# fx_executor: SmolVLA phase graphs on the GPU, bit-exact to atlascc's schedule

Runs an exported SmolVLA FX phase bundle node by node and computes every node the way the Atlas chip does under
atlascc 3e52f0fd's plan, with Chloe Wong's RTL-faithful functional models ported to the GPU. Every node is
checked byte for byte against atlascc's own `reference_eval`.

## Pieces

| file | what |
|---|---|
| `refeval/prepare.py` | `atlasc deploy`'s capture + policy derivation for a bundle (atlasc install's Python) |
| `refeval/plan_dump.py` | atlascc's application planner on the capture, deploy's onchip options; writes `selected-plan.json` with buffer edges |
| `refeval/run_ref.py` | `reference_eval.evaluate` (unmodified) under the plan's per-node decisions; dumps every node's words and `routes.json` |
| `functionalize.py` | rewrites `empty_like`/`slice`/`copy_` (RoPE) and `add_` (residuals) into functional nodes; shared by both sides |
| `executor.py` | the walker: dispatches each node by its route (`routes.json`), mirroring `reference_eval`'s `_call` |
| `device_ops.py` | MXU1 (IPT Triton kernel + two BF16 exponent vmuls), VPU sequences on `TritonLanes`, activation quantizer |
| `host_ops.py` | RV64 host C arithmetic as eager torch: IEEE f32 RNE, BF16 adds exact, no CPU-scalar shortcuts |
| `verify.py` | byte comparison against a `run_ref` dump: `isolated` (teacher-forced per node) or `run` (free-running) |
| `tests/test_ipt_variants.py` | IPT variants vs npu-model 47b8599 / b97b2f5 and `reference_eval`'s MXU1 chain |
| `tests/traps.py` | negative controls: near-miss implementations and how many words they change |
| `dump_all.py` + `refeval/check_all.py` | sharded per-node check: every node evaluated by `reference_eval.evaluate` on a one-node graph fed the executor's values (same decisions, splits and relaxations as `run_ref`), in parallel processes. All nodes matching implies the sequential run matches (induction over source order); minutes instead of hours for a prefix |
| `dump_nodes.py` + `refeval/check_nodes.py` | the same for chosen nodes |

## Routes and arithmetic

| route (atlascc plan) | executor |
|---|---|
| `already_quantized` (qlinear, qk, pv) | IPT Triton kernel, K32 ascending, BF16-seeded continuation, M/N/K zero padded; then `(readout * 2^lhs) * 2^rhs` as two `vmul`s; f32 outputs widened exactly. Exponents outside [-50, 47] refuse (atlascc takes a scalar fallback or refuses). |
| `activation_quantize_device`, `static_quantize`, `dynamic_quantize` | one implementation: BF16 words (F32 rounded RNE), static or group-amax exponent (`ref`/`nc`), refused outside +-127, FP8Pack with byte `exp + 127` (Chloe's encoder) |
| `pointwise` (bf16 mul) | `vmul`, operand codes 0 or [0x2000, 0x5f00], finite normal result |
| `pointwise_math` rsqrt / silu | `vrecip(vsqrt(x))`; `vmul(x, vrecip(vadd(1, vexp(-x))))`, inputs narrowed RNE, results widened |
| `masked_softmax` | two-pass 32-wide tiles: masked lanes and pad = -32, `vredmax` + `vmaximum` LTR, `vsub`, `vexp`, `vmul` keep, `vredsum` + chop `vadd` LTR, one `vrecip`, `vmul`; rowspan80 domain refused outside |
| `reduction` + host `f32_div` (mean) | tiled `vredsum` + chop `vadd` from +0 (operand narrowed RNE, -0 -> +0), widened, IEEE f32 divide by N on the host |
| `float_arithmetic` (host) | IEEE f32 RNE ops in eager torch; BF16 + BF16 adds exact then RNE |
| `exact_float_device` casts / adds | exact widening, RNE narrowing of finite values, f32 adds |

The IPT variant is switchable (`--variant`). The three differ only in how one K32 instruction converts its 32-bit
anchor-aligned total to BF16:

| variant | short totals (< 8 significant bits) | BF16 underflow | what it is |
|---|---|---|---|
| `numba` | normalised | the lane model's signed underflow tail (can give -0) | Chloe's audited lane model (`ipt_numba`), = npu-model after 19caa5c except the signed zero |
| `model47` | not normalised (low bits used as the mantissa) | +0 | npu-model 47b8599, the commit atlascc's MXU1 policy name ("model47") refers to |
| `b97b2f5` (default) | normalised | +0 | npu-model b97b2f5, the commit atlascc 3e52f0fd's `reference_eval` pins and cross-checks its MXU1 integer chain against |

`tests/test_ipt_variants.py`: `b97b2f5` == npu-model b97b2f5 == `reference_eval.device.matmul_codes`; `model47` ==
npu-model 47b8599; they differ on tiles whose total cancels below 8 bits. BF16 underflow is unreachable from E4M3
operands (the smallest nonzero total is far above 2^-126), so `numba` and `b97b2f5` agree on every reachable input.
On the denoise steps (base, p1, the 10 chunk steps) all three give identical words. On the base prefix (diagnostic
run), `numba` equals `b97b2f5` on every node, but `model47` differs: 1 word of 12,582,912 at n690 (vision layer 1
`qk_matmul`; 0xB7200000 vs 0xB7000000, a tile total that cancels below 8 bits), cascading to 218 words in 111
nodes. Which variant the silicon implements therefore changes real outputs. That is an open question for the
atlascc author (its policy says "model47"; its `reference_eval` pins b97b2f5).

## Prefix: atlascc refuses this bundle; diagnostic mode

Under the plan, two input-domain guards fail on the base prefix. The executor raises at both, and so does
`reference_eval`; the compiled program's softmax wrapper would return INPUT_DOMAIN:

* n697 (vision layer 1 softmax, image 0) and n1696 (the same layer, image 1): 79 and 83 rows whose kept-score span
  is up to 88.5 and 85.75, over rowspan80's 80. The bundle's policy selects rowspan80; atlascc's rowspan96 would
  admit these, but `reference_eval` accepts only the absolute32 and rowspan80 domains.
* every text-layer masked softmax (n2627, ...: 15 nodes): 510 rows with no kept key (34 padded language tokens x 15
  heads; `keep_self_for_padded` off). The selected `masked_softmax` refuses empty rows; atlascc's guarded variant
  (`empty_rows_zero`) is in the derived policy but not selected.

`--diag-softmax-span 96 --diag-guarded-softmax` (verify, run_chunk, run_ref) relaxes exactly these guards, on both
sides identically, and never the arithmetic: span bound 96 (rowspan96's bound) and, for empty rows, atlascc's guarded
lowering (merlin `tiled_softmax.py:240-248`: `s = vmaximum(s, 1)` before `vrecip`, so empty rows give p = 0 and
nonempty rows are unchanged). `reference_eval` has no guarded adapter: `run_ref.relax_softmax_span` makes it from
`placed_device._softmax`'s own source by asserted text substitutions. Diagnostic mode is off by default, is printed
and recorded, and every report splits nodes and words into `strict_verified` and `diagnostic_only`. The second group
holds the nodes that needed a relaxed guard plus every node depending on them, and in a chunk every step, because
the steps read the prefix's K / V.

## Action chunk

`chunk.py` is the host loop (loop_manifest.json): step i takes x_t (noise, then the previous Euler output), time
`euler.times[i]`, lerobot's time embedding (precomputed; t = 1 reproduces the capture's bytes), the step capture's
mask and RoPE tables (same observation as the prefix capture), and the prefix's 32 K / V outputs. Euler is
`x + float32(-0.1) * v` in f32. `refeval/run_chunk_ref.py` runs the reference chain (one `run_ref` per step);
`run_chunk.py verify` runs the executor chain and compares every phase. `run_chunk.py time` runs the chunk with all
glue on the GPU, deferred domain checks and value freeing.

## Running

Reference side (atlasc install, CPU; once per bundle / input set):

    I=/bwrcq/scratch/reednicolas/atlasc-20261119-r13b
    env -i HOME=$HOME PATH=/usr/bin:/bin bash -c "source $I/activate; \
      python3 -B fx_executor/refeval/prepare.py BUNDLE OUT/capture-dir && \
      python3 -B fx_executor/refeval/plan_dump.py OUT/capture-dir/capture OUT/capture-dir/precision-policy.json OUT/plan && \
      python3 -B fx_executor/refeval/run_ref.py OUT/capture-dir/capture OUT/plan OUT/ref [--inputs inputs.npz]"

Executor and comparison (GPU, the vla venv):

    CUDA_VISIBLE_DEVICES=0 python -m fx_executor.verify isolated CAPTURE OUT/ref out.json
    CUDA_VISIBLE_DEVICES=0 python -m fx_executor.verify run CAPTURE OUT/ref out.json [--stop-after NODE_ID]

## Where the reference is not stock reference_eval

`reference_eval` refuses parts of these graphs. `run_ref.py` supplies exactly these pieces and records each use.
A node verified through one of them shows that the executor matches what this harness composed from
`reference_eval`'s or npu-model's primitives in the plan's order. It does not show that stock `reference_eval`
evaluates the node. Specifically:

* **Decisions.** No native compile ran, so decisions come from the planner's `selected-plan.json` through
  `reference_eval`'s own `_join_rows` / `SelectedDecisions.node_rules`, without manifest digests. The softmax
  declarations (policy, rowspan80 domain, exclusion bits 0xff7f0000) come from the planner's adapter
  (`application.py:1191-1193`).
* **Stage splits.** Ops the plan splits across host and device have no `stages.CONTRACTS` entry, so they are
  composed in the plan's order:
  - `mean.dim`: device `_sum`, host f32 divide;
  - the norm-weight mul: exact widen, host f32 mul;
  - `layer_norm`: model2MLIR `build_layer_norm_body` under the plan's routes;
  - tanh `gelu`: atlascc `gelu.py` `GeluTiling` on npu-model's tables;
  - `where`: host select.

  Stock `reference_eval` refuses at the first `mean.dim`. Its own device mean (`placed_device._reduce`) would
  divide with `vmul(vrecip)`, which is not what the plan selects. The gelu and layer_norm matches show that two
  implementations of the sequence read from atlascc's lowering agree; `reference_eval` has no opinion on them.

| composed by the harness | denoise step (2120 call nodes) | prefix (4041 call nodes) |
|---|---:|---:|
| functionalized: RoPE `empty_like`/`copy_` -> `cat` | 24 | 31 |
| functionalized: `add_` -> `add` (layer 0 bf16+f32 also split: host add, device cast) | 32 (+2) | 30 |
| layout-only nodes outside `evaluator._HOST_OPS` (`expand_as`, `split`, `flatten`) | 25 | 33 |
| no plan region, evaluated as source host ops (constructors, integer/bool mask ops) | 0 | 18 |
| adapters: `index.Tensor` (no handler), `to.device` f32 -> bool (no conversion) | 0 | 2 + 4 |
| splits: `mean.dim` / mul / `layer_norm` / `gelu` / `where` | 33 / 1 / 0 / 0 / 0 | 31 / 1 / 50 / 24 / 2 |

Every other node goes through stock `reference_eval` handlers.

## Prefix: atlascc refuses this bundle; diagnostic mode

Under the plan, two input-domain guards fail on the base prefix. The executor raises at both, and so does
`reference_eval`; the compiled program's softmax wrapper would return INPUT_DOMAIN:

* n697 (vision layer 1 softmax, image 0) and n1696 (the same layer, image 1): 79 and 83 rows whose kept-score span
  is up to 88.5 and 85.75, over rowspan80's 80. The bundle's policy selects rowspan80; atlascc's rowspan96 would
  admit these, but `reference_eval` accepts only the absolute32 and rowspan80 domains.
* every text-layer masked softmax (n2627, ...: 15 nodes): 510 rows with no kept key (34 padded language tokens x 15
  heads; `keep_self_for_padded` off). The selected `masked_softmax` refuses empty rows; atlascc's guarded variant
  (`empty_rows_zero`) is in the derived policy but not selected.

`--diag-softmax-span 96 --diag-guarded-softmax` (verify, run_chunk, run_ref) relaxes exactly these guards, on both
sides identically, and never the arithmetic: span bound 96 (rowspan96's bound) and, for empty rows, atlascc's guarded
lowering (merlin `tiled_softmax.py:240-248`: `s = vmaximum(s, 1)` before `vrecip`, so empty rows give p = 0 and
nonempty rows are unchanged). `reference_eval` has no guarded adapter: `run_ref.relax_softmax_span` makes it from
`placed_device._softmax`'s own source by asserted text substitutions. Diagnostic mode is off by default, is printed
and recorded, and every report splits nodes and words into `strict_verified` and `diagnostic_only`. The second group
holds the nodes that needed a relaxed guard plus every node depending on them, and in a chunk every step, because
the steps read the prefix's K / V.

## Action chunk

`chunk.py` is the host loop (loop_manifest.json): step i takes x_t (noise, then the previous Euler output), time
`euler.times[i]`, lerobot's time embedding (precomputed; t = 1 reproduces the capture's bytes), the step capture's
mask and RoPE tables (same observation as the prefix capture), and the prefix's 32 K / V outputs. Euler is
`x + float32(-0.1) * v` in f32. `refeval/run_chunk_ref.py` runs the reference chain (one `run_ref` per step);
`run_chunk.py verify` runs the executor chain and compares every phase. `run_chunk.py time` runs the chunk with all
glue on the GPU, deferred domain checks and value freeing.

## Running

Reference side (atlasc install, CPU; once per bundle / input set):

    I=/bwrcq/scratch/reednicolas/atlasc-20261119-r13b
    env -i HOME=$HOME PATH=/usr/bin:/bin bash -c "source $I/activate; \
      python3 -B fx_executor/refeval/prepare.py BUNDLE OUT/capture-dir && \
      python3 -B fx_executor/refeval/plan_dump.py OUT/capture-dir/capture OUT/capture-dir/precision-policy.json OUT/plan && \
      python3 -B fx_executor/refeval/run_ref.py OUT/capture-dir/capture OUT/plan OUT/ref [--inputs inputs.npz]"

Executor and comparison (GPU, the vla venv):

    CUDA_VISIBLE_DEVICES=0 python -m fx_executor.verify isolated CAPTURE OUT/ref out.json
    CUDA_VISIBLE_DEVICES=0 python -m fx_executor.verify run CAPTURE OUT/ref out.json [--stop-after NODE_ID]

## Where the reference is not stock reference_eval

`reference_eval` refuses parts of these graphs. `run_ref.py` supplies exactly these pieces, and records each use:

* no native compile ran, so decisions come from the planner's `selected-plan.json` through `reference_eval`'s own
  `_join_rows` / `SelectedDecisions.node_rules`, without manifest digests; the masked-softmax declaration
  (policy, rowspan80 domain, exclusion bits 0xff7f0000) comes from the planner's adapter;
* `functionalize.py` (24 RoPE buffers, 32 `add_` in the denoise step);
* layout-only nodes outside `evaluator._HOST_OPS` (`expand_as`, `split`: 25) are admitted with no arithmetic;
* ops the plan splits across host and device without a `stages.CONTRACTS` entry are composed from
  `reference_eval`'s own primitives in the plan's order: `mean.dim` (33: device `_sum`, host f32 divide) and layer 0's
  input-norm weight mul (1: exact widen, host f32 mul). Stock `reference_eval` refuses at the first `mean.dim`. Its
  own device mean (`placed_device._reduce`) would divide with `vmul(vrecip)`, which is not what the plan selects.

## Results (zero tolerance, words = every BF16 / F32 / integer word of every result)

"computed" excludes the weights and phase inputs that placeholders load. Outputs are in /scratch/lorenhung/demo-out/executor/.

| rung | bundle | mode | nodes (computed) | words (computed) | mismatches |
|---|---|---|---:|---:|---:|
| (a) every node teacher-forced | base denoise_step | strict | 2202 (1893) | 210,363,445 (108,565,214) | 0 |
| (b) layer 0 free-running | base denoise_step | strict | 481 (172) | 111,191,503 (9,393,272) | 0 |
| (c) full step free-running | base denoise_step | strict | 2202 (1893) | 210,363,445 (108,565,214) | 0 |
| (c) | p1 denoise_step | strict | 2202 (1893) | 210,363,445 (108,565,214) | 0 |
| (d) prefix free-running | base prefix | strict | 680 (151) | 511,713,175 (263,474,324) | 0, then both refuse at n697 |
| (d) prefix, per node | base prefix | DIAGNOSTIC | 3624 | 4,267,902,183 | 0 |
| (e) 10 chained steps, sequential reference | base | DIAGNOSTIC (prefix K / V) | 22,020 (18,930) | 2,103,634,450 (1,085,652,140) | 0 |
| (e) prefix + 10 steps, sequential references | base | DIAGNOSTIC | 26,174 (22,555) | 6,621,587,964 (5,355,366,803) | 0 |
| (e) prefix + 10 steps, per node | p1 | DIAGNOSTIC | 22,544 | 5,353,538,323 | 0 |

The strict denoise rungs use the step capture's own inputs: atlas-torchao's fixture, whose K / V came from torch,
not from a chip prefix.

Per chunk on the RTX PRO 6000 (shared): eager 3.6 s, CUDA graphs 1.38 s (prefix about 0.7 s of IPT kernel time);
peak GPU memory 1.06 GB.

Notes on scope:

* **Guards the executor adds.** Besides `reference_eval`'s guards, the executor refuses exponents outside [-50, 47]
  at exponent restoration (atlascc's direct-route range, `exponent_restoration.py:17-19`; `reference_eval` does not
  check it; never triggered here). The GELU input domain is my reading of `gelu.py:43-52`, mirrored in the
  reference adapter.
* **The guarded floor.** In diagnostic mode the floor `vmaximum(s, 1)` is also applied to the unmasked vision
  softmaxes. It is a no-op on nonempty rows (they hold an exp(0) = 1 lane, and chopped adds of nonnegative partials
  never drop below it). Measured: the diagnostic dump equals the strict reference on all 150 nodes before n697,
  including vision layer 0's softmax (263,474,324 words).
* **Per-node checks.** `check_all` feeds every node contiguous `.npy` inputs, so it cannot see `reference_eval`
  refusals that depend on layout (`view` or `clone` of a non-contiguous source). Only a sequential `run_ref` shows
  those. The base prefix's diagnostic sequential run (`09-ref-prefix-base-DIAG-span96-guarded`) completed:
  EXPECTED, 4571 nodes, 3.1 h of CPU numpy.
* **Anchor to torch.** The strict denoise output against the capture's torch golden: relative RMS 3.5%, cosine
  0.9994 (`04-verify-denoise-base/anchor_vs_torch_golden.json`). This is at quantization-noise level, so the shared
  pieces (`functionalize.py`, the mirrored compositions) show no gross error.
* **CUDA graphs.** A replay with one fully masked query row reports the refusal (n456); a clean replay equals eager.
