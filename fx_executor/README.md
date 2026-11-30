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
| `device_ops.py` | MXU1 (IPT kernel + two BF16 exponent vmuls), VPU sequences on `CudaLanes` / `TritonLanes`, activation quantizer; kernel backend switch (see below) |
| `host_ops.py` | RV64 host C arithmetic as eager torch: IEEE f32 RNE, BF16 adds exact, no CPU-scalar shortcuts |
| `verify.py` | byte comparison against a `run_ref` dump: `isolated` (teacher-forced per node) or `run` (free-running) |
| `tests/test_ipt_variants.py` | IPT variants vs npu-model 47b8599 / b97b2f5 and `reference_eval`'s MXU1 chain |
| `tests/test_numerics_edge.py` | edge cases vs npu-model b97b2f5 / `reference_eval`, both backends + torch port: IPT underflow (every seed, every variant), row sum of +-inf, FP8Pack at every E8M0 byte, exponent restoration over the full exponent range |
| `tests/traps.py` | negative controls: near-miss implementations and how many words they change |
| `tests/run_suite.sh` (`suite.py`) | atlascc-20261128 (`--program cc1128`): every exactness gate, negative controls, CUDA graph == eager, determinism, speed and kernel profile in one command, REPORT.md per run (steps in `suite.py`'s docstring) |
| `dump_all.py` + `refeval/check_all.py` | sharded per-node check: every node evaluated by `reference_eval.evaluate` on a one-node graph fed the executor's values (same decisions, splits and relaxations as `run_ref`), in parallel processes. All nodes matching implies the sequential run matches (induction over source order); minutes instead of hours for a prefix |
| `dump_nodes.py` + `refeval/check_nodes.py` | the same for chosen nodes |

## Routes and arithmetic

| route (atlascc plan) | executor |
|---|---|
| `already_quantized` (qlinear, qk, pv) | IPT kernel (CUDA or Triton), K32 ascending, BF16-seeded continuation, M/N/K zero padded; then `readout * BF16(2^(lhs + rhs))` as one `vmul`, `reference_eval`'s `readout_bf16` for every exponent (atlascc's two-vmul fast path for factors in [-50, 47] gives the same words on every readout the IPT produces; outside it atlascc takes a scalar path, which `reference_eval` models the same way); f32 outputs widened exactly. |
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
| `numba` | normalised | +0 | Chloe's audited lane model (`ipt_numba`) with npu-model's +0 underflow; now identical to `b97b2f5` (see below) |
| `model47` | not normalised (low bits used as the mantissa) | +0 | npu-model 47b8599, the commit atlascc's MXU1 policy name ("model47") refers to |
| `b97b2f5` (default) | normalised | +0 | npu-model b97b2f5, the commit atlascc 3e52f0fd's `reference_eval` pins and cross-checks its MXU1 integer chain against |

`tests/test_ipt_variants.py`: `b97b2f5` == npu-model b97b2f5 == `reference_eval.device.matmul_codes`; `model47` ==
npu-model 47b8599; they differ on tiles whose total cancels below 8 bits. BF16 underflow is unreachable from E4M3
operands (the smallest nonzero total is far above 2^-126). Every variant gives +0 there, as npu-model's `ipt_row`
does; the RTL can give -0 on a negative total that underflows to a zero fraction (`FPUtils.alignedIntToIEEE` keeps
the sign of a clamped zero, `AnchorAccumulationTree.scala:126-129` sanitizes only subnormal and NaN), which the
lane model's `_underflow_tail` reproduces and the ports keep only for reference (seed 0x8001, no products: npu-model
and the ports 0x0000, RTL 0x8000). So `numba` and `b97b2f5` are identical.
On the denoise steps (base, p1, the 10 chunk steps) all three give identical words. On the base prefix (diagnostic
run), `numba` equals `b97b2f5` on every node, but `model47` differs: 1 word of 12,582,912 at n690 (vision layer 1
`qk_matmul`; 0xB7200000 vs 0xB7000000, a tile total that cancels below 8 bits), cascading to 218 words in 111
nodes. Which variant the silicon implements therefore changes real outputs. That is an open question for the
atlascc author (its policy says "model47"; its `reference_eval` pins b97b2f5).

## Kernel backends (CUDA and Triton)

The device arithmetic runs on one of two kernel sets, bit-identical to each other:

| | MXU1 | VPU lanes | FP8 pack |
|---|---|---|---|
| `cuda` | `funct_models_ipt/ipt_cuda` | `funct_models_vector/torch_port/vec_cuda` (`CudaLanes`) | `vec_cuda.pack_e4m3` |
| `triton` | `funct_models_ipt/ipt_triton` | `vec_triton` (`TritonLanes`) | `kernels.pack_e4m3` |

Select with `Executor(..., backend=)` / `Device(backend=)`, else `$FX_KERNEL_BACKEND`, else
`device_ops.DEFAULT_BACKEND` (`cuda`; `FX_KERNEL_BACKEND=triton` for the Triton kernels); the CLIs (`verify`, `served_check`, `backend_check`) take `--backend`. Triton is imported
only when selected. The CUDA kernels are the Triton kernels ported line for line to CUDA C++ (`*.cu` next to each
Triton file; the systolic array's too, `func_models_sa/systolic_cuda`, though no route uses it).

Toolchain: `nvrtc_kernels` compiles the `.cu` sources at first use with NVRTC 12.8 (the venv's
`nvidia-cuda-nvrtc-cu12`, which torch 2.11+cu128 ships) straight to an sm_120 CUBIN, caches it under
`~/.cache/smolvla_quant/nvrtc` (`$NVRTC_KERNEL_CACHE`), and launches through the driver API (`cuLaunchKernel`, ctypes)
on torch's current stream, so CUDA-graph capture works as for any torch kernel. The system nvcc (12.6) cannot target
sm_120, and nothing here needs nvcc, a host compiler or an extension build. Options: `-fmad=false -ftz=false
-prec-div=true -prec-sqrt=true`, never fast math (the Triton kernels compile with `enable_fp_fusion=False`).

On the CUDA backend the two launch-heavy host binary32 composites of the cc1128 program, `softmax_f32` and
`layer_norm_bf16` (the pinned torch CPU wheel's BF16 Welford), run as fused kernels (`host_math_cuda.cu`, one thread
per row) instead of one torch launch per step (`host_math_cc`, which the Triton backend keeps): the same binary32 /
binary64 operations in the same order, `fma32` included (its binary64 adds written as torch's `fma(+-1, b, a)`).
`tests/test_host_math_cuda.py` compares them with `host_math_cc` (expf_cr on all 2^32 inputs).

`python -m fx_executor.backend_check` checks a whole phase per backend: `expected` (the deploy's
`reference/expected.npz` on the capture's inputs) and `graph` (one CUDA graph captured on call A, replayed on call B
and A, each vs eager and the reference) and `cross` (both backends free-running, every node's words compared: for
phases without a reference dump). `python -m fx_executor.bench_backends` times both backends per kernel and per
call.

Checks (zero tolerance; outputs in /scratch/lorenhung/demo-out/cuda-port/):

| check | words compared | CUDA mismatches |
|---|---:|---:|
| vector kernels vs Triton and torch (`test_vec_cuda`): all 2^32 BF16 pairs x add/sub/mul/max/min, every unary table x 2^16 codes x 5 input dtypes, FP8 pack/unpack x 256 scales, ... | 22,435,804,461 per pair | 0 |
| IPT vs Triton, torch, npu-model, reference_eval (`test_ipt_cuda`, `test_ipt_variants`): K=1 all act x weight x bias codes per variant x pop x block, random ragged / batched / cancellation | 262,877,360 | 0 |
| systolic array vs Triton and torch (`test_sa_cuda`) / vs the C model (`test_sa_vs_c --impl cuda`) | 68,774,765 / 42,901 | 0 |
| cc1128 denoise calls 00001 and 00095 vs stock reference_eval (`verify run`, Triton not importable) | 209,431,445 each | 0 |
| 3e52f0fd base denoise (device softmax, row reduces) | 210,363,445 | 0 |
| deploy `reference/expected.npz` (capture inputs) | 1,600 (sha256 equal) | 0 |
| CUDA graph captured on call 00001, replayed on 00095 then 00001, vs eager and reference | 3 x 1,600 | 0 |
| fused softmax / layer_norm vs host_math_cc (`test_host_math_cuda`; expf_cr all 2^32 inputs) | 4,385,424,220 | 0 |
| prefix frame 030, CUDA (+ fused host math) vs Triton (+ torch host math), every node (`backend_check cross`) | 4,517,953,514 | 0 |
| quantizer scale / codes vs reference_eval, every BF16 magnitude x {ref, nc} (`test_quantize_scale`) | 6,229,176 | 0 |
| exactness suite (branch tests/exactness-suite merged), CUDA default | 40 gates PASS | 0 FAIL, 3 PENDING (prefix references still running) |

Speed on the RTX PRO 6000, `bench_backends` (demo-out/cuda-port/13-speed). The GPU and host are shared with another
user's job, so every number is contended and run-to-run spread is large (eager most of all: it is CPU-dispatch bound).
Kernel rows: each launch shape of a real call timed alone with CUDA events, median of 30 (prefix 7), summed over the
call's launches. Call rows: the whole phase through PhaseRunner, median of 30 (prefix 7). The `triton` backend also
uses host_math_cc's torch softmax / layer_norm; `cuda` the fused kernels.

| | denoise call 00001 Triton / CUDA | call 00095 Triton / CUDA | prefix frame 030 Triton / CUDA |
|---|---:|---:|---:|
| IPT kernels per call | 19.6 / 10.6 ms (148 launches) | 19.7 / 10.8 ms | 833 / 480 ms (334 launches) |
| vector ew + FP8 pack kernels per call | 1.6 / 1.4 ms | 10.7 / 7.2 ms (noisy) | 8.8 / 10.2 ms |
| whole call, CUDA graph replay | 75.9 / 60.0 ms | 86.0 / 64.6 ms | 2290 / 1082 ms |
| whole call, eager | 241 / 185 ms | 255 / 195 ms | 3618 / 1232 ms |

The call rows mix two changes (kernel port and fused host math). The port alone (07-speed, before the fused kernels):
CUDA-graph denoise call 90-94 -> 79-80 ms. The exactness suite's chunk (prefix + 10 denoise steps, CUDA graphs) read
2.97 s in run-01-full (Triton) and 1.70 s in demo-out/cuda-port/11-exactness-suite (CUDA default), but at host load
averages of about 39 and 12, so that pair is not like for like.

Kernels the phases above do not time (`bench_micro`, demo-out/cuda-port/15-extra-checks, Triton / CUDA, us):
ew add 2^20 words 4.4 / 4.3, pairmax 4.4 / 8.3, exp table 6.3 / 8.1, rcp table 6.4 / 7.3; row rsum and rmax
[750, 1024] 4.1 / 4.3 and 4.1 / 4.2; FP8 pack 2^20 slots 6.4 / 6.4, unpack 5.8 / 8.5; systolic array 50 x 720 x 720
365 / 191; host softmax [15, 50, 1024] torch 11,192 / fused 726; host layer_norm [1024, 768] torch 41,679 / fused 666.
A few small vector kernels are slower in CUDA by microseconds (one grid-stride kernel with runtime dtype switches).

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
| (d) prefix free-running, sequential reference | p1 | DIAGNOSTIC | 4154 (3625) | 4,517,953,514 (4,269,714,663) | 0 |

The strict denoise rungs use the step capture's own inputs: atlas-torchao's fixture, whose K / V came from torch,
not from a chip prefix.

Per chunk on the RTX PRO 6000 (shared), 3e52f0fd program: eager 3.6 s, CUDA graphs 1.38 s (prefix about 0.7 s of IPT
kernel time); peak GPU memory 1.06 GB.

atlascc-20261128 program (`--program cc1128`, `tests/run_suite.sh`, run 2026-11-29 on a contended GPU): chunk eager
6.8 s, CUDA graphs 2.97 s (prefix 2.16 s, denoise step 0.080 s); peak 1.05 GB eager. Per chunk under graphs the IPT
kernel is 1.33 s of 2.71 s kernel time; the host binary32 composites (layer_norm's Welford loop above all: 364k
elementwise launches in the prefix) are most of the rest. Report: /scratch/lorenhung/demo-out/exactness-suite/REPORT.md.

Notes on scope:

* **Guards the executor adds.** None at exponent restoration any more: outside [-50, 47] the executor computes
  `reference_eval`'s single multiply instead of refusing (`Device.restore`, `tests/test_numerics_edge.py`). The GELU
  input domain is my reading of `gelu.py:43-52`, mirrored in the reference adapter.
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
