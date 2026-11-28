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

The IPT variant is switchable (`--variant`): `b97b2f5` (default; the npu-model commit `reference_eval` pins),
`model47` (npu-model 47b8599, the name in atlascc's MXU1 policy) or `numba` (the audited lane model). On the base
denoise step all three give identical words (no tile total cancels below 8 bits).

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
