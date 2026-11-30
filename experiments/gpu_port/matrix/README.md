# GPU ports of the matrix units

Both Atlas matrix units, ported to the GPU in two forms each. The torch ports are the readable reference; the Triton
kernels are what to run. Every port is tested for bit-exactness against the CPU models in this repo, comparing raw
output words (BF16 bits or E4M3 bytes) at the code level: E4M3 bytes in, words out, no float rescale.

| unit | CPU model (reference) | torch port | Triton kernel |
|---|---|---|---|
| MXU1, inner product trees (IPT) | `funct_models_ipt/ipt_numba` (`compute_lanes_batch`), `funct_models_ipt/ipt_c` | `funct_models_ipt/ipt_torch` | `funct_models_ipt/ipt_triton` |
| MXU0, systolic array (SA) | `func_models_sa/systolic_c` (`sa_linear_call`) | `func_models_sa/systolic_torch` | `func_models_sa/systolic_triton` |

All four take `(a_codes [M, K] uint8, w_codes [N, K] uint8, b_codes [N] or None, scale_exp, out_e4m3)` and return
`[M, N]` int32 words. The schedule is the CPU models': K tiles of 32 in ascending order, chained through the BF16
accumulator, zero-padded tails, BF16 pop, or an E4M3 pop at the last tile with the E8M0 shift clamped to [-128, 127].
They are registered as functional models `ipt_torch`, `ipt_triton`, `systolic_torch` and `systolic_triton`.

The IPT ports take `variant="numba"` (default: the audited lane model, equal to npu-model after 19caa5c) or
`variant="model47"` (npu-model 47b8599, which atlascc 3e52f0fd pins: a tile total with fewer than 8 significant
bits is not normalised, and underflow gives +0).

The two units give different words on the same operands (on Gaussian operands, K = 960, about 94% of lanes differ,
by a median of about 3% relative), so a bit-exact claim has to name the unit. atlascc lowers every quantized matmul
to MXU1, the IPT.

## Tests

From the repo root, with a CUDA GPU (Triton needs one; the torch ports also run on CPU with `--device cpu`):

    # IPT vs ipt_numba (and ipt_c with --also-c): random codes incl. subnormal / 0x7F / 0xFF codes, E4M3 pop with
    # per-lane exponents, bias, ragged K and N, edge values, and (--smolvla) operands from a real SmolVLA chunk
    python -m funct_models_ipt.ipt_torch.test_ipt_torch_vs_numba --impl torch
    python -m funct_models_ipt.ipt_torch.test_ipt_torch_vs_numba --impl triton --also-c --smolvla

    # IPT, both variants, vs npu-model rtl_math.ipt_row at 47b8599 and HEAD (needs a git checkout of npu_model,
    # NPU_MODEL_GIT); includes tiles whose total cancels below 8 bits, where the variants differ
    python -m funct_models_ipt.ipt_torch.test_ipt_vs_npu_model --impl triton

    # SA vs the C model (also reports how often IPT and SA disagree)
    python -m func_models_sa.systolic_torch.test_sa_vs_c --impl torch
    python -m func_models_sa.systolic_torch.test_sa_vs_c --impl triton

Each exits non-zero on any mismatched word. `--smolvla` needs lerobot and atlas-arm-sim (see the script).

## Benchmarks

    python experiments/gpu_port/matrix/bench_ipt.py OUT.json     # numba vs torch (eager, compiled) vs Triton
    python experiments/gpu_port/matrix/bench_sa.py OUT.json      # C vs torch vs Triton

Shapes are SmolVLA's: expert MLP (50 x 720 -> 2048), VLM MLP (177 x 960 -> 2560) and the vision MLP
(1024 x 768 -> 3072). The per-chunk figure extrapolates the slowest rate to one `lerobot/smolvla_libero` chunk
(prefix plus 10 denoising steps: 2.6e11 multiply-accumulates).

## Running an FX phase bundle on the IPT

`fx_bundle_run.py` executes an atlas-torchao SmolVLA phase bundle (`fx_export --native-fp8`) with every
`atlas::qlinear`, `qconv2d`, `qk_matmul` and `pv_matmul` on the IPT kernel, in the sequence atlascc lowers them to:
the IPT readout from the export's own codes, then `(readout * 2^lhs_exp) * 2^rhs_exp` as two BF16 multiplies by
powers of two, then the bias as a separate add. Softmax, norms and activations stay on torch.

    ATLAS_TORCHAO_SRC=<atlas-torchao>/src ARMSIM_ROOT=<atlas-arm-sim> FX_BUNDLES=<dir with the bundles> \
      python experiments/gpu_port/matrix/fx_bundle_run.py OUT.json [--chunk] [--check-encoder] [--variant model47]

`--check-encoder` compares atlas-torchao's activation encoder (`e4m3_vpack`) with this repo's FP8Pack model on every
BF16 pattern at shifts -16..16. `--chunk` runs one action chunk through atlas-arm-sim's host loop.
