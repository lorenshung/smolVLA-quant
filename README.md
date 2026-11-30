# smolVLA-quant

Hardware-accurate matmul and vector-op simulation framework for [SmolVLA](https://huggingface.co/lerobot/smolvla_base).

Routes every `nn.Linear` and attention score matmul through a hardware-accurate
Inner Product Tree (IPT) functional model, and routes every vector operation
(RMSNorm, activations, elementwise ops) through `VectorRTLFunctions` — a
lane-exact BF16 simulation of the hardware vector unit.

Both simulation paths are independent and optional. Omitting both gives a
zero-RMSE BF16 passthrough for verifying that the patching infrastructure
itself introduces no error.

---

## Run an atlas-torchao export on the GPU, bit-exact to Atlas

`fx_executor` runs an exported model node by node on an NVIDIA GPU, computing every value exactly as the Atlas chip
does under atlascc-20261128's compiled program. It is checked word for word against atlascc's own `reference_eval`:
0 mismatches on SmolVLA's prefix (4.5 B words) and denoise step (209 M words).

**You need:** an NVIDIA GPU; a Python env with torch (CUDA), this repo's requirements and `nvidia-cuda-nvrtc-cu12`
(12.8+ for Blackwell); an atlascc-20261128 install (CPU only; at BWRC: `/bwrcq/scratch/reednicolas/atlascc-20261128`);
an FX phase bundle from atlas-torchao's FP8 export, with a passing `verify_bundle.json` (for SmolVLA, atlas-ft's
`scripts/fx_export.sh` makes the `prefix` and `denoise_step` bundles). Run everything from the repo root.

```bash
# 1. Once: clone and fetch the fpEX exp model (not tracked; sha256-checked)
git clone --recurse-submodules git@github.com:lorenshung/smolVLA-quant.git && cd smolVLA-quant
scripts/fetch_fpex_model.sh

# 2. Compile the bundle with atlascc (CPU, clean env)
CC=/bwrcq/scratch/reednicolas/atlascc-20261128
env -i HOME=$HOME PATH=/usr/bin:/bin bash -c "source $CC/activate && atlascc deploy BUNDLE -o DEPLOY"

# 3. Routes (atlascc's per-node placement) + a reference dump of every node (CPU)
env -i HOME=$HOME PATH=/usr/bin:/bin bash -c "source $CC/activate && \
  python3 -B fx_executor/refeval/run_ref_cc.py DEPLOY REF [--inputs INPUTS.npz]"

# 4. Run on the GPU and compare with the reference, zero tolerance
python -m fx_executor.verify run DEPLOY/capture REF out.json --program cc1128 [--inputs INPUTS.npz]
```

**Pass** = `mismatched_words`, `nodes_with_mismatch` and `problems` all 0 in `out.json`. The command still exits 1:
the reference's RoPE buffer writes (`reference_entries_not_compared`: 120 per denoise step, 155 per prefix) are folded
into one node on the GPU, and every node reading them is compared.

Then use it:
- **Closed loop in LIBERO** (the simulator calls the executor over the chip link): atlas-ft `scripts/chip_eval.sh`.
- **One SmolVLA action chunk** (prefix, then 10 denoise steps):
  `python -m fx_executor.run_chunk time PREFIX_CAPTURE PREFIX_ROUTES STEP_CAPTURE STEP_ROUTES HOST_INPUTS.npz out.json --cuda-graph`.
  About 1.7 s per chunk on an RTX PRO 6000.

Notes:
- Expect hours on CPU for steps 2–3 for SmolVLA. The denoise-step deploy takes about 3 h. The reference takes
  about 2.5 min per denoise step and about 6 h per prefix frame.
- atlascc-20261128 refuses to compile SmolVLA's prefix for the board, but its selected plan exists. Run step 3 with
  `--selection-only TARGET_RULES.json` (atlas-ft guide §4.3).
- `--backend triton` (or `FX_KERNEL_BACKEND=triton`) uses the Triton kernels instead of CUDA; the words are identical.
- Full walkthrough, troubleshooting and the recorded results: `docs/numerics-gpu.md` in
  [ucb-ee290c/atlas-ft](https://github.com/ucb-ee290c/atlas-ft). Executor internals: `fx_executor/README.md`.
  Every exactness gate in one command: `fx_executor/tests/run_suite.sh`.

## What it simulates

### Matrix path (linear layers + attention)

Every `nn.Linear` is replaced with a `QuantLinear` that delegates the matmul to a
hardware-accurate functional model:

```
x_fp8, w_fp8 = quantize_to_fp8_e4m3(x, w)       # po2-scaled per-tensor
y             = functional_model(x_fp8, w_fp8, b)  # hardware-accurate BF16 accumulation
```

Attention score matmuls (`Q@K^T` and `weights@V`) use the same functional model
via `patch_attn_smolvla` (VLM text + expert layers) and `patch_attn_idefics3_eager`
(SigLIP vision encoder).

### Vector path

`patch_vector_ops` installs a `TorchDispatchMode` that routes all vector operations
through `VectorRTLFunctions` (lane-box RTL-accurate simulation, BF16 in → BF16 out):

`add`, `sub`, `mul`, `pow`, `div`, `reciprocal`, `sqrt`, `sin`, `cos`, `tanh`,
`log2`, `exp`, `neg`, `sum` — plus fused composite ops `native_layer_norm`,
`_softmax`, `gelu`, `silu` which are decomposed into VPU primitive sequences.

---

## Architecture components

RMSE is measured per layer and aggregated across five components:

| Component | Layers |
|---|---|
| `vision` | SigLIP ViT encoder (Idefics3) — 12 layers, no GQA |
| `transformer` | SmolVLM2 text backbone — 16 layers |
| `language` | SmolVLM2 cross-attention and language projection |
| `action_expert` | SmolVLA action-expert transformer — 16 layers |
| `action_head` | Flow-matching action projection MLPs |

---

## Requirements

- Python >= 3.10
- PyTorch >= 2.1
- CUDA GPU (tested on L40S)
- `numba` for `ipt_numba` (recommended fastest FM)
- `lerobot` for real dataset evaluation

`npu_model` (for ISA simulation experiments) is included as a git submodule
and requires Python >= 3.12.

---

## Setup

### 1. Clone with submodules

```bash
git clone --recurse-submodules https://github.com/chloe-wong/smolVLA-quant.git
cd smolVLA-quant
```

If you already cloned without `--recurse-submodules`:
```bash
git submodule update --init --recursive
```

### 2. Create and activate environment

```bash
conda create -n smolvla python=3.10
conda activate smolvla
```

### 3. Install dependencies

```bash
pip install -e .
pip install numba
pip install lerobot
```

> `lerobot` pulls in `transformers`, `huggingface-hub`, and dataset utilities
> automatically.

### 4. Install npu_model (for ISA simulation experiments only)

```bash
cd npu_model
pip install -e .
cd ..
```

> `npu_model` requires Python >= 3.12. If your main env is 3.10, create a
> separate env or use the `uv` venv inside `npu_model/` (see its README).

### 5. Verify install

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/run_eval.py \
    --label baseline_check \
    --n-batches 1 --steps 2
```

Expected output: `RMSE = 0.0` for every layer (passthrough sanity check).

---

## Quick start

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/run_eval.py \
    --label smolvla_full_v1 \
    --functional-model ipt_numba \
    --vec-functional-model vector \
    --ops linear,conv2d,attention \
    --steps 10
```

Results are written to `experiments/results/<label>/`:

| File | Contents |
|---|---|
| `config.json` | Exact parameters used |
| `chronological.csv` | One row per op call in execution order |
| `grouped.csv` | Same rows sorted by (component, layer_name) |
| `summary.csv` | Per-component aggregate RMSE stats |
| `worst_layers.csv` | Top-20 layers by relative RMSE |
| `per_layer.csv` | Combined matrix + vector RMSE per transformer layer |

A top-level `experiments/results/all_runs_summary.csv` accumulates one row
per run across all configs.

---

## Common configs

```bash
# Matrix path only — hardware-accurate matmuls, passthrough vector ops
python experiments/run_eval.py --label mx_only \
    --functional-model ipt_numba \
    --ops linear,conv2d,attention

# Vector path only — passthrough matmuls, hardware-accurate vector ops
python experiments/run_eval.py --label vec_only \
    --vec-functional-model vector

# Full hardware path — both matrix and vector
python experiments/run_eval.py --label full_hw \
    --functional-model ipt_numba \
    --vec-functional-model vector \
    --ops linear,conv2d,attention

# Baseline sanity check — zero RMSE expected
python experiments/run_eval.py --label baseline

# Action components only
python experiments/run_eval.py --label action_only \
    --functional-model ipt_numba \
    --active-groups action_expert,action_head

# Real dataset (requires lerobot/droid_1.0.1 cached locally)
LEROBOT_ROOT=/path/to/lerobot python experiments/run_eval.py \
    --label real_data \
    --functional-model ipt_numba \
    --vec-functional-model vector \
    --ops linear,conv2d,attention \
    --dataset lerobot/droid_1.0.1 \
    --steps 10
```

---

## Key CLI flags

| Flag | Default | Description |
|---|---|---|
| `--label` | *(required)* | Output folder name under `results/` |
| `--functional-model` | passthrough | Matmul FM: `ipt_numba`, `ipt_c`, `python_ipt_base` |
| `--vec-functional-model` | passthrough | Vector FM: `vector` |
| `--ops` | `linear` | Op types: `linear`, `conv2d`, `attention` |
| `--active-groups` | all | Components: `vision`, `transformer`, `language`, `action_expert`, `action_head` |
| `--pretrained` | `lerobot/smolvla_base` | HF Hub model ID |
| `--n-batches` | 4 | Number of observation batches |
| `--steps` | 10 | Diffusion steps per batch |
| `--dataset` | `lerobot/droid_1.0.1` | HF Hub dataset ID or local path |
| `--gpu` | 0 | CUDA device index |
| `--trace` | off | Log every op call with shape + RMSE to stdout |

---

## Passthrough (zero-RMSE baseline)

Omitting both `--functional-model` and `--vec-functional-model` gives BF16 passthrough:

- **Matrix path:** `QuantLinear` receives `QuantFormat.BFLOAT16` — quantization
  is a no-op, original weights and activations pass through unchanged.
- **Vector path:** `VectorQuantMode` has `functional_model=None`, so
  `__torch_dispatch__` falls through to `return func(*args, **kwargs)` —
  the original PyTorch op runs unchanged.

Use this to verify the patching infrastructure adds zero error before enabling
hardware simulation.

---

## Functional models

### Matrix functional models

Each `nn.Linear` gets its own model instance via a factory `(in_features, out_features) → model`.
The model receives raw `(x, w, b)` tensors, quantizes to FP8 E4M3 internally, and
returns a hardware-accurate BF16 result.

| Name | Description | Speed |
|---|---|---|
| `python_ipt_base` | Pure Python reference | Very slow |
| `ipt_numba` | Parallel Numba JIT kernel | Fast (recommended) |
| `ipt_c` | C/ctypes compiled kernel | Fastest (requires pi0-quant C ext) |

All models simulate: E4M3 inputs with po2 scaling, BF16 partial sums, BF16 output.

### Adding a new matrix functional model

```python
from smolvla_inout.functional_models import register_functional_model

def my_factory(in_features: int, out_features: int):
    return MyModel(in_features, out_features)

register_functional_model("my_model", my_factory)
```

Then pass `--functional-model my_model` to `run_eval.py`.

### Vector functional model

`--vec-functional-model vector` routes all vector ops through `VectorRTLFunctions`
from `funct_models_vector/vector_rtl_forward.py`. Each op is executed by the
corresponding hardware lane box:

| Op type | Hardware accurate? |
|---|---|
| add, sub, mul | Yes — AddSubSumVec |
| rcp, sqrt | Yes — MulRec / Sqrt |
| sin, cos | Yes — SinCosVec |
| tanh | Yes — TanhRec LUT |
| log2, exp, exp2 | Yes — Log / Exp |
| RMSNorm | Decomposed: square → rsum → mul → add → sqrt → rcp → mul |
| Softmax | Decomposed: rmax → sub → exp → rsum → rcp → mul |
| GELU (tanh approx) | Decomposed into VPU primitives |
| SiLU | Decomposed: neg → exp → add → rcp → mul |

---

## GPU ports of the matrix units

`funct_models_ipt/ipt_torch` and `ipt_triton` (inner product trees) and `func_models_sa/systolic_torch` and
`systolic_triton` (systolic array) run the matrix models on a CUDA GPU, bit-exact against `ipt_numba` / `ipt_c` and
`systolic_c`. Registered as `ipt_torch`, `ipt_triton`, `systolic_torch`, `systolic_triton`. Tests, benchmarks and an
FX-bundle runner: `experiments/gpu_port/matrix/README.md`.

---

## Attention layer coverage

SmolVLA has three distinct attention implementations that each require a
separate patcher:

| Patcher | Layers covered | Method |
|---|---|---|
| `patch_attn_idefics3_eager` | 12 SigLIP vision encoder layers | Module-level patch on `modeling_smolvlm.eager_attention_forward` |
| `patch_attn_smolvla` | 16 VLM text + 16 expert layers | Instance method via `types.MethodType` on the model |

Both patchers check instance `id()` to avoid double-patching. Together they cover
every attention score matmul in a full SmolVLA forward pass.

---

## Programmatic API

```python
from smolvla_inout import (
    QuantGroup, StatsTracker, QuantFormat,
    patch_model, unpatch_model,
    patch_attn_smolvla, unpatch_attn_smolvla,
    patch_attn_idefics3_eager, unpatch_attn_idefics3_eager,
    patch_vector_ops, unpatch_vector_ops,
    get_functional_model_factory,
)
from funct_models_vector.vector_rtl_forward import VectorRTLFunctions

mx_tracker  = StatsTracker()
vec_tracker = StatsTracker()
active      = {QuantGroup.ACTION_EXPERT, QuantGroup.ACTION_HEAD}
factory     = get_functional_model_factory("ipt_numba")

patch_model(model,
    mx_input_fmt=QuantFormat.FLOAT8_E4M3,
    mx_output_fmt=QuantFormat.BFLOAT16,
    tracker=mx_tracker,
    active_groups=active,
    functional_model_factory=factory,
)
attn_handles = patch_attn_smolvla(model, active_groups=active,
                                   tracker=mx_tracker, functional_model_factory=factory)
patch_attn_idefics3_eager(model, active_groups=active,
                           tracker=mx_tracker, functional_model_factory=factory)

vrf = VectorRTLFunctions(num_lanes=16)
vec_handles, vec_ctx = patch_vector_ops(model, active_groups=active,
                                         tracker=vec_tracker, functional_model=vrf)

with torch.no_grad(), vec_ctx:
    actions = model.sample_actions(device, obs, num_steps=10)

mx_tracker.summary().print()
vec_tracker.summary().print()

unpatch_model(model)
unpatch_attn_smolvla(attn_handles)
unpatch_attn_idefics3_eager()
unpatch_vector_ops(vec_handles)
```

---

## ISA simulation experiments

`experiments/test_rms_norm_isa_vs_vrf.py` compares the NPU ISA implementation
of RMSNorm against the VRF and PyTorch on multiple inputs. Requires
`npu_model` (included as a submodule, needs Python >= 3.12):

```bash
cd npu_model
CUDA_VISIBLE_DEVICES=0 /path/to/python3.12 \
    ../experiments/test_rms_norm_isa_vs_vrf.py
```

`experiments/test_kernels_unit.py` runs per-kernel RMSE unit tests for all
SmolVLA operation types using tiny synthetic inputs:

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/test_kernels_unit.py
```

---

## Package layout

```
smolvla_inout/
├── quant_types.py          QuantFormat enum, quant()
├── quant_linear.py         QuantLinear: drop-in nn.Linear replacement
├── quant_vector.py         VectorQuantMode: TorchDispatchMode for vector ops
├── vpu_decomp.py           VPU decompositions + _VEC_FM_DISPATCH table
├── model_patcher.py        patch_model(), patch_attn_*(), QuantGroup
├── functional_models.py    Registry for functional model factories
├── stats_tracker.py        StatsTracker: per-layer Welford RMSE accumulator
├── hw_float_ops.py         Hardware-faithful BF16 float ops
├── _dispatch_guards.py     Re-entrancy guard (shared by quant_linear + quant_vector)
├── matmul_io_store.py      Per-call matmul I/O capture (for debugging)
└── vector_io_store.py      Per-call vector op I/O capture

funct_models_vector/
├── vector_rtl_forward.py   VectorRTLFunctions torch adapter
├── vector_engine_model.py  VectorEngineModel lane-box routing
└── lane_boxes/             Individual lane box implementations (add, mul, sqrt, ...)

funct_models_ipt/
├── python_ipt_base/        Pure Python IPT ("python_ipt_base")
├── ipt_numba/              Numba JIT IPT ("ipt_numba")  ← recommended
└── ipt_c/                  C/ctypes IPT ("ipt_c", requires pi0-quant C ext)

func_models_sa/
└── systolic_c/             Systolic array C kernel

npu_model/                  Git submodule — NPU ISA + cycle-accurate simulator

experiments/
├── run_eval.py             Main evaluation runner
├── test_kernels_unit.py    Per-kernel RMSE unit tests (synthetic inputs)
├── test_rms_norm_isa_vs_vrf.py  ISA vs VRF vs PyTorch RMSNorm comparison
└── test_patching.py        Patching infrastructure smoke tests
```
