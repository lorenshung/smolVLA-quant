"""
test_rms_norm_isa_vs_vrf.py
---------------------------
Compares three implementations of RMSNorm on multiple 32x32 bfloat16 inputs:

  1. PyTorch reference  -- float32 rsqrt in one pass (ideal baseline)
  2. VRF               -- VectorRTLFunctions BF16 hardware model
                          (RTL pairwise BF16 reduction tree for row-sum)
  3. ISA               -- SmolVLARmsNormProgram via cycle-accurate Simulation
                          (torch.sum/sqrt/reciprocal per instruction exec)

Per-input RMSE table + first-row outputs so differences are visible.

Run:
    cd /path/to/npu_model        # NPU_MODEL_ROOT (default: this repo's npu_model submodule)
    CUDA_VISIBLE_DEVICES=0 /path/to/npu_model/.venv/bin/python3.14 \\
        /path/to/smolVLA-quant/experiments/test_rms_norm_isa_vs_vrf.py
"""

import io
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import torch

# -- repo roots ---------------------------------------------------------------
_SMOLVLA = Path(__file__).resolve().parent.parent
_NPU     = Path(os.environ.get("NPU_MODEL_ROOT", _SMOLVLA / "npu_model"))
for p in [str(_SMOLVLA), str(_NPU)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# -- imports ------------------------------------------------------------------
from npu_model.configs.programs.smolvla_rms_norm import (
    SmolVLARmsNormProgram,
    INPUT,
    DRAM_X_H0, DRAM_X_H1,
    DRAM_INV_DIM, DRAM_EPS,
    DRAM_OUT_H0, DRAM_OUT_H1,
)
from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation

from funct_models_vector.vector_rtl_forward import VectorRTLFunctions
from smolvla_inout.vpu_decomp import _vpu_rsum_all


# =============================================================================
# 1. PyTorch reference  (float32, one-shot rsqrt -- the math ideal)
# =============================================================================

def pytorch_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


# =============================================================================
# 2. VRF  (BF16 RTL lane-box model, pairwise reduction tree for row-sum)
# =============================================================================

def vrf_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    vrf = VectorRTLFunctions(num_lanes=16)
    xb  = x.to(torch.bfloat16)
    sq      = vrf.square(xb)
    row_sum = _vpu_rsum_all(vrf, sq)                          # BF16 pairwise tree
    inv_dim = torch.full_like(row_sum, 1.0 / 32.0)
    mean_sq = vrf.mul(row_sum, inv_dim)
    denom   = vrf.add(mean_sq, torch.full_like(mean_sq, eps))
    inv_rms = vrf.rcp(vrf.sqrt(denom))
    return vrf.mul(xb, inv_rms.expand_as(xb)).to(x.dtype)


# =============================================================================
# 3. ISA  (cycle-accurate simulation; arithmetic = torch.* per exec method)
# =============================================================================

_INV_DIM_TILE = torch.full((32, 16), 1.0 / 32.0, dtype=torch.bfloat16)
_EPS_TILE     = torch.full((32, 16), 1e-6,        dtype=torch.bfloat16)


def isa_rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Run ISA simulation with arbitrary 32x32 bf16 input x."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        trace_path = f.name
    try:
        program = SmolVLARmsNormProgram()
        sim = Simulation(
            hardware_config=DefaultHardwareConfig(),
            logger_config=LoggerConfig(filename=trace_path),
            program=program,
            verbose=False,
        )
        # Overwrite DRAM with the new input (program pre-loaded seed=42 data)
        xb = x.to(torch.bfloat16)
        sim.core.arch_state.write_dram(
            DRAM_X_H0, xb[:, :16].contiguous().view(torch.uint8)
        )
        sim.core.arch_state.write_dram(
            DRAM_X_H1, xb[:, 16:].contiguous().view(torch.uint8)
        )
        sim.core.arch_state.write_dram(
            DRAM_INV_DIM, _INV_DIM_TILE.contiguous().view(torch.uint8)
        )
        sim.core.arch_state.write_dram(
            DRAM_EPS, _EPS_TILE.contiguous().view(torch.uint8)
        )

        with redirect_stdout(io.StringIO()):
            sim.run(max_cycles=100_000)

        h0 = _read_dram(sim, DRAM_OUT_H0, (32, 16))
        h1 = _read_dram(sim, DRAM_OUT_H1, (32, 16))
        sim.close()
        return torch.cat([h0, h1], dim=-1).to(x.dtype)
    finally:
        try:
            Path(trace_path).unlink(missing_ok=True)
        except OSError:
            pass


def _read_dram(sim, base_addr: int, shape: tuple) -> torch.Tensor:
    n_bytes = 1
    for d in shape:
        n_bytes *= d
    n_bytes *= 2  # bf16 = 2 bytes
    data = sim.core.arch_state.read_dram(base_addr, n_bytes)
    return data.view(torch.bfloat16).reshape(shape).clone()


# =============================================================================
# Helpers
# =============================================================================

def rmse(a, b):
    return (a.float() - b.float()).pow(2).mean().sqrt().item()

def maxabs(a, b):
    return (a.float() - b.float()).abs().max().item()


# =============================================================================
# Main
# =============================================================================

SEEDS = [42, 0, 1, 7, 99]   # seed=42 matches the npu_model fixed input


def main():
    W = 70
    print("=" * W)
    print("RMSNorm comparison  --  32x32 bfloat16, multiple inputs")
    print("=" * W)

    hdr = f"{'seed':>6}  {'VRF vs PT':>12}  {'ISA vs PT':>12}  {'ISA vs VRF':>12}"
    print("\nPer-input RMSE:")
    print(hdr)
    print("-" * len(hdr))

    all_stats = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        x = torch.randn(32, 32, dtype=torch.bfloat16)

        out_pt  = pytorch_rms_norm(x)
        out_vrf = vrf_rms_norm(x)
        out_isa = isa_rms_norm(x)

        stats = dict(
            seed=seed, x=x,
            pt=out_pt, vrf=out_vrf, isa=out_isa,
            vrf_pt=rmse(out_vrf, out_pt),
            isa_pt=rmse(out_isa, out_pt),
            isa_vrf=rmse(out_isa, out_vrf),
        )
        all_stats.append(stats)
        print(f"  {seed:>4}  {stats['vrf_pt']:>12.4e}  {stats['isa_pt']:>12.4e}  {stats['isa_vrf']:>12.4e}")

    # -- per-input first-row outputs ------------------------------------------
    print(f"\n{'=' * W}")
    print("First-row outputs  (cols 0-7 of row 0)")
    print("=" * W)

    for s in all_stats:
        print(f"\nseed={s['seed']}")
        print(f"  input  : {s['x'][0, :8].tolist()}")
        print(f"  PyTorch: {s['pt'][0, :8].tolist()}")
        print(f"  VRF    : {s['vrf'][0, :8].tolist()}")
        print(f"  ISA    : {s['isa'][0, :8].tolist()}")

    # -- aggregate summary -----------------------------------------------------
    print(f"\n{'=' * W}")
    print("Aggregate (mean over all seeds)")
    print("-" * W)
    avg = lambda key: sum(s[key] for s in all_stats) / len(all_stats)
    print(f"  VRF vs PyTorch  mean RMSE = {avg('vrf_pt'):.4e}")
    print(f"  ISA vs PyTorch  mean RMSE = {avg('isa_pt'):.4e}")
    print(f"  ISA vs VRF      mean RMSE = {avg('isa_vrf'):.4e}")


if __name__ == "__main__":
    main()
