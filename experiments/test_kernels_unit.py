#!/usr/bin/env python3
"""
test_kernels_unit.py
--------------------
Per-kernel RMSE unit tests for ipt_numba (matmul) and VectorRTLFunctions (vector).

No model loading, no dataset — tiny synthetic inputs, completes in seconds.
Tests every op category that appears in SmolVLA:

  IPT / QuantLinear    — weight-activation matmuls (all linear layers)
  IPT / QuantConv2d    — patch-embedding Conv2d (im2col → IPT)
  IPT / Attn Q@K^T     — attention score matmul
  IPT / Attn attn@V    — attention context matmul
  VRF / pointwise      — add, sub, mul, div, rsqrt, sqrt, sin, cos, exp, log2, tanh, ...
  VRF / reductions     — rsum, rmax, mean
  VRF / composite      — LayerNorm, Softmax, GELU, SiLU
  VRF / dispatch       — TorchDispatchMode end-to-end interception

Parallelism note:
  ipt_numba uses @njit(parallel=True) + prange(batch) in _numba_kernels.py:234.
  Parallelism kicks in automatically when batch > 1.

Usage:
  /path/to/venv/bin/python experiments/test_kernels_unit.py
  /path/to/venv/bin/python experiments/test_kernels_unit.py --fm ipt_numba,systolic_c
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from smolvla_inout.quant_linear import QuantLinear
from smolvla_inout.model_patcher import QuantConv2d
from smolvla_inout.quant_types import QuantFormat
from smolvla_inout.hw_float_ops import quantize_bf16_to_e4m3
from smolvla_inout.stats_tracker import Component
from smolvla_inout.quant_vector import VectorQuantMode
from smolvla_inout._dispatch_guards import _in_quant_guard
from smolvla_inout.functional_models import get_functional_model_factory
from smolvla_inout.vpu_decomp import (
    _vpu_rsum_all, _vpu_rmax_all,
    _vpu_layer_norm, _vpu_softmax, _vpu_gelu_tanh, _vpu_silu,
)
from funct_models_vector.vector_rtl_forward import VectorRTLFunctions

torch.manual_seed(42)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).pow(2).mean().sqrt().item()


def _hdr(title: str) -> None:
    print(f"\n{'='*75}")
    print(f"  {title}")
    print(f"{'='*75}")
    print(f"  {'kernel / shape':<35}  {'[FM | aten op]':<28}  rmse")
    print(f"  {'-'*35}  {'-'*28}  --------")


def _row(label: str, fm_op: str, rmse_val: float) -> None:
    print(f"  {label:<35}  {fm_op:<28}  {rmse_val:.4e}")


# ---------------------------------------------------------------------------
# IPT helper: po2-quantize tensors → E4M3 norm → call FM → rescale
# ---------------------------------------------------------------------------

def _ipt_mm(fm, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """
    Compute x @ w.T using IPT FM with E4M3 pre-quantization.

    Mirrors QuantLinear.forward exactly (no bias).
    Returns bfloat16 on the same device as x.
    """
    _in_quant_guard.active = True
    try:
        x_fp8, sx = quantize_bf16_to_e4m3(x.bfloat16())
        w_fp8, sw = quantize_bf16_to_e4m3(w.bfloat16())
    finally:
        _in_quant_guard.active = False
    x_norm = x_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    w_norm = w_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    y_us = fm(x_norm, w_norm, None)
    return (y_us * (2.0 ** (sx + sw))).bfloat16()


# ---------------------------------------------------------------------------
# Section 1: QuantLinear — weight-activation matmul
# ---------------------------------------------------------------------------

def test_quant_linear(fm_name: str) -> None:
    _hdr(f"QuantLinear (mm / addmm)  —  {fm_name}")
    factory = get_functional_model_factory(fm_name)

    configs = [
        # (batch, in_features, out_features)
        (4,  64,  128),    # tiny
        (4,  256, 512),    # medium
        (4, 1024, 2048),   # transformer-scale
    ]
    for B, C_in, C_out in configs:
        lin = nn.Linear(C_in, C_out, bias=True).bfloat16()
        fm  = factory(C_in, C_out)
        ql  = QuantLinear(
            linear=lin,
            mx_input_fmt=QuantFormat.BFLOAT16,
            mx_output_fmt=QuantFormat.BFLOAT16,
            component=Component.LANGUAGE,
            functional_model=fm,
        )
        x = torch.randn(B, C_in).bfloat16()
        with torch.no_grad():
            y_ref = lin(x)
            y_fm  = ql(x)
        _row(f"B={B} in={C_in} out={C_out}", f"[{fm_name} | mm: x@w^T+b]", _rmse(y_ref, y_fm))


# ---------------------------------------------------------------------------
# Section 2: QuantConv2d — patch-embedding convolution (im2col path)
# ---------------------------------------------------------------------------

def test_quant_conv2d(fm_name: str) -> None:
    _hdr(f"QuantConv2d  (conv2d → im2col → IPT)  —  {fm_name}")
    factory = get_functional_model_factory(fm_name)

    configs = [
        # (B, C_in, C_out, H, W, kernel, padding)
        (1, 16, 32,  8,  8, 3, 1),
        (2, 32, 64, 16, 16, 3, 1),
    ]
    for B, C_in, C_out, H, W, k, pad in configs:
        conv = nn.Conv2d(C_in, C_out, k, padding=pad, bias=False).bfloat16()
        fm   = factory(C_in * k * k, C_out)   # im2col input width
        qc   = QuantConv2d(
            conv=conv,
            mx_input_fmt=QuantFormat.BFLOAT16,
            mx_output_fmt=QuantFormat.BFLOAT16,
            component=Component.VISION,
            layer_name="test.patch_embedding",
            functional_model=fm,
        )
        x = torch.randn(B, C_in, H, W).bfloat16()
        with torch.no_grad():
            y_ref = conv(x)
            y_fm  = qc(x)
        _row(f"B={B} C={C_in}→{C_out} {H}×{W} k={k}", f"[{fm_name} | conv2d→im2col→mm]", _rmse(y_ref, y_fm))


# ---------------------------------------------------------------------------
# Section 3: Attention Q@K^T  (IPT bmm)
# ---------------------------------------------------------------------------

def test_attn_qk(fm_name: str) -> None:
    _hdr(f"Attention Q@K^T  (bmm)  —  {fm_name}")
    factory = get_functional_model_factory(fm_name)

    configs = [
        # (Sq, Skv, D_head)
        ( 4,  8, 64),    # tiny
        (16, 16, 64),    # square
        (32, 64, 64),    # asymmetric (prefix-cache style)
    ]
    for Sq, Skv, D in configs:
        fm = factory(0, 0)   # IPT infers dims from tensor shapes
        q  = torch.randn(Sq, D).bfloat16()
        k  = torch.randn(Skv, D).bfloat16()

        y_ref = (q.float() @ k.float().T).bfloat16()     # reference: [Sq, Skv]
        y_fm  = _ipt_mm(fm, q, k)                        # fm(q, k, None) = q @ k^T
        _row(f"Sq={Sq} Skv={Skv} D={D}", f"[{fm_name} | bmm: Q@K^T]", _rmse(y_ref, y_fm))


# ---------------------------------------------------------------------------
# Section 4: Attention attn@V  (IPT bmm)
# ---------------------------------------------------------------------------

def test_attn_av(fm_name: str) -> None:
    _hdr(f"Attention attn@V  (bmm)  —  {fm_name}")
    factory = get_functional_model_factory(fm_name)

    configs = [
        # (Sq, Skv, Dv)
        ( 4,  8, 64),
        (16, 16, 64),
        (32, 64, 64),
    ]
    for Sq, Skv, Dv in configs:
        fm     = factory(0, 0)
        attn_w = torch.rand(Sq, Skv).bfloat16()    # attention probs ∈ [0,1]
        v      = torch.randn(Skv, Dv).bfloat16()

        y_ref = (attn_w.float() @ v.float()).bfloat16()   # [Sq, Dv]

        # Mirror patch_attn_smolvla: fm_av(attn_w_norm, v_norm.T, None)
        # IPT computes x @ w^T, so fm(attn_w, v^T, None) = attn_w @ v  ✓
        _in_quant_guard.active = True
        try:
            aw_fp8, saw = quantize_bf16_to_e4m3(attn_w)
            v_fp8,  sv  = quantize_bf16_to_e4m3(v)
        finally:
            _in_quant_guard.active = False
        aw_norm = aw_fp8.view(torch.float8_e4m3fn).to(torch.float32)
        v_norm  = v_fp8.view(torch.float8_e4m3fn).to(torch.float32)
        y_fm = (fm(aw_norm, v_norm.T.contiguous(), None) * (2.0 ** (saw + sv))).bfloat16()

        _row(f"Sq={Sq} Skv={Skv} Dv={Dv}", f"[{fm_name} | bmm: A@V]", _rmse(y_ref, y_fm))


# ---------------------------------------------------------------------------
# Section 5: VRF pointwise — direct API calls (no TorchDispatchMode)
# ---------------------------------------------------------------------------

def test_vrf_pointwise() -> None:
    _hdr("VRF pointwise ops  (direct API)")
    vrf = VectorRTLFunctions(num_lanes=16)
    N = 64

    x  = torch.randn(N).bfloat16()
    y  = torch.randn(N).bfloat16()
    xp = (x.abs() + 0.05).bfloat16()   # positive, safe for log/sqrt/rsqrt/rcp

    # (label, aten_op, ref_tensor, vrf_tensor)
    tests = [
        ("add  [64]",           "add.Tensor",          x + y,                    vrf.add(x, y)),
        ("sub  [64]",           "sub.Tensor",          x - y,                    vrf.sub(x, y)),
        ("mul  [64]",           "mul.Tensor",          x * y,                    vrf.mul(x, y)),
        ("div  [64]  →rcp·mul", "div.Tensor",          x / (y.abs()+0.05),       vrf.mul(x, vrf.rcp(y.abs()+0.05))),
        ("rsqrt [64] →sqrt·rcp","rsqrt.default",       torch.rsqrt(xp),          vrf.rcp(vrf.sqrt(xp))),
        ("sqrt  [64]",          "sqrt.default",        torch.sqrt(xp),           vrf.sqrt(xp)),
        ("rcp   [64]",          "reciprocal.default",  torch.reciprocal(xp),     vrf.rcp(xp)),
        ("sin   [64]",          "sin.default",         torch.sin(x),             vrf.sin(x)),
        ("cos   [64]",          "cos.default",         torch.cos(x),             vrf.cos(x)),
        ("exp   [64]",          "exp.default",         torch.exp(x / 10),        vrf.exp(x / 10)),
        ("exp2  [64]",          "exp2.default",        torch.exp2(x / 10),       vrf.exp2(x / 10)),
        ("log2  [64]",          "log2.default",        torch.log2(xp),           vrf.log2(xp)),
        ("tanh  [64]",          "tanh.default",        torch.tanh(x),            vrf.tanh(x)),
        ("neg   [64]",          "neg.default",         -x,                       vrf.sub(torch.zeros_like(x), x)),
        ("square [64] pow(x,2)","pow.Tensor_Scalar",   x ** 2,                   vrf.square(x)),
        ("cube   [64] pow(x,3)","pow.Tensor_Scalar",   x ** 3,                   vrf.cube(x)),
        ("pairwise_max [64]",   "pairmax",             torch.maximum(x, y),      vrf.pairwise_max(x, y)),
        ("pairwise_min [64]",   "pairmin",             torch.minimum(x, y),      vrf.pairwise_min(x, y)),
    ]

    for label, aten_op, y_ref, y_vrf in tests:
        _row(label, f"[VRF | {aten_op}]", _rmse(y_ref, y_vrf))


# ---------------------------------------------------------------------------
# Section 6: VRF reductions
# ---------------------------------------------------------------------------

def test_vrf_reductions() -> None:
    _hdr("VRF reductions  (direct API)")
    vrf = VectorRTLFunctions(num_lanes=16)

    x = torch.randn(4, 64).bfloat16()
    K = x.shape[-1]

    # rsum: staged pair-wise row sum → (..., 1)
    y_ref_sum  = x.float().sum(dim=-1, keepdim=True)
    y_vrf_sum  = _vpu_rsum_all(vrf, x)
    _row("rsum [4,64]→[4,1]", "[VRF | sum.dim_IntList]", _rmse(y_ref_sum, y_vrf_sum))

    # rmax: staged pair-wise row max → (..., 1)
    y_ref_max  = x.float().amax(dim=-1, keepdim=True)
    y_vrf_max  = _vpu_rmax_all(vrf, x)
    _row("rmax [4,64]→[4,1]", "[VRF | amax.default]", _rmse(y_ref_max, y_vrf_max))

    # mean: rsum / K
    y_ref_mean = x.float().mean(dim=-1, keepdim=True)
    y_vrf_mean = vrf.mul(_vpu_rsum_all(vrf, x), torch.full_like(_vpu_rsum_all(vrf, x), 1.0 / K))
    _row("mean [4,64]→[4,1]  (rsum÷K)", "[VRF | mean.dim]", _rmse(y_ref_mean, y_vrf_mean))


# ---------------------------------------------------------------------------
# Section 7: VRF composite (fused) ops
# ---------------------------------------------------------------------------

def test_vrf_composite() -> None:
    _hdr("VRF composite / fused ops  (direct API)")
    vrf = VectorRTLFunctions(num_lanes=16)

    B, K = 4, 64
    x = torch.randn(B, K).bfloat16()

    # LayerNorm
    w_ln = torch.ones(K).bfloat16()
    b_ln = torch.zeros(K).bfloat16()
    y_ref = F.layer_norm(x.float(), [K], w_ln.float(), b_ln.float(), 1e-5).bfloat16()
    y_vrf = _vpu_layer_norm(vrf, x, w_ln, b_ln, 1e-5)
    _row("layer_norm [4,64]", "[VRF | native_layer_norm]", _rmse(y_ref, y_vrf))

    # Softmax
    y_ref = F.softmax(x.float(), dim=-1).bfloat16()
    y_vrf = _vpu_softmax(vrf, x, dim=-1)
    _row("softmax [4,64] dim=-1", "[VRF | _softmax.default]", _rmse(y_ref, y_vrf))

    # GELU (tanh approx)
    y_ref = F.gelu(x.float(), approximate="tanh").bfloat16()
    y_vrf = _vpu_gelu_tanh(vrf, x)
    _row("gelu_tanh [4,64]", "[VRF | gelu.default]", _rmse(y_ref, y_vrf))

    # SiLU
    y_ref = F.silu(x.float()).bfloat16()
    y_vrf = _vpu_silu(vrf, x)
    _row("silu [4,64]", "[VRF | silu.default]", _rmse(y_ref, y_vrf))


# ---------------------------------------------------------------------------
# Section 8: VRF via TorchDispatchMode (end-to-end interception path)
#
# Verifies that __torch_dispatch__ correctly intercepts each aten op and
# routes it through VRF.  RMSE should be ≈ same as direct-API tests above.
# ---------------------------------------------------------------------------

def test_vrf_dispatch() -> None:
    _hdr("VRF via TorchDispatchMode  (end-to-end interception)")
    vrf = VectorRTLFunctions(num_lanes=16)

    N = 64
    x  = torch.randn(N).bfloat16()
    y  = torch.randn(N).bfloat16()
    xp = (x.abs() + 0.05).bfloat16()

    def _dispatch_rmse(name: str, ref_fn, vrf_fn) -> None:
        y_ref = ref_fn().detach()
        _in_quant_guard.active = False
        with VectorQuantMode(functional_model=vrf):
            y_vrf = vrf_fn().detach()
        _row(f"dispatch {name} [{N}]", f"[VRF | {name}]", _rmse(y_ref, y_vrf))

    # For each op: ref_fn = native PyTorch, vrf_fn = same call inside dispatch mode
    _dispatch_rmse("add.Tensor",    lambda: x + y,                              lambda: x.clone() + y)
    _dispatch_rmse("sub.Tensor",    lambda: x - y,                              lambda: x.clone() - y)
    _dispatch_rmse("mul.Tensor",    lambda: x * y,                              lambda: x.clone() * y)
    _dispatch_rmse("sin.default",   lambda: torch.sin(x),                       lambda: torch.sin(x.clone()))
    _dispatch_rmse("cos.default",   lambda: torch.cos(x),                       lambda: torch.cos(x.clone()))
    _dispatch_rmse("rsqrt.default", lambda: torch.rsqrt(xp),                    lambda: torch.rsqrt(xp.clone()))
    _dispatch_rmse("sqrt.default",  lambda: torch.sqrt(xp),                     lambda: torch.sqrt(xp.clone()))
    _dispatch_rmse("exp.default",   lambda: torch.exp(x / 10),                  lambda: torch.exp(x.clone() / 10))
    _dispatch_rmse("tanh.default",  lambda: torch.tanh(x),                      lambda: torch.tanh(x.clone()))
    _dispatch_rmse("silu.default",  lambda: F.silu(x),                          lambda: F.silu(x.clone()))
    _dispatch_rmse("gelu.default",  lambda: F.gelu(x, approximate="tanh"),      lambda: F.gelu(x.clone(), approximate="tanh"))
    _dispatch_rmse("_softmax",      lambda: F.softmax(x, dim=0),                lambda: F.softmax(x.clone(), dim=0))
    w_ln = torch.ones(N).bfloat16()
    b_ln = torch.zeros(N).bfloat16()
    _dispatch_rmse("layer_norm",
        lambda: F.layer_norm(x.float(), [N], w_ln.float(), b_ln.float()).bfloat16(),
        lambda: F.layer_norm(x.clone().float(), [N], w_ln.float(), b_ln.float()).bfloat16(),
    )

    # In-place ops: in TARGET_OPS (intercepted) but pass through in FM path
    # (not in _VEC_FM_DISPATCH).  RMSE should be 0.0.
    a = x.clone(); b = y.clone()
    a_ref = x.clone(); a_ref.add_(y)
    _in_quant_guard.active = False
    with VectorQuantMode(functional_model=vrf):
        a.add_(b)
    _row("add_.Tensor [in-place residual]", "[VRF | add_.Tensor→vrf.add]", _rmse(a_ref, a))

    a = x.clone(); b = y.clone()
    a_ref = x.clone(); a_ref.mul_(y)
    _in_quant_guard.active = False
    with VectorQuantMode(functional_model=vrf):
        a.mul_(b)
    _row("mul_.Tensor [in-place weight]", "[VRF | mul_.Tensor→vrf.mul]", _rmse(a_ref, a))

    t = torch.arange(N, dtype=torch.bfloat16)
    y_ref_cs = torch.cumsum(t, dim=0)
    _in_quant_guard.active = False
    with VectorQuantMode(functional_model=vrf):
        y_vrf_cs = torch.cumsum(t.clone(), dim=0)
    _row("cumsum.default [passthrough]", "[TARGET_OPS | not in VRF]", _rmse(y_ref_cs, y_vrf_cs))


# ---------------------------------------------------------------------------
# Warm-up: trigger Numba JIT compilation before timed tests
# ---------------------------------------------------------------------------

def _warmup_ipt(fm_name: str) -> None:
    print(f"  Warming up {fm_name} JIT... ", end="", flush=True)
    factory = get_functional_model_factory(fm_name)
    fm_warm = factory(32, 32)
    x_w = torch.randn(2, 32).bfloat16()
    w_w = torch.randn(32, 32).bfloat16()
    _ipt_mm(fm_warm, x_w, w_w)
    print("done")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fm", default="ipt_numba",
                        help="Comma-separated FM names to test (default: ipt_numba)")
    args = parser.parse_args()
    fm_names = [s.strip() for s in args.fm.split(",") if s.strip()]

    print("=== SmolVLA kernel RMSE unit tests ===")
    print(f"  torch {torch.__version__}  device=cpu")
    print(f"  functional models: {fm_names}")

    for fm_name in fm_names:
        _warmup_ipt(fm_name)

    for fm_name in fm_names:
        test_quant_linear(fm_name)
        test_quant_conv2d(fm_name)
        test_attn_qk(fm_name)
        test_attn_av(fm_name)

    test_vrf_pointwise()
    test_vrf_reductions()
    test_vrf_composite()
    test_vrf_dispatch()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
