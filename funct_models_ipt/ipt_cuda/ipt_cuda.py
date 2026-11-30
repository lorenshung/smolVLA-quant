"""CUDA kernel for the IPT functional model: a line-for-line port of funct_models_ipt/ipt_triton (ipt_cuda.cu),
compiled at runtime by NVRTC (nvrtc_kernels). Same contracts and variants as ipt_triton; bit-exact with it, with the
torch port and with npu-model (tests: fx_executor/tests/test_ipt_variants.py --impl cuda,
funct_models_ipt/ipt_cuda/test_ipt_cuda.py). Nothing here imports Triton.
"""
from __future__ import annotations

from pathlib import Path

import torch

from nvrtc_kernels import Module

_SIG = "pppppiiiiqqqqqq"     # A, W, SEED, SE, OUT, M, N, K, T, sam, swn, som, sab, swb, sob
MODULE = Module((Path(__file__).with_name("ipt_cuda.cu")).read_text(), "ipt_cuda",
                {f"ipt_{v}_{pop}_bm{bm}": _SIG for v in ("numba", "model47", "b97b2f5") for pop in ("bf16", "e4m3")
                 for bm in (2, 8)})

# NORM: a tile total shorter than 8 significant bits is normalised. PZERO: BF16 underflow gives +0. Every variant
# uses PZERO, as npu_model's rtl_math.ipt_row does (b97b2f5, the oracle). The RTL can instead give -0 on a negative
# total that underflows to a zero fraction (FPUtils.alignedIntToIEEE clamps the recoded exponent to 0 and keeps the
# sign; AnchorAccumulationTree.scala:126-129 sanitizes only subnormal and NaN), which the lane model's underflow
# tail (_underflow_tail) reproduces; no variant selects it. With PZERO, "numba" equals "b97b2f5".
# Same table as ipt_triton.VARIANTS.
VARIANTS = {"numba": dict(NORM=True, PZERO=True), "model47": dict(NORM=False, PZERO=True),
            "b97b2f5": dict(NORM=True, PZERO=True)}


def bias_seed(b_codes: torch.Tensor | None, n: int, device) -> torch.Tensor:
    """E4M3 bias codes -> the BF16 words compute_lanes_batch's first tile effectively adds (ipt_triton.bias_seed)."""
    if b_codes is None:
        return torch.zeros(n, dtype=torch.int32, device=device)
    b = b_codes.to(torch.int32) & 0xFF
    e = (b >> 3) & 0xF
    f = b & 7
    flush = (e == 0) | ((e == 0xF) & (f == 7))
    word = ((b >> 7) << 15) | ((e - 7 + 127) << 7) | (f << 4)
    return torch.where(flush, 0, word).to(torch.int32)


def _codes(x):
    return x.contiguous().view(torch.uint8) if x.dtype != torch.uint8 else x.contiguous()


def _launch(variant, out_e4m3, a, w, seed, se, out, M, N, K, T, strides, B, block_m):
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: one of {sorted(VARIANTS)}")
    if block_m not in (2, 8):
        raise ValueError("block_m: 2 or 8")
    if M == 0 or N == 0 or B == 0:
        return
    name = f"ipt_{variant}_{'e4m3' if out_e4m3 else 'bf16'}_bm{block_m}"
    grid = (-(-M // block_m), -(-N // 32), B)
    MODULE(name, a.device.index)(grid, (32, block_m), [a, w, seed, se, out, M, N, K, T, *strides])


def _block_m(M, block_m):
    return block_m if block_m is not None else (8 if M >= 64 else 2)


def ipt_bits(a_codes: torch.Tensor, w_codes: torch.Tensor, b_codes: torch.Tensor | None = None, scale_exp=0,
             out_e4m3: bool = False, block_m: int | None = None, vec_len: int = 32, variant: str = "numba") -> torch.Tensor:
    """Same contract as ipt_triton.ipt_bits: [M, K] x [N, K] uint8 codes -> [M, N] int32 words (variant "numba",
    "model47" or "b97b2f5")."""
    if vec_len != 32:
        raise ValueError("the CUDA kernel is built for K32 tiles")
    dev = a_codes.device
    a, w = _codes(a_codes), _codes(w_codes)
    M, K = a.shape
    N = w.shape[0]
    T = (K + 31) // 32
    seed = bias_seed(b_codes, N, dev)
    se = torch.as_tensor(scale_exp, dtype=torch.int32, device=dev).expand(N).contiguous()
    out = torch.empty(M, N, dtype=torch.int32, device=dev)
    _launch(variant, out_e4m3, a, w, seed, se, out, M, N, K, T,
            (a.stride(0), w.stride(0), out.stride(0), 0, 0, 0), 1, _block_m(M, block_m))
    return out


def ipt_bits_batched(a_codes: torch.Tensor, w_codes: torch.Tensor, variant: str = "numba", block_m: int | None = None,
                     vec_len: int = 32) -> torch.Tensor:
    """[B, M, K] x [B, N, K] uint8 codes -> [B, M, N] int32 BF16 readout words, no bias, BF16 pop (ipt_triton's
    ipt_bits_batched): ipt_bits on each batch entry in one launch (grid z)."""
    if vec_len != 32:
        raise ValueError("the CUDA kernel is built for K32 tiles")
    a, w = _codes(a_codes), _codes(w_codes)
    B, M, K = a.shape
    N = w.shape[1]
    T = (K + 31) // 32
    seed = torch.zeros(N, dtype=torch.int32, device=a.device)
    out = torch.empty(B, M, N, dtype=torch.int32, device=a.device)
    _launch(variant, False, a, w, seed, seed, out, M, N, K, T,
            (a.stride(1), w.stride(1), out.stride(1), a.stride(0), w.stride(0), out.stride(0)), B, _block_m(M, block_m))
    return out


def ipt_linear_codes(a_codes, w_codes, b_codes=None, scale_exp=0, out_e4m3=False, **kw):
    from funct_models_ipt.ipt_torch.ipt_torch import decode_bits
    return decode_bits(ipt_bits(a_codes, w_codes, b_codes, scale_exp, out_e4m3, **kw), out_e4m3)


class IPTLinearCuda:
    """Drop-in for funct_models_ipt.ipt_numba.ipt_rtl_linear.IPTLinearRTLFunction, on the GPU (CUDA kernel)."""

    def __init__(self, out_e4m3: bool = False, device=None):
        self.out_e4m3 = out_e4m3
        self.device = device
        self._w_cache = None

    def __call__(self, x_q, w_q, b_q=None, scale_exp: int = 0):
        from funct_models_ipt.ipt_torch.ipt_torch import encode_e4m3
        dev = self.device or (x_q.device if x_q.is_cuda else torch.device("cuda"))
        key = (w_q.data_ptr(), tuple(w_q.shape), str(w_q.device), getattr(w_q, "_version", None))
        if self._w_cache is None or self._w_cache[0] != key:
            self._w_cache = (key, encode_e4m3(w_q.to(dev)), w_q)
        a = encode_e4m3(x_q.reshape(-1, x_q.shape[-1]).to(dev))
        b = encode_e4m3(b_q.to(dev)) if b_q is not None else None
        y = ipt_linear_codes(a, self._w_cache[1], b, scale_exp, self.out_e4m3)
        return y.to(x_q.device).reshape(*x_q.shape[:-1], w_q.shape[0])
