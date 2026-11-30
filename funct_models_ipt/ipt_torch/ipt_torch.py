"""GPU (torch) port of the IPT functional model in funct_models_ipt/ipt_numba (_numba_kernels.compute_lanes_batch
and ipt_rtl_linear.IPTLinearRTLFunction).

Exactness: every rounding step of the numba kernel is reproduced with integer tensor ops (int32/int64 shifts, masks,
compares, where). Products come from the numba kernel's own 65536-entry LUT; the only float use is reading the bit
length of an int (< 2^32) through torch.frexp on its exact float64 value. No float add/mul/matmul touches the emulated
accumulation, so TF32, tensor cores and FMA contraction cannot change the bits.

One intended divergence: numba computes `sig_wide >> rshift` on int64 with rshift unbounded. For rshift >= 64 that is
undefined in LLVM (x86 masks the count to 6 bits). Mathematically the result is 0 (sig_wide < 2^32), which is what
this port returns. It only arises when the addend (bias / psum) exponent exceeds the largest product exponent by
more than 56; see the tests for whether numba hits it.

Entry points
  ipt_bits(a_codes, w_codes, b_codes=None, scale_exp=0, out_e4m3=False) -> int32 [M, N] raw output words (uint16)
  ipt_linear_codes(...)  same, decoded to float32 like ipt_rtl_linear.decode_model_output_bits
  IPTLinearTorch()       drop-in for IPTLinearRTLFunction: __call__(x_q, w_q, b_q=None, scale_exp=0)
"""
from __future__ import annotations

import os

import numpy as np
import torch

from funct_models_ipt.ipt_numba.converters import _E4M3_MUL_TO_PROD_LUT

SENTINEL = -1024
_LUTS: dict = {}


def _lut(name: str, device) -> torch.Tensor:
    key = (name, str(device))
    if key not in _LUTS:
        if name == "mul":
            t = torch.tensor(np.array(_E4M3_MUL_TO_PROD_LUT, dtype=np.int32))
        elif name == "enc":   # BF16 bits -> E4M3 byte, FP8Pack at shift 0 (funct_models_ipt/e4m3_input.py)
            from funct_models_ipt.e4m3_input import _lut as enc_lut
            t = torch.from_numpy(enc_lut().astype(np.int32))
        elif name == "dec":   # E4M3 byte -> float32 (ipt_rtl_linear._E4M3_FLOAT_LUT)
            from funct_models_ipt.ipt_numba.ipt_rtl_linear import _E4M3_FLOAT_LUT
            t = _E4M3_FLOAT_LUT.clone()
        _LUTS[key] = t.to(device)
    return _LUTS[key]


def _wrap32(v: torch.Tensor) -> torch.Tensor:
    v = v & 0xFFFFFFFF
    return torch.where((v & 0x80000000) != 0, v - 0x100000000, v)


def _ieee_to_aligned(bits, sign_bit, exp_mask, mant_bits, ieee_bias, anchor, int_width=32):
    """_bias_to_aligned (E4M3) / _psum_to_aligned (BF16). bits, anchor int64."""
    sign = (bits >> sign_bit) & 1
    ef = (bits >> mant_bits) & exp_mask
    frac = bits & ((1 << mant_bits) - 1)
    zero = (ef == 0) & (frac == 0)
    unb = ef - ieee_bias
    full = torch.where(ef == 0, frac, frac | (1 << mant_bits))
    rs = anchor - unb - (int_width - 1 - mant_bits)
    right = full >> rs.clamp(0, 63)
    left = full << (-rs).clamp(0, 63)
    mag = torch.where(rs >= 32, 0, torch.where(rs >= 0, right, torch.where(rs > -32, left, 0)))
    mag = mag & 0xFFFFFFFF
    out = _wrap32(torch.where(sign == 1, -mag, mag))
    return torch.where(zero, 0, out)


def _underflow_tail(sign, mant, biased):
    e = torch.clamp(biased + 129, min=0)
    sig9 = (((e >> 6) != 0).to(e.dtype) << 7) | mant
    d = ((sig9 >> 1) >> ((1 - (e & 7)) & 7)) & 0x7F
    return torch.where(d != 0, 0, sign << 15)


def _aligned_to_bf16(total, anchor, variant: str = "numba"):
    """_aligned_to_bf16 + _f64_to_bf16_rne, in integers. total int64 (already wrapped to int32 range).
    variant "model47": npu-model 47b8599 rtl_math.ipt_row (the arithmetic atlascc 3e52f0fd pins): a total with fewer than
    8 significant bits is not normalised (its low 7 bits become the mantissa field) and an underflow gives +0
    instead of the RTL underflow tail. npu-model 19caa5c moved to the numba behaviour. variant "b97b2f5" (npu-model
    b97b2f5, pinned by atlascc's reference_eval): normalised as "numba". Every variant gives +0 on underflow, as
    npu_model's ipt_row does; the RTL can give -0 there (the lane model's _underflow_tail, kept for reference; see
    ipt_triton.VARIANTS), so "numba" now equals "b97b2f5"."""
    norm, pzero = variant != "model47", True
    sign = (total < 0).to(torch.int64)
    a = total.abs()
    _, L = torch.frexp(a.to(torch.float64))      # a == m * 2^L, m in [0.5, 1): L = bit length (exact)
    L = L.to(torch.int64)
    unb = (L - 1) + anchor - 31
    s = L - 8
    sp = s.clamp(min=1)
    top8 = torch.where(s <= 0, a << (-s).clamp(min=0) if norm else a, a >> s.clamp(min=0))
    guard = torch.where(s > 0, (a >> (sp - 1)) & 1, 0)
    sticky = torch.where(s > 0, ((a & ((torch.ones_like(a) << (sp - 1)) - 1)) != 0).to(torch.int64), 0)
    top8 = top8 + (guard & (sticky | (top8 & 1)))
    carry = top8 >= 256
    top8 = torch.where(carry, top8 >> 1, top8)
    unb = torch.where(carry, unb + 1, unb)
    biased = unb + 127
    normal = (sign << 15) | (biased << 7) | (top8 & 0x7F)
    out = torch.where(biased >= 0xFF, torch.where(sign == 1, 0xFF7F, 0x7F7F),
                      torch.where(biased <= 0, torch.zeros_like(normal) if pzero else
                                  _underflow_tail(sign, top8 & 0x7F, biased), normal))
    return torch.where(a == 0, 0, out)


def _sanitize_bf16(bits):
    bits = bits & 0xFFFF
    ex = (bits >> 7) & 0xFF
    fr = bits & 0x7F
    sat = torch.where((bits & 0x8000) != 0, 0xFF7F, 0x7F7F)
    return torch.where(ex == 0, torch.where(fr == 0, bits, 0),
                       torch.where(ex == 0xFF, torch.where(fr != 0, 0, sat), bits))


def _rshift4_rne(x):
    trunc = (x >> 4) & 0xF
    guard = (x >> 3) & 1
    sticky = ((x & 7) != 0).to(x.dtype)
    return trunc + (guard & (sticky | (trunc & 1)))


def _bf16_to_e4m3(bits, scale_exp):
    se = scale_exp.clamp(-128, 127)
    bits = bits & 0xFFFF
    sign = (bits >> 15) & 1
    ex = (bits >> 7) & 0xFF
    fr = bits & 0x7F
    sat = torch.where(sign == 1, 0xFE, 0x7E)
    scaled = ex - 127 + se
    rn = _rshift4_rne(0x80 | fr)
    fe = torch.where(rn == 16, scaled + 1, scaled)
    nm = torch.where(rn == 16, 0, (rn - 8) & 7)
    packed = ((sign & 1) << 7) | (((fe + 7) & 0xF) << 3) | (nm & 7)
    normal = torch.where(fe > 8, sat, torch.where(fe >= -6, packed, 0))
    return torch.where(ex == 0, 0, torch.where(ex == 0xFF, torch.where(fr != 0, 0, sat), normal))


def _flush_bias(b):
    e = (b >> 3) & 0xF
    return torch.where((e == 0) | ((e == 0xF) & ((b & 7) == 7)), 0, b)


def _tile_step(prod, psum, bias, addend_sel: int, out_e4m3: bool, scale_exp, variant: str = "numba"):
    """One compute_lanes_batch call for every (row, lane) at once.
    prod [M, N, V] int32 (LUT products); psum [M, N] int64 (previous tile word); bias [N] int64 E4M3 codes;
    scale_exp [N] int64. Returns [M, N] int64 output words."""
    prod = prod.to(torch.int64)
    eb = (prod >> 7) & 0x1F
    pe = torch.where(eb == 0, SENTINEL, eb - 13)
    max_pe = pe.amax(-1)
    if addend_sel == 1:
        b = _flush_bias(bias & 0xFF)
        aexp = torch.where(((b >> 3) & 0x1F) != 0, ((b >> 3) & 0xF) - 7, SENTINEL).expand_as(max_pe)
    elif addend_sel == 2:
        p = psum & 0xFFFF
        pef, pfr = (p >> 7) & 0xFF, p & 0x7F
        aexp = torch.where((pef == 0) & (pfr == 0), SENTINEL, pef - 127)
    else:
        aexp = torch.full_like(max_pe, SENTINEL)
    anchor = torch.maximum(max_pe, aexp) + 7
    # _prod_to_aligned: ((0x80|man) << 24) >> rshift, rshift = anchor - (eb - 13) >= 7
    rs = anchor.unsqueeze(-1) - (eb - 13)
    sig = (0x80 | (prod & 0x7F)) << 24
    mag = torch.where(rs >= 64, 0, sig >> rs.clamp(0, 63)) & 0xFFFFFFFF
    aligned = torch.where(eb == 0, 0, torch.where(((prod >> 12) & 1) == 1, -mag, mag))
    prod_sum = aligned.sum(-1)
    if addend_sel == 1:
        add = _ieee_to_aligned(b.expand_as(anchor), 7, 0xF, 3, 7, anchor)
    elif addend_sel == 2:
        add = _ieee_to_aligned(p, 15, 0xFF, 7, 127, anchor)
    else:
        add = torch.zeros_like(anchor)
    total = _wrap32(prod_sum + add)
    bf = _aligned_to_bf16(total, anchor, variant)
    s = _sanitize_bf16(bf)
    out = _bf16_to_e4m3(s, scale_exp) & 0xFF if out_e4m3 else s
    return out & 0xFFFF


_STEP = _tile_step
if os.environ.get("IPT_TORCH_COMPILE", "1") == "1":
    try:
        import torch._dynamo
        # addend_sel (3) x out_e4m3 (2) specialisations plus a few shape guards
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        _STEP = torch.compile(_tile_step, dynamic=True)
    except Exception:  # pragma: no cover
        _STEP = _tile_step


def ipt_bits(a_codes: torch.Tensor, w_codes: torch.Tensor, b_codes: torch.Tensor | None = None,
             scale_exp=0, out_e4m3: bool = False, vec_len: int = 32, max_elems: int = 1 << 25,
             variant: str = "numba") -> torch.Tensor:
    """a_codes [M, K] uint8, w_codes [N, K] uint8, b_codes [N] uint8 or None, scale_exp int or [N] -> [M, N] int32
    output words, as ipt_rtl_linear.__call__ builds y_bits (32 lanes per output tile; lanes are independent, so the
    tiling over N does not change any lane's result). variant: "numba" (the audited lane model, default),
    "model47" or "b97b2f5" (see _aligned_to_bf16)."""
    if variant not in ("numba", "model47", "b97b2f5"):
        raise ValueError(f"variant {variant!r}: 'numba', 'model47' or 'b97b2f5'")
    dev = a_codes.device
    M, K = a_codes.shape
    N = w_codes.shape[0]
    T = (K + vec_len - 1) // vec_len
    Kp = T * vec_len
    a = torch.zeros(M, Kp, dtype=torch.int32, device=dev)
    a[:, :K] = a_codes.to(torch.int32) & 0xFF
    w = torch.zeros(N, Kp, dtype=torch.int32, device=dev)
    w[:, :K] = w_codes.to(torch.int32) & 0xFF
    a = a.view(M, T, vec_len)
    w = w.view(N, T, vec_len)
    lut = _lut("mul", dev)
    se = torch.as_tensor(scale_exp, dtype=torch.int64, device=dev).expand(N).contiguous()
    bias = (b_codes.to(torch.int64) & 0xFF) if b_codes is not None else torch.zeros(N, dtype=torch.int64, device=dev)
    out = torch.empty(M, N, dtype=torch.int32, device=dev)
    rows = max(1, max_elems // max(1, N * vec_len))
    for m0 in range(0, M, rows):
        m1 = min(M, m0 + rows)
        psum = torch.zeros(m1 - m0, N, dtype=torch.int64, device=dev)
        for t in range(T):
            idx = (a[m0:m1, t, :].unsqueeze(1) << 8) | w[:, t, :].unsqueeze(0)
            prod = lut[idx]
            sel = (1 if b_codes is not None else 0) if t == 0 else 2
            step = _STEP if dev.type == "cuda" else _tile_step   # inductor's CPU codegen fails on this graph
            psum = step(prod, psum, bias, sel, out_e4m3 and t == T - 1, se, variant)
        out[m0:m1] = psum.to(torch.int32)
    return out


def encode_e4m3(x: torch.Tensor) -> torch.Tensor:
    """float -> E4M3 byte as funct_models_ipt/e4m3_input.float_to_e4m3_bytes_torch (BF16 RNE, then FP8Pack LUT)."""
    bits = x.detach().float().to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    return _lut("enc", x.device)[bits].to(torch.uint8)


def decode_bits(bits: torch.Tensor, out_e4m3: bool) -> torch.Tensor:
    if not out_e4m3:
        return ((bits.to(torch.int32) & 0xFFFF) << 16).view(torch.float32)
    return _lut("dec", bits.device)[(bits & 0xFF).to(torch.int64)]


def ipt_linear_codes(a_codes, w_codes, b_codes=None, scale_exp=0, out_e4m3=False):
    return decode_bits(ipt_bits(a_codes, w_codes, b_codes, scale_exp, out_e4m3), out_e4m3)


class IPTLinearTorch:
    """Drop-in for funct_models_ipt.ipt_numba.ipt_rtl_linear.IPTLinearRTLFunction (OutBF16 by default)."""

    def __init__(self, out_e4m3: bool = False, device=None):
        self.out_e4m3 = out_e4m3
        self.device = device
        self._w_cache = None

    def _codes(self, t):
        if t is None:
            return None
        key = (t.data_ptr(), tuple(t.shape), str(t.device), getattr(t, "_version", None))
        if self._w_cache is not None and self._w_cache[0] == key:
            return self._w_cache[1]
        c = encode_e4m3(t.to(self.device) if self.device else t)
        self._w_cache = (key, c, t)
        return c

    def __call__(self, x_q, w_q, b_q=None, scale_exp: int = 0):
        shp = x_q.shape[:-1]
        dev = self.device or (torch.device("cuda") if torch.cuda.is_available() else x_q.device)
        a = encode_e4m3(x_q.reshape(-1, x_q.shape[-1]).to(dev))
        w = self._codes(w_q)
        b = encode_e4m3(b_q.to(dev)) if b_q is not None else None
        y = ipt_linear_codes(a, w, b, scale_exp, self.out_e4m3)
        return y.to(x_q.device).reshape(*shp, w_q.shape[0])
