"""Triton kernel for the IPT functional model (funct_models_ipt/ipt_numba/_numba_kernels.compute_lanes_batch driven
by ipt_rtl_linear.IPTLinearRTLFunction's tiling). Oracle: funct_models_ipt/ipt_torch (itself bit-exact vs numba).

One program per (block of BM rows, 32-lane output tile); the K-tile loop runs inside the program, carrying the BF16
partial-sum word per (row, lane) exactly as the numba wrapper carries psum_np between compute_lanes_batch calls.

Everything is integer arithmetic on bit fields:
  product     E4M3 x E4M3 from the fields, the same arithmetic as converters._build_e4m3_mul_to_prod_lut
              (zero if either exponent field is 0; NaN codes are ordinary numbers there, so here too)
  anchor      max(product exps, addend exp) + 7
  align       (sig8 << 24) >> rshift, magnitude first, sign after (truncation toward zero), int32
  tree sum    exact int32 sum of the 32 aligned products (|sum| < 2^30, no wrap possible)
  round       bit length via an exact int -> float64 conversion, then RNE to 8 significant bits, saturate,
              RTL underflow tail, sanitize; OutE4M3 at the last tile with the per-lane E8M0 shift clamped to
              [-128, 127]
Bias: compute_lanes_batch adds the E4M3 bias (flushed like e4m3ToBf16) as the addend of the first K tile. Its value
is exactly a BF16 word, and the aligned integer is identical whether it is read as E4M3 (mant 3, shift 28) or as that
BF16 word (mant 7, shift 24), so the kernel seeds the partial sum with it and treats every tile as UsePsum. With no
bias the seed is 0, which gives the UseAct result (addend exponent = sentinel, addend 0). The tests check both.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

SENTINEL = -1024
# NORM: a tile total shorter than 8 significant bits is normalised. PZERO: BF16 underflow gives +0. Every variant
# uses PZERO, as npu_model's rtl_math.ipt_row does (b97b2f5, the oracle). The RTL can instead give -0 on a negative
# total that underflows to a zero fraction (FPUtils.alignedIntToIEEE clamps the recoded exponent to 0 and keeps the
# sign; AnchorAccumulationTree.scala:126-129 sanitizes only subnormal and NaN), which the lane model's underflow
# tail (_underflow_tail) reproduces; no variant selects it. With PZERO, "numba" equals "b97b2f5".
VARIANTS = {"numba": dict(NORM=True, PZERO=True), "model47": dict(NORM=False, PZERO=True),
            "b97b2f5": dict(NORM=True, PZERO=True)}


@triton.jit
def _to_bf16_word(total, anchor, NORM: tl.constexpr, PZERO: tl.constexpr):
    """_aligned_to_bf16 + _f64_to_bf16_rne + _underflow_tail, then _sanitize_bf16. total int32 (|total| < 2^31)."""
    sign = (total < 0).to(tl.int32)
    a = tl.abs(total)
    # bit length of a (exact: a < 2^31 is exactly representable in float64)
    fb = a.to(tl.float64).to(tl.int64, bitcast=True)
    L = (((fb >> 52) & 0x7FF) - 1022).to(tl.int32)        # a == 0 gives -1022; masked below
    unb = (L - 1) + anchor - 31
    s = L - 8
    sl = tl.minimum(tl.maximum(-s, 0), 31)
    sr = tl.minimum(tl.maximum(s, 0), 31)
    if not NORM:
        top8 = tl.where(s <= 0, a, a >> sr)      # npu-model 47b8599: short totals are not normalised
    else:
        top8 = tl.where(s <= 0, a << sl, a >> sr)
    sp = tl.minimum(tl.maximum(s, 1), 31)
    guard = tl.where(s > 0, (a >> (sp - 1)) & 1, 0)
    sticky = tl.where(s > 0, ((a & ((1 << (sp - 1)) - 1)) != 0).to(tl.int32), 0)
    top8 = top8 + (guard & (sticky | (top8 & 1)))
    carry = top8 >= 256
    top8 = tl.where(carry, top8 >> 1, top8)
    unb = tl.where(carry, unb + 1, unb)
    biased = unb + 127
    mant = top8 & 0x7F
    # _underflow_tail
    e = tl.maximum(biased + 129, 0)
    sig9 = (((e >> 6) != 0).to(tl.int32) << 7) | mant
    d = ((sig9 >> 1) >> ((1 - (e & 7)) & 7)) & 0x7F
    tail = tl.where(d != 0, 0, sign << 15)
    if PZERO:
        tail = tail * 0                          # npu-model ipt_row (every variant): underflow gives +0
    normal = (sign << 15) | (biased << 7) | mant
    sat = tl.where(sign == 1, 0xFF7F, 0x7F7F)
    w = tl.where(biased >= 0xFF, sat, tl.where(biased <= 0, tail, normal))
    w = tl.where(a == 0, 0, w)
    # _sanitize_bf16 (only the exp == 0 & frac != 0 branch can fire here)
    ex = (w >> 7) & 0xFF
    fr = w & 0x7F
    w = tl.where((ex == 0) & (fr != 0), 0, w)
    return w & 0xFFFF


@triton.jit
def _bf16_to_e4m3(bits, se):
    se = tl.minimum(tl.maximum(se, -128), 127)
    sign = (bits >> 15) & 1
    ex = (bits >> 7) & 0xFF
    fr = bits & 0x7F
    sat = tl.where(sign == 1, 0xFE, 0x7E)
    scaled = ex - 127 + se
    x = 0x80 | fr
    trunc = (x >> 4) & 0xF
    rn = trunc + (((x >> 3) & 1) & (((x & 7) != 0).to(tl.int32) | (trunc & 1)))
    fe = tl.where(rn == 16, scaled + 1, scaled)
    nm = tl.where(rn == 16, 0, (rn - 8) & 7)
    packed = ((sign & 1) << 7) | (((fe + 7) & 0xF) << 3) | (nm & 7)
    normal = tl.where(fe > 8, sat, tl.where(fe >= -6, packed, 0))
    return tl.where(ex == 0, 0, tl.where(ex == 0xFF, tl.where(fr != 0, 0, sat), normal))


@triton.jit
def ipt_kernel(A, W, SEED, SE, OUT, M, N, K, T, sam, swn, som, sab, swb, sob,
               OUT_E4M3: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, V: tl.constexpr, NORM: tl.constexpr,
               PZERO: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)          # batch (attention heads); strides 0 for a single matrix
    A += pid_b * sab
    W += pid_b * swb
    OUT += pid_b * sob
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, V)
    mm = rm < M
    mn = rn < N
    psum = tl.load(SEED + rn, mask=mn, other=0)[None, :] + tl.zeros((BM, BN), dtype=tl.int32)
    for t in range(0, T):
        k = t * V + rk
        mk = k < K
        a = tl.load(A + rm[:, None] * sam + k[None, :], mask=mm[:, None] & mk[None, :], other=0).to(tl.int32)
        w = tl.load(W + rn[:, None] * swn + k[None, :], mask=mn[:, None] & mk[None, :], other=0).to(tl.int32)
        a3 = a[:, None, :]
        w3 = w[None, :, :]
        ae = (a3 >> 3) & 15
        we = (w3 >> 3) & 15
        nz = (ae != 0) & (we != 0)
        ps = (8 | (a3 & 7)) * (8 | (w3 & 7))
        ns = ps >> 7
        pe = tl.where(nz, ae + we + ns - 1 - 13, -1024)
        max_pe = tl.max(pe, axis=2)
        # addend: the BF16 partial-sum word (bias seed on the first tile)
        p = psum & 0xFFFF
        pef = (p >> 7) & 0xFF
        pfr = p & 0x7F
        pzero = (pef == 0) & (pfr == 0)
        aexp = tl.where(pzero, -1024, pef - 127)
        anchor = tl.maximum(max_pe, aexp) + 7
        rs = anchor[:, :, None] - pe                            # >= 7 where nz
        sig8 = tl.where(ns == 1, ps, ps << 1)
        mag = tl.where(rs <= 24, sig8 << tl.minimum(tl.maximum(24 - rs, 0), 31),
                       sig8 >> tl.minimum(tl.maximum(rs - 24, 0), 31))
        mag = tl.where(rs >= 32, 0, mag)
        neg = (((a3 ^ w3) >> 7) & 1) == 1
        aligned = tl.where(nz, tl.where(neg, -mag, mag), 0)
        prod_sum = tl.sum(aligned, axis=2)
        # _psum_to_aligned: full = 0x80|frac (or frac if exp 0), rshift = anchor - unb - 24
        full = tl.where(pef == 0, pfr, pfr | 0x80)
        prs = anchor - (pef - 127) - 24
        pmag = tl.where(prs >= 32, 0,
                        tl.where(prs >= 0, full >> tl.minimum(tl.maximum(prs, 0), 31),
                                 tl.where(prs > -32, full << tl.minimum(tl.maximum(-prs, 0), 31), 0)))
        padd = tl.where(pzero, 0, tl.where(((p >> 15) & 1) == 1, -pmag, pmag))
        psum = _to_bf16_word(prod_sum + padd, anchor, NORM, PZERO)
    if OUT_E4M3:
        se = tl.load(SE + rn, mask=mn, other=0)
        psum = _bf16_to_e4m3(psum, se[None, :]) & 0xFF
    tl.store(OUT + rm[:, None] * som + rn[None, :], psum, mask=mm[:, None] & mn[None, :])


def bias_seed(b_codes: torch.Tensor | None, n: int, device) -> torch.Tensor:
    """E4M3 bias codes -> the BF16 words compute_lanes_batch's first tile effectively adds (flushed like
    _flush_bias: zero/subnormal exponent and the NaN code -> 0)."""
    if b_codes is None:
        return torch.zeros(n, dtype=torch.int32, device=device)
    b = b_codes.to(torch.int32) & 0xFF
    e = (b >> 3) & 0xF
    f = b & 7
    flush = (e == 0) | ((e == 0xF) & (f == 7))
    word = ((b >> 7) << 15) | ((e - 7 + 127) << 7) | (f << 4)
    return torch.where(flush, 0, word).to(torch.int32)


def ipt_bits(a_codes: torch.Tensor, w_codes: torch.Tensor, b_codes: torch.Tensor | None = None, scale_exp=0,
             out_e4m3: bool = False, block_m: int = 2, vec_len: int = 32, variant: str = "numba") -> torch.Tensor:
    """Same contract as funct_models_ipt.ipt_torch.ipt_bits: [M, K] x [N, K] uint8 codes -> [M, N] int32 words.
    variant "numba" (audited lane model, default), "model47" (npu-model 47b8599, named by atlascc 3e52f0fd's MXU1
    policy) or "b97b2f5" (npu-model b97b2f5, which atlascc 3e52f0fd's reference_eval pins: short totals normalised
    as in "numba", underflow +0 as in "model47")."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: one of {sorted(VARIANTS)}")
    dev = a_codes.device
    a = a_codes.contiguous().view(torch.uint8) if a_codes.dtype != torch.uint8 else a_codes.contiguous()
    w = w_codes.contiguous().view(torch.uint8) if w_codes.dtype != torch.uint8 else w_codes.contiguous()
    M, K = a.shape
    N = w.shape[0]
    T = (K + vec_len - 1) // vec_len
    seed = bias_seed(b_codes, N, dev)
    se = torch.as_tensor(scale_exp, dtype=torch.int32, device=dev).expand(N).contiguous()
    out = torch.empty(M, N, dtype=torch.int32, device=dev)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, 32))
    ipt_kernel[grid](a, w, seed, se, out, M, N, K, T, a.stride(0), w.stride(0), out.stride(0), 0, 0, 0,
                     OUT_E4M3=bool(out_e4m3), BM=block_m, BN=32, V=vec_len, **VARIANTS[variant])
    return out


def ipt_bits_batched(a_codes: torch.Tensor, w_codes: torch.Tensor, variant: str = "numba", block_m: int = 2,
                     vec_len: int = 32) -> torch.Tensor:
    """[B, M, K] x [B, N, K] uint8 codes -> [B, M, N] int32 BF16 readout words, no bias, BF16 pop: ipt_bits on each
    batch entry, in one launch (grid axis 2)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: one of {sorted(VARIANTS)}")
    a = a_codes.contiguous().view(torch.uint8) if a_codes.dtype != torch.uint8 else a_codes.contiguous()
    w = w_codes.contiguous().view(torch.uint8) if w_codes.dtype != torch.uint8 else w_codes.contiguous()
    B, M, K = a.shape
    N = w.shape[1]
    T = (K + vec_len - 1) // vec_len
    seed = torch.zeros(N, dtype=torch.int32, device=a.device)
    out = torch.empty(B, M, N, dtype=torch.int32, device=a.device)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, 32), B)
    ipt_kernel[grid](a, w, seed, seed, out, M, N, K, T, a.stride(1), w.stride(1), out.stride(1),
                     a.stride(0), w.stride(0), out.stride(0),
                     OUT_E4M3=False, BM=block_m, BN=32, V=vec_len, **VARIANTS[variant])
    return out


def ipt_linear_codes(a_codes, w_codes, b_codes=None, scale_exp=0, out_e4m3=False, **kw):
    from funct_models_ipt.ipt_torch.ipt_torch import decode_bits
    return decode_bits(ipt_bits(a_codes, w_codes, b_codes, scale_exp, out_e4m3, **kw), out_e4m3)


class IPTLinearTriton:
    """Drop-in for funct_models_ipt.ipt_numba.ipt_rtl_linear.IPTLinearRTLFunction, on the GPU."""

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
