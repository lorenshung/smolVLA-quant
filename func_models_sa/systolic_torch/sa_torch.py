"""GPU (torch) port of the systolic-array functional model in func_models_sa/systolic_c (systolic_array_model.h:
sa_e4m3_prod_add_bf16 / sa_compute_now, driven by systolic_array_linear.h:sa_linear_call).

Schedule. Each output lane is a chain of PEs: the BF16 addend enters at row 0 (E4M3 bias widened by sa_e4m3_to_bf16,
or zero), and row i replaces it with E4M3ProdAddBF16(act[i] * w[i], addend). Between K tiles the raw BF16 word is
carried as the next tile's addend (UsePsum) with no conversion (the SA pops the raw accumulator; the OutE4M3 pop
happens only at the last tile). Zero-padded tail elements give a zero product, which returns the addend unchanged.
So for every (row, lane) the model is one sequential fold over k = 0 .. K-1 in ascending order, and that is what
this port computes, vectorised over all (row, lane) pairs.

Exactness: integer tensor ops on bit fields only (the bit length of an 11-bit value is read through torch.frexp of
its exact float32 value). Products use the same arithmetic as converters.h _build_e4m3_mul_to_prod_lut.

Entry points
  sa_bits(a_codes, w_codes, b_codes=None, scale_exp=0, out_e4m3=False) -> int32 [M, N] raw output words (uint16)
  SALinearTorch()  drop-in for systolic_array_rtl_linear.SARTLLinearFunction: __call__(x_q, w_q, b_q=None, scale_exp=0)
"""
from __future__ import annotations

import os

import torch


def e4m3_prod(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """13-bit E5M7 product word (converters.h _build_e4m3_mul_to_prod_lut), int32 in, broadcasting."""
    ae, we = (a >> 3) & 15, (w >> 3) & 15
    sign = ((a ^ w) >> 7) & 1
    ps = (8 | (a & 7)) * (8 | (w & 7))
    ns = (ps >> 7) & 1
    man = torch.where(ns == 1, ps & 0x7F, (ps & 0x3F) << 1)
    ex = ae + we + ns - 1
    word = (sign << 12) | ((ex & 0x1F) << 7) | man
    return torch.where((ae == 0) | (we == 0), sign << 12, word)


def _bitlen(x: torch.Tensor) -> torch.Tensor:
    _, e = torch.frexp(x.to(torch.float32))       # exact for x < 2^24; x == 0 gives 0
    return e.to(x.dtype)


def prod_add_bf16(prod13: torch.Tensor, addend16: torch.Tensor) -> torch.Tensor:
    """sa_e4m3_prod_add_bf16 (E4M3ProdAddBF16.scala), elementwise on int32 tensors."""
    prod13 = prod13 & 0x1FFF
    addend16 = addend16 & 0xFFFF
    p_sign = (prod13 >> 12) & 1
    p_exp5 = (prod13 >> 7) & 0x1F
    p_man7 = prod13 & 0x7F
    p_zero = p_exp5 == 0
    p_exp8 = (p_exp5 + 114) & 0xFF
    a_sign = (addend16 >> 15) & 1
    a_exp8 = (addend16 >> 7) & 0xFF
    a_man7 = addend16 & 0x7F
    a_zero = a_exp8 == 0
    p_sig11 = (0x80 | p_man7) << 3
    a_sig11 = (0x80 | a_man7) << 3
    p_gt_a = (p_exp8 > a_exp8) | ((p_exp8 == a_exp8) & (p_sig11 >= a_sig11))
    e_max = torch.where(p_gt_a, p_exp8, a_exp8)
    e_min = torch.where(p_gt_a, a_exp8, p_exp8)
    s_max = torch.where(p_gt_a, p_sign, a_sign)
    s_min = torch.where(p_gt_a, a_sign, p_sign)
    sig_max = torch.where(p_gt_a, p_sig11, a_sig11)
    sig_min = torch.where(p_gt_a, a_sig11, p_sig11)
    shift = torch.clamp(e_max - e_min, max=11)
    shifted_out = (sig_min >> shift) & 0x7FF
    sticky = ((sig_min & ((torch.ones_like(shift) << shift) - 1)) != 0).to(prod13.dtype)
    sig_min_al = shifted_out | sticky
    sig_sum = torch.where(s_max == s_min, sig_max + sig_min_al, sig_max - sig_min_al) & 0xFFF
    cancel_zero = sig_sum == 0
    carry = (sig_sum >> 11) & 1
    s_after = torch.where(carry == 1, sig_sum >> 1, sig_sum & 0x7FF)
    st_after = torch.where(carry == 1, sticky | (sig_sum & 1), sticky)
    e_after = torch.where(carry == 1, e_max + 1, e_max)
    lzc = 11 - _bitlen(s_after)
    need_left = (carry == 0) & (((s_after >> 10) & 1) == 0)
    lsa = torch.where(need_left, torch.minimum(lzc, e_after), 0)
    sig_norm = torch.where(need_left, (s_after << lsa) & 0x7FF, s_after)
    e_norm = e_after - lsa
    G = (sig_norm >> 2) & 1
    R = (sig_norm >> 1) & 1
    S = (sig_norm & 1) | st_after
    m7 = (sig_norm >> 3) & 0x7F
    mr = m7 + (G & (R | S | ((sig_norm >> 3) & 1)))
    ro = (mr >> 7) & 1
    m_out = torch.where(ro == 1, 0, mr & 0x7F)
    e_r = torch.where(ro == 1, e_norm + 1, e_norm)
    overflow = e_r > 254
    underflow = e_norm <= 0
    e_o = torch.where(overflow, 254, torch.where(underflow, 0, e_r & 0xFF))
    m_o = torch.where(overflow, 0x7F, torch.where(underflow, 0, m_out))
    res = torch.where(cancel_zero, 0, (s_max << 15) | (e_o << 7) | m_o)
    p_word = (p_sign << 15) | (p_exp8 << 7) | p_man7
    return torch.where(p_zero, addend16, torch.where(a_zero, p_word & 0xFFFF, res))


def e4m3_to_bf16(b: torch.Tensor) -> torch.Tensor:
    """sa_e4m3_to_bf16: zero/subnormal exponent and the NaN code become a signed BF16 zero."""
    sign, e, m = (b >> 7) & 1, (b >> 3) & 0xF, b & 7
    flush = (e == 0) | ((e == 0xF) & (m == 7))
    return torch.where(flush, sign << 15, (sign << 15) | ((e + 120) << 7) | ((m << 4) & 0x7F))


def _step(a_col, w_col, acc):
    return prod_add_bf16(e4m3_prod(a_col.unsqueeze(1), w_col.unsqueeze(0)), acc)


_STEP = _step
if os.environ.get("SA_TORCH_COMPILE", "1") == "1":
    try:
        _STEP = torch.compile(_step, dynamic=True)
    except Exception:  # pragma: no cover
        _STEP = _step


def sa_bits(a_codes: torch.Tensor, w_codes: torch.Tensor, b_codes: torch.Tensor | None = None, scale_exp=0,
            out_e4m3: bool = False) -> torch.Tensor:
    """[M, K] x [N, K] uint8 E4M3 codes -> [M, N] int32 output words (BF16 bits, or E4M3 bytes if out_e4m3)."""
    from funct_models_ipt.ipt_torch.ipt_torch import _bf16_to_e4m3
    dev = a_codes.device
    a = a_codes.to(torch.int32) & 0xFF
    w = w_codes.to(torch.int32) & 0xFF
    M, K = a.shape
    N = w.shape[0]
    if b_codes is not None:
        acc = e4m3_to_bf16(b_codes.to(torch.int32) & 0xFF).unsqueeze(0).expand(M, N).contiguous()
    else:
        acc = torch.zeros(M, N, dtype=torch.int32, device=dev)
    at = a.t().contiguous()
    wt = w.t().contiguous()
    step = _STEP if dev.type == "cuda" else _step     # compiled on CUDA only
    for k in range(K):
        acc = step(at[k], wt[k], acc)
    if out_e4m3:
        se = torch.as_tensor(scale_exp, dtype=torch.int64, device=dev).expand(N)
        acc = (_bf16_to_e4m3(acc.to(torch.int64), se) & 0xFF).to(torch.int32)
    return acc & 0xFFFF


class SALinearTorch:
    """Drop-in for func_models_sa.systolic_c.systolic_array_rtl_linear.SARTLLinearFunction (OutBF16 by default)."""

    def __init__(self, out_e4m3: bool = False, device=None):
        self.out_e4m3 = out_e4m3
        self.device = device

    def __call__(self, x_q, w_q, b_q=None, scale_exp: int = 0):
        from funct_models_ipt.ipt_torch.ipt_torch import decode_bits, encode_e4m3
        dev = self.device or (torch.device("cuda") if torch.cuda.is_available() else x_q.device)
        a = encode_e4m3(x_q.reshape(-1, x_q.shape[-1]).to(dev))
        w = encode_e4m3(w_q.to(dev))
        b = encode_e4m3(b_q.to(dev)) if b_q is not None else None
        y = decode_bits(sa_bits(a, w, b, scale_exp, self.out_e4m3), self.out_e4m3)
        return y.to(x_q.device).reshape(*x_q.shape[:-1], w_q.shape[0])
