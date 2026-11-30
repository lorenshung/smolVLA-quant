"""Triton kernel for the systolic-array functional model (func_models_sa/systolic_c). Oracle: func_models_sa/
systolic_torch (bit-exact vs the C model). See sa_torch.py for why the model is one ascending fold over k per lane.

One program per (block of BM rows, BN output lanes); the k loop runs inside the program with the BF16 accumulator
word in registers. Operands are passed K-major (transposed on the host) so each step loads contiguous codes.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _prod_add(a, w, addend):
    """E4M3 product (converters.h LUT arithmetic) + sa_e4m3_prod_add_bf16, int32 [BM, BN]."""
    ae = (a >> 3) & 15
    we = (w >> 3) & 15
    p_sign = ((a ^ w) >> 7) & 1
    ps = (8 | (a & 7)) * (8 | (w & 7))
    ns = (ps >> 7) & 1
    p_man7 = tl.where(ns == 1, ps & 0x7F, (ps & 0x3F) << 1)
    p_zero = (ae == 0) | (we == 0)
    p_exp8 = (((ae + we + ns - 1) & 0x1F) + 114) & 0xFF
    a_sign = (addend >> 15) & 1
    a_exp8 = (addend >> 7) & 0xFF
    a_man7 = addend & 0x7F
    a_zero = a_exp8 == 0
    p_sig11 = (0x80 | p_man7) << 3
    a_sig11 = (0x80 | a_man7) << 3
    p_gt_a = (p_exp8 > a_exp8) | ((p_exp8 == a_exp8) & (p_sig11 >= a_sig11))
    e_max = tl.where(p_gt_a, p_exp8, a_exp8)
    e_min = tl.where(p_gt_a, a_exp8, p_exp8)
    s_max = tl.where(p_gt_a, p_sign, a_sign)
    s_min = tl.where(p_gt_a, a_sign, p_sign)
    sig_max = tl.where(p_gt_a, p_sig11, a_sig11)
    sig_min = tl.where(p_gt_a, a_sig11, p_sig11)
    shift = tl.minimum(e_max - e_min, 11)
    shifted_out = (sig_min >> shift) & 0x7FF
    sticky = ((sig_min & ((1 << shift) - 1)) != 0).to(tl.int32)
    sig_min_al = shifted_out | sticky
    sig_sum = tl.where(s_max == s_min, sig_max + sig_min_al, sig_max - sig_min_al) & 0xFFF
    carry = (sig_sum >> 11) & 1
    s_after = tl.where(carry == 1, sig_sum >> 1, sig_sum & 0x7FF)
    st_after = tl.where(carry == 1, sticky | (sig_sum & 1), sticky)
    e_after = tl.where(carry == 1, e_max + 1, e_max)
    fb = s_after.to(tl.float32).to(tl.int32, bitcast=True)
    bitlen = tl.where(s_after == 0, 0, ((fb >> 23) & 0xFF) - 126)
    lzc = 11 - bitlen
    need_left = (carry == 0) & (((s_after >> 10) & 1) == 0)
    lsa = tl.where(need_left, tl.minimum(lzc, e_after), 0)
    sig_norm = tl.where(need_left, (s_after << lsa) & 0x7FF, s_after)
    e_norm = e_after - lsa
    G = (sig_norm >> 2) & 1
    R = (sig_norm >> 1) & 1
    S = (sig_norm & 1) | st_after
    m7 = (sig_norm >> 3) & 0x7F
    mr = m7 + (G & (R | S | ((sig_norm >> 3) & 1)))
    ro = (mr >> 7) & 1
    m_out = tl.where(ro == 1, 0, mr & 0x7F)
    e_r = tl.where(ro == 1, e_norm + 1, e_norm)
    overflow = e_r > 254
    underflow = e_norm <= 0
    e_o = tl.where(overflow, 254, tl.where(underflow, 0, e_r & 0xFF))
    m_o = tl.where(overflow, 0x7F, tl.where(underflow, 0, m_out))
    res = tl.where(sig_sum == 0, 0, (s_max << 15) | (e_o << 7) | m_o)
    p_word = ((p_sign << 15) | (p_exp8 << 7) | p_man7) & 0xFFFF
    return tl.where(p_zero, addend, tl.where(a_zero, p_word, res))


@triton.jit
def sa_kernel(AT, WT, SEED, OUT, M, N, K, sak, swk, som, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm = rm < M
    mn = rn < N
    acc = tl.load(SEED + rn, mask=mn, other=0)[None, :] + tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, K):
        a = tl.load(AT + k * sak + rm, mask=mm, other=0).to(tl.int32)
        w = tl.load(WT + k * swk + rn, mask=mn, other=0).to(tl.int32)
        acc = _prod_add(a[:, None], w[None, :], acc)
    tl.store(OUT + rm[:, None] * som + rn[None, :], acc & 0xFFFF, mask=mm[:, None] & mn[None, :])


def sa_bits(a_codes: torch.Tensor, w_codes: torch.Tensor, b_codes: torch.Tensor | None = None, scale_exp=0,
            out_e4m3: bool = False, block_m: int | None = None, block_n: int | None = None) -> torch.Tensor:
    """Same contract as func_models_sa.systolic_torch.sa_bits. Default blocks: 16 x 32 below 512 rows, else 32 x 64
    (the fastest measured on SmolVLA shapes, experiments/gpu_port/matrix/bench_sa.py)."""
    from func_models_sa.systolic_torch.sa_torch import e4m3_to_bf16
    from funct_models_ipt.ipt_torch.ipt_torch import _bf16_to_e4m3
    dev = a_codes.device
    at = a_codes.to(torch.uint8).t().contiguous()
    wt = w_codes.to(torch.uint8).t().contiguous()
    K, M = at.shape
    N = wt.shape[1]
    seed = (e4m3_to_bf16(b_codes.to(torch.int32) & 0xFF).to(torch.int32) if b_codes is not None
            else torch.zeros(N, dtype=torch.int32, device=dev))
    out = torch.empty(M, N, dtype=torch.int32, device=dev)
    if block_m is None or block_n is None:
        block_m, block_n = (16, 32) if M < 512 else (32, 64)
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    sa_kernel[grid](at, wt, seed, out, M, N, K, at.stride(0), wt.stride(0), out.stride(0), BM=block_m, BN=block_n)
    if out_e4m3:   # the pop: one elementwise conversion of the final word
        se = torch.as_tensor(scale_exp, dtype=torch.int64, device=dev).expand(N)
        out = (_bf16_to_e4m3(out.to(torch.int64), se) & 0xFF).to(torch.int32)
    return out


class SALinearTriton:
    """Drop-in for func_models_sa.systolic_c.systolic_array_rtl_linear.SARTLLinearFunction, on the GPU."""

    def __init__(self, out_e4m3: bool = False, device=None):
        self.out_e4m3 = out_e4m3
        self.device = device

    def __call__(self, x_q, w_q, b_q=None, scale_exp: int = 0):
        from funct_models_ipt.ipt_torch.ipt_torch import decode_bits, encode_e4m3
        dev = self.device or (x_q.device if x_q.is_cuda else torch.device("cuda"))
        a = encode_e4m3(x_q.reshape(-1, x_q.shape[-1]).to(dev))
        w = encode_e4m3(w_q.to(dev))
        b = encode_e4m3(b_q.to(dev)) if b_q is not None else None
        y = decode_bits(sa_bits(a, w, b, scale_exp, self.out_e4m3), self.out_e4m3)
        return y.to(x_q.device).reshape(*x_q.shape[:-1], w_q.shape[0])
