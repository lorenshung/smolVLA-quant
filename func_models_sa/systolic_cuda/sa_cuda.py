"""CUDA kernel for the systolic-array functional model: a line-for-line port of func_models_sa/systolic_triton
(sa_cuda.cu), compiled at runtime by NVRTC (nvrtc_kernels). Same contract as sa_triton.sa_bits; bit-exact with it, the
torch port and the C model (func_models_sa/systolic_torch/test_sa_vs_c.py --impl cuda). Nothing here imports Triton.
"""
from __future__ import annotations

from pathlib import Path

import torch

from nvrtc_kernels import Module

MODULE = Module((Path(__file__).with_name("sa_cuda.cu")).read_text(), "sa_cuda",
                {"sa_kernel_bm8": "ppppiiiqqq"})       # AT, WT, SEED, OUT, M, N, K, sak, swk, som
BM = 8


def sa_bits(a_codes: torch.Tensor, w_codes: torch.Tensor, b_codes: torch.Tensor | None = None, scale_exp=0,
            out_e4m3: bool = False) -> torch.Tensor:
    """Same contract as func_models_sa.systolic_torch.sa_bits / systolic_triton.sa_bits: [M, K] x [N, K] uint8 E4M3
    codes -> [M, N] int32 output words (BF16 bits, or E4M3 bytes if out_e4m3)."""
    from func_models_sa.systolic_torch.sa_torch import e4m3_to_bf16
    from funct_models_ipt.ipt_torch.ipt_torch import _bf16_to_e4m3
    dev = a_codes.device
    at = a_codes.to(torch.uint8).t().contiguous()
    wt = w_codes.to(torch.uint8).t().contiguous()
    K, M = at.shape
    N = wt.shape[1]
    seed = (e4m3_to_bf16(b_codes.to(torch.int32) & 0xFF).to(torch.int32).contiguous() if b_codes is not None
            else torch.zeros(N, dtype=torch.int32, device=dev))
    out = torch.empty(M, N, dtype=torch.int32, device=dev)
    if M and N:
        MODULE("sa_kernel_bm8", dev.index)((-(-M // BM), -(-N // 32)), (32, BM),
                                           [at, wt, seed, out, M, N, K, at.stride(0), wt.stride(0),
                                            out.stride(0)])
    if out_e4m3:   # the pop: one elementwise conversion of the final word (as sa_triton)
        se = torch.as_tensor(scale_exp, dtype=torch.int64, device=dev).expand(N)
        out = (_bf16_to_e4m3(out.to(torch.int64), se) & 0xFF).to(torch.int32)
    return out


class SALinearCuda:
    """Drop-in for func_models_sa.systolic_c.systolic_array_rtl_linear.SARTLLinearFunction, on the GPU (CUDA)."""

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
