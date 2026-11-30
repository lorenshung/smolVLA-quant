"""Fused CUDA kernels (host_math_cuda.cu) for host_math_cc's two launch-heavy binary32 composites: softmax_f32 and
layer_norm_bf16. Same operations in the same order as the torch versions in host_math_cc (which stay the reference
and the Triton backend's path), one thread per row instead of one torch launch per step of the Welford / fold
loops. Bit-identical: fx_executor/tests/test_host_math_cuda.py (expf_cr on all 2^32 inputs, fma32, softmax and
layer_norm rows with edge values, every chunk / merge-stack depth). Used by the executor's CUDA backend.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nvrtc_kernels import Module

F32 = torch.float32
MODULE = Module((Path(__file__).with_name("host_math_cuda.cu")).read_text(), "host_math_cuda", {
    "softmax_f32_kernel": "ppqqq", "ln_moments_kernel": "pppqqf", "ln_apply_kernel": "ppppppqq",
    "expf_cr_kernel": "ppq", "fma32_kernel": "ppppq"})
_THREADS = 128


def _blocks(n, per=_THREADS):
    return min(max(-(-n // per), 1), 65536)


def softmax_f32(x: torch.Tensor, dim: int) -> torch.Tensor:
    """host_math_cc.softmax_f32 (binary32 result, before packing)."""
    x = x.to(F32).contiguous()
    dim = dim % x.dim()
    L = x.shape[dim]
    inner = 1
    for s in x.shape[dim + 1:]:
        inner *= s
    rows = x.numel() // max(L, 1)
    out = torch.empty_like(x)
    if rows and L:
        MODULE("softmax_f32_kernel", x.device.index)((_blocks(rows),), (_THREADS,), [x, out, rows, L, inner])
    return out


def layer_norm_bf16(x: torch.Tensor, n_trailing: int, weight=None, bias=None, eps=1e-5) -> torch.Tensor:
    """host_math_cc.layer_norm_bf16 (BF16 source, binary32 result before packing)."""
    if x.dtype != torch.bfloat16:
        raise TypeError("layer_norm_bf16: BF16 source")
    shape = x.shape
    W = 1
    for s in shape[len(shape) - n_trailing:]:
        W *= s
    words = x.contiguous().view(torch.int16).reshape(-1, W)
    R = words.shape[0]
    w = (weight.to(F32).reshape(-1) if weight is not None else torch.ones(W, dtype=F32, device=x.device)).contiguous()
    b = (bias.to(F32).reshape(-1) if bias is not None else torch.zeros(W, dtype=F32, device=x.device)).contiguous()
    rstd = torch.empty(R, dtype=F32, device=x.device)
    offset = torch.empty(R, dtype=F32, device=x.device)
    out = torch.empty(R, W, dtype=F32, device=x.device)
    if R and W:
        dev = x.device.index
        MODULE("ln_moments_kernel", dev)((_blocks(R),), (_THREADS,), [words, rstd, offset, R, W, float(np.float32(eps))])
        MODULE("ln_apply_kernel", dev)((_blocks(R * W, 256),), (256,), [words, rstd, offset, w, b, out, R, W])
    return out.reshape(shape)


def expf_cr(x: torch.Tensor) -> torch.Tensor:
    """The kernels' expf_cr alone (tests): binary64 exp rounded once to binary32."""
    x = x.to(F32).contiguous()
    out = torch.empty_like(x)
    if x.numel():
        MODULE("expf_cr_kernel", x.device.index)((_blocks(x.numel(), 256),), (256,), [x, out, x.numel()])
    return out


def fma32(a, b, c) -> torch.Tensor:
    """The kernels' fma32 alone (tests): host_math_cc.fma32."""
    a, b, c = (t.to(F32).contiguous() for t in torch.broadcast_tensors(a, b, c))
    out = torch.empty_like(a)
    if a.numel():
        MODULE("fma32_kernel", a.device.index)((_blocks(a.numel(), 256),), (256,), [a, b, c, out, a.numel()])
    return out
