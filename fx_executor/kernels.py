"""Small Triton launches built from Chloe's per-instruction Triton helpers (no new arithmetic)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from funct_models_vector.torch_port.vec_triton import _e4m3


@triton.jit
def _pack_kernel(x_ptr, s_ptr, o_ptr, n, group, KIND: tl.constexpr, BLOCK: tl.constexpr):
    """FP8Pack of BF16 words with one E8M0 shift per `group` consecutive elements (vec_triton._e4m3)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(x_ptr + offs, mask=m, other=0).to(tl.int32) & 0xFFFF
    sh = tl.load(s_ptr + offs // group, mask=m, other=0)
    tl.store(o_ptr + offs, _e4m3(b, sh).to(tl.uint8), mask=m)


def pack_e4m3(words: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """words: int32 BF16 words [..., *]; shift: int32 broadcastable over leading dims, constant over each trailing
    group (scalar, or [..., 1, 1] per head / [..., 1] per row). Returns uint8 codes of words' shape."""
    words = words.contiguous()
    n = words.numel()
    if shift.dim() == 0 or shift.numel() == 1:
        s, group = shift.reshape(1).to(torch.int32).contiguous(), max(n, 1)
    else:
        lead = shift.dim()
        while lead > 0 and shift.shape[lead - 1] == 1:
            lead -= 1
        if tuple(shift.shape[:lead]) != tuple(words.shape[:lead]):
            raise ValueError("pack_e4m3: shift must cover the leading dims exactly")
        s = shift.reshape(-1).to(torch.int32).contiguous()
        group = n // s.numel()
    out = torch.empty(words.shape, dtype=torch.uint8, device=words.device)
    if n:
        _pack_kernel[(triton.cdiv(n, 2048),)](words, s, out, n, group, KIND=0, BLOCK=2048)
    return out
