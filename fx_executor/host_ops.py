"""RV64 host C arithmetic (source_float_arithmetic and friends) on the GPU, in eager torch.

IEEE binary32 with RNE, one operation per source node, in the source's declared order (reference_eval host.py).
Rules that matter for bits:
  * dtype: one F32 operand makes the op F32 (BF16 widened exactly); a Python scalar becomes float32 by RNE.
  * scalars are always materialised as device tensors, so torch never takes its CPU-scalar shortcuts
    (true division by a CPU scalar is a multiply by its reciprocal in torch's CUDA kernel).
  * BF16 + BF16 add/sub: one f32 add then RNE to BF16 equals the exact sum rounded once (two 8-bit significands:
    the f32 sum is exact unless the exponents differ by > 16, and then it cannot reach a BF16 midpoint).
  * a BF16 result of any other op is RNE of the f32 result and refuses non-finite values, as reference_eval's
    _pack does; an F32 result keeps inf/NaN.
No torch.compile, no fused kernels: each torch op here is one elementwise CUDA kernel.
"""
from __future__ import annotations

import numpy as np
import torch

from .bits import DomainError, bits16, const, from_bits16, narrow_rne_words


def _immediate(ok, reason):
    if not bool(ok.all()):
        raise DomainError(reason)


require = _immediate          # the executor points this at Device.require (immediate or deferred)


def result_dtype(*vals):
    types = {v.dtype for v in vals if isinstance(v, torch.Tensor)}
    if not types:
        raise DomainError("host arithmetic requires a tensor operand")
    if len(types) == 1:
        return next(iter(types))
    if types <= {torch.bfloat16, torch.float32}:
        return torch.float32
    raise DomainError("mixed host tensor dtype promotion is not qualified")


def operand(v, dtype, device):
    if isinstance(v, torch.Tensor):
        return v.float() if v.dtype == torch.bfloat16 else v
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise DomainError("host arithmetic operand must be a tensor or source scalar")
    if dtype in (torch.float32, torch.bfloat16):
        return const(np.float32(v).item(), torch.float32, device)       # float32 by RNE, as np.float32
    return const(v, torch.int64 if isinstance(v, int) else None, device)


def to_bf16_checked(f: torch.Tensor) -> torch.Tensor:
    require(torch.isfinite(f), "F32-to-BF16 conversion is qualified only for finite source values")
    return from_bits16(narrow_rne_words(f))


def pack(f: torch.Tensor, dtype):
    if dtype == torch.bfloat16:
        return to_bf16_checked(f)
    return f


def bf16_add(a: torch.Tensor, b: torch.Tensor, subtract=False):
    """host._bf16_add: the exact sum with one RNE boundary; NaN and inf - inf refused."""
    wa, wb = bits16(a), bits16(b)
    for w in (wa, wb):
        require((w & 0x7FFF) <= 0x7F80, "source BF16 add/subtract NaN is unqualified")
    fa, fb = a.float(), b.float()
    if subtract:
        fb = -fb
    require(~(torch.isinf(fa) & torch.isinf(fb) & (torch.sign(fa) != torch.sign(fb))),
            "source BF16 infinity cancellation is unqualified")
    return from_bits16(narrow_rne_words(fa + fb))


OPS = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div,
       "maximum": torch.maximum, "minimum": torch.minimum,
       "eq": torch.eq, "ne": torch.ne, "lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge}


def binary(op, a, b, alpha=1, device=None):
    """host._binary."""
    dtype = result_dtype(a, b)
    if op in ("add", "sub") and dtype == torch.bfloat16 and isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) \
            and alpha == 1:
        return bf16_add(*torch.broadcast_tensors(a, b), subtract=op == "sub")
    dev = device or next(v.device for v in (a, b) if isinstance(v, torch.Tensor))
    x, y = operand(a, dtype, dev), operand(b, dtype, dev)
    if op in ("add", "sub") and alpha != 1:
        y = torch.mul(y, operand(alpha, dtype, dev))
    if op == "pow":
        if isinstance(b, bool) or not isinstance(b, (int, float)) or b != 2:
            raise DomainError("host pow is qualified only for the source square exponent 2")
        r = torch.mul(x, x)
    else:
        if op == "div" and dtype not in (torch.float32, torch.bfloat16):
            raise DomainError("integer true-division promotion is not qualified")
        r = OPS[op](x, y)
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
        return r
    return pack(r, dtype)
