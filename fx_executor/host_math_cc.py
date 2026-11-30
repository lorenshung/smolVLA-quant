"""Host f32 arithmetic of atlascc-20261128's selected program on the GPU, bit-exact to its reference_eval host.py.

atlascc-20261128 places softmax, SiLU, rsqrt and the mean's sum on the RV64 host in binary32 (families host.f32-softmax,
host.f32-silu, host.f32-rsqrt, host.f32-sum). reference_eval (atlas_mlir_native/reference_eval/host.py) defines their
bits; the compiled host C must match it (deploy's EXACT gate). This module reproduces host.py:

  * expf (softmax): CORE-MATH cr_expf through merlin's host-math supplier = correctly rounded. Here: CUDA binary64 exp,
    then one RNE to binary32. Checked equal to the supplier's x86 build on all 2^32 inputs (cc1128 02-hostmath).
  * SiLU: host.py _sleef_expf (SLEEF expf u10 with fused steps), x / (1 + e). fma32 below is correctly rounded.
  * rsqrt (f32 source): 1 / sqrt(x), two IEEE roundings (host.py _composite rsqrt branch).
  * sum, host_order 'lexicographic-f32': a left fold from the first element (host.py _reduce).
  * sum, host_order 'torch-2.11-cpu-f32-sum-v1' (aten.mean.dim): host.py _torch_f32_sum / _cascade, ported.
  * softmax: f32 widen, max (exact), subtract, expf, lexicographic sum, divide, pack to the result dtype.
Every op is one elementwise CUDA kernel on f32 (or f64 for exp / fma), no fused multiply-adds except fma32.
"""
from __future__ import annotations

import numpy as np
import torch

F32, F64 = torch.float32, torch.float64


def _c(v, like):
    return torch.tensor(v, dtype=like.dtype, device=like.device)


def expf_cr(x: torch.Tensor) -> torch.Tensor:
    """cr_expf: CUDA binary64 exp rounded once to binary32 (validated exhaustively against CORE-MATH)."""
    return torch.exp(x.to(F64)).to(F32)


def fma32(a, b, c):
    """Correctly rounded binary32 RN(a*b + c), elementwise (host.py _fma32).

    a*b is exact in binary64; s = RN64(a*b + c). RN32(s) differs from RN32(exact) only when s is exactly a binary32
    midpoint while the exact sum is not; TwoSum gives the exact remainder e = (a*b + c) - s, and its sign then
    decides the direction (e == 0 keeps the tie-to-even of RN32(s))."""
    a, b, c = torch.broadcast_tensors(a.to(F32), b.to(F32), c.to(F32))
    p = a.to(F64) * b.to(F64)
    cc = c.to(F64)
    s = p + cc
    bp = s - cc
    e = (p - bp) + (cc - (s - bp))                       # TwoSum: exact, both operands binary64
    r = s.to(F32)
    mid = (s.view(torch.int64) & ((1 << 29) - 1)) == (1 << 28)
    fix = mid & (e != 0) & torch.isfinite(s)
    # no host sync: both neighbours are computed for every lane and selected where a midpoint needs it
    up = torch.nextafter(s, torch.full_like(s, float("inf"))).to(F32)
    down = torch.nextafter(s, torch.full_like(s, float("-inf"))).to(F32)
    return torch.where(fix & (e > 0), up, torch.where(fix & (e < 0), down, r))


_L2E = 1.442695040888963407359924681001892137426645954152985934135449406931
_COEF = (0.00139304355252534151077271, 0.00833336077630519866943359, 0.0416664853692054748535156,
         0.166666671633720397949219, 0.5)


def sleef_expf(x: torch.Tensor) -> torch.Tensor:
    """host.py _sleef_expf, operation for operation."""
    x = x.to(F32)
    d = torch.clamp(x, -104.0, 100.0)
    q = torch.round(d * _c(_L2E, d))                     # f32 multiply, then rint (half to even)
    s = fma32(q, _c(-0.693145751953125, d), d)
    s = fma32(q, _c(-1.428606765330187045e-06, d), s)
    u = torch.full_like(x, 0.000198527617612853646278381)
    for coef in _COEF:
        u = fma32(u, s, _c(coef, s))
    u = _c(1.0, u) + fma32(s * s, u, s)
    n = q.to(torch.int32)
    half = n >> 1
    for part in (half, n - half):
        u = u * ((part + 127) << 23).view(F32)
    u = torch.where(x < -104, _c(0.0, u), u)
    return torch.where(x > 100, _c(float("inf"), u), u)


def silu_f32(x: torch.Tensor) -> torch.Tensor:
    """host.py _composite SiLU on widened values: x / (1 + sleef_expf(-x)), binary32 (packing is the caller's)."""
    x = x.to(F32)
    return x / (_c(1.0, x) + sleef_expf(-x))


def rsqrt_f32(x: torch.Tensor) -> torch.Tensor:
    """host.py rsqrt for an f32 source: IEEE sqrt, then IEEE 1 / that."""
    return _c(1.0, x) / torch.sqrt(x.to(F32))


def lex_sum(x: torch.Tensor, dim: int, keepdim=False) -> torch.Tensor:
    """'lexicographic-f32': result = x[..., 0] + x[..., 1] + ... left to right, one binary32 rounding per add."""
    dim = dim % x.dim()
    x = x.to(F32).movedim(dim, -1)
    total = torch.zeros(x.shape[:-1], dtype=F32, device=x.device)     # host.py starts from np.zeros (+0)
    for i in range(x.shape[-1]):
        total = total + x[..., i]
    return total.unsqueeze(dim) if keepdim else total


def lex_max(x: torch.Tensor, dim: int) -> torch.Tensor:
    """host.py max: fold with np.maximum from the first element (NaN-propagating); exact."""
    x = x.to(F32).movedim(dim, -1)
    r = x[..., 0].clone()
    for i in range(1, x.shape[-1]):
        r = torch.maximum(r, x[..., i])
    return r


def _cascade(rows: torch.Tensor) -> torch.Tensor:
    """host.py _cascade on [R, L] binary32 rows (the wheel's scalar row sum)."""
    R, length = rows.shape
    size = length // 4
    power = max(4, (0 if size <= 1 else int(size - 1).bit_length()) // 4)
    step, mask = 1 << power, (1 << power) - 1
    levels = torch.zeros((4, R, 4), dtype=F32, device=rows.device)
    index = 0
    while index + step <= size:
        for _ in range(step):
            levels[0] = levels[0] + rows[:, index * 4:index * 4 + 4]
            index += 1
        for level in range(1, 4):
            levels[level] = levels[level] + levels[level - 1]
            levels[level - 1] = 0
            if index & (mask << (level * power)):
                break
    for at in range(index, size):
        levels[0] = levels[0] + rows[:, at * 4:at * 4 + 4]
    for level in range(1, 4):
        levels[level] = levels[level] + levels[level - 1]
    partial = levels[3].clone()
    for column in range(size * 4, length):
        partial[:, 0] = partial[:, 0] + rows[:, column]
    total = partial[:, 0]
    for lane in range(1, 4):
        total = total + partial[:, lane]
    return total


def torch_f32_sum(x: torch.Tensor) -> torch.Tensor:
    """host.py _torch_f32_sum: sum of the last axis in the pinned wheel's kernel order."""
    x = x.to(F32).contiguous()
    outer, length = x.shape[:-1], x.shape[-1]
    rows = x.reshape(-1, length)
    count = length // 8
    if not count:
        return _cascade(rows).reshape(outer)
    R = rows.shape[0]
    # the 8 lane cascades are independent row sums: run them as one batch of 8R rows (lane-major)
    stacked = torch.cat([rows[:, lane:count * 8:8] for lane in range(8)], 0).contiguous()
    lanes = list(_cascade(stacked).reshape(8, R))
    if length % 8:
        tail = rows[:, count * 8]
        for column in range(count * 8 + 1, length):
            tail = tail + rows[:, column]
        lanes[0] = lanes[0] + tail
    total = lanes[0]
    for lane in lanes[1:]:
        total = total + lane
    return total.reshape(outer)


def softmax_f32(x: torch.Tensor, dim: int) -> torch.Tensor:
    """host.py _composite softmax in binary32 (before packing): max, x - max, cr expf, lexicographic sum, divide."""
    x = x.to(F32)
    dim = dim % x.dim()
    m = lex_max(x, dim).unsqueeze(dim)
    e = expf_cr(x - m)
    total = lex_sum(e, dim, keepdim=True)
    return e / total


def tanhf_cr(x: torch.Tensor) -> torch.Tensor:
    """cr_tanhf (merlin host-math): CUDA binary64 tanh rounded once (validated on all 2^32 inputs)."""
    return torch.tanh(x.to(F64)).to(F32)


def erff_cr(x: torch.Tensor) -> torch.Tensor:
    """cr_erff (merlin host-math): CUDA binary64 erf rounded once (validated on all 2^32 inputs)."""
    return torch.erf(x.to(F64)).to(F32)


def gelu_f32(x: torch.Tensor, approximate="none") -> torch.Tensor:
    """host.py _composite GELU on widened values (binary32), before packing."""
    x = x.to(F32)
    if approximate == "none":
        erf = erff_cr(x * _c(0.7071067811865476, x))
        return (x * _c(0.5, x)) * (_c(1.0, x) + erf)
    if approximate != "tanh":
        raise ValueError("unknown GELU approximation")
    cube = (x * x) * x
    inner = _c(0.7978845608028654, x) * (x + _c(0.044715, x) * cube)
    return (x * _c(0.5, x)) * (_c(1.0, x) + tanhf_cr(inner))


_LANES, _CHUNK = 8, 16


def _add_moments_vec(add, m1_add, m2_add, m0, m1, m2):
    """host.py _add_moments_vec; counts are Python ints shared by every row, moments are [R, 8] binary32."""
    n = m0 + add
    if n:
        c = torch.tensor(float(np.float32(np.float32(add) / np.float32(n))), dtype=F32, device=m1.device)
    else:
        c = torch.zeros((), dtype=F32, device=m1.device)
    delta = m1_add - m1
    m2_tmp = m2 + m2_add
    c_delta = c * delta
    m0_delta = delta * torch.tensor(float(m0), dtype=F32, device=m1.device)
    return n, m1 + c_delta, fma32(m0_delta, c_delta, m2_tmp)


def _row_moments(x: torch.Tensor):
    """host.py _torch_bf16_row_moments for every row of x [R, W] (binary32 widened BF16) at once."""
    R, width = x.shape
    dev = x.device
    vectors = width // (2 * _LANES)
    chunks = -(-vectors // _CHUNK)
    depth = (chunks - 1).bit_length() if chunks > 1 else 0
    zero = torch.zeros((R, _LANES), dtype=F32, device=dev)
    stack = [[0, zero.clone(), zero.clone()] for _ in range(max(depth, 1))]
    weights = [torch.tensor(float(np.float32(np.float32(1) / np.float32(j + 1))), dtype=F32, device=dev) for j in range(_CHUNK)]
    for i in range(chunks):
        count = min(_CHUNK, vectors - i * _CHUNK)
        halves = []
        for h in range(2):
            m1, m2 = zero.clone(), zero.clone()
            for j in range(count):
                start = (i * _CHUNK + j) * 2 * _LANES + h * _LANES
                v = x[:, start:start + _LANES]
                delta = v - m1
                m1 = fma32(delta, weights[j], m1)
                m2 = fma32(delta, v - m1, m2)
            halves.append((m1, m2))
        for m1, m2 in halves:
            stack[0] = list(_add_moments_vec(count, m1, m2, *stack[0]))
        mask, level = i + 1, 1
        while level < depth and not mask & 1:
            stack[level] = list(_add_moments_vec(*stack[level - 1], *stack[level]))
            stack[level - 1] = [0, zero.clone(), zero.clone()]
            mask >>= 1
            level += 1
    for level in range(1, depth):
        stack[0] = list(_add_moments_vec(*stack[level], *stack[0]))
    m0 = 0
    m1 = torch.zeros(R, dtype=F32, device=dev)
    m2 = torch.zeros(R, dtype=F32, device=dev)
    for k in range(vectors * 2 * _LANES, width):
        v = x[:, k]
        delta = v - m1
        m0 += 1
        m1 = m1 + delta / torch.tensor(float(m0), dtype=F32, device=dev)
        m2 = m2 + delta * (v - m1)
    for lane in range(_LANES):
        add = 2 * vectors
        n = m0 + add
        c = torch.tensor(float(np.float32(np.float32(add) / np.float32(n))) if n else 0.0, dtype=F32, device=dev)
        delta = stack[0][1][:, lane] - m1
        m1 = fma32(c, delta, m1)
        term = (delta * delta) * c
        m2 = m2 + fma32(term, torch.tensor(float(m0), dtype=F32, device=dev), stack[0][2][:, lane])
        m0 = n
    return m1, m2 / torch.tensor(float(width), dtype=F32, device=dev)


def layer_norm_bf16(x: torch.Tensor, n_trailing: int, weight=None, bias=None, eps=1e-5) -> torch.Tensor:
    """host.py _torch_bf16_layer_norm (the pinned 2.11.0+cpu wheel's BF16 kernel), binary32 result before packing."""
    shape = x.shape
    W = 1
    for s in shape[len(shape) - n_trailing:]:
        W *= s
    rows = x.to(F32).reshape(-1, W)
    w = weight.to(F32).reshape(-1) if weight is not None else torch.ones(W, dtype=F32, device=x.device)
    b = bias.to(F32).reshape(-1) if bias is not None else torch.zeros(W, dtype=F32, device=x.device)
    mean, variance = _row_moments(rows)
    e = torch.tensor(float(np.float32(eps)), dtype=F32, device=x.device)
    rstd = _c(1.0, variance) / torch.sqrt(variance + e)
    offset = (-mean) * rstd
    out = fma32(fma32(rows, rstd[:, None], offset[:, None]), w[None, :], b[None, :])
    return out.reshape(shape)


def mean_torch_order(x: torch.Tensor, dims, keepdim=False) -> torch.Tensor:
    """host.py _reduce(kind='mean') under 'torch-2.11-cpu-f32-sum-v1': last axis of an f32 operand only."""
    x = x.to(F32)
    axes = sorted({d % x.dim() for d in (dims if isinstance(dims, (list, tuple)) else [dims])})
    if axes != [x.dim() - 1]:
        raise ValueError("the torch f32 sum order is qualified for the last axis")
    total = torch_f32_sum(x)
    r = total / torch.tensor(float(x.shape[-1]), dtype=F32, device=x.device)
    return r.unsqueeze(-1) if keepdim else r
