"""Instruction sequences atlascc emits for SmolVLA's vector work, written over a lanes object.

`lanes` is anything with `execute(op, a, b=None, ...)` on BF16 bit tensors: TorchLanes,
TritonLanes, or ReferenceLanes (the Python lane boxes). Every step is one lane instruction,
so a sequence is bit-exact on a port whenever its instructions are. Nothing here is fused.

Sources: the atlascc decompositions (AQ/pointwise_math.py rsqrt_bf16_lut, AQ/sigmoid.py
silu_bf16_lut, AQ/row_softmax.py + MS/semantic_compiler/tiled_softmax.py, AQ/reduction.py),
as summarized in the atlascc probe notes. The emitted programs were not inspected, but every
sequence here gives the same bits as atlascc's own reference evaluator (reference_eval
placed_device on npu_model's RtlNumerics) on everything it admits: test_vs_reference_eval.py.

Layouts: rows along dim 0, the reduced dim last, split into 32-lane tiles.
"""
from __future__ import annotations

import torch

BF16_ONE = 0x3F80
BF16_ZERO = 0x0000
SOFTMAX_PAD = 0xC200          # -32.0: masked lanes and the padding of a partial last tile


def _full_like(x, bits):
    return torch.full_like(x, bits)


def rsqrt(lanes, x):
    """rsqrt_bf16_lut: vsqrt then vrecip."""
    return lanes.execute("rcp", lanes.execute("sqrt", x))


def silu(lanes, x):
    """silu_bf16_lut: n = vsub(0, x); e = vexp(n); d = vadd(1, e); s = vrecip(d); y = vmul(x, s)."""
    n = lanes.execute("sub", _full_like(x, BF16_ZERO), x)
    e = lanes.execute("exp", n)
    d = lanes.execute("add", _full_like(x, BF16_ONE), e)
    s = lanes.execute("rcp", d)
    return lanes.execute("mul", x, s)


def _tiles(x, pad_bits):
    """(R, K) -> list of (R, 32) tiles, the last padded with pad_bits."""
    K = x.shape[-1]
    pad = (-K) % 32
    if pad:
        x = torch.cat([x, torch.full((*x.shape[:-1], pad), pad_bits, dtype=x.dtype, device=x.device)], dim=-1)
    return list(x.split(32, dim=-1)), pad


def tiled_row_sum(lanes, x):
    """bf16-adjacent-fp32-tree-rne-seeded-tile-sum-ltr-chop-v1: per 32-lane tile vredsum.row,
    then a truncating vadd into a BF16 accumulator seeded with +0, left to right.
    (R, K) -> (R,). The last tile is zero padded."""
    tiles, _ = _tiles(x, BF16_ZERO)
    acc = torch.full(x.shape[:-1], BF16_ZERO, dtype=x.dtype, device=x.device)
    for t in tiles:
        acc = lanes.execute("add", acc, lanes.execute("rsum", t))
    return acc


def row_mean_f32(lanes, x):
    """mean(dim=-1) as atlascc plans it for an F32 source: the device tiled_row_sum (BF16),
    widened exactly to F32, then an IEEE F32 division by K on the host (RNE). The division is
    host C (float_arithmetic region), not a lane instruction. (R, K) BF16 bits -> (R,) float32."""
    s = (tiled_row_sum(lanes, x).to(torch.int32) & 0xFFFF) << 16
    return s.view(torch.float32) / torch.tensor(float(x.shape[-1]), dtype=torch.float32, device=x.device)


def prepare_masked_scores(scores, excluded):
    """Masked-softmax boundary: keep = 0x3F80 where a score is retained, 0x0000 where the
    additive mask excluded it (score == the BF16-minimum sentinel); excluded lanes are set to
    SOFTMAX_PAD. Returns (scores, keep) for masked_softmax."""
    excluded = excluded.to(scores.device)
    keep = torch.where(excluded, BF16_ZERO, BF16_ONE).to(scores.dtype)
    return torch.where(excluded, torch.full_like(scores, SOFTMAX_PAD), scores), keep


def masked_softmax(lanes, scores, keep):
    """Device masked_softmax for one block of rows. scores, keep: (R, K) BF16 bits, keep is
    0x3F80 / 0x0000; masked lanes must already hold SOFTMAX_PAD (-32), as the compiler requires.

    1. m = vredmax.row(t0), then m = vmaximum(m, vredmax.row(tj)), j = 1.. left to right
    2. e_j = vmul(vexp(vsub(t_j, m)), keep_j)
    3. s = vredsum.row(e0), then s = vadd(s, vredsum.row(ej)) left to right (truncating)
    4. r = vrecip(s); p_j = vmul(e_j, r)
    Returns (R, K) BF16 bits."""
    K = scores.shape[-1]
    t, _ = _tiles(scores, SOFTMAX_PAD)
    k, _ = _tiles(keep, BF16_ZERO)
    m = lanes.execute("rmax", t[0])
    for tj in t[1:]:
        m = lanes.execute("pairmax", m, lanes.execute("rmax", tj))
    mb = m.unsqueeze(-1).expand(*m.shape, 32).contiguous()
    e = [lanes.execute("mul", lanes.execute("exp", lanes.execute("sub", tj, mb)), kj) for tj, kj in zip(t, k)]
    s = lanes.execute("rsum", e[0])
    for ej in e[1:]:
        s = lanes.execute("add", s, lanes.execute("rsum", ej))
    r = lanes.execute("rcp", s)
    rb = r.unsqueeze(-1).expand(*r.shape, 32).contiguous()
    p = [lanes.execute("mul", ej, rb) for ej in e]
    return torch.cat(p, dim=-1)[..., :K]


def restore_exponent(lanes, x, exponent: int):
    """Exponent restoration after a matmul: vmul by the exact power of two 2**exponent
    (exponent in [-126, 127]; the compiler falls back to the scalar core outside [-50, 47])."""
    if not -126 <= exponent <= 127:
        raise ValueError("power of two outside the normal BF16 range")
    return lanes.execute("mul", x, _full_like(x, (exponent + 127) << 7))


def quantize_fp8(lanes, low, high, exponent: int):
    """Activation quantization: VPU PACK bf16_to_fp8, scale byte clamp(exp, -127, 127) + 127."""
    return lanes.execute("fp8pack", low, high, scale_e8m0=max(-127, min(127, exponent)) + 127)
