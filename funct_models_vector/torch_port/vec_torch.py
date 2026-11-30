"""Torch port of `VectorRTLFunctions` (funct_models_vector/vector_rtl_forward.py).

Same methods, same semantics, bit for bit, but vectorized over whole tensors on the
input's device instead of looping over 16-lane chunks in Python.

How each op family is ported:
  - unary (rcp, sqrt, sin, cos, log2, tanh, exp, exp2, square, cube, relu, mov):
    a 65536-entry table built from the Python lane boxes (see luts.py), indexed by the
    BF16 input bits. Exact by construction.
  - add / sub: FP32 add of the zero-padded BF16 operands, BF16 = raw upper 16 bits of the
    FP32 result, NaN -> 0x7FC0 (AddSubSumVec + bf16_upper_half_of_fp32_bits). The
    reference rounds the exact FP64 sum to FP32; FP64 has >= 2*24+2 bits, so that double
    rounding equals a single FP32 RNE, which is what an IEEE FP32 add on the GPU does.
  - mul: FP32 product (exact for two 8-bit significands, except in the FP32 subnormal
    range where it is the same single RNE the reference does), then BF16 RNE on the FP32
    bits (f32_to_bf16_bits_rne).
  - pairmax / pairmin, rmax / rmin: the RTL's sign-magnitude total order
    (bf16_ordered_key); with a total order on bit patterns, the tree order cannot change
    the result.
  - rsum: VectorEngineModel._exec_row_reduce: 32 lanes widened to FP32, adjacent-pair
    tree (0,1),(2,3),... for 5 levels, +inf + -inf = NaN at a node (npu_model), final FP32 -> BF16
    RNE.
  - csum / cmax / cmin: stream_col_reduce, sequential over rows, vectorized over columns.
  - fp8pack / fp8unpack: fp8_e4m3 conversions in integer arithmetic, the engine's E8M0
    clamp, FP8Pack / FP8Unpack slot layout.
  - vli*: VectorLoadImm.

`TorchLanes.execute` is the bit-level API (BF16 bit patterns in int32 tensors, mirroring
VectorEngineModel.execute); `TorchVectorRTLFunctions` is the float-tensor adapter.

Requires a device that does not flush FP32 subnormals (PyTorch's default elementwise
kernels on CPU and CUDA do not).
"""
from __future__ import annotations

import torch

from .luts import UNARY_OPS, load_tables

_NAN_BF16 = 0x7FC0


# ---------------------------------------------------------------- bit helpers

def f32_to_bf16_bits(x: torch.Tensor) -> torch.Tensor:
    """float -> BF16 bit pattern (int32 holding 0..0xFFFF), RNE, canonical NaN.
    Same as vector_rtl_forward.torch_float_to_bf16_bits."""
    x32 = x.float().contiguous()
    u = x32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = u + (0x7FFF + ((u >> 16) & 1))
    bits = ((rounded >> 16) & 0xFFFF).to(torch.int32)
    return torch.where(torch.isnan(x32), torch.full_like(bits, _NAN_BF16), bits)


def bf16_bits_to_f32(bits: torch.Tensor) -> torch.Tensor:
    return ((bits.to(torch.int32) & 0xFFFF) << 16).view(torch.float32)


def _f32_bits_u(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def _upper_half(s: torch.Tensor) -> torch.Tensor:
    """FP32 value -> BF16 by raw upper-16-bit slice, NaN -> canonical."""
    out = ((_f32_bits_u(s) >> 16) & 0xFFFF).to(torch.int32)
    return torch.where(torch.isnan(s), torch.full_like(out, _NAN_BF16), out)


def _rne_from_f32(p: torch.Tensor) -> torch.Tensor:
    """fp_formats.f32_to_bf16_bits_rne applied to FP32 values: NaN -> 0x7FC0, inf passes."""
    u = _f32_bits_u(p)
    rounded = u + (0x7FFF + ((u >> 16) & 1))
    out = ((rounded >> 16) & 0xFFFF).to(torch.int32)
    out = torch.where(torch.isinf(p), ((u >> 16) & 0xFFFF).to(torch.int32), out)
    return torch.where(torch.isnan(p), torch.full_like(out, _NAN_BF16), out)


def bits_to_dtype(bits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """BF16 bits -> a tensor of `dtype`. For bfloat16 the bits are kept as they are (NaN stays
    0x7FC0); other dtypes go through float32, as VectorRTLFunctions does."""
    if dtype == torch.bfloat16:
        return bits.to(torch.int16).view(torch.bfloat16)
    return bf16_bits_to_f32(bits).to(dtype)


def ordered_key(bits: torch.Tensor) -> torch.Tensor:
    """bf16_utils.bf16_ordered_key, vectorized."""
    b = bits & 0xFFFF
    return torch.where((b & 0x8000) != 0, (~b) & 0xFFFF, b ^ 0x8000)


def _from_key(k: torch.Tensor) -> torch.Tensor:
    return torch.where((k & 0x8000) != 0, k ^ 0x8000, (~k) & 0xFFFF)


# ---------------------------------------------------------------- bit-level ops

def add_bits(a, b):
    return _upper_half(bf16_bits_to_f32(a) + bf16_bits_to_f32(b))


def sub_bits(a, b):
    return _upper_half(bf16_bits_to_f32(a) - bf16_bits_to_f32(b))


def mul_bits(a, b):
    return _rne_from_f32(bf16_bits_to_f32(a) * bf16_bits_to_f32(b))


def pairmax_bits(a, b):
    return torch.where(ordered_key(a) > ordered_key(b), a & 0xFFFF, b & 0xFFFF)


def pairmin_bits(a, b):
    return torch.where(ordered_key(a) < ordered_key(b), a & 0xFFFF, b & 0xFFFF)


def _rsum_node(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """rsum tree node: FP32 add (+inf + -inf = NaN), as npu_model's RtlNumerics.row_sum. The RTL's tree node
    (AddRawFN1 in SumRedu.scala, invalidExc tied low at :123/:153; sign = OR) gives -inf for +inf + -inf;
    npu_model (the oracle) gives NaN, so this follows npu_model."""
    return x + y


def rsum32_bits(bits32: torch.Tensor) -> torch.Tensor:
    """(..., 32) BF16 bits -> (...,) BF16 bits."""
    v = bf16_bits_to_f32(bits32)
    while v.shape[-1] > 1:
        v = _rsum_node(v[..., 0::2], v[..., 1::2])
    return _rne_from_f32(v[..., 0])


def rmax32_bits(bits32):
    return _from_key(ordered_key(bits32).amax(dim=-1))


def rmin32_bits(bits32):
    return _from_key(ordered_key(bits32).amin(dim=-1))


def rsum16_lanebox_bits(bits16: torch.Tensor) -> torch.Tensor:
    """AddSubSumVec.compute_now(isSum=True): 16 lanes, pairs (i, i+8), (i, i+4), (i, i+2),
    (0, 1), plain FP32 adds, BF16 = raw upper 16 bits. (..., 16) -> (...,)."""
    v = bf16_bits_to_f32(bits16)
    while v.shape[-1] > 1:
        h = v.shape[-1] // 2
        v = v[..., :h] + v[..., h:]
    return _upper_half(v[..., 0])


def csum_bits(rows: torch.Tensor) -> torch.Tensor:
    """stream_col_reduce('csum'): (N, lanes) -> (lanes,), FP32 accumulator seeded with +0,
    rows added in order, raw upper-16 narrowing."""
    acc = torch.zeros(rows.shape[-1], dtype=torch.float32, device=rows.device)
    for i in range(rows.shape[0]):
        acc = bf16_bits_to_f32(rows[i]) + acc
    return _upper_half(acc)


# ---------------------------------------------------------------- FP8 pack / unpack

def e8m0_to_shift(scale_e8m0: int) -> int:
    """VectorEngine.scala:44-51: E8M0 byte - 127, clamped to int8."""
    return max(-128, min(127, (int(scale_e8m0) & 0xFF) - 127))


def bf16_to_e4m3_bits(bits: torch.Tensor, exp_shift: int) -> torch.Tensor:
    """fp8_e4m3.bf16_to_e4m3_byte, vectorized (int32 in, int32 bytes out). The shift (int or int tensor) is clamped
    to [-128, 127] as the engine (VectorEngine.scala:53-60) and npu_model's pack_row do: E8M0 byte 255 acts as +127."""
    exp_shift = exp_shift.clamp(-128, 127) if isinstance(exp_shift, torch.Tensor) else max(-128, min(127, int(exp_shift)))
    b = bits.to(torch.int32) & 0xFFFF
    sign = (b >> 15) & 1
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    mant8 = 0x80 | m
    trunc = (mant8 >> 4) & 0xF
    inc = (((mant8 >> 3) & 1) == 1) & (((mant8 & 0x7) != 0) | ((trunc & 1) == 1))
    rs = trunc + inc.to(torch.int32)
    carry = rs == 16
    fexp = (e - 127 - exp_shift) + carry.to(torch.int32)
    mfp8 = torch.where(carry, torch.zeros_like(rs), (rs - 8) & 0x7)
    maxv = torch.where(sign == 1, 0xFE, 0x7E).to(torch.int32)
    packed = (sign << 7) | (((fexp + 7) & 0xF) << 3) | mfp8
    out = torch.where((packed & 0x7F) == 0x7F, maxv, packed)
    out = torch.where(fexp < -6, torch.zeros_like(out), out)
    out = torch.where(fexp > 8, maxv, out)
    out = torch.where((e == 0xFF) & (m == 0), maxv, out)              # inf
    out = torch.where((e == 0) | ((e == 0xFF) & (m != 0)), torch.zeros_like(out), out)  # zero, sub, NaN
    return out


def e4m3_to_bf16_bits(byte: torch.Tensor, exp_shift: int) -> torch.Tensor:
    """fp8_e4m3.e4m3_byte_to_bf16, vectorized."""
    f = byte.to(torch.int32) & 0xFF
    sign = (f >> 7) & 1
    e = (f >> 3) & 0xF
    m = f & 0x7
    wide = (e - 7) + exp_shift + 127
    out = (sign << 15) | ((wide & 0xFF) << 7) | (m << 4)
    out = torch.where(wide >= 255, torch.where(sign == 1, 0xFF7F, 0x7F7F).to(torch.int32), out)
    zero = (e == 0) | ((e == 0xF) & (m == 0x7)) | (wide <= 0)
    return torch.where(zero, sign << 15, out)


def fp8_pack_bits(low: torch.Tensor, high: torch.Tensor, scale_e8m0: int) -> torch.Tensor:
    """FP8Pack.pack_two_rows with the engine's E8M0 clamp. (..., 16) BF16 rows -> (..., 16)
    16-bit slots: slot j = bytes (2j+1, 2j) of the low row, slot j+8 of the high row."""
    s = e8m0_to_shift(scale_e8m0)
    lo, hi = bf16_to_e4m3_bits(low, s), bf16_to_e4m3_bits(high, s)
    pk = lambda r: (r[..., 1::2] << 8) | r[..., 0::2]
    return torch.cat([pk(lo), pk(hi)], dim=-1)


def fp8_unpack_bits(slots: torch.Tensor, scale_e8m0: int) -> torch.Tensor:
    """FP8Unpack.unpack_both_rows: (..., 16) slots -> (..., 32) BF16 (low row, then high row)."""
    s = e8m0_to_shift(scale_e8m0)
    sl = slots.to(torch.int32) & 0xFFFF
    n = sl.shape[-1]

    def bytes_of(x):
        return torch.stack([x & 0xFF, (x >> 8) & 0xFF], dim=-1).reshape(*x.shape[:-1], 2 * x.shape[-1])

    lo = e4m3_to_bf16_bits(bytes_of(sl[..., : n // 2]), s)
    hi = e4m3_to_bf16_bits(bytes_of(sl[..., n // 2:]), s)
    return torch.cat([lo, hi], dim=-1)


def vli_bits(op: str, imm: int, row_idx: int = 0, num_lanes: int = 16, device="cpu") -> torch.Tensor:
    """VectorLoadImm.compute_now for one row."""
    out = torch.zeros(num_lanes, dtype=torch.int32, device=device)
    v = int(imm) & 0xFFFF
    if op == "vliAll" or (op == "vliRow" and row_idx == 0):
        out[:] = v
    elif op == "vliCol" or (op == "vliOne" and row_idx == 0):
        out[0] = v
    elif op not in ("vliRow", "vliOne"):
        raise ValueError(f"unknown VLI op {op!r}")
    return out


# ---------------------------------------------------------------- lane-level API

class TorchLanes:
    """Bit-level mirror of VectorEngineModel.execute, vectorized over leading dims.

    All inputs and outputs are BF16 bit patterns (uint16 values in int32 tensors):
      pointwise:      a (..., 16) [, b (..., 16)]          -> (..., 16)
      row reduce:     a (..., 32)  (low lanes, high lanes)  -> (...,)   (the broadcast scalar)
      col reduce:     a (N, 16) streamed rows               -> (16,)    (stream_col_reduce)
      fp8pack:        a (..., 16) low row, b (..., 16) high row, scale_e8m0 -> (..., 16) slots
      fp8unpack:      a (..., 16) slots, scale_e8m0         -> (..., 32)
      vli*:           imm, row_idx                          -> (16,)
    The lane count only matters for row/col layouts; pointwise ops accept any shape.
    """

    BINARY = {"add": add_bits, "sub": sub_bits, "mul": mul_bits, "pairmax": pairmax_bits, "pairmin": pairmin_bits}
    ROW = {"rsum": rsum32_bits, "rmax": rmax32_bits, "rmin": rmin32_bits}

    def __init__(self):
        self._tables_cpu = load_tables("cpu")
        self._tables: dict = {}

    def table(self, op, device):
        key = (op, str(device))
        t = self._tables.get(key)
        if t is None:
            t = self._tables[key] = self._tables_cpu[op].to(device)
        return t

    def execute(self, op, a=None, b=None, imm=0, scale_e8m0=0, row_idx=0):
        if op in UNARY_OPS:
            return self.table(op, a.device)[(a & 0xFFFF).long()]
        if op in self.BINARY:
            return self.BINARY[op](a, b)
        if op in self.ROW:
            return self.ROW[op](a)
        if op == "csum":
            return csum_bits(a)
        if op in ("cmax", "cmin"):
            return (rmax32_bits if op == "cmax" else rmin32_bits)(a.transpose(0, 1))
        if op == "fp8pack":
            return fp8_pack_bits(a, b, scale_e8m0)
        if op == "fp8unpack":
            return fp8_unpack_bits(a, scale_e8m0)
        if op.startswith("vli"):
            return vli_bits(op, imm, row_idx)
        raise ValueError(f"unknown op {op!r}")


# ---------------------------------------------------------------- torch adapter

class TorchVectorRTLFunctions:
    """Drop-in for VectorRTLFunctions; computes on the input's device."""

    def __init__(self, num_lanes: int = 16):
        if num_lanes != 16:
            raise ValueError("the tables are built for 16 lanes (the RTL's lane count)")
        self.num_lanes = num_lanes
        self._tables_cpu = load_tables("cpu")
        self._tables: dict = {}

    def _table(self, op, device):
        key = (op, str(device))
        t = self._tables.get(key)
        if t is None:
            t = self._tables_cpu[op].to(device)
            self._tables[key] = t
        return t

    # -- binary pointwise
    def _binary(self, fn, op, a, b):
        if a.shape != b.shape:
            raise ValueError(f"{op}: shape mismatch a={tuple(a.shape)} b={tuple(b.shape)}")
        out = fn(f32_to_bf16_bits(a.reshape(-1)), f32_to_bf16_bits(b.reshape(-1).to(a.device)))
        return bits_to_dtype(out, a.dtype).reshape(a.shape)

    def add(self, a, b):
        return self._binary(add_bits, "add", a, b)

    def sub(self, a, b):
        return self._binary(sub_bits, "sub", a, b)

    def mul(self, a, b):
        return self._binary(mul_bits, "mul", a, b)

    def pairwise_max(self, a, b):
        return self._binary(pairmax_bits, "pairmax", a, b)

    def pairwise_min(self, a, b):
        return self._binary(pairmin_bits, "pairmin", a, b)

    # -- unary pointwise (tables)
    def _unary(self, op, a):
        bits = f32_to_bf16_bits(a.reshape(-1))
        out = self._table(op, bits.device)[bits.long()]
        return bits_to_dtype(out, a.dtype).reshape(a.shape)

    def relu(self, a):
        return self._unary("relu", a)

    def rcp(self, a):
        return self._unary("rcp", a)

    def sqrt(self, a):
        return self._unary("sqrt", a)

    def sin(self, a):
        return self._unary("sin", a)

    def cos(self, a):
        return self._unary("cos", a)

    def log2(self, a):
        return self._unary("log", a)

    def tanh(self, a):
        return self._unary("tanh", a)

    def exp(self, a):
        return self._unary("exp", a)

    def exp2(self, a):
        return self._unary("exp2", a)

    def square(self, a):
        return self._unary("square", a)

    def cube(self, a):
        return self._unary("cube", a)

    # -- row reductions: (..., K) -> (..., K // 32)
    def _row(self, fn, op, a):
        pw = 2 * self.num_lanes
        if a.shape[-1] % pw != 0:
            raise ValueError(f"{op}: last dim {a.shape[-1]} must be a multiple of {pw}")
        bits = f32_to_bf16_bits(a).reshape(*a.shape[:-1], a.shape[-1] // pw, pw)
        return bits_to_dtype(fn(bits), a.dtype)

    def rsum(self, a):
        return self._row(rsum32_bits, "rsum", a)

    def rmax(self, a):
        return self._row(rmax32_bits, "rmax", a)

    def rmin(self, a):
        return self._row(rmin32_bits, "rmin", a)

    # -- col reductions: (N, num_lanes) -> (num_lanes,)
    def _col(self, op, a):
        if a.dim() != 2 or a.shape[1] != self.num_lanes:
            raise ValueError(f"{op}: expected shape (N, {self.num_lanes}), got {tuple(a.shape)}")
        bits = f32_to_bf16_bits(a)
        if op == "csum":
            acc = torch.zeros(self.num_lanes, dtype=torch.float32, device=a.device)
            for i in range(bits.shape[0]):
                acc = bf16_bits_to_f32(bits[i]) + acc
            out = _upper_half(acc)
        else:
            out = (rmax32_bits if op == "cmax" else rmin32_bits)(bits.transpose(0, 1))
        return bits_to_dtype(out, a.dtype)

    def csum(self, a):
        return self._col("csum", a)

    def cmax(self, a):
        return self._col("cmax", a)

    def cmin(self, a):
        return self._col("cmin", a)

    def fp8_pack(self, a, scale_e8m0):
        """(2, num_lanes) BF16 rows -> (num_lanes,) int32 packed slots (VectorRTLFunctions.fp8_pack)."""
        if a.shape != (2, self.num_lanes):
            raise ValueError(f"fp8_pack expects shape (2, {self.num_lanes}), got {tuple(a.shape)}")
        bits = f32_to_bf16_bits(a)
        return fp8_pack_bits(bits[0], bits[1], scale_e8m0)

    def fp8_unpack(self, a, scale_e8m0):
        """(num_lanes,) packed slots -> (2, num_lanes) float32 (VectorRTLFunctions.fp8_unpack)."""
        if a.shape != (self.num_lanes,):
            raise ValueError(f"fp8_unpack expects shape ({self.num_lanes},), got {tuple(a.shape)}")
        out = fp8_unpack_bits(a, scale_e8m0)
        return bf16_bits_to_f32(out).reshape(2, self.num_lanes)


__all__ = ["TorchLanes", "TorchVectorRTLFunctions", "UNARY_OPS", "f32_to_bf16_bits", "bf16_bits_to_f32"]
