"""Triton kernels for the vector-engine lane ops (CUDA).

Each kernel implements single lane instructions on BF16 bit patterns (uint16 values in
int32 registers), bit-exact with the torch port (vec_torch.py) and with the Python lane
boxes (VectorEngineModel.execute):

  _ew_kernel        add, sub, mul, pairmax, pairmin, and every unary op through its
                    65536-entry table (rcp, sqrt, exp, exp2, log, sin, cos, tanh, square,
                    cube, relu, mov)
  _row32_kernel     rsum / rmax / rmin over 32-lane rows (rsum: the engine's adjacent-pair
                    FP32 tree, +inf + -inf = NaN as npu_model, final RNE to BF16)
  _fp8_pack_kernel  FP8Pack.pack_two_rows with the engine's E8M0 clamp
  _fp8_unpack_kernel FP8Unpack.unpack_both_rows

There are no fused decomposition kernels: the compiler's instruction sequences for
softmax / norms differ from vpu_decomp, so sequences are built from these instructions.

`TritonLanes.execute` mirrors `VectorEngineModel.execute` on bit tensors; the col reduces
and vli use the torch port. `TritonVectorRTLFunctions` is the float-tensor adapter with the
`VectorRTLFunctions` API (CPU tensors fall back to the torch port).

Kernels are compiled with FP fusion off, so an add next to a mul is never contracted into
an FMA. FP32 subnormals are kept (no flush-to-zero), as checked by the tests.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .luts import UNARY_OPS
from .vec_torch import TorchLanes, TorchVectorRTLFunctions, e8m0_to_shift, f32_to_bf16_bits

OP_ADD, OP_SUB, OP_MUL, OP_MAX, OP_MIN, OP_LUT = 0, 1, 2, 3, 4, 5
_BINARY_CODES = {"add": OP_ADD, "sub": OP_SUB, "mul": OP_MUL, "pairmax": OP_MAX, "pairmin": OP_MIN}
_ROW_CODES = {"rsum": 0, "rmax": 1, "rmin": 2}
_NAN = tl.constexpr(0x7FC0)
_BLOCK = 2048
_OPTS = {"enable_fp_fusion": False}


# ---------------------------------------------------------------- device helpers

@triton.jit
def _load_bits(ptr, offs, mask, KIND: tl.constexpr):
    """Load BF16 bit patterns. KIND 0: int32/int16 bit tensor, used as is; 1: bfloat16 and
    2: float32, converted as vector_rtl_forward.torch_float_to_bf16_bits (RNE, canonical NaN)."""
    if KIND == 0:
        bits = tl.load(ptr + offs, mask=mask, other=0).to(tl.int32) & 0xFFFF
    elif KIND == 1:
        # bfloat16 values: NaN canonicalizes as in torch_float_to_bf16_bits(x.float())
        bits = tl.load(ptr + offs, mask=mask, other=0).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        bits = tl.where(((bits & 0x7F80) == 0x7F80) & ((bits & 0x7F) != 0), _NAN, bits)
    else:
        x = tl.load(ptr + offs, mask=mask, other=0.0)
        u = x.to(tl.uint32, bitcast=True)
        r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
        bits = tl.where(x != x, _NAN, r.to(tl.int32))
    return bits


@triton.jit
def _f32(bits):
    return ((bits & 0xFFFF).to(tl.uint32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _upper(s):
    """FP32 -> BF16 bits by raw upper-16 slice, canonical NaN (AddSubSumVec)."""
    u = s.to(tl.uint32, bitcast=True)
    return tl.where(s != s, _NAN, ((u >> 16) & 0xFFFF).to(tl.int32))


@triton.jit
def _rne(p):
    """FP32 -> BF16 bits, RNE, canonical NaN (fp_formats.f32_to_bf16_bits_rne)."""
    u = p.to(tl.uint32, bitcast=True)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    return tl.where(p != p, _NAN, r.to(tl.int32))


@triton.jit
def _key(b):
    return tl.where((b & 0x8000) != 0, (~b) & 0xFFFF, b ^ 0x8000)


@triton.jit
def _unkey(k):
    return tl.where((k & 0x8000) != 0, k ^ 0x8000, (~k) & 0xFFFF)


@triton.jit
def _node(x, y):
    """rsum tree node: FP32 add (+inf + -inf = NaN), as npu_model's RtlNumerics.row_sum and
    VectorEngineModel._rsum_node_add. The RTL's tree node (AddRawFN1 in SumRedu.scala, invalidExc tied low at :123/:153; sign = OR) gives -inf for
    +inf + -inf; npu_model's RtlNumerics.row_sum (the oracle) gives NaN, so this follows npu_model."""
    return x + y


@triton.jit
def _tree32(v, R: tl.constexpr):
    """[R, 32] FP32 -> [R], pairs (0,1),(2,3),... for five levels."""
    a, b = tl.split(tl.reshape(v, [R, 16, 2]))
    v = _node(a, b)
    a, b = tl.split(tl.reshape(v, [R, 8, 2]))
    v = _node(a, b)
    a, b = tl.split(tl.reshape(v, [R, 4, 2]))
    v = _node(a, b)
    a, b = tl.split(tl.reshape(v, [R, 2, 2]))
    v = _node(a, b)
    a, b = tl.split(tl.reshape(v, [R, 1, 2]))
    v = _node(a, b)
    return tl.reshape(v, [R])


@triton.jit
def _e4m3(b, shift):
    """fp8_e4m3.bf16_to_e4m3_byte on bit patterns. The shift is clamped to [-128, 127] as the engine's
    e8m0ToScaleExpClamped (VectorEngine.scala:53-60) and npu_model's pack_row do: E8M0 byte 255 acts as +127."""
    shift = tl.minimum(tl.maximum(shift, -128), 127)
    sign = (b >> 15) & 1
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    mant8 = 0x80 | m
    trunc = (mant8 >> 4) & 0xF
    inc = (((mant8 >> 3) & 1) == 1) & (((mant8 & 0x7) != 0) | ((trunc & 1) == 1))
    rs = trunc + inc.to(tl.int32)
    carry = rs == 16
    fexp = (e - 127 - shift) + carry.to(tl.int32)
    mf = tl.where(carry, 0, (rs - 8) & 0x7)
    maxv = tl.where(sign == 1, 0xFE, 0x7E)
    packed = (sign << 7) | (((fexp + 7) & 0xF) << 3) | mf
    out = tl.where((packed & 0x7F) == 0x7F, maxv, packed)
    out = tl.where(fexp < -6, 0, out)
    out = tl.where(fexp > 8, maxv, out)
    out = tl.where((e == 0xFF) & (m == 0), maxv, out)
    out = tl.where((e == 0) | ((e == 0xFF) & (m != 0)), 0, out)
    return out


@triton.jit
def _bf16_from_e4m3(f, shift):
    """fp8_e4m3.e4m3_byte_to_bf16 on bytes."""
    sign = (f >> 7) & 1
    e = (f >> 3) & 0xF
    m = f & 0x7
    wide = (e - 7) + shift + 127
    out = (sign << 15) | ((wide & 0xFF) << 7) | (m << 4)
    out = tl.where(wide >= 255, tl.where(sign == 1, 0xFF7F, 0x7F7F), out)
    zero = (e == 0) | ((e == 0xF) & (m == 0x7)) | (wide <= 0)
    return tl.where(zero, sign << 15, out)


# ---------------------------------------------------------------- kernels

@triton.jit
def _ew_kernel(a_ptr, b_ptr, lut_ptr, o_ptr, n, OP: tl.constexpr, A_KIND: tl.constexpr, B_KIND: tl.constexpr,
               BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = _load_bits(a_ptr, offs, m, A_KIND)
    if OP == 5:
        r = tl.load(lut_ptr + a, mask=m, other=0)
    else:
        b = _load_bits(b_ptr, offs, m, B_KIND)
        if OP == 0:
            r = _upper(_f32(a) + _f32(b))
        elif OP == 1:
            r = _upper(_f32(a) - _f32(b))
        elif OP == 2:
            r = _rne(_f32(a) * _f32(b))
        elif OP == 3:
            r = tl.where(_key(a) > _key(b), a, b)
        else:
            r = tl.where(_key(a) < _key(b), a, b)
    tl.store(o_ptr + offs, r.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _row32_kernel(x_ptr, o_ptr, rows, RED: tl.constexpr, KIND: tl.constexpr, R: tl.constexpr):
    ri = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    offs = ri[:, None] * 32 + tl.arange(0, 32)[None, :]
    m = (ri < rows)[:, None]
    bits = _load_bits(x_ptr, offs, m, KIND)
    if RED == 0:
        out = _rne(_tree32(_f32(bits), R))
    elif RED == 1:
        out = _unkey(tl.max(_key(bits), axis=1))
    else:
        out = _unkey(tl.min(_key(bits), axis=1))
    tl.store(o_ptr + ri, out.to(o_ptr.dtype.element_ty), mask=ri < rows)


@triton.jit
def _fp8_pack_kernel(lo_ptr, hi_ptr, o_ptr, n_slots, shift, KIND: tl.constexpr, BLOCK: tl.constexpr):
    """Output slot s (row = s // 16, j = s % 16): bytes (2j'+1, 2j') of the low row for j < 8,
    of the high row for j >= 8, with j' = j % 8."""
    s = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = s < n_slots
    row = s // 16
    j = s % 16
    src = row * 16 + 2 * (j % 8)
    use_hi = j >= 8
    b0 = tl.where(use_hi, _load_bits(hi_ptr, src, m, KIND), _load_bits(lo_ptr, src, m, KIND))
    b1 = tl.where(use_hi, _load_bits(hi_ptr, src + 1, m, KIND), _load_bits(lo_ptr, src + 1, m, KIND))
    out = (_e4m3(b1, shift) << 8) | _e4m3(b0, shift)
    tl.store(o_ptr + s, out.to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _fp8_unpack_kernel(x_ptr, o_ptr, n_out, shift, BLOCK: tl.constexpr):
    """Output element k of row r (k in 0..31): half = k // 16, i = k % 16;
    byte i of slots [8 * half, 8 * half + 8): slot 8*half + i//2, byte (i % 2)."""
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = k < n_out
    row = k // 32
    kk = k % 32
    i = kk % 16
    slot = tl.load(x_ptr + row * 16 + (kk // 16) * 8 + i // 2, mask=m, other=0).to(tl.int32) & 0xFFFF
    byte = (slot >> (8 * (i % 2)).to(tl.int32)) & 0xFF
    tl.store(o_ptr + k, _bf16_from_e4m3(byte, shift).to(o_ptr.dtype.element_ty), mask=m)


# ---------------------------------------------------------------- host side

def _kind(t):
    if t.dtype == torch.bfloat16:
        return 1
    if t.dtype == torch.float32:
        return 2
    if t.dtype in (torch.int32, torch.int16, torch.int64):
        return 0
    raise TypeError(f"unsupported dtype {t.dtype}")


class TritonLanes(TorchLanes):
    """VectorEngineModel.execute on bit tensors (int32 in, int32 out), Triton on CUDA."""

    def ew(self, op, a, b=None, out_dtype=torch.int32):
        a = a.contiguous()
        n = a.numel()
        if op in UNARY_OPS:
            code, b, lut = OP_LUT, a, self.table(op, a.device)
        else:
            code, lut = _BINARY_CODES[op], a
            b = b.contiguous().to(a.device)
            if b.shape != a.shape:
                raise ValueError(f"{op}: shape mismatch a={tuple(a.shape)} b={tuple(b.shape)}")
        out = torch.empty(a.shape, dtype=out_dtype, device=a.device)
        if n:
            _ew_kernel[(triton.cdiv(n, _BLOCK),)](a, b, lut, out, n, OP=code, A_KIND=_kind(a), B_KIND=_kind(b),
                                                  BLOCK=_BLOCK, **_OPTS)
        return out

    def row(self, op, a, out_dtype=torch.int32):
        a = a.contiguous()
        if a.shape[-1] % 32:
            raise ValueError(f"{op}: last dim {a.shape[-1]} must be a multiple of 32")
        rows = a.numel() // 32
        out = torch.empty(a.shape[:-1] + (a.shape[-1] // 32,), dtype=out_dtype, device=a.device)
        R = 64
        if rows:
            _row32_kernel[(triton.cdiv(rows, R),)](a, out, rows, RED=_ROW_CODES[op], KIND=_kind(a), R=R, **_OPTS)
        return out

    def fp8_pack(self, low, high, scale_e8m0):
        low, high = low.contiguous(), high.contiguous().to(low.device)
        if low.shape != high.shape or low.shape[-1] != 16:
            raise ValueError("fp8pack: low and high rows must share a (..., 16) shape")
        out = torch.empty(low.shape, dtype=torch.int32, device=low.device)
        n = out.numel()
        if n:
            _fp8_pack_kernel[(triton.cdiv(n, _BLOCK),)](low, high, out, n, e8m0_to_shift(scale_e8m0),
                                                        KIND=_kind(low), BLOCK=_BLOCK, **_OPTS)
        return out

    def fp8_unpack(self, slots, scale_e8m0):
        slots = slots.contiguous()
        if slots.shape[-1] != 16:
            raise ValueError("fp8unpack: slots must be (..., 16)")
        out = torch.empty(slots.shape[:-1] + (32,), dtype=torch.int32, device=slots.device)
        n = out.numel()
        if n:
            _fp8_unpack_kernel[(triton.cdiv(n, _BLOCK),)](slots, out, n, e8m0_to_shift(scale_e8m0),
                                                          BLOCK=_BLOCK, **_OPTS)
        return out

    def execute(self, op, a=None, b=None, imm=0, scale_e8m0=0, row_idx=0):
        on_cuda = a is not None and a.device.type == "cuda"
        if on_cuda and (op in UNARY_OPS or op in _BINARY_CODES):
            return self.ew(op, a, b)
        if on_cuda and op in _ROW_CODES:
            if a.shape[-1] != 32:
                raise ValueError(f"{op}: lane-level rows are (..., 32), got {tuple(a.shape)}")
            return self.row(op, a).squeeze(-1)
        if on_cuda and op == "fp8pack":
            return self.fp8_pack(a, b, scale_e8m0)
        if on_cuda and op == "fp8unpack":
            return self.fp8_unpack(a, scale_e8m0)
        return super().execute(op, a, b, imm=imm, scale_e8m0=scale_e8m0, row_idx=row_idx)


class TritonVectorRTLFunctions(TorchVectorRTLFunctions):
    """VectorRTLFunctions API on the Triton kernels; CPU tensors use the torch port."""

    def __init__(self, num_lanes: int = 16):
        super().__init__(num_lanes)
        self.lanes = TritonLanes()
        self.lanes._tables_cpu = self._tables_cpu

    @staticmethod
    def _out(bits16, a):
        y = bits16.view(torch.bfloat16)
        return y if a.dtype == torch.bfloat16 else y.float().to(a.dtype)

    def _binary(self, fn, op, a, b):
        if a.device.type != "cuda":
            return super()._binary(TorchLanes.BINARY[op], op, a, b)
        if a.shape != b.shape:
            raise ValueError(f"{op}: shape mismatch a={tuple(a.shape)} b={tuple(b.shape)}")
        return self._out(self.lanes.ew(op, a, b, out_dtype=torch.int16), a)

    def add(self, a, b):
        return self._binary(None, "add", a, b)

    def sub(self, a, b):
        return self._binary(None, "sub", a, b)

    def mul(self, a, b):
        return self._binary(None, "mul", a, b)

    def pairwise_max(self, a, b):
        return self._binary(None, "pairmax", a, b)

    def pairwise_min(self, a, b):
        return self._binary(None, "pairmin", a, b)

    def _unary(self, op, a):
        if a.device.type != "cuda":
            return super()._unary(op, a)
        return self._out(self.lanes.ew(op, a, out_dtype=torch.int16), a)

    def _row(self, fn, op, a):
        if a.device.type != "cuda":
            return super()._row(TorchLanes.ROW[op], op, a)
        return self._out(self.lanes.row(op, a, out_dtype=torch.int16), a)

    def rsum(self, a):
        return self._row(None, "rsum", a)

    def rmax(self, a):
        return self._row(None, "rmax", a)

    def rmin(self, a):
        return self._row(None, "rmin", a)

    def fp8_pack(self, a, scale_e8m0):
        if a.device.type != "cuda":
            return super().fp8_pack(a, scale_e8m0)
        if a.shape != (2, self.num_lanes):
            raise ValueError(f"fp8_pack expects shape (2, {self.num_lanes}), got {tuple(a.shape)}")
        bits = f32_to_bf16_bits(a)
        return self.lanes.fp8_pack(bits[0], bits[1], scale_e8m0)
