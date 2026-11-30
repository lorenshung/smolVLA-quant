"""CUDA kernels for the vector-engine lane ops: a line-for-line port of vec_triton.py (vec_cuda.cu), compiled at
runtime by NVRTC (nvrtc_kernels). Bit-exact with the Triton kernels, the torch port (vec_torch.py) and the Python lane
boxes; tests: funct_models_vector/torch_port/test_vec_cuda.py.

  ew_kernel          add, sub, mul, pairmax, pairmin, and every unary op through its 65536-entry table
  row32_kernel       rsum / rmax / rmin over 32-lane rows, one warp per row (rsum: the engine's adjacent-pair FP32
                     tree, +inf + -inf = NaN as npu_model, final RNE to BF16)
  fp8_pack_kernel    FP8Pack.pack_two_rows with the engine's E8M0 clamp
  fp8_unpack_kernel  FP8Unpack.unpack_both_rows
  pack_group_kernel  fx_executor.kernels.pack_e4m3 (FP8Pack with one shift per group of elements)

`CudaLanes` mirrors `TritonLanes` (same methods and contracts); `CudaVectorRTLFunctions` mirrors
`TritonVectorRTLFunctions`. Nothing here imports Triton.
"""
from __future__ import annotations

from pathlib import Path

import torch

from nvrtc_kernels import Module

from .luts import UNARY_OPS
from .vec_torch import TorchLanes, TorchVectorRTLFunctions, e8m0_to_shift, f32_to_bf16_bits

MODULE = Module((Path(__file__).with_name("vec_cuda.cu")).read_text(), "vec_cuda", {
    "ew_kernel": "ppppqiiii", "row32_kernel": "ppqiii", "fp8_pack_kernel": "pppqii",
    "fp8_unpack_kernel": "ppqii", "pack_group_kernel": "pppqqi"})

OP_ADD, OP_SUB, OP_MUL, OP_MAX, OP_MIN, OP_LUT = 0, 1, 2, 3, 4, 5
_BINARY_CODES = {"add": OP_ADD, "sub": OP_SUB, "mul": OP_MUL, "pairmax": OP_MAX, "pairmin": OP_MIN}
_ROW_CODES = {"rsum": 0, "rmax": 1, "rmin": 2}
_IN_KIND = {torch.int16: 0, torch.int32: 1, torch.int64: 2, torch.bfloat16: 3, torch.float32: 4}
_OUT_KIND = {torch.int16: 0, torch.int32: 1, torch.uint8: 2}
_THREADS = 256
_MAX_BLOCKS = 65536


def _kind(t):
    k = _IN_KIND.get(t.dtype)
    if k is None:
        raise TypeError(f"unsupported dtype {t.dtype}")
    return k


def _out_kind(dtype):
    k = _OUT_KIND.get(dtype)
    if k is None:
        raise TypeError(f"unsupported output dtype {dtype}")
    return k


def _blocks(n, per_block=_THREADS):
    return min(max(-(-n // per_block), 1), _MAX_BLOCKS)


def _int_bits(t):
    """The Triton kernels read slot/word tensors with .to(int32): a floating tensor is value-converted first."""
    return t if t.dtype in (torch.int16, torch.int32, torch.int64) else t.to(torch.int32)


class CudaLanes(TorchLanes):
    """VectorEngineModel.execute on bit tensors (int32 in, int32 out), CUDA kernels on CUDA tensors."""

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
            MODULE("ew_kernel", a.device.index)((_blocks(n),), (_THREADS,),
                                                [a, b, lut, out, n, code, _kind(a), _kind(b), _out_kind(out_dtype)])
        return out

    def row(self, op, a, out_dtype=torch.int32):
        a = a.contiguous()
        if a.shape[-1] % 32:
            raise ValueError(f"{op}: last dim {a.shape[-1]} must be a multiple of 32")
        rows = a.numel() // 32
        out = torch.empty(a.shape[:-1] + (a.shape[-1] // 32,), dtype=out_dtype, device=a.device)
        if rows:
            MODULE("row32_kernel", a.device.index)((_blocks(rows, _THREADS // 32),), (_THREADS,),
                                                   [a, out, rows, _ROW_CODES[op], _kind(a), _out_kind(out_dtype)])
        return out

    def fp8_pack(self, low, high, scale_e8m0):
        low, high = low.contiguous(), high.contiguous().to(low.device)
        if low.shape != high.shape or low.shape[-1] != 16:
            raise ValueError("fp8pack: low and high rows must share a (..., 16) shape")
        if low.dtype != high.dtype:
            raise TypeError("fp8pack: low and high rows must share a dtype")
        out = torch.empty(low.shape, dtype=torch.int32, device=low.device)
        n = out.numel()
        if n:
            MODULE("fp8_pack_kernel", low.device.index)((_blocks(n),), (_THREADS,),
                                                        [low, high, out, n, e8m0_to_shift(scale_e8m0), _kind(low)])
        return out

    def fp8_unpack(self, slots, scale_e8m0):
        slots = _int_bits(slots.contiguous())
        if slots.shape[-1] != 16:
            raise ValueError("fp8unpack: slots must be (..., 16)")
        out = torch.empty(slots.shape[:-1] + (32,), dtype=torch.int32, device=slots.device)
        n = out.numel()
        if n:
            MODULE("fp8_unpack_kernel", slots.device.index)((_blocks(n),), (_THREADS,),
                                                            [slots, out, n, e8m0_to_shift(scale_e8m0), _kind(slots)])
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


def pack_e4m3(words: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """fx_executor.kernels.pack_e4m3 on CUDA. words: int32 BF16 words [..., *]; shift: int32 broadcastable over
    leading dims, constant over each trailing group (scalar, or [..., 1, 1] per head / [..., 1] per row). Returns
    uint8 codes of words' shape."""
    words = _int_bits(words.contiguous())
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
        MODULE("pack_group_kernel", words.device.index)((_blocks(n),), (_THREADS,),
                                                        [words, s, out, n, group, _kind(words)])
    return out


class CudaVectorRTLFunctions(TorchVectorRTLFunctions):
    """VectorRTLFunctions API on the CUDA kernels; CPU tensors use the torch port (as TritonVectorRTLFunctions)."""

    def __init__(self, num_lanes: int = 16):
        super().__init__(num_lanes)
        self.lanes = CudaLanes()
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
