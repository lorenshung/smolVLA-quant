"""Raw-word helpers. Tensors keep their logical torch dtype (bfloat16, float32, uint8, int32, int64, bool) as an
exact carrier; arithmetic is done explicitly on words or in IEEE f32, never by torch's bfloat16 kernels."""
from __future__ import annotations

import numpy as np
import torch

DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "f32": torch.float32, "float32": torch.float32,
          "u8": torch.uint8, "uint8": torch.uint8, "i32": torch.int32, "int32": torch.int32,
          "i64": torch.int64, "int64": torch.int64, "bool": torch.bool}
LOGICAL = {torch.bfloat16: "bf16", torch.float32: "f32", torch.uint8: "u8", torch.int32: "i32",
           torch.int64: "i64", torch.bool: "bool"}


class DomainError(ValueError):
    """An input outside the domain atlascc admits for the selected route: the chip program would refuse
    (sticky status, no published output), as reference_eval does. Never computed through."""


def tdtype(name: str) -> torch.dtype:
    return DTYPES[str(name).removeprefix("torch.")]


def logical(t: torch.Tensor) -> str:
    return LOGICAL[t.dtype]


def bits16(t: torch.Tensor) -> torch.Tensor:
    """bfloat16 tensor -> int32 words 0..65535."""
    assert t.dtype == torch.bfloat16
    return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def from_bits16(w: torch.Tensor) -> torch.Tensor:
    return w.to(torch.int32).to(torch.int16).view(torch.bfloat16)


def bits32(t: torch.Tensor) -> torch.Tensor:
    """float32 tensor -> int64 words 0..2^32-1."""
    assert t.dtype == torch.float32
    return t.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def widen(w16: torch.Tensor) -> torch.Tensor:
    """BF16 words -> float32 (exact)."""
    return from_bits16(w16).float()


def narrow_rne_words(f: torch.Tensor) -> torch.Tensor:
    """float32 -> BF16 words, (u + 0x7fff + lsb) >> 16 on the f32 word, as reference_eval's casts."""
    u = bits32(f)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).to(torch.int32) & 0xFFFF


def to_numpy_raw(t: torch.Tensor) -> np.ndarray:
    """Tensor -> reference_eval storage (BF16 uint16 words, F32 uint32 words, integers/bool as is)."""
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).cpu().numpy().view(np.uint16)
    if t.dtype == torch.float32:
        return t.view(torch.int32).cpu().numpy().view(np.uint32)
    return t.cpu().numpy()


def from_numpy_raw(raw: np.ndarray, dtype: str, device) -> torch.Tensor:
    raw = np.array(raw, copy=True, order="C")          # keeps 0-d arrays 0-d (ascontiguousarray does not)
    if dtype == "bf16":
        return torch.from_numpy(raw.view(np.int16).copy()).to(device).view(torch.bfloat16)
    if dtype == "f32":
        return torch.from_numpy(raw.view(np.int32).copy()).to(device).view(torch.float32)
    return torch.from_numpy(raw.copy()).to(device)


_CONST: dict = {}


def const(value, dtype: torch.dtype, device) -> torch.Tensor:
    """A cached 0-d device constant (value converted as torch.tensor would). Cached so a CUDA-graph capture never
    issues a host-to-device copy; callers must not write to it."""
    key = (repr(value), dtype, str(device))
    t = _CONST.get(key)
    if t is None:
        t = _CONST[key] = torch.tensor(value, dtype=dtype, device=device)
    return t
