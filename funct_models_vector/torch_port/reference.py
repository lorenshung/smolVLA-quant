"""ReferenceLanes: the Python lane boxes (VectorEngineModel.execute) behind the bit-tensor
`execute` API of TorchLanes, so the same sequence code runs on the reference and the ports.
Slow (Python loop over 16-lane rows); for tests."""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from funct_models_vector.vector_engine_model import VectorEngineModel
from funct_models_vector.vector_params import VectorParams

_POINTWISE = {"add", "sub", "mul", "pairmax", "pairmin", "rcp", "sqrt", "sin", "cos", "tanh", "log", "exp",
              "exp2", "square", "cube", "relu", "mov"}


class ReferenceLanes:
    def __init__(self):
        self.model = VectorEngineModel(dataclasses.replace(VectorParams(), num_lanes=16))

    def execute(self, op, a=None, b=None, imm=0, scale_e8m0=0, row_idx=0):
        m = self.model
        dev = a.device if a is not None else "cpu"
        A = a.cpu().numpy().astype(np.int64) & 0xFFFF if a is not None else None
        B = b.cpu().numpy().astype(np.int64) & 0xFFFF if b is not None else None
        if op in _POINTWISE:
            fa = A.reshape(-1)
            fb = B.reshape(-1) if B is not None else None
            out = np.empty_like(fa)
            for i in range(0, fa.size, 16):
                ca = [int(v) for v in fa[i:i + 16]]
                pad = 16 - len(ca)
                kw = {"a_vec": ca + [0] * pad}
                if fb is not None:
                    kw["b_vec"] = [int(v) for v in fb[i:i + 16]] + [0] * pad
                out[i:i + 16] = np.asarray(m.execute(op, **kw)[:16 - pad])
            res = out.reshape(A.shape)
        elif op in ("rsum", "rmax", "rmin"):
            rows = A.reshape(-1, 32)
            res = np.array([m.execute(op, a_vec=[int(v) for v in r])[0] for r in rows]).reshape(A.shape[:-1])
        elif op in ("csum", "cmax", "cmin"):
            res = np.array(m.stream_col_reduce(op, [[int(v) for v in r] for r in A]))
        elif op == "fp8pack":
            lo, hi = A.reshape(-1, 16), B.reshape(-1, 16)
            res = np.array([m.execute("fp8pack", a_vec=[int(v) for v in l], b_vec=[int(v) for v in h],
                                      scale_e8m0=scale_e8m0) for l, h in zip(lo, hi)]).reshape(A.shape)
        elif op == "fp8unpack":
            rows = A.reshape(-1, 16)
            res = np.array([m.execute("fp8unpack", a_vec=[int(v) for v in r], scale_e8m0=scale_e8m0)
                            for r in rows]).reshape(*A.shape[:-1], 32)
        elif op.startswith("vli"):
            res = np.array(m.execute(op, imm=imm, row_idx=row_idx))
        else:
            raise ValueError(f"unknown op {op!r}")
        return torch.from_numpy(np.asarray(res, dtype=np.int64) & 0xFFFF).to(torch.int32).to(dev)
