"""65536-entry tables for the unary lane boxes, generated from the Python lane-box models.

Every unary op of the vector engine (rcp, sqrt, sin, cos, log, tanh, exp, exp2, square,
cube, relu, mov) is a pure per-lane function of one 16-bit BF16 pattern, so the whole
function is a table indexed by the input bits. The tables are built by running
`VectorEngineModel.execute` on all 65536 patterns, so they are the reference model by
construction; `check_lane_independence` confirms no lane depends on another lane.

Tables are cached on disk, keyed by a hash of the lane-box sources, so a change to the
Python models regenerates them.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

UNARY_OPS = ("rcp", "sqrt", "sin", "cos", "log", "tanh", "exp", "exp2", "square", "cube", "relu", "mov")

_PKG = Path(__file__).resolve().parents[1]          # funct_models_vector/
_REPO = _PKG.parent


def _source_hash() -> str:
    h = hashlib.sha256()
    files = sorted(_PKG.glob("lane_boxes/*.py")) + sorted(_PKG.glob("lut_sources/*.py")) + [
        _PKG / "bf16_utils.py", _PKG / "vector_engine_model.py", _PKG / "vector_params.py",
        _REPO / "dependencies" / "fpex" / "model" / "bf16_exp_model.py",
        _REPO / "funct_models_ipt" / "python_ipt_base" / "fp_formats.py",
    ]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes() if f.exists() else b"<missing>")
    return h.hexdigest()[:16]


def _cache_path() -> Path:
    root = Path(os.environ.get("VPU_LUT_CACHE", Path.home() / ".cache" / "smolvla_quant"))
    return root / f"vpu_unary_luts_{_source_hash()}.npz"


def build_tables(ops=UNARY_OPS, num_lanes: int = 16, perm_seed: int | None = None) -> dict[str, np.ndarray]:
    """Run the reference model over all 65536 inputs. With `perm_seed`, inputs are
    placed in lanes in a shuffled order (used to check lane independence)."""
    import dataclasses
    from funct_models_vector.vector_engine_model import VectorEngineModel
    from funct_models_vector.vector_params import VectorParams

    model = VectorEngineModel(dataclasses.replace(VectorParams(), num_lanes=num_lanes))
    inputs = np.arange(65536, dtype=np.int64)
    if perm_seed is not None:
        inputs = np.random.default_rng(perm_seed).permutation(inputs)
    out = {}
    for op in ops:
        table = np.zeros(65536, dtype=np.int32)
        for i in range(0, 65536, num_lanes):
            chunk = [int(v) for v in inputs[i:i + num_lanes]]
            res = model.execute(op, a_vec=chunk)
            table[inputs[i:i + num_lanes]] = np.asarray(res[:num_lanes], dtype=np.int64) & 0xFFFF
        out[op] = table
    return out


def load_tables(device="cpu") -> dict[str, torch.Tensor]:
    path = _cache_path()
    if path.exists():
        z = np.load(path)
        tables = {k: z[k] for k in z.files}
        missing = [op for op in UNARY_OPS if op not in tables]
        if missing:
            tables.update(build_tables(missing))
    else:
        tables = build_tables()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
        np.savez(tmp, **tables)
        os.replace(tmp, path)
    return {k: torch.from_numpy(v.astype(np.int32)).to(device) for k, v in tables.items()}
