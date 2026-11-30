"""Bit-exactness tests of the GPU vector ports against the Python lane boxes (fast subset).

    PYTHONPATH=. python -m pytest -q funct_models_vector/torch_port/test_vec_port.py

The full sweep (about 203M cases) is experiments/gpu_port/vector/vector_bitexact.py.
The Triton and CUDA-kernel ("cudak") cases run only when CUDA is available.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from funct_models_vector.lane_boxes.add_sub_sum_vec import AddSubSumReq
from funct_models_vector.vector_engine_model import VectorEngineModel
from funct_models_vector.vector_params import VectorParams
from funct_models_vector.vector_rtl_forward import VectorRTLFunctions
from funct_models_vector.torch_port import vec_torch as vt
from funct_models_vector.torch_port.luts import UNARY_OPS, build_tables

EDGES = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80,
         0x7FC0, 0xFFC0, 0x7F81, 0x5F80, 0x1F80, 0xC2C8, 0xC400, 0x42B2]

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _impls():
    out = [("torch", d) for d in DEVICES]
    if torch.cuda.is_available():
        out.append(("triton", "cuda"))
        out.append(("cudak", "cuda"))      # the CUDA C++ kernels (vec_cuda)
    return out


IMPLS = _impls()


@pytest.fixture(scope="module")
def model():
    return VectorEngineModel(dataclasses.replace(VectorParams(), num_lanes=16))


@pytest.fixture(scope="module")
def ref_tables():
    return build_tables(perm_seed=7)


def lanes(kind):
    if kind == "triton":
        from funct_models_vector.torch_port.vec_triton import TritonLanes
        return TritonLanes()
    if kind == "cudak":
        from funct_models_vector.torch_port.vec_cuda import CudaLanes
        return CudaLanes()
    return vt.TorchLanes()


def T(x, dev):
    return torch.from_numpy(np.asarray(x, dtype=np.int32)).to(dev)


def N(t):
    return t.cpu().numpy().astype(np.int64) & 0xFFFF


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", UNARY_OPS)
def test_unary_exhaustive(model, ref_tables, kind, dev, op):
    got = N(lanes(kind).execute(op, T(np.arange(65536), dev)))
    assert (got != ref_tables[op]).sum() == 0


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", ["add", "sub", "mul", "pairmax", "pairmin"])
def test_binary(model, kind, dev, op):
    rng = np.random.default_rng(1)
    a = np.concatenate([rng.integers(0, 65536, 40000), np.repeat(EDGES, len(EDGES))])
    b = np.concatenate([rng.integers(0, 65536, 40000), np.tile(EDGES, len(EDGES))])
    ref = np.concatenate([model.execute(op, a_vec=[int(v) for v in a[i:i + 16]], b_vec=[int(v) for v in b[i:i + 16]])
                          for i in range(0, len(a), 16)])[: len(a)]
    got = N(lanes(kind).execute(op, T(a, dev), T(b, dev)))
    assert ((ref & 0xFFFF) != got).sum() == 0


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", ["rsum", "rmax", "rmin"])
def test_row_reduce(model, kind, dev, op):
    rng = np.random.default_rng(2)
    rows = rng.integers(0, 65536, (3000, 32))
    rows[::7, 3] = 0x7F80
    rows[::11, 9] = 0xFF80
    ref = np.array([model.execute(op, a_vec=[int(v) for v in r])[0] for r in rows])
    got = N(lanes(kind).execute(op, T(rows, dev)))
    assert ((ref & 0xFFFF) != got).sum() == 0


def test_lanebox_rsum16(model):
    rng = np.random.default_rng(3)
    rows = rng.integers(0, 65536, (3000, 16))
    ref = np.array([model.add_sub_sum.compute_now(AddSubSumReq(aVec=[int(v) for v in r], isSum=True)).result[0]
                    for r in rows])
    assert ((ref & 0xFFFF) != N(vt.rsum16_lanebox_bits(T(rows, "cpu")))).sum() == 0


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", ["csum", "cmax", "cmin"])
def test_col_reduce(model, kind, dev, op):
    rng = np.random.default_rng(4)
    for n in (1, 2, 17, 150):
        rows = rng.integers(0, 65536, (n, 16))
        ref = np.array(model.stream_col_reduce(op, [[int(v) for v in r] for r in rows]))
        assert ((ref & 0xFFFF) != N(lanes(kind).execute(op, T(rows, dev)))).sum() == 0


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("scale", [0, 120, 127, 133, 254, 255])
def test_fp8_pack_unpack(model, kind, dev, scale):
    lo = np.arange(65536).reshape(-1, 16)
    hi = np.roll(np.arange(65536), 777).reshape(-1, 16)
    L = lanes(kind)
    ref = np.array([model.execute("fp8pack", a_vec=[int(v) for v in l], b_vec=[int(v) for v in h], scale_e8m0=scale)
                    for l, h in zip(lo, hi)])
    assert ((ref & 0xFFFF) != N(L.execute("fp8pack", T(lo, dev), T(hi, dev), scale_e8m0=scale))).sum() == 0
    ref = np.array([model.execute("fp8unpack", a_vec=[int(v) for v in r], scale_e8m0=scale) for r in lo])
    assert ((ref & 0xFFFF) != N(L.execute("fp8unpack", T(lo, dev), scale_e8m0=scale))).sum() == 0


@pytest.mark.parametrize("op", ["vliAll", "vliRow", "vliCol", "vliOne"])
def test_vli(model, op):
    for imm in (0, 0x3F80, 0xFFFF, -1, 70000):
        for row_idx in (0, 1, 31):
            ref = np.array(model.execute(op, imm=imm, row_idx=row_idx))
            got = N(vt.TorchLanes().execute(op, imm=imm, row_idx=row_idx))
            assert ((ref & 0xFFFF) != got).sum() == 0


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adapter_matches_vector_rtl_functions(kind, dev, dtype):
    if kind == "triton":
        from funct_models_vector.torch_port.vec_triton import TritonVectorRTLFunctions as A
    elif kind == "cudak":
        from funct_models_vector.torch_port.vec_cuda import CudaVectorRTLFunctions as A
    else:
        A = vt.TorchVectorRTLFunctions
    ref, port = VectorRTLFunctions(16), A(16)
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(2016, generator=g) * 3,
                   vt.bf16_bits_to_f32(torch.tensor(EDGES, dtype=torch.int32)),
                   torch.tensor([1e-40, -3.4e38, 3.4e38, float("nan")] + [0.0] * 8)]).to(dtype)
    y = x.flip(0) * 0.5
    for meth, n in [("add", 2), ("sub", 2), ("mul", 2), ("exp", 1), ("rcp", 1), ("sqrt", 1), ("sin", 1),
                    ("tanh", 1), ("rsum", 1), ("rmax", 1)]:
        r = getattr(ref, meth)(*(x, y)[:n])
        p = getattr(port, meth)(*(t.to(dev) for t in (x, y)[:n]))
        assert torch.equal(vt.f32_to_bf16_bits(r), vt.f32_to_bf16_bits(p.cpu())), meth


@pytest.mark.parametrize("kind,dev", IMPLS)
def test_mul_by_powers_of_two(model, kind, dev):
    """The compiler restores exponents after matmuls with VPU mul by exact powers of two."""
    rng = np.random.default_rng(5)
    pw = np.array([(s << 15) | (e << 7) for s in (0, 1) for e in range(1, 255)])
    base = np.concatenate([rng.integers(0, 65536, 120), EDGES])
    a, b = np.repeat(base, len(pw)), np.tile(pw, len(base))
    ref = np.concatenate([model.execute("mul", a_vec=[int(v) for v in a[i:i + 16]], b_vec=[int(v) for v in b[i:i + 16]])
                          for i in range(0, len(a), 16)])[: len(a)]
    assert ((ref & 0xFFFF) != N(lanes(kind).execute("mul", T(a, dev), T(b, dev)))).sum() == 0


@pytest.mark.parametrize("kind,dev", IMPLS)
def test_atlascc_sequences(kind, dev):
    """The compiler's instruction sequences give the same bits on the port as on the lane boxes."""
    from funct_models_vector.torch_port import sequences as S
    from funct_models_vector.torch_port.reference import ReferenceLanes
    ref, L = ReferenceLanes(), lanes(kind)
    g = torch.Generator().manual_seed(3)
    b16 = vt.f32_to_bf16_bits
    sc = torch.rand(4, 70, generator=g) * 60 - 20
    keep = torch.ones(4, 70)
    keep[:, 50:] = 0
    keep[1] = 0
    scb = torch.where(keep > 0, b16(sc), torch.full_like(b16(sc), S.SOFTMAX_PAD))
    keepb = torch.where(keep > 0, S.BF16_ONE, S.BF16_ZERO).to(torch.int32)
    x = b16(torch.randn(4, 100, generator=g) * 4)
    cases = [
        (S.silu, (x,)),
        (S.rsqrt, (b16(torch.rand(256, generator=g) * 50 + 1e-3),)),
        (S.tiled_row_sum, (b16(torch.randn(4, 100, generator=g) ** 2),)),
        (S.masked_softmax, (scb, keepb)),
        (lambda Ls, t: S.restore_exponent(Ls, t, -13), (x,)),
    ]
    for fn, args in cases:
        r = fn(ref, *args)
        p = fn(L, *(t.to(dev) for t in args)).cpu()
        assert torch.equal(r & 0xFFFF, p & 0xFFFF), fn
