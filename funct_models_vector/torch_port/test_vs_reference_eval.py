"""sequences.py against atlascc's own reference evaluator (reference_eval.placed_device), bit for bit.

    PYTHONPATH=. python -m pytest -q funct_models_vector/torch_port/test_vs_reference_eval.py

reference_eval runs npu_model's RtlNumerics at the revision atlascc pins (b97b2f5) through the
same routes the SmolVLA plan selects (atlascc_reference.py). Skipped when atlascc or that
npu_model checkout is not available (ATLASCC_ROOT, ATLAS_NPU_MODEL_ROOT).

Words reference_eval refuses (outside the route's admitted domain; atlascc refuses them at run
time too) are not compared; every test asserts that some words were compared.
With VECSEQ_REAL_INPUTS=<captured .safetensors> it also runs the captured SmolVLA activations
of fixture case 0. The full sweep is experiments/gpu_port/vector/vs_reference_eval.py.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from funct_models_vector.torch_port import atlascc_reference as A
from funct_models_vector.torch_port import sequences as S
from funct_models_vector.torch_port.vec_torch import TorchLanes

try:
    REF = A.AtlasccReference()
except A.Unavailable as exc:  # pragma: no cover - depends on the machine
    pytest.skip(f"atlascc reference_eval unavailable: {exc}", allow_module_level=True)

IMPLS = [("torch", "cpu")] + ([("torch", "cuda"), ("triton", "cuda")] if torch.cuda.is_available() else [])
_LANES = {}
_REF_CACHE = {}


def lanes(kind):
    if kind not in _LANES:
        if kind == "triton":
            from funct_models_vector.torch_port.vec_triton import TritonLanes
            _LANES[kind] = TritonLanes()
        else:
            _LANES[kind] = TorchLanes()
    return _LANES[kind]


def f32_raw(x):
    return np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32)


def check(kind, dev, op, key, raw, *, unbounded=False, **kw):
    """Compare one op on one input set; returns words compared. Asserts no mismatch."""
    row_op = A.OPS[op][2]
    raw2d = raw.reshape(-1, raw.shape[-1]) if row_op else raw.reshape(-1, 1)
    ck = (op, key, unbounded)
    if ck not in _REF_CACHE:
        ctx = REF.unbounded() if unbounded else _null()
        with ctx:
            _REF_CACHE[ck] = A.reference_outputs(REF, op, raw2d if row_op else raw2d[:, 0],
                                                 unbounded=unbounded, **kw)
    r_out, r_ok, _ = _REF_CACHE[ck]
    seq_kw = {"masked": kw["masked"]} if "masked" in kw else {}
    s_out = A.sequence_outputs(lanes(kind), op, raw2d, dev, **seq_kw)
    words, bad, examples = A.compare_outputs(r_out, r_ok, s_out, op)
    assert words > 0, "no word admitted by reference_eval: the comparison would be vacuous"
    assert bad == 0, f"{bad} mismatches (row, col, reference_eval, sequences): {examples}"
    return words


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


EVERY_CODE = np.arange(65536, dtype=np.uint16)


def _f32_words(n=8192, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.integers(127 - 70, 127 + 70, n).astype(np.uint32)
    w = (rng.integers(0, 2, n).astype(np.uint32) << 31) | (e << 23) | rng.integers(0, 1 << 23, n).astype(np.uint32)
    return np.concatenate([w, (w[: n // 4] & ~np.uint32(0xFFFF)) | np.uint32(0x8000)])   # + exact RNE ties


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", ["rsqrt", "silu"])
def test_pointwise_every_bf16_code(kind, dev, op):
    assert check(kind, dev, op, "every", EVERY_CODE) > 16000


@pytest.mark.parametrize("op", ["rsqrt", "silu"])
def test_domain_edges_admission(op):
    """The pointwise admission prediction agrees with reference_eval at every domain edge."""
    edges = [0x0000, 0x8000, 0x0001, 0x1FFF, 0x2000, 0x4200, 0x4201, 0x5F00, 0x5F01, 0x7F7F, 0x7F80, 0x7FC0]
    codes = np.array(sorted({c | s for c in edges for s in (0, 0x8000)}), np.uint16)
    predicted = A.pointwise_admitted(op, codes)
    for c, p in zip(codes, predicted):
        try:
            getattr(REF, op)(np.array([c], np.uint16))
            admitted = True
        except ValueError:
            admitted = False
        assert admitted == p, hex(int(c))


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", ["rsqrt", "silu"])
def test_pointwise_f32_inputs_narrowing(kind, dev, op):
    check(kind, dev, op, "f32words", _f32_words())


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("op", ["rsqrt", "silu"])
def test_pointwise_every_code_guards_off(kind, dev, op):
    """reference_eval's sequence with its domain guards disabled: NaN, inf, subnormals and the
    vexp wrap region (silu of x >= 336) agree too."""
    assert check(kind, dev, op, "every", EVERY_CODE, unbounded=True) == 65536


def _sum_rows(K, n=24, seed=0):
    rng = np.random.default_rng(seed + K)
    x = (rng.standard_normal((n, K)) * np.exp2(rng.integers(-40, 40, (n, 1)))).astype(np.float32)
    x[1] = np.abs(x[1])
    x[2] = -0.0
    x[3, ::2] = -0.0
    x[4, : K // 2 * 2] = np.repeat(rng.standard_normal(K // 2), 2) * np.tile([1, -1], K // 2)
    x[5] = np.float32(2.0 ** 62)
    return x


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("K", [1, 31, 32, 33, 177, 227, 720, 1000])
def test_row_sum_and_mean(kind, dev, K):
    x = _sum_rows(K)
    bf = (A.narrow(f32_raw(x)).numpy() & 0xFFFF).astype(np.uint16)
    check(kind, dev, "row_sum", f"bf16-{K}", bf)
    check(kind, dev, "row_sum", f"f32-{K}", f32_raw(x))
    check(kind, dev, "mean", f"f32-{K}", f32_raw(x))


def _scores(K, n=32, seed=0, keep_p=0.5, absolute=False):
    rng = np.random.default_rng(seed + 7 * K)
    if absolute:
        s = rng.uniform(-32, 32, (n, K)).astype(np.float32)
    else:
        m = rng.uniform(-32, 48, (n, 1))
        s = (m - rng.uniform(0, 79.5, (n, K))).astype(np.float32)
        s[np.arange(n), rng.integers(0, K, n)] = m[:, 0]
    raw = f32_raw(s).copy()
    keep = rng.random((n, K)) < keep_p
    keep[np.arange(n), np.argmax(s, axis=1)] = True
    keep[0] = True
    keep[1] = False
    keep[1, np.argmax(s[1])] = True                       # one kept key
    raw[~keep] = A.EXCLUSION_F32
    raw[2] = f32_raw(np.full(K, -32.0, np.float32))      # kept scores equal to the pad value
    raw[3] = f32_raw(np.full(K, -0.0, np.float32))
    return raw


@pytest.mark.parametrize("kind,dev", IMPLS)
@pytest.mark.parametrize("K", [1, 17, 32, 33, 177, 227, 1024])
def test_masked_softmax_rowspan80(kind, dev, K):
    """The SmolVLA declaration: masked route, rowspan80 score domain (K = 177 and 227 there)."""
    check(kind, dev, "softmax", f"rowspan80-{K}", _scores(K))


@pytest.mark.parametrize("kind,dev", IMPLS)
def test_softmax_long_rows_and_plain_route(kind, dev):
    check(kind, dev, "softmax", "absolute32-2081", _scores(2081, n=8, absolute=True), domain=A.ABSOLUTE32)
    check(kind, dev, "softmax", "plain-227", _scores(227, keep_p=1.0), masked=False)


def test_all_masked_row_is_refused():
    """atlascc refuses a softmax row with no retained key (reference_eval and
    tiled_softmax.materialize_row_softmax_inputs); the sequence itself would give NaN."""
    raw = np.full((1, 40), A.EXCLUSION_F32, np.uint32)
    with pytest.raises(ValueError, match="retained key"):
        REF.softmax(raw)
    out = A.sequence_outputs(lanes("torch"), "softmax", raw, "cpu")
    assert np.all(out == 0x7FC0)


def test_rsum_mixed_infinities_known_difference():
    """Known, outside every admitted domain: a 32-lane tile holding +inf and -inf. npu_model's
    row_sum gives NaN; the lane box (and the RTL: SumRedu.scala, AddRawFN1) gives -inf."""
    row = np.zeros((1, 32), np.uint16)
    row[0, :2] = [0x7F80, 0xFF80]
    with REF.unbounded():
        assert REF.row_sum(row)[0] == 0x7FC0
    assert A.sequence_outputs(lanes("torch"), "row_sum", row, "cpu")[0, 0] == 0xFF80


def test_reference_eval_placed_mean_is_not_the_plan():
    """reference_eval's placed-device aten.mean.dim is mul(sum, rcp(N)) on the VPU. atlascc's plan
    for SmolVLA's mean is the device sum and an IEEE F32 divide on the host (regions
    source_reduction + source_float_arithmetic f32_div), which row_mean_f32 implements."""
    x = f32_raw(np.random.default_rng(5).random((64, 720), np.float32) * 3)
    planned = REF.mean_as_planned(x)
    placed = REF.mean_placed(x).astype(np.uint32) << 16
    assert np.any(planned != placed)
    seq = A.sequence_outputs(lanes("torch"), "mean", x, "cpu")[:, 0].astype(np.uint32)
    assert np.array_equal(seq, planned)


REAL = os.environ.get("VECSEQ_REAL_INPUTS")


@pytest.mark.skipif(not REAL or not Path(REAL).exists(), reason="VECSEQ_REAL_INPUTS not set")
@pytest.mark.parametrize("kind,dev", [i for i in IMPLS if i[1] == "cuda"] or IMPLS[:1])
def test_real_smolvla_inputs(kind, dev):
    import json
    from safetensors import safe_open
    meta = json.loads(Path(REAL).with_suffix(".json").read_text())
    f = safe_open(REAL, "pt")
    ops = {"aten.softmax.int": ["softmax"], "aten.silu.default": ["silu"], "aten.rsqrt.default": ["rsqrt"],
           "aten.mean.dim": ["row_sum", "mean"]}
    words = 0
    for key in sorted(k for k in f.keys() if k.startswith("case0.")):
        t = f.get_tensor(key)
        raw = t.view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16 else t.numpy().view(np.uint32)
        for op in ops[meta[key.split(".", 1)[1]]["target"]]:
            words += check(kind, dev, op, "real-" + key, raw)
    assert words > 0
