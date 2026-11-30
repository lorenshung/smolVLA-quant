"""atlascc's own reference evaluator (reference_eval.placed_device), per op, beside sequences.py.

`AtlasccReference` imports reference_eval from an atlascc checkout and calls its per-op
adapters (`placed_device.call`, `host.call`) with the rules the SmolVLA plan selects. No
arithmetic is reimplemented here: every compared word comes from reference_eval, which runs
npu_model's RtlNumerics at the pinned revision b97b2f5 (it authenticates the checkout and
refuses any other).

reference_eval refuses a whole call when one word leaves the route's admitted domain.
`reference_outputs` therefore isolates refusals:
- row ops (softmax, sums, means): calls are bisected until each refused row is on its own;
- pointwise ops (rsqrt, silu): admission is predicted from placed_device's own domain constants
  (`pointwise_admitted`), the predicted-admitted words go to reference_eval in bulk (a refusal
  there falls back to bisection, so a too-loose prediction only moves words to "refused"), and
  predicted refusals are confirmed one by one: every refused code adjacent to an admitted code,
  plus a random sample. A refused word that reference_eval admits raises.
Refused words are counted apart, with the reason, and never compared.

Environment:
  ATLASCC_ROOT          atlascc checkout, e.g. /path/to/atlascc-3e52f0f (required)
  ATLAS_NPU_MODEL_ROOT  npu_model git checkout at b97b2f5, e.g. the r13b install's src/npu_model
                        (/path/to/atlasc-20261119-r13b/src/npu_model; required)
Used by test_vs_reference_eval.py and experiments/gpu_port/vector/vs_reference_eval.py.
"""
from __future__ import annotations

import contextlib
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import sequences as S
from .vec_torch import bf16_bits_to_f32, f32_to_bf16_bits

NPU_MODEL_REVISION = "b97b2f5"

# Declarations the SmolVLA plan makes (atlascc planner run on the bundle; reference_eval
# placed_device.py _SOFTMAX_POLICIES, ROWSPAN80_DOMAIN, _SENTINEL).
MASKED_SOFTMAX_POLICY = "bf16-tiled-masked-row-softmax-zero-neginf-v1"
PLAIN_SOFTMAX_POLICY = "bf16-tiled-row-softmax-ltr-fp32-rne-chop-rcp-lut-v1"
ROWSPAN80 = "bf16-row-relative-span80-pad32-v1"
ABSOLUTE32 = "bf16-signed-zero-or-normal-exp8-to132-abs-at-most32-v1"
EXCLUSION_F32 = 0xFF7F0000      # BF16 minimum finite, widened: the additive mask's excluded value
EXCLUSION_BF16 = 0xFF7F


class Unavailable(RuntimeError):
    pass


@contextlib.contextmanager
def _quiet_import_state():
    """Write no bytecode into the atlascc tree; keep torch's thread count."""
    old_bc, threads = sys.dont_write_bytecode, torch.get_num_threads()
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = old_bc
        torch.set_num_threads(threads)


def _git_safe(path: str):
    """reference_eval runs git on the npu_model checkout; trust it for this process only."""
    n = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    for i in range(n):
        if os.environ.get(f"GIT_CONFIG_VALUE_{i}") == path:
            return
    os.environ[f"GIT_CONFIG_KEY_{n}"] = "safe.directory"
    os.environ[f"GIT_CONFIG_VALUE_{n}"] = path
    os.environ["GIT_CONFIG_COUNT"] = str(n + 1)


class AtlasccReference:
    def __init__(self, atlascc_root=None, npu_model_root=None):
        root = atlascc_root or os.environ.get("ATLASCC_ROOT")
        nm = npu_model_root or os.environ.get("ATLAS_NPU_MODEL_ROOT")
        if not root:
            raise Unavailable("ATLASCC_ROOT is not set: point it at an atlascc checkout with src/atlas-mlir/python "
                              "(e.g. /path/to/atlascc-3e52f0f)")
        if not nm:
            raise Unavailable("ATLAS_NPU_MODEL_ROOT is not set: point it at an npu_model git checkout at "
                              f"{NPU_MODEL_REVISION} (e.g. /path/to/atlasc-20261119-r13b/src/npu_model)")
        root, nm = Path(root), Path(nm)
        py = root / "src" / "atlas-mlir" / "python"
        if not (py / "atlas_mlir_native" / "reference_eval" / "placed_device.py").exists():
            raise Unavailable(f"no atlascc reference_eval under {root}")
        if not (nm / "npu_model" / "configs" / "numerics.py").exists():
            raise Unavailable(f"no npu_model checkout at {nm}")
        _git_safe(str(nm))
        if str(py) not in sys.path:
            sys.path.append(str(py))
        with _quiet_import_state():
            try:
                from atlas_mlir_native.reference_eval import host, placed_device
                from atlas_mlir_native.reference_eval.evaluator import Tensor
            except ImportError as exc:
                raise Unavailable(f"cannot import reference_eval: {exc}") from exc
        self.P, self.H, self.Tensor = placed_device, host, Tensor
        self.root, self.npu_model_root = root, nm
        self.base = {"npu_model_revision": NPU_MODEL_REVISION, "numerics": "rtl",
                     "npu_model_root": str(nm), "execution": "device"}
        try:
            self.rsqrt(np.array([0x3F80], np.uint16))      # authenticates npu_model (git, table pins)
        except Exception as exc:  # noqa: BLE001
            raise Unavailable(f"reference_eval refuses the npu_model checkout: {exc}") from exc

    # ---- raw <-> reference_eval tensors -------------------------------------------------
    def _tensor(self, raw):
        raw = np.ascontiguousarray(raw)
        if raw.dtype == np.uint16:
            return self.Tensor(raw, "bf16")
        if raw.dtype == np.uint32:
            return self.Tensor(raw, "f32")
        raise TypeError("raw BF16 (uint16) or F32 (uint32) bits expected")

    @staticmethod
    def _bits16(t):
        """Result words as BF16 bits; an F32 result must be a widened BF16 except for host ops."""
        if t.dtype == "bf16":
            return t.raw.astype(np.uint16)
        if np.any(t.raw & 0xFFFF):
            raise AssertionError("placed-device F32 result is not a widened BF16 word")
        return (t.raw >> 16).astype(np.uint16)

    def _call(self, target, args, kwargs, routes, **extra):
        with _quiet_import_state():
            return self.P.call(target, args, kwargs, {**self.base, "selected_routes": routes, **extra})

    # ---- per-op adapters (graph dtype of the raw input is kept) ---------------------------
    def rsqrt(self, raw):
        return self._bits16(self._call("aten.rsqrt.default", [self._tensor(raw)], {}, ["source_pointwise_math"]))

    def silu(self, raw):
        # bf16 MLP gates: exact cast + pointwise_math composite; f32 time-MLP: pointwise_math alone
        routes = (["source_exact_float_device", "source_pointwise_math"] if raw.dtype == np.uint16
                  else ["source_pointwise_math"])
        return self._bits16(self._call("aten.silu.default", [self._tensor(raw)], {}, routes))

    def softmax(self, raw, *, masked=True, domain=ROWSPAN80):
        decl = {"policy": MASKED_SOFTMAX_POLICY if masked else PLAIN_SOFTMAX_POLICY, "score_domain": domain}
        if masked:
            decl["exclusion_bits"] = EXCLUSION_F32
        route = "source_masked_softmax" if masked else "source_softmax"
        return self._bits16(self._call("aten.softmax.int", [self._tensor(raw), -1], {}, [route], softmax=decl))

    def row_sum(self, raw):
        """Device part of mean: aten.sum over the last dim (reduction route)."""
        out = self._call("aten.sum.dim_IntList", [self._tensor(raw), [-1], False], {}, ["source_reduction"])
        return self._bits16(out)

    def mean_as_planned(self, raw):
        """atlascc's plan for mean(dim=-1) on F32: device sum (reduction region), result widened
        to F32, then IEEE F32 division by N on the host (float_arithmetic region). Both halves
        are reference_eval's own adapters. Returns F32 bits (uint32)."""
        out = self._call("aten.sum.dim_IntList", [self._tensor(raw), [-1], False], {}, ["source_reduction"])
        with _quiet_import_state():
            out = self.H.call("aten.div.Tensor", [out, raw.shape[-1]], {}, {"execution": "host"})
        return out.raw.astype(np.uint32)

    def mean_placed(self, raw):
        """reference_eval's placed-device aten.mean.dim: mul(sum, rcp(N)) on the VPU."""
        out = self._call("aten.mean.dim", [self._tensor(raw), [-1], False], {}, ["source_reduction"])
        return self._bits16(out)

    @contextlib.contextmanager
    def unbounded(self):
        """Disable placed_device's operand/result domain guards (_bounded, _normal_result) so
        out-of-domain words reach the same instruction sequence. Softmax keeps its inline
        domain checks. Not a mode atlascc has: atlascc refuses such inputs."""
        P = self.P
        saved = P._bounded, P._normal_result
        P._bounded = lambda bits, **_: bits
        P._normal_result = lambda bits: bits
        try:
            yield
        finally:
            P._bounded, P._normal_result = saved


# ---- the sequences.py side ------------------------------------------------------------------

def narrow(raw: np.ndarray) -> torch.Tensor:
    """Graph-dtype raw bits -> BF16 bits (int32) the way the routes' boundaries narrow F32 (RNE)."""
    if raw.dtype == np.uint16:
        return torch.from_numpy(raw.astype(np.int32))
    return f32_to_bf16_bits(torch.from_numpy(raw.view(np.float32).copy()))


def seq_rsqrt(lanes, raw, dev):
    return S.rsqrt(lanes, narrow(raw).to(dev))


def seq_silu(lanes, raw, dev):
    return S.silu(lanes, narrow(raw).to(dev))


def seq_softmax(lanes, raw, dev, *, masked=True):
    """The masked-softmax boundary: keep = (score != exclusion), excluded lanes set to -32."""
    if masked:
        excluded = torch.from_numpy((raw == (EXCLUSION_F32 if raw.dtype == np.uint32 else EXCLUSION_BF16)))
    else:
        excluded = torch.zeros(raw.shape, dtype=torch.bool)
    scores, keep = S.prepare_masked_scores(narrow(raw), excluded)
    return S.masked_softmax(lanes, scores.to(dev), keep.to(dev))


def seq_row_sum(lanes, raw, dev):
    return S.tiled_row_sum(lanes, narrow(raw).to(dev))


def seq_mean(lanes, raw, dev):
    return S.row_mean_f32(lanes, narrow(raw).to(dev)).view(torch.int32)


# ---- comparison -----------------------------------------------------------------------------

OPS = {
    # name: (reference method, sequence fn, row op?)
    "rsqrt": ("rsqrt", seq_rsqrt, False),
    "silu": ("silu", seq_silu, False),
    "softmax": ("softmax", seq_softmax, True),
    "row_sum": ("row_sum", seq_row_sum, True),
    "mean": ("mean_as_planned", seq_mean, True),
}


def reference_partitioned(ref_fn, raw2d):
    """Run ref_fn on (R, K) rows, bisecting refused calls down to single rows.
    Returns (out (R, Kout) or None, ok mask (R,), Counter of refusal reasons)."""
    R = raw2d.shape[0]
    ok = np.zeros(R, bool)
    reasons: Counter = Counter()
    outs = {}

    def go(lo, hi):
        try:
            outs[lo] = np.asarray(ref_fn(raw2d[lo:hi])).reshape(hi - lo, -1)
            ok[lo:hi] = True
        except ValueError as exc:
            if hi - lo == 1:
                reasons[str(exc).split(": index=")[0][:160]] += 1
            else:
                mid = (lo + hi) // 2
                go(lo, mid)
                go(mid, hi)

    if R:
        go(0, R)
    if not outs:
        return None, ok, reasons
    width = next(iter(outs.values())).shape[1]
    out = np.zeros((R, width), next(iter(outs.values())).dtype)
    for lo, o in outs.items():
        out[lo:lo + o.shape[0]] = o
    return out, ok, reasons


def pointwise_admitted(op: str, raw: np.ndarray) -> np.ndarray:
    """Which words placed_device admits for a pointwise route, from its own constants
    (_bounded: zero or magnitude 0x2000..0x5f00; exp operand 0x0080..0x4200; rsqrt operand
    positive; _narrow refuses F32 NaN). Only used to avoid one reference_eval call per refused
    word: admitted words go to reference_eval in bulk (a refusal there falls back to
    bisection), and a sample of the predicted refusals is confirmed refused one by one."""
    codes = narrow(raw).numpy() & 0xFFFF
    mag = codes & 0x7FFF
    ok = (mag == 0) | ((mag >= 0x2000) & (mag <= 0x5F00))
    if raw.dtype == np.uint32:
        ok &= (raw & 0x7FFFFFFF) <= 0x7F800000
    if op == "rsqrt":
        ok &= (codes < 0x8000) & (mag != 0)
    elif op == "silu":
        ok &= (mag == 0) | (mag <= 0x4200)
    return ok


def reference_outputs(ref: AtlasccReference, op: str, raw: np.ndarray, *, unbounded=False,
                      confirm=256, rng=None, **kw):
    """reference_eval output for `raw` (graph dtype), with refusals isolated per row
    (row ops) or per element (pointwise ops). Returns (out, ok, reasons)."""
    method, _, row_op = OPS[op]
    fn = getattr(ref, method)
    if kw:
        fn = (lambda f: (lambda x: f(x, **kw)))(fn)
    if row_op:
        return reference_partitioned(fn, raw.reshape(-1, raw.shape[-1]))
    flat = raw.reshape(-1)
    pred = np.ones(flat.shape, bool) if unbounded else pointwise_admitted(op, flat)
    out = np.zeros((flat.size, 1), np.uint16)
    ok = np.zeros(flat.size, bool)
    idx = np.flatnonzero(pred)
    r_out, r_ok, reasons = reference_partitioned(fn, flat[idx].reshape(-1, 1))
    if r_out is not None:
        out[idx] = r_out
    ok[idx] = r_ok
    refused = np.flatnonzero(~pred)
    if refused.size:
        rng = rng or np.random.default_rng(0)
        pick = refused if refused.size <= confirm else rng.choice(refused, confirm, replace=False)
        # every refused code next to an admitted one (the domain edges), once per code
        codes = narrow(flat).numpy() & 0xFFFF
        admitted = np.zeros(65537, bool)
        admitted[codes[pred]] = True
        edge = refused[admitted[(codes[refused] + 1) & 0xFFFF] | admitted[(codes[refused] - 1) & 0xFFFF]]
        edge = edge[np.unique(codes[edge], return_index=True)[1]]
        pick = np.union1d(pick, edge)
        for i in pick:
            try:
                fn(flat[i:i + 1])
            except ValueError as exc:
                reasons[str(exc)[:160]] += 1
                continue
            raise AssertionError(f"reference_eval admits word {hex(int(flat[i]))} the domain predicate refuses")
        reasons[f"(predicted refused; {pick.size} of {refused.size} confirmed one by one, "
                f"incl. {edge.size} domain-edge codes)"] += 0
    return out, ok, reasons


def sequence_outputs(lanes, op: str, raw: np.ndarray, dev, **kw):
    _, seq, row_op = OPS[op]
    raw2d = raw.reshape(-1, raw.shape[-1]) if row_op else raw.reshape(-1, 1)
    out = seq(lanes, raw2d, dev, **kw).cpu().numpy()
    return out.reshape(raw2d.shape[0], -1)


def compare_outputs(ref_out, ok, seq_out, op):
    """Mismatch count over the admitted rows. F32 results (mean) compare 32-bit words."""
    mask32 = 0xFFFFFFFF if op == "mean" else 0xFFFF
    if ref_out is None or not ok.any():
        return 0, 0, []
    r = ref_out[ok].astype(np.int64) & mask32
    s = seq_out[ok].astype(np.int64) & mask32
    bad = np.argwhere(r != s)
    rows = np.flatnonzero(ok)
    examples = [(int(rows[i]), int(j), int(r[i, j]), int(s[i, j])) for i, j in bad[:8]]
    return int(r.size), int(len(bad)), examples
