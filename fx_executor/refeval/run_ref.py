"""Evaluate a SmolVLA capture with atlascc's reference_eval under the planner's placements; dump every node.

Runs under the atlasc install's Python (source its `activate`; it sets ATLAS_NPU_MODEL_ROOT to npu_model b97b2f5).
reference_eval is used unmodified, as a library: `evaluate(nodes, constants, inputs, rules, decisions=...)`.
Three things are supplied here because no native compile ran (they are what its CLI would read from a compiled
application directory):

* Decisions: `PlanDecisions` is reference_eval's own `SelectedDecisions.node_rules`, fed from `plan_dump.py`'s
  selected-plan.json / source-request.json and the capture's model.mlir through the same `_join_rows` and
  `_source_provenance`, minus the manifest digest checks. The masked-softmax declaration (policy, score domain,
  exclusion bits) comes from the adapter the planner built (plan-summary.json), not from a compiled segment.
* The functionalization pass (`fx_executor.functionalize`) for empty_like / copy_ / add_, which reference_eval
  cannot evaluate. Synthetic nodes get the placements of the plan rows of the node they came from.
* Stage splits reference_eval has no contract for (see SPLITS below); each is composed from reference_eval's own
  device and host primitives in the order the plan places them. Every such node is listed in the record.

usage: python run_ref.py CAPTURE PLAN_DIR OUT [--inputs inputs.npz] [--stop-after NODE_ID]
OUT gets values.npz (every node's raw result words), index.json and record.json (status, refusal, routes used).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fx_executor.functionalize import functionalize  # noqa: E402

from atlas_mlir_native.reference_eval import EvaluationError, Tensor, evaluate  # noqa: E402
from atlas_mlir_native.reference_eval import decisions as D  # noqa: E402
from atlas_mlir_native.reference_eval import device, host, placed_device  # noqa: E402
from atlas_mlir_native.reference_eval.source_io import (capture_inputs, capture_sources, digest,  # noqa: E402
                                                        safetensor_constants)


def base_rules():
    return {"npu_model_revision": device.MODEL_REVISION, "numerics": "rtl", "k_order": "ascending-k32",
            "npu_model_root": os.environ["ATLAS_NPU_MODEL_ROOT"]}


class PlanDecisions(D.SelectedDecisions):
    """SelectedDecisions over a planner dump instead of an authenticated compiled application."""

    def __init__(self, plan_dir: Path, capture: Path, synthetic_of: dict):
        plan = json.loads((plan_dir / "selected-plan.json").read_text())
        if plan.get("schema") != "global_plan_v1":
            raise ValueError("unsupported selected-plan schema")
        request = json.loads((plan_dir / "source-request.json").read_text())
        pure = [n["id"] for n in request["nodes"] if n["effect"] == "pure"]
        members = {row["id"]: [pure[i] for i in row.get("nodes", [])] for row in plan["selected"]}
        text = (capture / "model.mlir").read_text()
        self._by_node = D._join_rows(plan["selected"], D._source_provenance(text), members)
        self._bindings = D._source_provenance(text, bindings=True)
        summary = json.loads((plan_dir / "plan-summary.json").read_text())["masked_softmax"]
        policy = json.loads((capture.parent / "precision-policy.json").read_text())
        # The planner's adapter selects one score domain for every softmax region (application.py:1191-1193,
        # already_quantized_score_domain); masked regions also declare the finite exclusion sentinel.
        self._declared_softmax = {
            "source_masked_softmax": {"policy": policy["masked_softmax"], "score_domain": summary["score_domain"],
                                      "exclusion_bits": summary["exclusion_bits"]},
            "source_softmax": {"policy": policy["row_softmax"], "score_domain": summary["score_domain"],
                               "exclusion_bits": None}}
        self._implementation = {row["id"]: row["implementation"] for row in plan["selected"]}
        self._softmax = {}
        self._synthetic_of = synthetic_of
        self.record = {"schema": "atlas.source_selected_decisions.v1", "plan_digest": plan.get("digest"),
                       "source": "plan_dump (no native compile)", "applied": {}, "splits": {}}

    def _softmax_declaration(self, region_id):
        return {"region": region_id, **self._declared_softmax[self._implementation[region_id]]}

    def rows(self, node_id):
        return self._by_node.get(node_id, [])

    def node_rules(self, node, base):
        node_id = node["id"]
        origin = self._synthetic_of.get(node_id)
        rows = self._by_node.get(origin or node_id, [])
        routes = {(r["placement"], r["implementation"]) for r in rows or []
                  if not r["implementation"].startswith("source_layout")
                  and r["implementation"] != "merlin.dense_buffer_view"}
        add_inplace_cast = routes == {("host", "source_float_arithmetic"), ("accelerator", "source_exact_float_device")}
        if node_id.endswith("~add") and add_inplace_cast:
            # The f32 add of an add_ whose self is BF16: the plan places the add on the host (f32_add) and the
            # two casts on the device (exact_float_device).
            self.record["splits"][node_id] = "add_ promoted add: host source_float_arithmetic"
            return {**base, "execution": "host", "authenticated_placement": True,
                    "selected_routes": ["source_float_arithmetic"]}
        if origin is None and node.get("target") == "aten.to.dtype" and add_inplace_cast and node_id + "~add" in self._synthetic_of:
            self.record["splits"][node_id] = "add_ result cast: accelerator source_exact_float_device"
            return {**base, "execution": "device", "authenticated_placement": True,
                    "selected_routes": ["source_exact_float_device"]}
        if not routes and node.get("target") in LAYOUT_EXTRA:
            # Pure layout ops evaluated by host._EXTRA but missing from evaluator._HOST_OPS, so
            # SelectedDecisions.node_rules refuses them ("no authenticated arithmetic placement").
            self.record["splits"][node_id] = "layout-only node outside evaluator._HOST_OPS"
            return dict(base)
        if not routes and rows is not None and (node.get("target") in NO_ROW_HOST or node.get("target") in ADAPTERS):
            # Constant constructors, integer/Boolean mask arithmetic and copies that the planner folded or kept
            # with no arithmetic region: no placement exists, so they evaluate as source host operations.
            self.record["splits"][node_id] = "no plan region: source host operation"
            return {**base, "execution": "host"}
        return super().node_rules(node, base)


LAYOUT_EXTRA = {"aten.expand_as.default", "aten.split.Tensor", "aten.flatten.using_ints"}
NO_ROW_HOST = {"aten.ones.default", "aten.zeros.default", "aten.arange.default", "aten.new_ones.default",
               "aten.lift_fresh_copy.default", "aten.detach_.default", "aten.to.device", "aten.add.Tensor",
               "aten.ge.Scalar", "aten.__and__.Tensor"}


# Source operations whose selected rows span host and device, which reference_eval's stage contracts
# (stages.CONTRACTS: qlinear/qconv2d bias, add) do not cover. Each is composed from reference_eval's own
# primitives in the plan's order. Keyed by (target, frozenset of (placement, implementation)).
def _mean_split(args, kwargs, rules):
    """mean(dim=-1, keepdim) = device `reduction` sum (placed_device._sum: tiled FP32 tree, LTR chop vadd,
    +0 seed, input narrowed by RNE with -0 -> +0), widened exactly to f32, then the host f32_div by N."""
    value, dims, keep = args[0], args[1], args[2] if len(args) > 2 else False
    rank = value.raw.ndim
    if [d % rank for d in dims] != [rank - 1] or kwargs:
        raise ValueError("split mean supports the last axis only")
    bits = placed_device._operand(value)
    rtl = placed_device._rtl(rules)
    total = placed_device._sum(rtl, bits, placed_device.REDUCTION_POLICY)
    if keep:
        total = total.reshape(*total.shape, 1)
    widened = Tensor(total.astype(np.uint32) << np.uint32(16), "f32")
    host_rules = {k: v for k, v in rules.items() if k not in ("execution", "selected_routes")}
    return host.call("aten.div.Tensor", [widened, value.raw.shape[-1]], {}, host_rules)


def _widen_then_host(target):
    def split(args, kwargs, rules):
        """BF16 operands widened exactly on the device (exact_float_device bf16_to_f32), then the host
        f32 op (float_arithmetic). host._binary widens BF16 exactly and computes in f32: the same arithmetic."""
        host_rules = {k: v for k, v in rules.items() if k not in ("execution", "selected_routes", "_split")}
        return host.call(target, args, kwargs, host_rules)
    return split


def _host_rules(rules):
    return {k: v for k, v in rules.items() if k not in ("execution", "selected_routes", "_split")}


def _layer_norm_split(args, kwargs, rules):
    """aten.layer_norm as model2MLIR's build_layer_norm_body (decompositions.py:1681-1783) under the plan's
    routes: widen x, w, b (exact); mean = device tiled sum / N (host f32_div); cen = x - mean (host); sq = cen*cen
    (host); var = device tiled sum(sq) / N (host); rstd = rsqrt(var + eps) (host f32_add, device vrecip(vsqrt));
    out = ((cen * rstd) * w) + b (host); narrow RNE (device exact cast)."""
    from atlas_mlir_native.reference_eval.evaluator import _convert
    x, shape, w, b = args[:4]
    eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
    if list(shape) != [x.raw.shape[-1]] or w is None or b is None:
        raise ValueError("split layer_norm supports one trailing axis with weight and bias")
    hr = _host_rules(rules)
    xw, ww, bw = (_convert(v, "f32") for v in (x, w, b))
    mean = _mean_split([xw, [-1], True], {}, rules)
    cen = host.call("aten.sub.Tensor", [xw, mean], {}, hr)
    var = _mean_split([host.call("aten.mul.Tensor", [cen, cen], {}, hr), [-1], True], {}, rules)
    ve = host.call("aten.add.Tensor", [var, float(eps)], {}, hr)
    rtl = placed_device._rtl(rules, ("sqrt", "rcp"))
    rstd = placed_device._pack(placed_device._pointwise(rtl, "rsqrt", [placed_device._operand(ve)]), "f32")
    out = host.call("aten.mul.Tensor", [host.call("aten.mul.Tensor", [cen, rstd], {}, hr), ww], {}, hr)
    return _convert(host.call("aten.add.Tensor", [out, bw], {}, hr), x.dtype)


GELU_DOMAIN = ((0, 0), (0x2F80, 0x4F80), (0x8000, 0x8000), (0xAF80, 0xCF80))


def _gelu_split(args, kwargs, rules):
    """tanh GELU as atlascc's GeluTiling (gelu.py:105-126): input narrowed to BF16 (admitted |x| in
    [2^-32, 2^32] or signed zero, gelu.py:43-52), then cube = vcube(x); s = vadd(x, vmul(cube, 0x3D37));
    t = vtanh(vmul(s, 0x3F4C)); y = vmul(vmul(x, 0x3F00), vadd(0x3F80, t)) (vadd: FP32 then chop), widened.
    Built from npu_model RtlNumerics (b97b2f5), whose cube/tanh tables are checked against the pinned commit."""
    approximate = kwargs.get("approximate", args[1] if len(args) > 1 else "none")
    if approximate != "tanh":
        raise ValueError("device GELU is the tanh form only")
    value = args[0]
    bits = placed_device._operand(value)
    ok = np.zeros(bits.shape, bool)
    for lo, hi in GELU_DOMAIN:
        ok |= (bits >= lo) & (bits <= hi)
    if not ok.all():
        raise ValueError("GELU operand leaves the selected BF16 code domain")
    rtl = placed_device._rtl(rules)
    root = str(Path(sys.modules["npu_model.configs.numerics"].__file__).parents[2])
    for name in ("cube", "tanh"):
        if (Path(root) / f"npu_model/configs/data/{name}.bin.gz").read_bytes() != placed_device._pinned_table(root, name):
            raise ValueError("device unary table differs from pinned model: " + name)
    t = placed_device._torch_bf16
    c = lambda code: t(np.full(bits.shape, code, np.uint16))  # noqa: E731
    x = t(bits)
    inner = rtl.mul(rtl.add(x, rtl.mul(rtl.unary("cube", x), c(0x3D37))), c(0x3F4C))
    y = rtl.mul(rtl.mul(x, c(0x3F00)), rtl.add(c(0x3F80), rtl.unary("tanh", inner)))
    return placed_device._pack(placed_device._normal_result(placed_device._bits(y)), value.dtype)


def _where_split(args, kwargs, rules):
    """where(cond, x, scalar): device scalar_broadcast gathers and a host predicate select; no arithmetic.
    host.call evaluates the source select."""
    return host.call("aten.where.ScalarOther", args, kwargs, _host_rules(rules))


SPLITS = {
    ("aten.layer_norm.default", frozenset({("accelerator", "source_exact_float_device"),
                                           ("accelerator", "source_pointwise_math"), ("accelerator", "source_reduction"),
                                           ("host", "source_float_arithmetic")})): _layer_norm_split,
    ("aten.gelu.default", frozenset({("accelerator", "source_exact_float_device"),
                                     ("accelerator", "source_pointwise_math")})): _gelu_split,
    ("aten.where.ScalarOther", frozenset({("accelerator", "source_scalar_broadcast"),
                                          ("host", "source_predicate")})): _where_split,
    ("aten.mul.Tensor", frozenset({("accelerator", "source_exact_float_device"), ("host", "source_float_arithmetic")})):
        _widen_then_host("aten.mul.Tensor"),
    ("aten.mean.dim", frozenset({("accelerator", "source_reduction"), ("host", "source_float_arithmetic")})): _mean_split,
}


def _index_adapter(args, kwargs, rules):
    """aten.index.Tensor (no reference_eval handler): advanced indexing, a pure gather of source words."""
    from atlas_mlir_native.reference_eval.evaluator import _tensor
    value, indices = _tensor(args[0]), args[1]
    if kwargs or any(i is not None and (not isinstance(i, Tensor) or i.dtype not in ("i64", "i32")) for i in indices):
        raise ValueError("index adapter supports integer index tensors only")
    key = tuple(slice(None) if i is None else i.raw for i in indices)
    return Tensor(np.ascontiguousarray(value.raw[key]), value.dtype)


def _to_device_adapter(args, kwargs, rules):
    """aten.to.device to bool from F32 (evaluator._convert has no such conversion): x != 0 (NaN is True)."""
    value = args[0]
    dtype = str(args[2]).removeprefix("torch.") if len(args) > 2 else None
    if value.dtype == "f32" and dtype == "bool":
        return Tensor(value.raw.view(np.float32) != 0, "bool")
    return host.call("aten.to.device", args, kwargs, _host_rules(rules))


ADAPTERS = {"aten.index.Tensor": _index_adapter, "aten.to.device": _to_device_adapter}


def relax_softmax_span(limit: int, guarded: bool = False, rowmax: float = 48.0):
    """DIAGNOSTIC: placed_device._softmax with its rowspan80 span bound (exact span <= 80, shifted scores in
    [-80, 0]) raised to `limit`, by asserted text substitutions in its own source; nothing else changes.
    atlascc's rowspan96 domain uses the same bound of 96 but is not admitted by reference_eval.
    guarded: atlascc's guarded masked softmax (tiled_softmax.py:240-248, empty_rows_zero): rows with no kept key
    are admitted (domain checks apply to nonempty rows) and the denominator is floored with vmaximum(s, 1).
    rowmax: the row-maximum bound of rowspan80's domain (row max in [-32, 48]) raised to `rowmax` (upper end only)."""
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(placed_device._softmax))
    subs = [("units(a) - units(b) > (80 << 133)", f"units(a) - units(b) > ({limit} << 133)"),
            ("(offsets < -80) | (offsets > 0)", f"(offsets < -{limit}) | (offsets > 0)")]
    if guarded:
        subs += [("    if not np.all(np.any(keep, axis=-1)):\n        raise ValueError(\"selected softmax requires a retained key in every row\")\n",
                  "    nonempty = np.any(keep, axis=-1)\n"),
                 ("np.any((maximum < -32) | (maximum > 48))", "np.any(((maximum < -32) | (maximum > 48)) & nonempty)"),
                 ("    reciprocal = rtl.unary(\"rcp\", denominator)",
                  "    denominator = rtl.maximum(denominator, _torch_bf16(np.full(_bits(denominator).shape, 0x3f80, np.uint16)))\n"
                  "    reciprocal = rtl.unary(\"rcp\", denominator)")]
    if float(rowmax) != 48:
        subs += [("(maximum > 48)", f"(maximum > {float(rowmax)!r})")]
    for old, new in subs:
        if src.count(old) != 1:
            raise RuntimeError("placed_device._softmax source differs from the audited text: " + old)
        src = src.replace(old, new)
    namespace = dict(vars(placed_device))
    exec(compile(src, f"<relaxed _softmax span {limit}>", "exec"), namespace)
    placed_device._softmax = namespace["_softmax"]
    return subs


DIAGNOSTIC = {}


def run(capture: Path, plan_dir: Path, out: Path, inputs_npz: Path | None, stop_after: str | None, splits=True,
        routes_only=False):
    receipt = digest(capture / "capture_receipt.json")
    root, nodes, auth = capture_sources(capture, receipt_sha256=receipt)
    nodes, frecord = functionalize(nodes)
    if stop_after:
        cut = next(i for i, n in enumerate(nodes) if n["id"] == stop_after)
        nodes = nodes[:cut + 1] + [{"id": "<stop>", "op": "output", "args": [[{"node_id": stop_after}]], "kwargs": {},
                                    "results": []}]
    constants = safetensor_constants(root / "weights.safetensors")
    inputs = capture_inputs(root, nodes, inputs_npz)
    decisions = PlanDecisions(plan_dir, capture, frecord["synthetic_of"])
    values, index = {}, {}
    used_splits = {}

    class Rules:
        """Wraps decisions: routes nodes with an uncovered host/device split to SPLITS."""

        def node_rules(self, node, base):
            rows = decisions.rows(node["id"])
            key = (node.get("target"), frozenset((r["placement"], r["implementation"]) for r in rows or []
                                                 if not r["implementation"].startswith("source_layout")
                                                 and r["implementation"] != "merlin.dense_buffer_view"))
            if splits and key in SPLITS:
                used_splits[node["id"]] = key[0]
                return {**base, "_split": key, "authenticated_placement": True}
            if splits and node.get("target") in ADAPTERS:
                used_splits[node["id"]] = "adapter:" + node["target"]
                rules = decisions.node_rules(node, base)
                return {**rules, "_adapter": node["target"]}
            return decisions.node_rules(node, base)

    original_call = __import__("atlas_mlir_native.reference_eval.evaluator", fromlist=["_call"])._call

    def call(target, args, kwargs, rules=None):
        if rules and "_split" in rules:
            return SPLITS[rules["_split"]](args, kwargs, rules)
        if rules and "_adapter" in rules:
            return ADAPTERS[rules["_adapter"]](args, kwargs, rules)
        return original_call(target, args, kwargs, rules)

    import atlas_mlir_native.reference_eval.evaluator as E
    E._call = call
    original_unsupported = E._unsupported
    # evaluator._unsupported refuses targets with no reference_eval handler before any rules apply; only the
    # ADAPTERS targets (index.Tensor) are admitted past it, and they are then evaluated by their adapter.
    E._unsupported = lambda node: None if node.get("target") in ADAPTERS else original_unsupported(node)

    def observer(node, value):
        key = f"v{len(index)}"
        if isinstance(value, Tensor):
            values[key] = np.array(value.raw, copy=True, order="C")
            index[node["id"]] = {"key": key, "dtype": value.dtype, "shape": list(value.raw.shape)}
        elif isinstance(value, (tuple, list)) and value and all(isinstance(v, Tensor) for v in value):
            index[node["id"]] = {"keys": []}
            for i, v in enumerate(value):
                k = f"{key}_{i}"
                values[k] = np.array(v.raw, copy=True, order="C")
                index[node["id"]]["keys"].append({"key": k, "dtype": v.dtype, "shape": list(v.raw.shape)})

    routes = {}
    for node in nodes:
        if node["op"] != "call_function" or node.get("target") in ("aten.cat.default", "<built-in function getitem>"):
            continue
        try:
            rules = Rules().node_rules(node, {})
        except ValueError as error:
            routes[node["id"]] = {"error": str(error)}
            continue
        routes[node["id"]] = {"execution": rules.get("execution"), "selected_routes": rules.get("selected_routes"),
                              "split": rules["_split"][0] if "_split" in rules else None,
                              "split_routes": sorted(map(list, rules["_split"][1])) if "_split" in rules else None,
                              "softmax": rules.get("softmax"), "adapter": rules.get("_adapter")}
    used_splits.clear()
    if routes_only:
        out.mkdir(parents=True, exist_ok=False)
        (out / "routes.json").write_text(json.dumps(routes, indent=0))
        print(json.dumps({"routes": len(routes), "errors": sum("error" in v for v in routes.values())}))
        return {"status": "EXPECTED"}
    record = {"capture": str(capture), "plan": str(plan_dir), "inputs": str(inputs_npz) if inputs_npz else "capture",
              "functionalize": {k: v for k, v in frecord.items() if k != "synthetic_of"},
              "synthetic_of": frecord["synthetic_of"], "nodes": len(nodes),
              "output_node": next(n["id"] for n in nodes if n["op"] == "output"),
              "diagnostic_mode": DIAGNOSTIC or None}
    t0 = time.time()
    try:
        result = evaluate(nodes, constants, inputs, base_rules(), observer=observer, decisions=Rules())
        record["status"] = "EXPECTED"
        record["completed"] = len(result.completed_node_ids)
    except EvaluationError as error:
        record.update(status="REFUSED", node_id=error.node_id, target=error.target, reason=error.reason,
                      completed=len(error.completed_node_ids))
    except BaseException as error:      # keep the partial dump for any other failure (hours of work)
        record.update(status="CRASHED", reason=f"{type(error).__name__}: {error}", completed=len(index))
    record["seconds"] = time.time() - t0
    record["splits_used"] = used_splits
    record["decision_splits"] = decisions.record["splits"]
    record["routes"] = {k: v.get("numerical_routes") for k, v in decisions.record["applied"].items()}
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "values.npz", **values)
    (out / "index.json").write_text(json.dumps(index))
    (out / "record.json").write_text(json.dumps(record, indent=1))
    (out / "routes.json").write_text(json.dumps(routes, indent=0))
    print(json.dumps({k: v for k, v in record.items() if k not in ("routes", "synthetic_of")}, indent=1))
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--stop-after")
    ap.add_argument("--no-splits", action="store_true", help="use reference_eval's decisions alone")
    ap.add_argument("--routes-only", action="store_true", help="write routes.json and stop")
    ap.add_argument("--diag-softmax-span", type=int, help="DIAGNOSTIC: raise the rowspan80 span bound to this")
    ap.add_argument("--diag-guarded-softmax", action="store_true", help="DIAGNOSTIC: guarded empty rows (p = 0)")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    a = ap.parse_args()
    if a.diag_softmax_span or a.diag_guarded_softmax or a.diag_softmax_rowmax != 48:
        DIAGNOSTIC.update(softmax_span=a.diag_softmax_span or 80, guarded_softmax=a.diag_guarded_softmax,
                          **({"softmax_rowmax": a.diag_softmax_rowmax} if a.diag_softmax_rowmax != 48 else {}),
                          substitutions=relax_softmax_span(a.diag_softmax_span or 80, a.diag_guarded_softmax,
                                                           a.diag_softmax_rowmax))
        print("DIAGNOSTIC softmax", DIAGNOSTIC)
    sys.exit(0 if run(a.capture, a.plan, a.out, a.inputs, a.stop_after, not a.no_splits, a.routes_only)["status"] == "EXPECTED" else 1)
