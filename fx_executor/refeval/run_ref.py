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
        self._declared_softmax = {"policy": policy["masked_softmax"], "score_domain": summary["score_domain"],
                                  "exclusion_bits": summary["exclusion_bits"]}
        self._softmax = {}
        self._synthetic_of = synthetic_of
        self.record = {"schema": "atlas.source_selected_decisions.v1", "plan_digest": plan.get("digest"),
                       "source": "plan_dump (no native compile)", "applied": {}, "splits": {}}

    def _softmax_declaration(self, region_id):
        return {"region": region_id, **self._declared_softmax}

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
        return super().node_rules(node, base)


LAYOUT_EXTRA = {"aten.expand_as.default", "aten.split.Tensor", "aten.flatten.using_ints"}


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


SPLITS = {
    ("aten.mul.Tensor", frozenset({("accelerator", "source_exact_float_device"), ("host", "source_float_arithmetic")})):
        _widen_then_host("aten.mul.Tensor"),
    ("aten.mean.dim", frozenset({("accelerator", "source_reduction"), ("host", "source_float_arithmetic")})): _mean_split,
}


def run(capture: Path, plan_dir: Path, out: Path, inputs_npz: Path | None, stop_after: str | None, splits=True):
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
            return decisions.node_rules(node, base)

    original_call = __import__("atlas_mlir_native.reference_eval.evaluator", fromlist=["_call"])._call

    def call(target, args, kwargs, rules=None):
        if rules and "_split" in rules:
            return SPLITS[rules["_split"]](args, kwargs, rules)
        return original_call(target, args, kwargs, rules)

    import atlas_mlir_native.reference_eval.evaluator as E
    E._call = call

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
                              "softmax": rules.get("softmax")}
    used_splits.clear()
    record = {"capture": str(capture), "plan": str(plan_dir), "inputs": str(inputs_npz) if inputs_npz else "capture",
              "functionalize": {k: v for k, v in frecord.items() if k != "synthetic_of"},
              "synthetic_of": frecord["synthetic_of"], "nodes": len(nodes)}
    t0 = time.time()
    try:
        result = evaluate(nodes, constants, inputs, base_rules(), observer=observer, decisions=Rules())
        record["status"] = "EXPECTED"
        record["completed"] = len(result.completed_node_ids)
    except EvaluationError as error:
        record.update(status="REFUSED", node_id=error.node_id, target=error.target, reason=error.reason,
                      completed=len(error.completed_node_ids))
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
    a = ap.parse_args()
    sys.exit(0 if run(a.capture, a.plan, a.out, a.inputs, a.stop_after, not a.no_splits)["status"] == "EXPECTED" else 1)
