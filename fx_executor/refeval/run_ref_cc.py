"""Stock reference_eval of an atlascc-20261128 deployment's capture, on given inputs, dumping every node.

Runs under the atlascc-20261128 install's Python (source its `activate`). Nothing here supplies arithmetic: it calls
`reference_eval.evaluate` exactly as `atlascc deploy`'s reference stage and `atlascc reference` do (deployment_stages.
_evaluate -> reference_eval __main__), with the deployment's own capture, compiled application (SelectedDecisions) and
target-rules.json, plus an observer that records each node's raw words and a wrapper that records each node's rules.

usage: python run_ref_cc.py DEPLOY_OUT OUT [--inputs inputs.npz] [--routes-only]
OUT gets values.npz (every node's raw result words), index.json, routes.json (per node: execution, selected routes,
softmax declaration, compile-time-constant flag) and record.json (status, refusal).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from atlas_mlir_native.reference_eval import EvaluationError, Tensor, evaluate
from atlas_mlir_native.reference_eval.decisions import SelectedDecisions
from atlas_mlir_native.reference_eval import decisions as D


class SelectionOnlyDecisions(SelectedDecisions):
    """SelectedDecisions over a selected plan whose native compile was refused (no stage-artifact digests in the
    failure manifest). Same _join_rows / _source_provenance / node_rules; the plan and request are hashed here instead
    of authenticated against a manifest. Only for the record: it is not what `atlascc deploy` evaluates."""

    def __init__(self, application_dir, capture_root, capture_receipt_sha256):
        app, capture = D.checked_path(application_dir), D.checked_path(capture_root)
        self._identities = {}
        plan = json.loads((app / "selected-plan.json").read_text())
        if plan.get("schema") != "global_plan_v1":
            raise ValueError("unsupported selected-plan schema")
        receipt = json.loads((capture / "capture_receipt.json").read_text())
        model_path = capture / "model.mlir"
        if D.digest(model_path) != receipt["artifacts"]["model.mlir"]["sha256"]:
            raise ValueError("source MLIR differs from the capture receipt")
        request = json.loads((app / "source-request.json").read_text())
        pure = [node["id"] for node in request["nodes"] if node["effect"] == "pure"]
        members = {row["id"]: [pure[i] for i in row.get("nodes", [])] for row in plan["selected"]}
        self._by_node = D._join_rows(plan["selected"], D._source_provenance(model_path.read_text()), members)
        self._bindings = D._source_provenance(model_path.read_text(), bindings=True)
        self._app, self._authenticate, self._softmax = app, None, {}
        self._artifacts, self._regions = {}, {}
        for name in ("selected-plan.json", "source-request.json", "manifest.json"):
            if (app / name).is_file():
                self._identities[str(app / name)] = D.digest(app / name)
        self.record = {"schema": "selection-only (native compile refused)", "identities": dict(self._identities),
                       "plan_digest": plan.get("digest"), "applied": {}}
from atlas_mlir_native.reference_eval.source_io import capture_inputs, capture_sources, digest, safetensor_constants


def run(deploy: Path, out: Path, inputs_npz: Path | None, routes_only=False, selection_only=False, app=None):
    capture = deploy / "capture"
    app = Path(app) if app else deploy / "compiled" / "application"
    receipt = digest(capture / "capture_receipt.json")
    root, nodes, auth = capture_sources(capture, receipt_sha256=receipt)
    if selection_only:
        # no deploy reference stage ran: the rules reference.deployment_stages.reference would write, with the
        # host-math supplier built separately (x86, the same build.py)
        rules_base = json.loads(Path(selection_only).read_text())
        decisions = SelectionOnlyDecisions(app, root, receipt)
    else:
        rules_base = json.loads((deploy / "target-rules.json").read_text())
        decisions = SelectedDecisions(app, digest(app / "manifest.json"), root, receipt)
    constants = safetensor_constants(root / "weights.safetensors")
    inputs = capture_inputs(root, nodes, inputs_npz)
    routes = {}
    original = decisions.node_rules

    def node_rules(node, base, **kw):
        try:
            rules = original(node, base, **kw)
        except ValueError as error:
            routes[node["id"]] = {"error": str(error), "target": node.get("target")}
            raise
        routes[node["id"]] = {"target": node.get("target"), "execution": rules.get("execution"),
                              "selected_routes": rules.get("selected_routes"), "softmax": rules.get("softmax"),
                              "stages": bool(rules.get("numerical_stages")),
                              "stage_routes": [[st.get("implementation"), st.get("placement")] for st in
                                               (rules.get("numerical_stages") or {}).get("stages", [])] or None,
                              "input_free": bool(kw.get("input_free"))}
        return rules

    decisions.node_rules = node_rules
    values, index = {}, {}

    def observer(node, value):
        if routes_only:
            return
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

    record = {"deploy": str(deploy), "application": str(app), "capture_receipt_sha256": receipt,
              "application_manifest_sha256": digest(app / "manifest.json") if (app / "manifest.json").is_file() else None,
              "target_rules_sha256": digest(Path(selection_only) if selection_only else deploy / "target-rules.json"),
              "decisions": "selection-only (selected plan, no compiled-application manifest)" if selection_only else "SelectedDecisions",
              "inputs": str(inputs_npz) if inputs_npz else "capture", "nodes": len(nodes),
              "input_sha256": {k: __import__("hashlib").sha256(v.raw.tobytes()).hexdigest() for k, v in inputs.items()}}
    t0 = time.time()
    try:
        result = evaluate(nodes, constants, inputs, rules_base, observer=observer, decisions=decisions)
        record["status"] = "EXPECTED"
        record["completed"] = len(result.completed_node_ids)
        outs = {f"output_{i}": v.raw for i, v in enumerate(result.outputs)}
    except EvaluationError as error:
        record.update(status="REFUSED", node_id=error.node_id, target=error.target, reason=error.reason,
                      completed=len(error.completed_node_ids))
        outs = None
    except BaseException as error:
        record.update(status="CRASHED", reason=f"{type(error).__name__}: {error}", completed=len(index))
        outs = None
    record["seconds"] = time.time() - t0
    decisions.verify()
    out.mkdir(parents=True, exist_ok=False)
    if outs is not None:
        np.savez(out / "expected.npz", **outs)
        record["expected_sha256"] = digest(out / "expected.npz")
    if not routes_only:
        np.savez(out / "values.npz", **values)
        (out / "index.json").write_text(json.dumps(index))
    (out / "routes.json").write_text(json.dumps(routes, indent=0))
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "input_sha256"}, indent=1))
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("deploy", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--routes-only", action="store_true", help="evaluate without dumping values (routes + outputs)")
    ap.add_argument("--selection-only", metavar="TARGET_RULES_JSON",
                    help="decisions from a refused compile's selected plan; target rules from this file")
    ap.add_argument("--app", type=Path, help="application directory (default DEPLOY/compiled/application)")
    a = ap.parse_args()
    sys.exit(0 if run(a.deploy, a.out, a.inputs, a.routes_only, a.selection_only, a.app)["status"] == "EXPECTED" else 1)
