"""Sharded per-node check: every node of a phase evaluated by reference_eval's own `evaluate` on a one-node graph
whose inputs are the executor's values (fx_executor.dump_all), under the same decisions, splits, adapters and
diagnostic relaxations as run_ref.py; results compared word for word. If every node matches, the sequential
reference_eval run matches too (by induction over source order), at a fraction of its wall time.

usage (atlasc Python): python check_all.py CAPTURE PLAN_DIR DUMP_DIR SHARD NSHARDS OUT.json [--inputs NPZ]
       [--diag-softmax-span N] [--diag-guarded-softmax]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import run_ref  # noqa: E402
from atlas_mlir_native.reference_eval import EvaluationError, Tensor, evaluate  # noqa: E402
from atlas_mlir_native.reference_eval.source_io import capture_inputs, safetensor_constants  # noqa: E402
from fx_executor.functionalize import _refs, functionalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for name in ("capture", "plan", "dump"):
        ap.add_argument(name, type=Path)
    ap.add_argument("shard", type=int)
    ap.add_argument("nshards", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--diag-softmax-span", type=int)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0)
    a = ap.parse_args()
    if a.diag_softmax_span or a.diag_guarded_softmax or a.diag_softmax_rowmax != 48:
        run_ref.relax_softmax_span(a.diag_softmax_span or 80, a.diag_guarded_softmax, a.diag_softmax_rowmax)
    nodes = json.loads((a.capture / "frontend-trace.json").read_text())["graphs"]["quantized"]["nodes"]
    nodes, frec = functionalize(nodes)
    byid = {n["id"]: n for n in nodes}
    owner = {r["id"]: n["id"] for n in nodes for r in n.get("results", []) if "id" in r}
    decisions = run_ref.PlanDecisions(a.plan, a.capture, frec["synthetic_of"])
    constants = safetensor_constants(a.capture / "weights.safetensors")
    inputs = capture_inputs(a.capture, nodes, a.inputs)
    dump = json.loads((a.dump / "index.json").read_text())["index"]

    def executor_value(nid):
        vals = [Tensor(np.load(a.dump / e["file"], mmap_mode="r"), e["dtype"]) for e in dump[nid]]
        return vals

    # route the shared evaluator through run_ref's splits / adapters exactly as run_ref.run does
    import atlas_mlir_native.reference_eval.evaluator as E
    original_call, original_unsupported = E._call, E._unsupported

    def call(target, args, kwargs, rules=None):
        if rules and "_split" in rules:
            return run_ref.SPLITS[rules["_split"]](args, kwargs, rules)
        if rules and "_adapter" in rules:
            return run_ref.ADAPTERS[rules["_adapter"]](args, kwargs, rules)
        return original_call(target, args, kwargs, rules)
    E._call = call
    E._unsupported = lambda node: None if node.get("target") in run_ref.ADAPTERS else original_unsupported(node)

    class Rules:
        def node_rules(self, node, base):
            rows = decisions.rows(node["id"])
            key = (node.get("target"), frozenset((r["placement"], r["implementation"]) for r in rows or []
                                                 if not r["implementation"].startswith("source_layout")
                                                 and r["implementation"] != "merlin.dense_buffer_view"))
            if key in run_ref.SPLITS:
                return {**base, "_split": key, "authenticated_placement": True}
            if node.get("target") in run_ref.ADAPTERS:
                return {**decisions.node_rules(node, base), "_adapter": node["target"]}
            return decisions.node_rules(node, base)

    work = [n for n in nodes if n["op"] == "call_function" and n["id"] in dump][a.shard::a.nshards]
    rows, t0 = [], time.time()
    for node in work:
        deps = []
        for r in _refs([node.get("args"), node.get("kwargs")], []):
            d = owner.get(r, r)
            if d not in deps:
                deps.append(d)
        want = executor_value(node["id"])
        if node["target"] == "<built-in function getitem>" and len(deps) == 1 and len(dump.get(deps[0], [])) > 1:
            got = [executor_value(deps[0])[node["args"][1]]]
        else:
            mini, mins = [], {}
            for d in deps:
                dn = byid[d]
                if dn["op"] == "placeholder":
                    mini.append(dn)
                    if dn.get("input_kind") == "USER_INPUT":
                        mins[d] = inputs[d]
                    continue
                vals = executor_value(d)
                if len(vals) != 1:
                    raise SystemExit(f"{node['id']}: multi-result dependency {d} outside getitem")
                mini.append({"id": d, "op": "placeholder", "input_kind": "USER_INPUT", "target": d,
                             "results": dn["results"]})
                mins[d] = vals[0]
            mini += [node, {"id": "<out>", "op": "output", "args": [[{"node_id": node["id"]}]], "kwargs": {}}]
            try:
                res = evaluate(mini, constants, mins, run_ref.base_rules(), decisions=Rules())
                v = res.values[node["id"]]
                got = list(v) if isinstance(v, (list, tuple)) else [v]
            except EvaluationError as e:
                rows.append({"id": node["id"], "target": node["target"], "words": 0, "mismatches": 0,
                             "refused": e.reason})
                continue
        words = sum(w.raw.size for w in want)
        bad = sum(int(np.count_nonzero(np.asarray(g.raw).reshape(w.raw.shape) != w.raw)) for g, w in zip(got, want))
        rows.append({"id": node["id"], "target": node["target"], "words": int(words), "mismatches": bad})
    out = {"shard": a.shard, "nshards": a.nshards, "nodes": len(rows), "words": sum(r["words"] for r in rows),
           "mismatches": sum(r["mismatches"] for r in rows), "refused": [r for r in rows if "refused" in r],
           "seconds": time.time() - t0, "bad": [r for r in rows if r["mismatches"]][:20]}
    a.out.write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k not in ("bad",)}))


if __name__ == "__main__":
    main()
