"""Evaluate single nodes with reference_eval (same decisions, splits and diagnostic relaxations as run_ref.py) on
the executor's own argument values (fx_executor.dump_nodes) and compare results word for word.
usage (atlasc Python): python check_nodes.py CAPTURE PLAN_DIR DUMP_DIR [--diag-softmax-span N] [--diag-guarded-softmax]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import run_ref  # noqa: E402
from atlas_mlir_native.reference_eval import Tensor  # noqa: E402
import atlas_mlir_native.reference_eval.evaluator as E  # noqa: E402
from fx_executor.functionalize import functionalize  # noqa: E402


def decode(v, arrays):
    if isinstance(v, dict) and "__tensor__" in v:
        return Tensor(arrays[v["__tensor__"]], v["dtype"])
    if isinstance(v, list):
        return [decode(x, arrays) for x in v]
    if isinstance(v, dict):
        return {k: decode(x, arrays) for k, x in v.items()}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("plan", type=Path)
    ap.add_argument("dump", type=Path)
    ap.add_argument("--diag-softmax-span", type=int)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0)
    a = ap.parse_args()
    if a.diag_softmax_span or a.diag_guarded_softmax or a.diag_softmax_rowmax != 48:
        run_ref.relax_softmax_span(a.diag_softmax_span or 80, a.diag_guarded_softmax, a.diag_softmax_rowmax)
    nodes = json.loads((a.capture / "frontend-trace.json").read_text())["graphs"]["quantized"]["nodes"]
    nodes, frec = functionalize(nodes)
    decisions = run_ref.PlanDecisions(a.plan, a.capture, frec["synthetic_of"])
    dump = json.loads((a.dump / "nodes.json").read_text())
    arrays = dict(np.load(a.dump / "arrays.npz"))
    base = run_ref.base_rules()
    original_call = E._call
    out = {}
    for nid, rec in dump["nodes"].items():
        node = dump["specs"][nid]
        rows = decisions.rows(nid)
        key = (node.get("target"), frozenset((r["placement"], r["implementation"]) for r in rows or []
                                             if not r["implementation"].startswith("source_layout")
                                             and r["implementation"] != "merlin.dense_buffer_view"))
        args, kwargs = decode(rec["args"], arrays), decode(rec["kwargs"], arrays)
        if key in run_ref.SPLITS:
            value = run_ref.SPLITS[key](args, kwargs, {**base, "authenticated_placement": True})
            how = "split"
        elif node.get("target") in run_ref.ADAPTERS:
            value = run_ref.ADAPTERS[node["target"]](args, kwargs, decisions.node_rules(node, base))
            how = "adapter"
        else:
            value = original_call(node["target"], args, kwargs, decisions.node_rules(node, base))
            how = "reference_eval"
        want = decode(rec["result"], arrays)
        got = list(value) if isinstance(value, (list, tuple)) else [value]
        want = want if isinstance(want, list) else [want]
        words = sum(w.raw.size for w in want)
        bad = sum(int(np.count_nonzero(np.asarray(g.raw).reshape(w.raw.shape) != w.raw)) for g, w in zip(got, want))
        out[nid] = {"target": node["target"], "via": how, "words": words, "mismatches": bad, "relaxed": rec["relaxed"]}
        print(nid, json.dumps(out[nid]), flush=True)
    (a.dump / "check.json").write_text(json.dumps({"diagnostic": dump["diagnostic"], "nodes": out}, indent=1))


if __name__ == "__main__":
    main()
