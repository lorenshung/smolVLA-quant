"""Byte comparison of the executor against reference_eval dumps (fx_executor/refeval/run_ref.py), zero tolerance.

  isolated  every node computed from reference_eval's own values of its inputs (teacher-forced): rung (a), and it
            names a bad node without cascade
  run       the executor free-running from the phase inputs; every node compared as it is produced; the first
            differing node is named. --stop-after NODE limits the run (one transformer layer = rung (b)).

Words: BF16 / F32 / int words of every tensor result, including both outputs of quantize_act. A reference entry
that the executor never produced (or a shape/dtype difference) counts as a failure, as does any executor refusal
where reference_eval completed.

usage: python -m fx_executor.verify {isolated,run} CAPTURE REF_DIR OUT.json [--stop-after NODE] [--variant V]
       [--backend cuda|triton]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .bits import from_numpy_raw, to_numpy_raw
from .executor import Executor, NodeError, _resolve


class Reference:
    def __init__(self, ref_dir: Path):
        self.dir = Path(ref_dir)
        self.index = json.loads((self.dir / "index.json").read_text())
        self.values = np.load(self.dir / "values.npz")
        self.record = json.loads((self.dir / "record.json").read_text())

    def entries(self, node_id):
        e = self.index[node_id]
        return [e] if "key" in e else e["keys"]

    def raw_entry(self, e):
        # run_ref at ckpt 01 stored 0-d results as 1-d (np.ascontiguousarray); index.json has the true shape
        return self.values[e["key"]].reshape(e["shape"])


class RefEnv(dict):
    """Lazy env of reference values on the GPU, keyed by node id and result value id."""

    def __init__(self, ref: Reference, nodes, device):
        super().__init__()
        self.ref, self.device = ref, device
        self.owner = {}
        for n in nodes:
            for i, r in enumerate(n.get("results", [])):
                if "id" in r:
                    self.owner[r["id"]] = (n["id"], i, len(n["results"]))

    def _load(self, node_id):
        if node_id not in self.ref.index:
            raise KeyError(node_id)
        vals = [from_numpy_raw(self.ref.raw_entry(e), e["dtype"], self.device) for e in self.ref.entries(node_id)]
        return vals[0] if "key" in self.ref.index[node_id] else tuple(vals)

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self.ref.index or key in self.owner

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        if key in self.ref.index:
            v = self._load(key)
        elif key in self.owner:
            nid, i, n = self.owner[key]
            v = self[nid][i] if n > 1 else self[nid]
        else:
            raise KeyError(key)
        dict.__setitem__(self, key, v)
        return v


def compare(node_id, value, ref: Reference):
    """-> (words, mismatches, problem or None)"""
    if node_id not in ref.index:
        return 0, 0, None
    want = ref.entries(node_id)
    got = list(value) if isinstance(value, (tuple, list)) else [value]
    if len(got) != len(want):
        return 0, 0, f"result count {len(got)} != {len(want)}"
    words = bad = 0
    for g, w in zip(got, want):
        raw = ref.raw_entry(w)
        if not isinstance(g, torch.Tensor):
            return words, bad, "executor result is not a tensor"
        gr = to_numpy_raw(g)
        if list(gr.shape) != w["shape"] or gr.dtype != raw.dtype:
            return words, bad, f"shape/dtype {gr.shape}/{gr.dtype} != {w['shape']}/{raw.dtype}"
        words += raw.size
        bad += int(np.count_nonzero(gr != raw))
    return words, bad, None


def kind(node, routes):
    r = routes.get(node["id"], {})
    route = r.get("split") and ("split:" + "+".join(sorted(x[1] for x in r["split_routes"]))) or \
        "+".join(r.get("selected_routes") or []) or ("layout" if node["op"] == "call_function" else node["op"])
    return f"{node.get('target') if node['op'] == 'call_function' else node['op']} [{route}]"


def split_rows(rows, ex):
    """strict-verified vs diagnostic-only: nodes that needed a relaxed guard and everything depending on them."""
    diag_nodes = ex.downstream(ex.dev.relaxed) if ex.dev.relaxed else set()
    out = {}
    for name, sel in (("strict_verified", lambda r: r["id"] not in diag_nodes),
                      ("diagnostic_only", lambda r: r["id"] in diag_nodes)):
        rs = [r for r in rows if sel(r)]
        out[name] = {"nodes": len(rs), "words": int(sum(r["words"] for r in rs)),
                     "mismatched_words": int(sum(r["bad"] for r in rs))}
    out["relaxed_nodes"] = dict(ex.dev.relaxed)
    return out


def summarize(rows, ref, ex, t0, extra):
    per = defaultdict(lambda: {"nodes": 0, "words": 0, "mismatches": 0})
    first = None
    for r in rows:
        k = per[r["kind"]]
        k["nodes"] += 1
        k["words"] += r["words"]
        k["mismatches"] += r["bad"]
        if first is None and (r["bad"] or r["problem"]):
            first = r
    compared = {r["id"] for r in rows}
    missing = [k for k in ref.index if k not in compared]
    total_words = sum(r["words"] for r in rows)
    total_bad = sum(r["bad"] for r in rows)
    problems = [r for r in rows if r["problem"]]
    out = {"nodes_compared": len(rows), "words_compared": int(total_words), "mismatched_words": int(total_bad),
           "nodes_with_mismatch": sum(1 for r in rows if r["bad"]), "problems": len(problems),
           "reference_entries_not_compared": len(missing), "first_bad": first, "missing_sample": missing[:10],
           "ok": total_bad == 0 and not problems and not missing,
           "seconds": time.time() - t0, "variant": ex.dev.variant, "device_stats": ex.dev.stats,
           "reference": str(ref.dir), "reference_status": ref.record.get("status"),
           "diagnostic_mode": ex.diagnostic or None, "split": split_rows(rows, ex),
           "per_kind": dict(sorted(per.items())), **extra}
    return out


def isolated(ex: Executor, ref: Reference, only=None, supplied=None):
    env = RefEnv(ref, ex.nodes, ex.device)
    rows = []
    from .executor import load_inputs
    inputs = load_inputs(ex.capture, ex.nodes, ex.device, supplied)
    last = max(i for i, n in enumerate(ex.nodes) if n["id"] in ref.index)     # a --stop-after reference ends early
    for node in ex.nodes[:last + 1]:
        if only and node["id"] not in only:
            continue
        if node["op"] == "placeholder":       # weights and phase inputs, as the executor loads them
            words, bad, problem = compare(node["id"], ex.placeholder(node, inputs), ref)
            rows.append({"id": node["id"], "kind": "placeholder", "words": words, "bad": bad, "problem": problem})
            continue
        if node["op"] == "output":
            value = _resolve(node.get("args", []), env)[0]
            words, bad, problem = compare(node["id"], value, ref)
            rows.append({"id": node["id"], "kind": "output", "words": words, "bad": bad, "problem": problem})
            continue
        if node["op"] != "call_function":
            continue
        args = _resolve(node.get("args", []), env)
        kwargs = _resolve(node.get("kwargs", {}), env)
        if node.get("target") == "<built-in function getitem>" and isinstance(node["args"][0], dict):
            args[0] = env[node["args"][0]["node_id"]]
        problem = None
        try:
            value = ex.call(node, args, kwargs)
            words, bad, problem = compare(node["id"], value, ref)
        except Exception as e:  # noqa: BLE001 - every refusal is reported, not hidden
            words, bad, problem = 0, 0, f"{type(e).__name__}: {e}"
        if node["id"] in ref.index or problem:
            rows.append({"id": node["id"], "kind": kind(node, ex.routes), "words": words, "bad": bad, "problem": problem})
    return rows


def free_run(ex: Executor, ref: Reference, stop_after=None, supplied=None):
    rows = []

    def observer(node, value):
        if node["id"] in ref.index:
            words, bad, problem = compare(node["id"], value, ref)
            rows.append({"id": node["id"], "kind": kind(node, ex.routes), "words": words, "bad": bad, "problem": problem})

    error = None
    t = time.time()
    try:
        with torch.no_grad():
            ex.run(observer=observer, stop_after=stop_after, supplied=supplied)
    except NodeError as e:
        error = str(e)
        rows.append({"id": e.node_id, "kind": e.target, "words": 0, "bad": 0, "problem": error})
    return rows, error, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["isolated", "run"])
    ap.add_argument("capture", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--stop-after")
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--variant", default="b97b2f5")
    ap.add_argument("--diag-softmax-span", type=int, default=80, help="DIAGNOSTIC: softmax span bound (atlascc: 80)")
    ap.add_argument("--diag-guarded-softmax", action="store_true", help="DIAGNOSTIC: guarded empty softmax rows")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    ap.add_argument("--program", default="3e52f0fd", choices=["3e52f0fd", "cc1128"],
                    help="which atlascc program the routes come from (cc1128: atlascc-20261128, refeval/run_ref_cc.py)")
    ap.add_argument("--backend", choices=["cuda", "triton"], help="kernel backend (default: $FX_KERNEL_BACKEND or "
                    "device_ops.DEFAULT_BACKEND)")
    a = ap.parse_args()
    t0 = time.time()
    ref = Reference(a.ref)
    ex = Executor(a.capture, a.routes or a.ref / "routes.json", variant=a.variant, softmax_span=a.diag_softmax_span,
                  guarded_softmax=a.diag_guarded_softmax, softmax_rowmax=a.diag_softmax_rowmax, program=a.program,
                  backend=a.backend)
    if ex.diagnostic:
        print("DIAGNOSTIC MODE (not atlascc's admitted domains):", ex.diagnostic, flush=True)
    extra = {"mode": a.mode, "capture": str(a.capture), "program": a.program, "inputs": str(a.inputs) if a.inputs else None}
    if a.mode == "isolated":
        rows = isolated(ex, ref, supplied=a.inputs)
        res = summarize(rows, ref, ex, t0, extra)
    else:
        rows, error, secs = free_run(ex, ref, a.stop_after, a.inputs)
        agreement = None
        if ref.record.get("status") == "REFUSED":
            agreement = bool(error) and rows[-1]["id"] == ref.record.get("node_id")
            if agreement:                    # both refuse at the same node: agreement, not a problem
                rows[-1] = {**rows[-1], "problem": None, "kind": rows[-1]["kind"] + " [both refuse]"}
        if a.stop_after:
            # only the nodes up to the stop point are expected
            order = [n["id"] for n in ex.nodes]
            cut = order.index(a.stop_after)
            ref.index = {k: v for k, v in ref.index.items() if k in set(order[:cut + 1])}
        res = summarize(rows, ref, ex, t0, {**extra, "executor_error": error, "run_seconds": secs,
                                            "stop_after": a.stop_after, "refusal_agreement": agreement,
                                            "reference_refusal": {k: ref.record.get(k) for k in ("node_id", "reason")}
                                            if ref.record.get("status") == "REFUSED" else None})
        if agreement is False:
            res["ok"] = False
    from .device_ops import kernel_backend_info
    res["kernel_backend"] = kernel_backend_info(ex.dev)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_kind"}, indent=1))
    for k, v in res["per_kind"].items():
        print(f"{v['nodes']:5d} {v['words']:11d} {v['mismatches']:8d}  {k}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
