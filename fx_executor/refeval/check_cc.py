"""Parallel per-unit check of the executor against STOCK atlascc-20261128 reference_eval (run_ref_cc.py's setup).

Runs under the atlascc-20261128 install's Python. Nothing here supplies arithmetic or patches the reference: every
value is computed by an unmodified `reference_eval.evaluate` call, with the deployment's own capture, the same
decisions object run_ref_cc.py uses (SelectionOnlyDecisions over the selected plan, or SelectedDecisions), the same
target-rules.json and the stock capture_inputs / safetensor_constants. Only the graph handed to `evaluate` differs:
the source graph is cut into units at node boundaries, and each unit is evaluated on the executor's values of its
inputs (fx_executor.dump_all --program cc1128).

Units (each node of the source graph is in exactly one; every node inside a unit is the unmodified source node):
  * input-free cone: every node the evaluator proves reads no user input, parameter or buffer (compile-time
    constants: the attention-mask nodes), evaluated together from their real sources, so `input_free` is derived
    by the evaluator exactly as in the full graph;
  * a RoPE buffer: empty_like + the slice views + the copy_s into them (evaluated with the buffer read by the
    unit's output, so the "fully written" check fires); compared with the executor's functionalized `E~cat`;
  * an in-place op (add_, detach_) with its producer (stock admits in-place ops only on a computed value in the
    same node list that no other node reads);
  * a multi-result producer (quantize_act, split) with its getitems;
  * every other node alone (including _assert_tensor_metadata, which has no words but can refuse).
A unit's inputs are placeholders: the source's own placeholders (weights from weights.safetensors, phase inputs
from capture_inputs) or, for a computed dependency, a USER_INPUT placeholder carrying the executor's words and the
source node's own id and result specs (evaluate's _bind checks dtype and shape against the source).

Induction: if the executor's phase inputs are the reference's inputs (sha256 checked), and every unit's stock output
on the executor's values of its inputs equals the executor's values byte for byte, then the free-running stock run
computes the same words at every node (source order), provided the full graph is admitted structurally: strides,
contiguity, single readers of in-place producers, buffer writes and placements are checked by the `audit`
subcommand (stock coverage.audit over the full graph). The rules each unit's nodes are evaluated under are recorded
and compared with the full-graph audit's (same decisions, same input_free flags).

usage:
  check_cc.py audit DEPLOY OUT_DIR [--inputs NPZ] [--selection-only RULES] [--app APP]
  check_cc.py check DEPLOY DUMP OUT_DIR [--inputs NPZ] [--selection-only RULES] [--app APP] [--workers N]
                    [--audit-routes routes.json] [--exec-routes routes.json] [--ref FREE_RUN_DIR]
                    [--heavy-cap N] [--only-units K] [--neg-flip NODE] [--neg-drop NODE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_ref_cc import SelectionOnlyDecisions  # noqa: E402  (the same class the running references use)
from atlas_mlir_native.reference_eval import EvaluationError, Tensor, evaluate  # noqa: E402
from atlas_mlir_native.reference_eval import evaluator as E  # noqa: E402
from atlas_mlir_native.reference_eval.decisions import SelectedDecisions  # noqa: E402
from atlas_mlir_native.reference_eval.source_io import (capture_inputs, capture_sources, digest,  # noqa: E402
                                                       safetensor_constants)

IMPL = Path(E.__file__).parent
CONTRACTIONS = {"atlas.qlinear.default", "atlas.qconv2d.default", "atlas.qk_matmul.default",
                "atlas.pv_matmul.default"}
GETITEM = "<built-in function getitem>"


def impl_hashes():
    return {p.name: digest(p) for p in sorted(IMPL.glob("*.py"))}


def sha(raw):
    return hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()


# --------------------------------------------------------------------------------------------- reference setup
class Setup:
    """What run_ref_cc.run builds before `evaluate`, plus a recorder of every node's rules (run_ref_cc's own)."""

    def __init__(self, deploy: Path, inputs_npz, selection_only=None, app=None):
        capture = deploy / "capture"
        app = Path(app) if app else deploy / "compiled" / "application"
        self.receipt = digest(capture / "capture_receipt.json")
        self.root, self.nodes, self.auth = capture_sources(capture, receipt_sha256=self.receipt)
        if selection_only:
            self.rules = json.loads(Path(selection_only).read_text())
            self.decisions = SelectionOnlyDecisions(app, self.root, self.receipt)
        else:
            self.rules = json.loads((deploy / "target-rules.json").read_text())
            self.decisions = SelectedDecisions(app, digest(app / "manifest.json"), self.root, self.receipt)
        self.constants = safetensor_constants(self.root / "weights.safetensors")
        self.inputs = capture_inputs(self.root, self.nodes, inputs_npz)
        self.record = {"deploy": str(deploy), "application": str(app), "capture_receipt_sha256": self.receipt,
                       "target_rules_sha256": digest(Path(selection_only) if selection_only else
                                                     deploy / "target-rules.json"),
                       "decisions": "selection-only" if selection_only else "SelectedDecisions",
                       "inputs": str(inputs_npz) if inputs_npz else "capture", "nodes": len(self.nodes),
                       "input_sha256": {k: sha(v.raw) for k, v in self.inputs.items()}}
        self.routes = {}
        original = self.decisions.node_rules

        def node_rules(node, base, **kw):           # run_ref_cc.run's recorder, verbatim fields
            try:
                rules = original(node, base, **kw)
            except ValueError as error:
                self.routes[node["id"]] = {"error": str(error), "target": node.get("target")}
                raise
            self.routes[node["id"]] = {
                "target": node.get("target"), "execution": rules.get("execution"),
                "selected_routes": rules.get("selected_routes"), "softmax": rules.get("softmax"),
                "stages": bool(rules.get("numerical_stages")),
                "stage_routes": [[st.get("implementation"), st.get("placement")] for st in
                                 (rules.get("numerical_stages") or {}).get("stages", [])] or None,
                "input_free": bool(kw.get("input_free"))}
            return rules
        self.decisions.node_rules = node_rules


# --------------------------------------------------------------------------------------------- graph structure
class Graph:
    def __init__(self, nodes):
        self.nodes = nodes
        self.byid = {n["id"]: n for n in nodes}
        self.order = {n["id"]: i for i, n in enumerate(nodes)}
        self.owner = {}
        for n in nodes:
            self.owner[n["id"]] = n["id"]
            for r in n.get("results", []):
                if "id" in r:
                    self.owner[r["id"]] = n["id"]
        self.deps = {n["id"]: list(dict.fromkeys(self.owner.get(r, r) for r in
                                                 E._references([n.get("args", []), n.get("kwargs", {})])))
                     for n in nodes}
        # input-free, as evaluator._walk derives it (cross-checked against the audit's recorded flags)
        self.free = set()
        for n in nodes:
            if n["op"] == "placeholder":
                if n.get("input_kind") == "CONSTANT_TENSOR":
                    self.free.add(n["id"])
            elif (n["op"] == "call_function" and not E._writes(n.get("target")) and not E._unrepeatable(n.get("target"))
                  and all(d in self.free for d in self.deps[n["id"]])):
                self.free.add(n["id"])

    def units(self):
        calls = [n for n in self.nodes if n["op"] == "call_function"]
        parent = {n["id"]: n["id"] for n in calls}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            if a not in parent or b not in parent:
                raise ValueError(f"unit join outside call nodes: {a} {b}")
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb, key=self.order.get)] = min(ra, rb, key=self.order.get)

        self.buffer_of = {}                         # slice / copy_ node -> its empty_like
        anchor = None
        for n in calls:
            nid, t = n["id"], n["target"]
            if t == GETITEM:
                union(nid, self.owner[E._references(n["args"][0]).__next__()])
            elif t == "aten.copy_.default":
                d = self.owner[next(E._references(n["args"][0]))]
                chain = [nid]
                while self.byid[d].get("target") in E._VIEW_OPS:
                    chain.append(d)
                    d = self.owner[next(E._references(self.byid[d]["args"][0]))]
                if self.byid[d].get("target") != "aten.empty_like.default":
                    raise ValueError(f"copy_ {nid} does not write into an empty_like buffer")
                for c in chain:
                    union(c, d)
                    self.buffer_of[c] = d
            elif E._out_of_place(t):
                union(nid, self.owner[next(E._references(n["args"][0]))])
            if nid in self.free:
                anchor = anchor or nid
                union(nid, anchor)
            for r in E._references([n.get("args", []), n.get("kwargs", {})]):
                d = self.owner.get(r, r)
                if d in parent and len(self.byid[d].get("results", [])) > 1 and t != GETITEM:
                    union(nid, d)
        groups = defaultdict(list)
        for n in calls:
            groups[find(n["id"])].append(n["id"])
        return sorted(groups.values(), key=lambda g: self.order[g[0]])


def unit_cost(graph, members):
    """(MACs of its contractions, result words, estimated peak bytes of the MXU emulation)."""
    macs = words = peak = 0
    for m in members:
        n = graph.byid[m]
        out = sum(int(np.prod(r.get("shape") or [1])) for r in n.get("results", []) if r.get("shape") is not None)
        words += out
        if n["target"] in CONTRACTIONS:
            a = graph.byid[graph.deps[m][0]]["results"]
            k = a[0]["shape"][-1] if a and a[0].get("shape") else 1
            macs += out * k
            peak = max(peak, out * 8 * 3 * 33)     # _inner_chunk keeps 32 products (3 int64 arrays each) + acc
    return macs, words, peak


# --------------------------------------------------------------------------------------------- worker state
G = {}          # filled in the parent before the workers fork


def dump_entries(nid):
    """The executor's tensors for a node id (list of (raw, logical dtype)), or None."""
    entries = G["dump"].get(nid)
    if entries is None:
        return None
    out = []
    for e in entries:
        raw = np.load(G["dump_dir"] / e["file"])
        if list(raw.shape) != e["shape"]:
            raise ValueError(f"dump {nid}: file shape {raw.shape} != index {e['shape']}")
        if nid == G.get("neg_flip"):                      # NEGATIVE CONTROL: one flipped bit in the last word
            raw = raw.copy()
            raw.reshape(-1)[-1] ^= 1
        out.append((raw, e["dtype"]))
    return out


def exec_key(nid):
    """The executor's node for a source node: its functionalized RoPE buffer for an empty_like."""
    return nid + "~cat" if G["graph"].byid[nid].get("target") == "aten.empty_like.default" else nid


def compare(value, want):
    """Strict: same result count, logical dtype, shape, storage dtype; -> (words, mismatches, problem, first)."""
    got = [value] if isinstance(value, Tensor) else list(value) if isinstance(value, (tuple, list)) else [value]
    if len(got) != len(want):
        return 0, 0, f"result count {len(got)} != {len(want)}", None
    words = bad = 0
    first = None
    for i, (g, (w, wd)) in enumerate(zip(got, want)):
        if not isinstance(g, Tensor):
            return words, bad, f"result {i} is {type(g).__name__}, not a Tensor", first
        gr = np.asarray(g.raw)
        if g.dtype != E._dtype(wd) or gr.shape != w.shape or gr.dtype != w.dtype:
            return words, bad, f"result {i}: {g.dtype}/{gr.shape}/{gr.dtype} != {wd}/{w.shape}/{w.dtype}", first
        diff = gr != w
        n = int(np.count_nonzero(diff))
        if n and first is None:
            k = int(np.flatnonzero(diff.reshape(-1))[0])
            first = {"result": i, "flat_index": k, "index": [int(x) for x in np.unravel_index(k, w.shape)],
                     "reference": hex(int(gr.reshape(-1)[k])), "other": hex(int(w.reshape(-1)[k])),
                     "mismatched_words": n, "words": int(w.size)}
        words += int(w.size)
        bad += n
    return words, bad, None, first


_REF = {}


def ref_entries(nid):
    if "npz" not in _REF:                                  # one handle per process (opened after the fork)
        _REF["npz"] = np.load(G["ref_dir"] / "values.npz")
    e = G["ref_index"].get(nid)
    if e is None:
        return None
    es = [e] if "key" in e else e["keys"]
    return [(_REF["npz"][x["key"]].reshape(x["shape"]), x["dtype"]) for x in es]


def run_unit(ui):
    graph, setup = G["graph"], G["setup"]
    members = G["units"][ui]
    mset = set(members)
    t0 = time.time()
    row = {"unit": ui, "first": members[0], "size": len(members),
           "targets": dict(Counter(graph.byid[m]["target"] for m in members)), "problems": [], "words": 0,
           "mismatches": 0, "compared": [], "covered_by_buffer": [], "first_bad": None}
    try:
        ext = []
        for m in members:
            for d in graph.deps[m]:
                if d not in mset and d not in ext:
                    ext.append(d)
        ext.sort(key=graph.order.get)
        mini, unit_inputs = [], {}
        for d in ext:
            dn = graph.byid[d]
            if dn["op"] == "placeholder":
                mini.append(dn)                            # the source's own placeholder (weights, phase inputs)
                if dn.get("input_kind") == "USER_INPUT":
                    unit_inputs[d] = setup.inputs[d]
                continue
            if len(dn.get("results", [])) != 1:
                row["problems"].append(f"multi-result dependency {d} outside its unit")
                return row
            vals = dump_entries(exec_key(d))
            if vals is None:
                row["problems"].append(f"executor value missing for dependency {d} ({exec_key(d)})")
                return row
            if len(vals) != 1:
                row["problems"].append(f"executor value of dependency {d} has {len(vals)} tensors")
                return row
            mini.append({"id": d, "op": "placeholder", "input_kind": "USER_INPUT", "target": d,
                         "results": dn["results"]})
            unit_inputs[d] = Tensor(vals[0][0], vals[0][1])
        mini += [graph.byid[m] for m in members]
        # The unit's output reads its values (so a RoPE buffer's "fully written" check fires), except an in-place
        # op's producer: stock admits the in-place op only when it is that producer's single reader.
        producers = {graph.owner[next(E._references(graph.byid[m]["args"][0]))] for m in members
                     if E._out_of_place(graph.byid[m]["target"]) and graph.byid[m]["target"] != "aten.copy_.default"}
        mini.append({"id": "<unit-output>", "op": "output", "kwargs": {},
                     "args": [[{"node_id": m} for m in members if graph.byid[m].get("results") and m not in producers]]})
        observed, stamps = {}, {}
        last = [time.time()]

        def observer(node, value):
            now = time.time()
            if node["id"] in mset:
                stamps[node["id"]] = now - last[0]
                if isinstance(value, Tensor):
                    observed[node["id"]] = value.dtype, np.array(value.raw, copy=True, order="C")
                elif isinstance(value, (tuple, list)) and value and all(isinstance(v, Tensor) for v in value):
                    observed[node["id"]] = [(v.dtype, np.array(v.raw, copy=True, order="C")) for v in value]
            last[0] = now
        setup.routes.clear()
        try:
            res = evaluate(mini, setup.constants, unit_inputs, setup.rules, observer=observer,
                           decisions=setup.decisions)
        except EvaluationError as error:
            row["problems"].append(f"REFUSED at {error.node_id} ({error.target}): {error.reason}")
            row["refused"] = {"node_id": error.node_id, "target": error.target, "reason": error.reason}
            return row
        row["node_seconds"] = {m: round(stamps.get(m, 0.0), 4) for m in members}
        # rules: the same as the full graph's (audit), node by node
        if G.get("audit_routes") is not None:
            for m in members:
                if m in setup.routes and not same_rules(setup.routes[m], G["audit_routes"].get(m)):
                    row["problems"].append(f"rules of {m} differ from the full-graph audit: {setup.routes[m]} "
                                           f"vs {G['audit_routes'].get(m)}")
        row["routes"] = dict(setup.routes)
        for m in members:
            n = graph.byid[m]
            value = res.values[m]
            if n["target"] == "aten.empty_like.default":
                value = res.values[m]                      # the buffer after every copy_ of the unit
            elif m in graph.buffer_of:
                row["covered_by_buffer"].append(m)
                continue
            if value is None:                              # _assert_tensor_metadata: evaluated, no words
                row.setdefault("none_valued", []).append(m)
                continue
            want = dump_entries(exec_key(m))
            if want is None:
                row["problems"].append(f"executor value missing for {m} ({exec_key(m)})")
                continue
            words, bad, problem, first = compare(value, want)
            row["compared"].append(m)
            row["words"] += words
            row["mismatches"] += bad
            if problem:
                row["problems"].append(f"{m}: {problem}")
            if first and row["first_bad"] is None:
                row["first_bad"] = {"node": m, "target": n["target"], **first}
        if G.get("ref_dir") is not None:               # the free-running reference, entry for entry (as observed)
            rw = rb = 0
            rfirst = None
            rcompared = []
            for m in members:
                want = ref_entries(m)
                if want is None:
                    continue
                got = observed.get(m)
                if got is None:
                    row["problems"].append(f"free-run reference has {m}, the unit observed no tensor")
                    continue
                got_t = (Tensor(got[1], got[0]) if isinstance(got, tuple) else [Tensor(r, d) for d, r in got])
                words, bad, problem, first = compare(got_t, want)
                rcompared.append(m)
                rw += words
                rb += bad
                if problem:
                    row["problems"].append(f"vs free run {m}: {problem}")
                if first and rfirst is None:
                    rfirst = {"node": m, **first}
            row.update(ref_words=rw, ref_mismatches=rb, ref_first_bad=rfirst, ref_compared=rcompared)
        return row
    except Exception as error:  # noqa: BLE001 - a crash is a failure, reported
        row["problems"].append(f"CRASH {type(error).__name__}: {error}\n{traceback.format_exc()}")
        return row
    finally:
        row["seconds"] = round(time.time() - t0, 3)
        row["pid"] = os.getpid()


def same_rules(mine, full):
    """A unit's recorded rules vs the full graph's. A free run recorded by an earlier run_ref_cc (frame 030's) has
    'split' (always None) in place of 'stages'/'stage_routes'; the fields both recorders have must be equal."""
    if full is None:
        return False
    keys = set(mine) & set(full)
    if not {"target", "execution", "selected_routes", "softmax", "input_free"} <= keys and "error" not in keys:
        return False
    return all(mine[k] == full[k] for k in keys)


def worker_finish(_):
    G["setup"].decisions.verify()
    return os.getpid()


# --------------------------------------------------------------------------------------------- subcommands
def cmd_audit(a):
    from atlas_mlir_native.reference_eval.coverage import audit
    t0 = time.time()
    hashes = impl_hashes()
    setup = Setup(a.deploy, a.inputs, a.selection_only, a.app)
    graph = Graph(setup.nodes)
    report = audit(setup.nodes, setup.constants, setup.inputs, setup.rules, decisions=setup.decisions)
    setup.decisions.verify()
    recorded_free = {k for k, v in setup.routes.items() if v.get("input_free")}
    calls_routed = {k for k in setup.routes}
    static_free = {k for k in graph.free if graph.byid[k]["op"] == "call_function"}
    free_mismatch = sorted((recorded_free ^ static_free) & calls_routed)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "routes.json").write_text(json.dumps(setup.routes, indent=0))
    (a.out / "audit.json").write_text(json.dumps(report, indent=0))
    summary = {**{k: v for k, v in setup.record.items()}, "seconds": time.time() - t0,
               "audit": {k: report[k] for k in ("nodes", "covered", "refused", "missing_rules", "rules")},
               "refusal_groups": [{k: g[k] for k in ("kind", "target", "reason", "value_dependent", "count")}
                                  | {"nodes": g["nodes"][:5]} for g in report["groups"]],
               "input_free_recorded": len(recorded_free), "input_free_static_calls": len(static_free),
               "input_free_static_vs_recorded_mismatch": free_mismatch,
               "compile_time_constants": sorted(k for k, v in setup.decisions.record["applied"].items()
                                                if "compile_time_constant" in v),
               "implementation_sha256": hashes, "implementation_unchanged": impl_hashes() == hashes}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("input_sha256", "implementation_sha256",
                                                                   "compile_time_constants")}, indent=1))


def normalize_route(r):
    if r is None:
        return None
    if "error" in r:
        return {"error": r["error"]}
    # the provisional prefix routes record a staged node's 'stages' as its stage-graph keys, without stage_routes
    return {k: r.get(k) for k in ("execution", "selected_routes", "softmax", "stage_routes")
            if k != "stage_routes" or isinstance(r.get("stages"), bool)}


def cmd_check(a):
    t0 = time.time()
    hashes = impl_hashes()
    setup = Setup(a.deploy, a.inputs, a.selection_only, a.app)
    graph = Graph(setup.nodes)
    units = graph.units()
    dump_index = json.loads((a.dump / "index.json").read_text())
    dump = dict(dump_index["index"])
    if a.neg_drop:
        dump.pop(a.neg_drop)                                # NEGATIVE CONTROL: an executor value missing
    heavy = [unit_cost(graph, u)[2] > a.heavy_bytes for u in units]
    G.update(setup=setup, graph=graph, units=units, dump=dump, dump_dir=a.dump, heavy=heavy, neg_flip=a.neg_flip)
    if a.audit_routes:
        G["audit_routes"] = json.loads(a.audit_routes.read_text())
    if a.ref:
        G["ref_dir"] = a.ref
        G["ref_index"] = json.loads((a.ref / "index.json").read_text())
    if not a.resummarize:
        a.out.mkdir(parents=True, exist_ok=False)
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    order = sorted(range(len(units)), key=lambda i: unit_cost(graph, units[i])[:2], reverse=True)
    if a.only_units:
        order = order[:a.only_units]
    rows = []
    if a.resummarize:
        return resummarize(a, setup, graph, units, dump_index, t0, hashes)
    log = (a.out / "units.jsonl").open("w")
    if a.resume:
        # rows an interrupted run of the same graph finished (same unit index and first node), kept as they are
        for line in (a.resume / "units.jsonl").open():
            r = json.loads(line)
            if r["unit"] < len(units) and r["first"] == units[r["unit"]][0] and r["size"] == len(units[r["unit"]]) \
                    and not any(p.startswith("CRASH") for p in r["problems"]) and r["unit"] in order:
                r["resumed_from"] = str(a.resume)
                rows.append(r)
                order.remove(r["unit"])
                log.write(json.dumps(r) + "\n")
        log.flush()
        print(f"resumed {len(rows)} units from {a.resume}", flush=True)
    print(f"{len(units)} units, {len(order)} to run, {sum(heavy)} heavy (cap {a.heavy_cap}), "
          f"{a.workers} workers; setup {time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as pool:
        pending, inflight = list(order), {}
        while pending or inflight:
            # largest first; a unit with a big MXU emulation only while fewer than heavy_cap of them run
            while pending and len(inflight) < a.workers:
                running_heavy = sum(heavy[u] for u in inflight.values())
                pick = next((u for u in pending if not heavy[u] or running_heavy < a.heavy_cap), None)
                if pick is None:
                    break
                pending.remove(pick)
                inflight[pool.submit(run_unit, pick)] = pick
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for f in done:
                del inflight[f]
                row = f.result()
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if row["problems"] or row["mismatches"] or row.get("ref_mismatches"):
                    print("PROBLEM", row["unit"], row["first"], row["problems"][:2], row["first_bad"],
                          row.get("ref_first_bad"), flush=True)
                if len(rows) % 200 == 0:
                    print(f"{len(rows)}/{len(order)} units, {time.time() - t1:.0f}s, "
                          f"words {sum(r['words'] for r in rows):,} mismatches {sum(r['mismatches'] for r in rows)}",
                          flush=True)
        verified = set(pool.map(worker_finish, range(4 * a.workers)))
    log.close()
    wall = time.time() - t1
    setup.decisions.verify()
    return summarize(a, setup, graph, units, rows, dump_index, wall, t0, hashes, verified, "summary.json")


def resummarize(a, setup, graph, units, dump_index, t0, hashes):
    """Re-account an earlier run's units.jsonl, with the rules comparison of same_rules (an earlier version
    compared the recorded rules dicts verbatim, which a free run recorded by an earlier run_ref_cc fails on its
    field names alone). Every other check is recomputed from the recorded rows."""
    rows = [json.loads(line) for line in (a.out / "units.jsonl").open()]
    prior = json.loads((a.out / "summary.json").read_text()) if (a.out / "summary.json").is_file() else {}
    for r in rows:
        r["problems"] = [p for p in r["problems"] if not p.startswith("rules of ")]
        if G.get("audit_routes") is not None:
            for m, v in r.get("routes", {}).items():
                if not same_rules(v, G["audit_routes"].get(m)):
                    r["problems"].append(f"rules of {m} differ from the full-graph audit: {v} vs "
                                         f"{G['audit_routes'].get(m)}")
    return summarize(a, setup, graph, units, rows, dump_index, prior.get("wall_seconds"), t0, hashes,
                     set(range(prior.get("worker_processes_verified_decisions", 0))), "summary-resummarized.json")


def summarize(a, setup, graph, units, rows, dump_index, wall, t0, hashes, verified, name):
    dump = G["dump"]

    # ---- global accounting
    calls = [n for n in setup.nodes if n["op"] == "call_function"]
    in_units = Counter(m for u in units for m in u)
    ran = {r["unit"] for r in rows}
    compared = Counter(m for r in rows for m in r["compared"])
    by_buffer = {m for r in rows for m in r["covered_by_buffer"]}
    none_valued = {m for r in rows for m in r.get("none_valued", [])}
    value_nodes = [n["id"] for n in calls if n["id"] not in none_valued]
    full = not a.only_units
    not_compared = [m for m in value_nodes if m not in compared and m not in by_buffer] if full else []
    used_exec = {exec_key(m) for m in compared}
    unused_exec = sorted(k for k in dump_index["index"] if k not in used_exec)
    synthetic = dump_index.get("synthetic_of", {})
    unexplained_unused = [k for k in unused_exec if not (k in synthetic and k.endswith("~add"))]
    base = {nid: (setup.record["input_sha256"].get(nid), dump_index.get("input_sha256", {}).get(nid))
            for nid in set(setup.record["input_sha256"]) | set(dump_index.get("input_sha256", {}))}
    base_ok = bool(base) and all(x == y and x is not None for x, y in base.values())
    route_diff = []
    recorded = {k: v for r in rows for k, v in r.get("routes", {}).items()}
    if a.exec_routes:
        ex_routes = json.loads(a.exec_routes.read_text())
        for k, v in recorded.items():
            mine, theirs = normalize_route(v), normalize_route(ex_routes.get(k))
            if theirs is None or any(mine.get(f) != theirs.get(f) for f in set(mine) & set(theirs)) \
                    or not {"execution", "selected_routes"} <= set(mine) & set(theirs) and "error" not in mine:
                route_diff.append({"node": k, "reference": v, "executor": ex_routes.get(k)})
    audit_missing = []
    if G.get("audit_routes") is not None:
        audit_missing = sorted(set(G["audit_routes"]) - set(recorded)) if full else []
    problems = [r for r in rows if r["problems"]]
    bad_rows = sorted((r for r in rows if r["mismatches"]), key=lambda r: graph.order[r["first_bad"]["node"]])
    per_target = defaultdict(lambda: {"nodes": 0, "seconds": 0.0})
    for r in rows:
        for m, s in r.get("node_seconds", {}).items():
            t = graph.byid[m]["target"]
            per_target[t]["nodes"] += 1
            per_target[t]["seconds"] += s
    slowest = sorted(((s, m) for r in rows for m, s in r.get("node_seconds", {}).items()), reverse=True)[:25]
    out = {
        "mode": "NEGATIVE CONTROL" if (a.neg_flip or a.neg_drop) else "check",
        "negative_control": {"flip": a.neg_flip, "drop": a.neg_drop} if (a.neg_flip or a.neg_drop) else None,
        **{k: v for k, v in setup.record.items() if k != "input_sha256"},
        "dump": str(a.dump), "dump_program": dump_index.get("program"), "dump_diagnostic": dump_index.get("diagnostic"),
        "dump_relaxed": dump_index.get("relaxed"), "exec_routes": str(a.exec_routes) if a.exec_routes else None,
        "induction_base_inputs_equal": base_ok, "inputs": {k: {"reference": x, "executor": y} for k, (x, y) in base.items()},
        "units": len(units), "units_run": len(rows), "only_units": a.only_units,
        "call_nodes": len(calls), "call_nodes_in_exactly_one_unit": all(in_units[n["id"]] == 1 for n in calls)
        and len(in_units) == len(calls),
        "nodes_compared": sum(compared.values()), "nodes_compared_twice": [m for m, c in compared.items() if c > 1],
        "buffer_views_and_copies_covered_by_buffer": len(by_buffer), "evaluated_without_words": len(none_valued),
        "value_nodes_not_compared": not_compared, "executor_values_unused": len(unused_exec),
        "executor_values_unused_unexplained": unexplained_unused,
        "words_compared": sum(r["words"] for r in rows), "mismatched_words": sum(r["mismatches"] for r in rows),
        "units_with_mismatch": len(bad_rows), "units_with_problems": len(problems),
        "first_bad": bad_rows[0]["first_bad"] if bad_rows else None,
        "problems_sample": [{"unit": r["unit"], "first": r["first"], "problems": r["problems"][:3]}
                            for r in sorted(problems, key=lambda r: graph.order[r["first"]])[:10]],
        "routes_recorded": len(recorded), "routes_vs_executor_differ": route_diff[:20],
        "routes_vs_executor_differ_count": len(route_diff), "audit_routes_not_recorded": audit_missing[:20],
        "workers": a.workers, "heavy_cap": a.heavy_cap, "wall_seconds": wall, "total_seconds": time.time() - t0,
        "cpu_seconds_in_units": sum(r["seconds"] for r in rows), "worker_processes_verified_decisions": len(verified),
        "per_target_seconds": dict(sorted(((k, {"nodes": v["nodes"], "seconds": round(v["seconds"], 1)})
                                           for k, v in per_target.items()), key=lambda kv: -kv[1]["seconds"])),
        "slowest_nodes": [{"node": m, "target": graph.byid[m]["target"], "seconds": s} for s, m in slowest],
        "implementation_sha256": hashes, "implementation_unchanged": impl_hashes() == hashes,
    }
    if a.ref:
        ref_compared = Counter(m for r in rows for m in r.get("ref_compared", []))
        ref_calls = [k for k in G["ref_index"] if graph.byid.get(k, {}).get("op") == "call_function"]
        ref_ph = [k for k in G["ref_index"] if graph.byid.get(k, {}).get("op") == "placeholder"]
        ph_bad = ph_words = 0
        for k in ref_ph:                                   # the free run's placeholders: stock-loaded words
            n = graph.byid[k]
            v = setup.inputs[k] if n.get("input_kind") == "USER_INPUT" else E._input(n, setup.constants, {})
            w, b, p, _ = compare(v, ref_entries(k))
            ph_words += w
            ph_bad += b + (1 if p else 0)
        expected = None
        if (a.ref / "expected.npz").is_file():           # the free run's outputs vs the executor's output nodes
            outn = next(n for n in setup.nodes if n["op"] == "output")
            refs = [graph.owner.get(r, r) for r in E._references(outn["args"][0])]
            exp = np.load(a.ref / "expected.npz")
            ebad = ewords = 0
            for i, nid in enumerate(refs):
                got = dump_entries(exec_key(nid))
                w = exp[f"output_{i}"]
                ewords += w.size
                ebad += int(np.count_nonzero(got[0][0].reshape(w.shape) != w)) if got and got[0][0].size == w.size \
                    else w.size
            expected = {"outputs": len(refs), "words": int(ewords), "mismatched_words": int(ebad)}
        out["free_run"] = {
            "dir": str(a.ref), "status": json.loads((a.ref / "record.json").read_text()).get("status"),
            "entries": len(G["ref_index"]), "call_entries": len(ref_calls),
            "call_entries_compared": sum(1 for k in ref_calls if ref_compared[k] == 1),
            "call_entries_not_compared": [k for k in ref_calls if ref_compared[k] != 1][:20] if full else None,
            "words_compared": sum(r.get("ref_words", 0) for r in rows),
            "mismatched_words": sum(r.get("ref_mismatches", 0) for r in rows),
            "first_bad": min((r["ref_first_bad"] for r in rows if r.get("ref_first_bad")),
                             key=lambda f: graph.order[f["node"]], default=None),
            "placeholder_entries": len(ref_ph), "placeholder_words": ph_words, "placeholder_mismatches": ph_bad,
            "expected_vs_executor_outputs": expected}
    ok = (base_ok and out["call_nodes_in_exactly_one_unit"] and not out["mismatched_words"] and not problems
          and not not_compared and not unexplained_unused and not out["nodes_compared_twice"] and full
          and out["implementation_unchanged"] and not route_diff and not audit_missing)
    if a.ref:
        fr = out["free_run"]
        ok = ok and not fr["mismatched_words"] and fr["call_entries_compared"] == fr["call_entries"] \
            and not fr["placeholder_mismatches"] and (fr["expected_vs_executor_outputs"] or {}).get("mismatched_words", 0) == 0
    out["ok"] = bool(ok)
    out["resummarized"] = name != "summary.json"
    (a.out / name).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_target_seconds", "slowest_nodes",
                                                                 "implementation_sha256", "inputs")}, indent=1))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "check"):
        p = sub.add_parser(name)
        p.add_argument("deploy", type=Path)
        if name == "check":
            p.add_argument("dump", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--inputs", type=Path)
        p.add_argument("--selection-only", metavar="TARGET_RULES_JSON")
        p.add_argument("--app", type=Path)
        if name == "check":
            p.add_argument("--workers", type=int, default=12)
            p.add_argument("--audit-routes", type=Path)
            p.add_argument("--exec-routes", type=Path)
            p.add_argument("--ref", type=Path, help="a free-running run_ref_cc output to compare entry for entry")
            p.add_argument("--heavy-cap", type=int, default=4, help="units with a big MXU emulation at once")
            p.add_argument("--heavy-bytes", type=float, default=4e9)
            p.add_argument("--only-units", type=int, help="the K most expensive units only (profiling)")
            p.add_argument("--neg-flip", help="NEGATIVE CONTROL: flip one bit of this node's executor value")
            p.add_argument("--neg-drop", help="NEGATIVE CONTROL: drop this node's executor value")
            p.add_argument("--resume", type=Path, help="keep the finished units of an interrupted run's OUT dir")
            p.add_argument("--resummarize", action="store_true",
                           help="re-account OUT/units.jsonl of an earlier run (writes summary-resummarized.json)")
    a = ap.parse_args()
    if a.cmd == "audit":
        cmd_audit(a)
        return 0
    return cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
