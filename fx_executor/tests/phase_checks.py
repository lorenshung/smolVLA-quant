"""Phase-level checks of the served path (fx_executor.phase_runner.PhaseRunner), zero tolerance.

For one phase and several input sets:
  * eager outputs vs every expected-output file given for the set (reference_eval / atlascc deploy expected.npz:
    output_<i> raw words), word by word;
  * CUDA-graph replay vs eager: one graph captured on the first set, then replayed on every set in order and on the
    first set again (a value baked in at capture would show on the second set or on the return);
  * determinism: each set run `repeats` times eagerly and replayed `repeats` times; sha256 of every output must agree.
The sha256 per set is written so a second process can be compared with the first (cross-process determinism).

usage: python -m fx_executor.tests.phase_checks CONFIG.json OUT.json
CONFIG: {"phase", "capture", "routes", "program" (cc1128), "repeats" (3),
         "sets": [{"name", "inputs" (npz with input_NNN, or null = the capture's inputs), "expected": [npz, ...]}]}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fx_executor.bits import to_numpy_raw
from fx_executor.executor import Executor, NodeError, load_inputs
from fx_executor.phase_runner import PhaseRunner


def digest(raws):
    h = hashlib.sha256()
    for r in raws:
        h.update(str((r.dtype.str, r.shape)).encode())
        h.update(np.ascontiguousarray(r).tobytes())
    return h.hexdigest()


def run(runner, tensors):
    try:
        with torch.no_grad():
            out, _ = runner(tensors)
        torch.cuda.synchronize()
        return [to_numpy_raw(o) for o in out], None
    except NodeError as e:
        return None, {"node_id": e.node_id, "target": e.target, "error": str(e)}


def word_diff(got, want):
    """-> (words, mismatches, problem)"""
    if len(got) != len(want):
        return 0, 0, f"output count {len(got)} != {len(want)}"
    words = bad = 0
    for g, w in zip(got, want):
        if g.shape != w.shape or g.dtype != w.dtype:
            return words, bad, f"shape/dtype {g.shape}/{g.dtype} != {w.shape}/{w.dtype}"
        words += w.size
        bad += int(np.count_nonzero(g != w))
    return words, bad, None


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out_path = Path(sys.argv[2])
    reps = int(cfg.get("repeats", 3))
    t0 = time.time()
    kw = {"program": cfg.get("program", "cc1128")}
    routes = json.loads(Path(cfg["routes"]).read_text())
    ex_e = Executor(cfg["capture"], routes, **kw)
    ex_g = Executor(cfg["capture"], routes, **kw)
    eager, graph = PhaseRunner(ex_e, cuda_graph=False), PhaseRunner(ex_g, cuda_graph=True)
    tensors = {}
    for s in cfg["sets"]:
        d = load_inputs(ex_e.capture, ex_e.nodes, ex_e.device, Path(s["inputs"]) if s.get("inputs") else None)
        tensors[s["name"]] = [d[n["id"]] for n in eager.users]
    res = {"phase": cfg["phase"], "capture": cfg["capture"], "routes": cfg["routes"], "program": kw["program"],
           "repeats": reps, "gpu": torch.cuda.get_device_name(0), "sets": {}, "graph_sequence": []}
    first = {}
    for s in cfg["sets"]:
        name = s["name"]
        row = {"inputs": s.get("inputs") or "capture", "eager_sha256": [], "refusal": None, "expected": []}
        for _ in range(reps):
            raws, refusal = run(eager, tensors[name])
            if refusal:
                row["refusal"] = refusal
                break
            row["eager_sha256"].append(digest(raws))
            first.setdefault(name, raws)
        row["eager_repeat_identical"] = len(set(row["eager_sha256"])) <= 1
        row["output_words"] = int(sum(r.size for r in first[name])) if name in first else 0
        for path in s.get("expected", []):
            if not Path(path).is_file():
                row["expected"].append({"file": path, "missing": True})
                continue
            z = np.load(path)
            want = [z[f"output_{i}"] for i in range(len(z.files))]
            if name not in first:
                row["expected"].append({"file": path, "words": 0, "mismatches": None, "problem": "executor refused"})
                continue
            words, bad, problem = word_diff(first[name], want)
            row["expected"].append({"file": path, "words": words, "mismatches": bad, "problem": problem})
        res["sets"][name] = row
        print(json.dumps({"set": name, **{k: v for k, v in row.items() if k != "eager_sha256"}}), flush=True)
    names = [s["name"] for s in cfg["sets"]]
    order = names + [names[0]] if len(names) > 1 else names * 2
    order += [names[-1]] * max(reps - 1, 0)
    for i, name in enumerate(order):
        raws, refusal = run(graph, tensors[name])
        g = {"step": i, "set": name, "refusal": refusal}
        if raws is not None:
            g["sha256"] = digest(raws)
            if name in first:
                g["words"], g["mismatches_vs_eager"], g["problem"] = word_diff(raws, first[name])
        res["graph_sequence"].append(g)
        print(json.dumps(g), flush=True)
    rows = res["sets"].values()
    exp = [e for r in rows for e in r["expected"]]
    res["checks"] = {
        "expected_files": len(exp),
        "expected_words": int(sum(e.get("words") or 0 for e in exp)),
        "expected_mismatches": int(sum(e.get("mismatches") or 0 for e in exp)),
        "expected_ok": all(e.get("mismatches") == 0 and not e.get("problem") and not e.get("missing") for e in exp),
        "graph_replays": len(res["graph_sequence"]),
        "graph_words": int(sum(g.get("words", 0) for g in res["graph_sequence"])),
        "graph_mismatches": int(sum(g.get("mismatches_vs_eager") or 0 for g in res["graph_sequence"])),
        "graph_ok": all(g["refusal"] is None and g.get("mismatches_vs_eager") == 0 and not g.get("problem")
                        for g in res["graph_sequence"]),
        "eager_refusals": {n: r["refusal"] for n, r in res["sets"].items() if r["refusal"]},
        "determinism_ok": all(r["eager_repeat_identical"] and r["refusal"] is None for r in rows) and all(
            len({g.get("sha256") for g in res["graph_sequence"] if g["set"] == n} | {res["sets"][n]["eager_sha256"][0]}) == 1
            for n in names if res["sets"][n]["eager_sha256"]),
    }
    res["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    res["seconds"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["checks"], indent=1))
    c = res["checks"]
    return 0 if c["expected_ok"] and c["graph_ok"] and c["determinism_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
