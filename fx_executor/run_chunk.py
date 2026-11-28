"""One action chunk on the GPU executor: prefix once, then 10 denoise steps through the host loop (chunk.py).

  verify  every node of every phase compared with a reference chunk (refeval/run_chunk_ref.py) as it is produced;
          host glue is chunk.py's numpy, the same bytes the reference chain used
  time    the same chunk with all glue on the GPU (no comparisons, no host copies); reports wall time per chunk and
          checks its actions against the verify run's bit for bit

usage: python -m fx_executor.run_chunk {verify,time} PREFIX_CAPTURE PREFIX_ROUTES STEP_CAPTURE STEP_ROUTES
           HOST_INPUTS.npz OUT.json [--prefix-ref DIR --chunk-ref DIR] [--repeats N] [--variant V]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .bits import from_numpy_raw, to_numpy_raw
from .chunk import DT, STEP_KV_FIRST, TIMES, capture_arrays, euler, step_inputs
from .executor import Executor, NodeError
from .verify import Reference, compare, kind, summarize


def inputs_from_arrays(ex: Executor, arrays: list[np.ndarray]):
    users = [n for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    out = {}
    for n, raw in zip(users, arrays, strict=True):
        dt = n["results"][0]["dtype"]
        out[n["id"]] = from_numpy_raw(raw, {"bfloat16": "bf16", "float32": "f32"}.get(dt, dt), ex.device) \
            if dt in ("bfloat16", "float32") else torch.from_numpy(np.array(raw)).to(ex.device)
    return out


def run_phase(ex: Executor, inputs, ref: Reference | None):
    rows = []

    def observer(node, value):
        if ref is not None and node["id"] in ref.index:
            words, bad, problem = compare(node["id"], value, ref)
            rows.append({"id": node["id"], "kind": kind(node, ex.routes), "words": words, "bad": bad, "problem": problem})
    error = None
    out = None
    try:
        with torch.no_grad():
            out, _ = ex.run(inputs=inputs, observer=observer if ref is not None else None)
    except NodeError as e:
        error = str(e)
        rows.append({"id": e.node_id, "kind": e.target, "words": 0, "bad": 0, "problem": error})
    return out, rows, error


def verify(a, pre: Executor, stp: Executor):
    host = dict(np.load(a.host_inputs))
    t0 = time.time()
    phases = {}
    pre_ref = Reference(a.prefix_ref)
    out, rows, err = run_phase(pre, inputs_from_arrays(pre, capture_arrays(pre.capture)), pre_ref)
    phases["prefix"] = summarize(rows, pre_ref, pre, t0, {"executor_error": err})
    print(json.dumps({"phase": "prefix", **{k: phases["prefix"][k] for k in ("nodes_compared", "words_compared",
                                                                             "mismatched_words", "ok")}}), flush=True)
    if err:
        return phases, None
    kv = [to_numpy_raw(t) for t in out]
    cap = capture_arrays(stp.capture)
    x = cap[0].astype(np.float32)
    for i in range(10):
        ref = Reference(a.chunk_ref / f"step_{i:02d}")
        t1 = time.time()
        out, rows, err = run_phase(stp, inputs_from_arrays(stp, list(step_inputs(cap, i, x, kv, host).values())), ref)
        phases[f"step_{i:02d}"] = summarize(rows, ref, stp, t1, {"executor_error": err})
        print(json.dumps({"phase": f"step_{i:02d}", **{k: phases[f"step_{i:02d}"][k] for k in (
            "nodes_compared", "words_compared", "mismatched_words", "ok")}}), flush=True)
        if err:
            return phases, None
        x = euler(x, to_numpy_raw(out[0]).view(np.float32))
        ref_x = np.load(a.chunk_ref / f"x_after_{i:02d}.npy")
        phases[f"step_{i:02d}"]["x_after_equal"] = bool(np.array_equal(x.view(np.uint32), ref_x.view(np.uint32)))
    return phases, x


def timed_chunk(pre: Executor, stp: Executor, pre_inputs, step_base, host_emb, x0):
    """All on the GPU: prefix, 10 steps, Euler in f32 (x + dt * v with dt a device float32 scalar)."""
    users = [n["id"] for n in stp.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    dt = torch.tensor(np.float32(DT), device=stp.device)
    with torch.no_grad():
        kv, _ = pre.run(inputs=pre_inputs)
        inputs = dict(step_base)
        for j, t in enumerate(kv):
            inputs[users[STEP_KV_FIRST + j]] = t
        x = x0
        for i in range(10):
            inputs[users[0]] = x
            inputs[users[1]] = torch.tensor([TIMES[i]], dtype=torch.float32, device=stp.device)
            inputs[users[2]] = host_emb[i:i + 1]
            v, _ = stp.run(inputs=inputs)
            x = torch.add(x, torch.mul(dt, v[0]))
    torch.cuda.synchronize()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["verify", "time"])
    for name in ("prefix_capture", "prefix_routes", "step_capture", "step_routes", "host_inputs", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--prefix-ref", type=Path)
    ap.add_argument("--chunk-ref", type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--variant", default="b97b2f5")
    ap.add_argument("--expect-x", type=Path, help="final x (npy) the time mode must reproduce")
    a = ap.parse_args()
    pre = Executor(a.prefix_capture, a.prefix_routes, variant=a.variant)
    stp = Executor(a.step_capture, a.step_routes, variant=a.variant)
    res = {"mode": a.mode, "variant": a.variant, "gpu": torch.cuda.get_device_name(0)}
    if a.mode == "verify":
        phases, x = verify(a, pre, stp)
        res["phases"] = phases
        res["ok"] = all(p["ok"] and p.get("x_after_equal", True) for p in phases.values()) and len(phases) == 11
        res["totals"] = {k: sum(p[k] for p in phases.values()) for k in ("nodes_compared", "words_compared",
                                                                         "mismatched_words")}
        if x is not None:
            np.save(a.out.with_suffix(".x.npy"), x)
            res["actions"] = x[:, :, :7].tolist()
    else:
        host = dict(np.load(a.host_inputs))
        pre_inputs = inputs_from_arrays(pre, capture_arrays(pre.capture))
        cap = capture_arrays(stp.capture)
        users = [n["id"] for n in stp.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
        step_base = inputs_from_arrays(stp, cap)
        emb = torch.from_numpy(host["time_embedding"].astype(np.float32)).to(stp.device)
        x0 = step_base[users[0]]
        walls = []
        for r in range(a.repeats + 1):
            torch.cuda.synchronize()
            t = time.perf_counter()
            x = timed_chunk(pre, stp, pre_inputs, step_base, emb, x0)
            walls.append(time.perf_counter() - t)
        res["wall_seconds"] = walls
        res["first_includes_weight_load_and_compile"] = True
        res["chunk_seconds_median_warm"] = float(np.median(walls[1:])) if len(walls) > 1 else walls[0]
        res["device_stats"] = {"prefix": pre.dev.stats, "step": stp.dev.stats}
        res["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        xn = to_numpy_raw(x).view(np.float32)
        if a.expect_x:
            res["actions_equal_verify_run"] = bool(np.array_equal(xn.view(np.uint32), np.load(a.expect_x).view(np.uint32)))
        res["actions"] = xn[:, :, :7].tolist()
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("phases", "actions")}, indent=1))
    return 0 if res.get("ok", True) and res.get("actions_equal_verify_run", True) else 1


if __name__ == "__main__":
    sys.exit(main())
