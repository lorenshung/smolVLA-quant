"""Dump the executor's resolved arguments and results for chosen nodes (free-running), for refeval/check_nodes.py.
usage: python -m fx_executor.dump_nodes CAPTURE ROUTES OUT_DIR NODE_ID... [--diag-softmax-span N]
       [--diag-guarded-softmax]"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .bits import logical, to_numpy_raw
from .executor import Executor, _resolve


def encode(v, arrays):
    if isinstance(v, torch.Tensor):
        key = f"a{len(arrays)}"
        arrays[key] = to_numpy_raw(v)
        return {"__tensor__": key, "dtype": logical(v)}
    if isinstance(v, (list, tuple)):
        return [encode(x, arrays) for x in v]
    if isinstance(v, dict):
        return {k: encode(x, arrays) for k, x in v.items()}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("routes", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("nodes", nargs="+")
    ap.add_argument("--diag-softmax-span", type=int, default=80)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    ap.add_argument("--inputs", type=Path, help="phase inputs (input_NNN raw words) instead of the capture's")
    a = ap.parse_args()
    ex = Executor(a.capture, a.routes, softmax_span=a.diag_softmax_span, guarded_softmax=a.diag_guarded_softmax, softmax_rowmax=a.diag_softmax_rowmax)
    want = {n if n.startswith("g:") else "g:quantized:root:" + n for n in a.nodes}
    arrays, records = {}, {}
    byid = {n["id"]: n for n in ex.nodes}
    env_ref = {}

    def observer(node, value):
        if node["id"] in want:
            env = env_ref["env"]
            args = _resolve(node.get("args", []), env)
            kwargs = _resolve(node.get("kwargs", {}), env)
            if node.get("target") == "<built-in function getitem>":
                args[0] = env[node["args"][0]["node_id"]]
            records[node["id"]] = {"target": node["target"], "args": encode(args, arrays),
                                   "kwargs": encode(kwargs, arrays), "result": encode(value, arrays),
                                   "relaxed": ex.dev.relaxed.get(node["id"])}


    # walk with the executor's own loop, keeping a handle on its env
    from .executor import load_inputs
    inputs = load_inputs(ex.capture, ex.nodes, ex.device, a.inputs)
    last = max(i for i, n in enumerate(ex.nodes) if n["id"] in want)
    with torch.no_grad():
        env = {}
        env_ref["env"] = env
        for node in ex.nodes[:last + 1]:
            if node["op"] == "placeholder":
                value = ex.placeholder(node, inputs)
            else:
                args = _resolve(node.get("args", []), env)
                kwargs = _resolve(node.get("kwargs", {}), env)
                if node.get("target") == "<built-in function getitem>" and isinstance(node["args"][0], dict) \
                        and isinstance(env.get(node["args"][0].get("node_id")), (tuple, list)):
                    args[0] = env[node["args"][0]["node_id"]]
                value = ex.call(node, args, kwargs)
            env[node["id"]] = value
            for i, r in enumerate(node.get("results", [])):
                if "id" in r:
                    env[r["id"]] = value[i] if len(node["results"]) > 1 else value
            observer(node, value)
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / "arrays.npz", **arrays)
    (a.out / "nodes.json").write_text(json.dumps({"diagnostic": ex.diagnostic, "nodes": records,
                                                  "specs": {k: byid[k] for k in records}}, indent=1))
    print({k: v["target"] for k, v in records.items()})


if __name__ == "__main__":
    main()
