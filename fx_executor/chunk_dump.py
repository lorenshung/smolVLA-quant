"""Run one chunk on the executor (prefix + 10 steps, chunk.py host glue) and dump every phase for
refeval/check_all.py: OUT/prefix/, OUT/step_NN/ (dump_all layout) and OUT/step_NN.inputs.npz.
usage: python -m fx_executor.chunk_dump PREFIX_CAPTURE PREFIX_ROUTES STEP_CAPTURE STEP_ROUTES HOST_INPUTS OUT
       [--diag-softmax-span N] [--diag-guarded-softmax]"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .bits import logical, to_numpy_raw
from .chunk import capture_arrays, euler, step_inputs
from .executor import Executor
from .run_chunk import inputs_from_arrays


def dump_phase(ex: Executor, inputs, out: Path):
    (out / "v").mkdir(parents=True, exist_ok=False)
    index, files = {}, []

    def save(t):
        name = f"v/{len(files)}.npy"
        files.append(name)
        np.save(out / name, to_numpy_raw(t))
        return {"file": name, "dtype": logical(t), "shape": list(t.shape)}

    def observer(node, value):
        if node["op"] == "placeholder":
            return
        if isinstance(value, torch.Tensor):
            index[node["id"]] = [save(value)]
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, torch.Tensor) for v in value):
            index[node["id"]] = [save(v) for v in value]
    with torch.no_grad():
        result, _ = ex.run(inputs=inputs, observer=observer)
    (out / "index.json").write_text(json.dumps({"diagnostic": ex.diagnostic, "relaxed": ex.dev.relaxed,
                                                "index": index}))
    return result


def main():
    ap = argparse.ArgumentParser()
    for name in ("prefix_capture", "prefix_routes", "step_capture", "step_routes", "host_inputs", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--diag-softmax-span", type=int, default=80)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    a = ap.parse_args()
    kw = dict(softmax_span=a.diag_softmax_span, guarded_softmax=a.diag_guarded_softmax, softmax_rowmax=a.diag_softmax_rowmax)
    pre, stp = Executor(a.prefix_capture, a.prefix_routes, **kw), Executor(a.step_capture, a.step_routes, **kw)
    a.out.mkdir(parents=True, exist_ok=False)
    kv = [to_numpy_raw(t) for t in dump_phase(pre, inputs_from_arrays(pre, capture_arrays(pre.capture)),
                                               a.out / "prefix")]
    record = {"diagnostic": pre.diagnostic or None, "prefix_relaxed": dict(pre.dev.relaxed),
              "kv_sha256": hashlib.sha256(b"".join(k.tobytes() for k in kv)).hexdigest(), "steps": []}
    host = dict(np.load(a.host_inputs))
    cap = capture_arrays(stp.capture)
    x = cap[0].astype(np.float32)
    for i in range(10):
        arrays = step_inputs(cap, i, x, kv, host)
        np.savez(a.out / f"step_{i:02d}.inputs.npz", **arrays)
        v = dump_phase(stp, inputs_from_arrays(stp, list(arrays.values())), a.out / f"step_{i:02d}")
        x = euler(x, to_numpy_raw(v[0]).view(np.float32))
        record["steps"].append({"step": i, "relaxed": dict(stp.dev.relaxed)})
    np.save(a.out / "x_final.npy", x)
    record["actions"] = x[:, :, :7].tolist()
    (a.out / "chunk.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "actions"})[:600])


if __name__ == "__main__":
    main()
