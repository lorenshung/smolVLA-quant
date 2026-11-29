"""Free-run the executor over a phase and save every node's result words (one .npy per tensor) for
refeval/check_all.py.  usage: python -m fx_executor.dump_all CAPTURE ROUTES OUT_DIR [--inputs NPZ]
       [--diag-softmax-span N] [--diag-guarded-softmax]"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .bits import logical, to_numpy_raw
from .executor import Executor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("routes", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--diag-softmax-span", type=int, default=80)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    a = ap.parse_args()
    ex = Executor(a.capture, a.routes, softmax_span=a.diag_softmax_span, guarded_softmax=a.diag_guarded_softmax, softmax_rowmax=a.diag_softmax_rowmax)
    (a.out / "v").mkdir(parents=True, exist_ok=False)
    index = {}

    def save(t):
        name = f"v/{len(files)}.npy"
        files.append(name)
        np.save(a.out / name, to_numpy_raw(t))
        return {"file": name, "dtype": logical(t), "shape": list(t.shape)}
    files = []

    def observer(node, value):
        if node["op"] == "placeholder":
            return
        if isinstance(value, torch.Tensor):
            index[node["id"]] = [save(value)]
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, torch.Tensor) for v in value):
            index[node["id"]] = [save(v) for v in value]
    with torch.no_grad():
        ex.run(observer=observer, supplied=a.inputs)
    (a.out / "index.json").write_text(json.dumps({"diagnostic": ex.diagnostic, "relaxed": ex.dev.relaxed,
                                                  "index": index}))
    print(len(index), "nodes dumped", ex.diagnostic, list(ex.dev.relaxed))


if __name__ == "__main__":
    main()
