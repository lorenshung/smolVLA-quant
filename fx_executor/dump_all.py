"""Free-run the executor over a phase and save every node's result words (one .npy per tensor) for
refeval/check_all.py (3e52f0fd program) or refeval/check_cc.py (--program cc1128).

usage: python -m fx_executor.dump_all CAPTURE ROUTES OUT_DIR [--inputs NPZ] [--program cc1128] [--variant V]
       [--backend cuda|triton] [--diag-softmax-span N] [--diag-guarded-softmax]

index.json also records the sha256 of every USER_INPUT placeholder's words as the executor loaded them (the
induction base of the per-node check: they must equal the reference's capture_inputs words), the executor's
functionalization record (synthetic node -> source node) and the device stats. Values are freed after their last
use (keep_env=False), so GPU memory stays at the working set of a node.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .bits import logical, to_numpy_raw
from .executor import Executor, load_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("routes", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--program", default="3e52f0fd", choices=["3e52f0fd", "cc1128"])
    ap.add_argument("--variant", default="b97b2f5")
    ap.add_argument("--backend", choices=["cuda", "triton"])
    ap.add_argument("--diag-softmax-span", type=int, default=80)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    a = ap.parse_args()
    t0 = time.time()
    ex = Executor(a.capture, a.routes, softmax_span=a.diag_softmax_span, guarded_softmax=a.diag_guarded_softmax,
                  softmax_rowmax=a.diag_softmax_rowmax, program=a.program, variant=a.variant, backend=a.backend)
    (a.out / "v").mkdir(parents=True, exist_ok=False)
    index = {}
    files = []

    def save(t):
        name = f"v/{len(files)}.npy"
        files.append(name)
        np.save(a.out / name, to_numpy_raw(t))
        return {"file": name, "dtype": logical(t), "shape": list(t.shape)}

    inputs = load_inputs(ex.capture, ex.nodes, ex.device, a.inputs)
    input_sha = {nid: hashlib.sha256(np.ascontiguousarray(to_numpy_raw(v)).tobytes()).hexdigest()
                 for nid, v in inputs.items()}

    def observer(node, value):
        if node["op"] in ("placeholder", "output"):
            return
        if isinstance(value, torch.Tensor):
            index[node["id"]] = [save(value)]
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, torch.Tensor) for v in value):
            index[node["id"]] = [save(v) for v in value]
    with torch.no_grad():
        ex.run(inputs=inputs, observer=observer, keep_env=False)
    from .device_ops import kernel_backend_info
    (a.out / "index.json").write_text(json.dumps({
        "diagnostic": ex.diagnostic, "relaxed": ex.dev.relaxed, "program": a.program, "variant": a.variant,
        "capture": str(a.capture), "routes": str(a.routes), "inputs": str(a.inputs) if a.inputs else None,
        "input_sha256": input_sha, "synthetic_of": ex.frecord["synthetic_of"], "device_stats": ex.dev.stats,
        "kernel_backend": kernel_backend_info(ex.dev), "seconds": time.time() - t0, "index": index}))
    print(len(index), "nodes dumped", len(files), "tensors", ex.diagnostic, list(ex.dev.relaxed),
          f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
