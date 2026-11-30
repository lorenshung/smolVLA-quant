"""Byte checks of phase results against a reference_eval dump (refeval/run_ref.py OUT: the output node's words).

  outputs CAPTURE REF OUTPUTS.npz      results a server returned (output_NNN raw words) vs the reference's outputs
  runner  CAPTURE ROUTES REF [--inputs NPZ] [--cuda-graph] [diag flags]
          PhaseRunner (the server's path, span recording on) eager, and replayed from a CUDA graph with --cuda-graph,
          vs the reference's outputs; prints the span summary
Exit 0 only when every word matches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .verify import Reference


def ref_outputs(capture: Path, ref: Reference):
    nodes = json.loads((capture / "frontend-trace.json").read_text())["graphs"]["quantized"]["nodes"]
    out = next(n for n in nodes if n["op"] == "output")
    return [ref.raw_entry(e) for e in ref.entries(out["id"])]


def compare(got: list[np.ndarray], want: list[np.ndarray]):
    rows = []
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        g = np.ascontiguousarray(g).reshape(w.shape).view(w.dtype) if g.dtype.itemsize == w.dtype.itemsize else g
        bad = int(np.count_nonzero(g != w)) if g.shape == w.shape and g.dtype == w.dtype else -1
        rows.append({"i": i, "dtype": str(w.dtype), "shape": list(w.shape), "words": int(w.size), "mismatched": bad})
    return {"outputs": len(rows), "words": sum(r["words"] for r in rows),
            "mismatched_words": sum(max(r["mismatched"], 0) for r in rows),
            "shape_or_dtype_errors": sum(r["mismatched"] < 0 for r in rows), "rows": rows,
            "ok": all(r["mismatched"] == 0 for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["outputs", "runner"])
    ap.add_argument("capture", type=Path)
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--variant", default="b97b2f5")
    ap.add_argument("--diag-softmax-span", type=int, default=80)
    ap.add_argument("--diag-guarded-softmax", action="store_true")
    ap.add_argument("--diag-softmax-rowmax", type=float, default=48.0, help="DIAGNOSTIC: softmax row-maximum bound (48)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--backend", choices=["cuda", "triton"], help="kernel backend (default: $FX_KERNEL_BACKEND or "
                    "device_ops.DEFAULT_BACKEND)")
    a = ap.parse_args()
    if a.mode == "outputs":
        ref_dir, npz = map(Path, a.rest)
        z = np.load(npz)
        got = [z[f"output_{i:03d}"] for i in range(len(z.files))]
        res = {"mode": "outputs", "served": str(npz), "ref": str(ref_dir),
               **compare(got, ref_outputs(a.capture, Reference(ref_dir)))}
    else:
        import torch

        from .bits import to_numpy_raw
        from .chunk import capture_arrays
        from .executor import Executor
        from .phase_runner import PhaseRunner
        from .run_chunk import inputs_from_arrays

        routes, ref_dir = map(Path, a.rest)
        want = ref_outputs(a.capture, Reference(ref_dir))
        res = {"mode": "runner", "ref": str(ref_dir), "inputs": str(a.inputs or "capture"), "runs": {}}
        for graph in ([False, True] if a.cuda_graph else [False]):
            ex = Executor(a.capture, routes, variant=a.variant, softmax_span=a.diag_softmax_span,
                          guarded_softmax=a.diag_guarded_softmax, softmax_rowmax=a.diag_softmax_rowmax,
                          backend=a.backend)
            if a.inputs:
                z = np.load(a.inputs)
                arrays = [z[f"input_{i:03d}"] for i in range(len(z.files))]
            else:
                arrays = capture_arrays(a.capture)
            users = [n["id"] for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
            d = inputs_from_arrays(ex, arrays)
            r = PhaseRunner(ex, cuda_graph=graph)
            outs = []
            for _ in range(2 if graph else 1):          # graph: capture call, then a pure replay
                out, spans = r([d[u] for u in users])
                torch.cuda.synchronize()
                outs.append(compare([to_numpy_raw(t) for t in out], want))
            res["runs"]["cuda_graph" if graph else "eager"] = {"calls": outs, "spans": spans,
                                                              "diagnostic": ex.diagnostic or None}
        res["ok"] = all(c["ok"] for run in res["runs"].values() for c in run["calls"])
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, default=str)[:2000])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
