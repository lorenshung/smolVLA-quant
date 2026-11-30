"""Whole-phase byte checks of one kernel backend (Triton or CUDA), beyond verify.py's per-node run.

  expected CAPTURE ROUTES EXPECTED.npz OUT.json
           the executor on the capture's own inputs vs the deploy's reference stage output (reference/expected.npz,
           output_NNN raw words): words compared, mismatches, sha256 of both
  graph    CAPTURE ROUTES OUT.json --a REF_A INPUTS_A --b REF_B INPUTS_B
           PhaseRunner eager on A and on B; then one CUDA graph captured on A and replayed on B, then on A again.
           Every replay is compared with eager on the same inputs and with the reference's outputs. Replaying on
           inputs other than the capture's shows that every kernel is in the graph (a kernel launched off the
           capture stream would leave A's values behind).

  cross    CAPTURE ROUTES INPUTS.npz OUT.json
           the phase free-running on the Triton backend and on the CUDA backend: every node's result words compared
           (sha256 per node), for phases with no reference dump yet (the prefix)

--backend triton|cuda selects the kernels (default: $FX_KERNEL_BACKEND or device_ops.DEFAULT_BACKEND). Exit 0 only
when every word matches. --block-triton makes any import of Triton fail (proof the CUDA path does not use it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .bits import to_numpy_raw
from .chunk import capture_arrays
from .executor import Executor
from .phase_runner import PhaseRunner
from .run_chunk import inputs_from_arrays
from .served_check import compare, ref_outputs
from .verify import Reference


def sha(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def make_executor(a, routes):
    kw = {"backend": a.backend} if a.backend else {}
    return Executor(a.capture, routes, program=a.program, **kw)


def npz_arrays(path: Path):
    z = np.load(path)
    return [z[f"input_{i:03d}"] for i in range(len(z.files))]


def backend_info(ex):
    from .device_ops import kernel_backend_info
    return kernel_backend_info(ex.dev)


def expected(a):
    routes, want_npz, out = map(Path, a.rest)
    ex = make_executor(a, routes)
    z = np.load(want_npz)
    want = [z[f"output_{i}"] for i in range(len(z.files))]
    d = inputs_from_arrays(ex, capture_arrays(a.capture))
    with torch.no_grad():
        got, _ = ex.run(inputs=d)
    torch.cuda.synchronize()
    got = [to_numpy_raw(t) for t in (got if isinstance(got, (list, tuple)) else [got])]
    res = {"mode": "expected", "capture": str(a.capture), "expected": str(want_npz), **compare(got, want),
           "sha256_executor": sha(got), "sha256_expected": sha(want), "backend": backend_info(ex)}
    res["ok"] = res["ok"] and res["sha256_executor"] == res["sha256_expected"]
    return res, out


def graph(a):
    routes, out = map(Path, a.rest)
    (ref_a, in_a), (ref_b, in_b) = a.a, a.b
    sides = {"A": (Path(ref_a), Path(in_a)), "B": (Path(ref_b), Path(in_b))}
    want = {k: ref_outputs(a.capture, Reference(r)) for k, (r, _) in sides.items()}
    res = {"mode": "graph", "A": {"ref": ref_a, "inputs": in_a}, "B": {"ref": ref_b, "inputs": in_b}, "calls": []}
    eager = {}
    for k, (_, npz) in sides.items():
        ex = make_executor(a, routes)
        r = PhaseRunner(ex, cuda_graph=False)
        users = [n["id"] for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
        d = inputs_from_arrays(ex, npz_arrays(npz))
        outs, _ = r([d[u] for u in users])
        torch.cuda.synchronize()
        eager[k] = [to_numpy_raw(t) for t in outs]
        res["calls"].append({"call": f"eager {k}", **compare(eager[k], want[k]), "sha256": sha(eager[k])})
    ex = make_executor(a, routes)
    res["backend"] = backend_info(ex)
    users = [n["id"] for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    feeds = {k: inputs_from_arrays(ex, npz_arrays(npz)) for k, (_, npz) in sides.items()}
    r = PhaseRunner(ex, cuda_graph=True)
    for label, k in (("graph capture+replay A", "A"), ("graph replay B", "B"), ("graph replay A", "A")):
        outs, _ = r([feeds[k][u] for u in users])
        torch.cuda.synchronize()
        got = [to_numpy_raw(t) for t in outs]
        vs_eager = compare(got, eager[k])
        res["calls"].append({"call": label, **compare(got, want[k]), "sha256": sha(got),
                             "vs_eager_mismatched_words": vs_eager["mismatched_words"], "vs_eager_ok": vs_eager["ok"]})
    res["eager_A_differs_from_eager_B"] = sha(eager["A"]) != sha(eager["B"])
    res["ok"] = all(c["ok"] and c.get("vs_eager_ok", True) for c in res["calls"]) and res["eager_A_differs_from_eager_B"]
    return res, out


def node_digests(a, routes, inputs_npz, backend):
    """Run the phase once on `backend`; {node id: (words, sha256 of every result's raw words)}."""
    ex = Executor(a.capture, routes, program=a.program, backend=backend)
    d = inputs_from_arrays(ex, npz_arrays(inputs_npz))
    out = {}

    def observer(node, value):
        vals = value if isinstance(value, (tuple, list)) else [value]
        if not all(isinstance(v, torch.Tensor) for v in vals):
            return
        raws = [to_numpy_raw(v) for v in vals]
        out[node["id"]] = (sum(r.size for r in raws), sha(raws))

    with torch.no_grad():
        ex.run(inputs=d, observer=observer, keep_env=False)
    torch.cuda.synchronize()
    return out, backend_info(ex)


def cross(a):
    routes, inputs_npz, out = map(Path, a.rest)
    t, ti = node_digests(a, routes, inputs_npz, "triton")
    c, ci = node_digests(a, routes, inputs_npz, "cuda")
    differ = [k for k in t if k in c and t[k][1] != c[k][1]]
    res = {"mode": "cross", "capture": str(a.capture), "routes": str(routes), "inputs": str(inputs_npz),
           "nodes_compared": len(set(t) & set(c)), "words_compared": int(sum(t[k][0] for k in t if k in c)),
           "nodes_differing": len(differ), "words_in_differing_nodes": int(sum(t[k][0] for k in differ)),
           "first_differing": differ[:10], "only_one_side": sorted(set(t) ^ set(c))[:10],
           "backend_triton": ti, "backend_cuda": ci}
    res["ok"] = not differ and set(t) == set(c) and bool(t)
    return res, out


def main():
    if "--block-triton" in sys.argv:
        sys.modules["triton"] = None                            # any `import triton` now raises ImportError
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["expected", "graph", "cross"])
    ap.add_argument("capture", type=Path)
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--a", nargs=2, metavar=("REF", "INPUTS"))
    ap.add_argument("--b", nargs=2, metavar=("REF", "INPUTS"))
    ap.add_argument("--backend", choices=["triton", "cuda"])
    ap.add_argument("--program", default="cc1128", choices=["3e52f0fd", "cc1128"])
    ap.add_argument("--block-triton", action="store_true")
    a = ap.parse_args()
    res, out = {"expected": expected, "graph": graph, "cross": cross}[a.mode](a)
    res["triton_blocked"] = a.block_triton
    res["program"] = a.program
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
