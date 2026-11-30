"""CUDA vs Triton kernel timings on one phase: per kernel (the shapes a real call launches) and per call.

  1. One eager run per backend records every kernel launch the device arithmetic makes (IPT batched matmul, vector
     ew / row reduce, FP8 pack) with its shape; the two backends launch the same list.
  2. Per kernel: every distinct (kernel, shape) is timed alone with CUDA events, median of --repeats after warm-up,
     for each backend; the per-call kernel total is sum(median x launches).
  3. Per call: PhaseRunner eager (wall time to synchronize) and CUDA-graph replay, median of --repeats, per backend.

Run under the shared timing lock (other jobs on the GPU skew timings):
  flock /scratch/lorenhung/demo-out/.local-gpu-timing.lock python -m fx_executor.bench_backends CAPTURE ROUTES \\
      INPUTS.npz OUT.json [--repeats 20]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .executor import Executor
from .phase_runner import PhaseRunner
from .run_chunk import inputs_from_arrays


def npz_arrays(path: Path):
    z = np.load(path)
    return [z[f"input_{i:03d}"] for i in range(len(z.files))]


class Recorder:
    """Wraps a Device's kernel entry points; records (kind, op, shape, dtypes) per launch."""

    def __init__(self, dev):
        self.calls = Counter()
        k, lanes = dev.kernels, dev.kernels.lanes
        ew, row, pack, ipt = lanes.ew, lanes.row, k.pack_e4m3, k.ipt_bits_batched

        def ew_rec(op, a, b=None, out_dtype=torch.int32):
            self.calls[("ew", op, tuple(a.shape), str(a.dtype), None if b is None else str(b.dtype))] += 1
            return ew(op, a, b, out_dtype)

        def row_rec(op, a, out_dtype=torch.int32):
            self.calls[("row", op, tuple(a.shape), str(a.dtype), None)] += 1
            return row(op, a, out_dtype)

        def pack_rec(words, shift):
            self.calls[("pack_e4m3", None, tuple(words.shape), str(words.dtype), tuple(shift.shape))] += 1
            return pack(words, shift)

        def ipt_rec(a, w, variant="numba", **kw):
            self.calls[("ipt", variant, tuple(a.shape), str(a.dtype), tuple(w.shape))] += 1
            return ipt(a, w, variant=variant, **kw)

        lanes.ew, lanes.row, k.pack_e4m3, k.ipt_bits_batched = ew_rec, row_rec, pack_rec, ipt_rec


def operands(key, gen):
    kind, op, shape, dtype, extra = key
    dev = "cuda"
    if kind == "ipt":
        a = torch.randint(0, 0x7F, shape, device=dev, dtype=torch.uint8, generator=gen)
        w = torch.randint(0, 0x7F, extra, device=dev, dtype=torch.uint8, generator=gen)
        return (a, w)
    if kind == "pack_e4m3":
        words = torch.randint(0, 0x7F00, shape, device=dev, dtype=torch.int32, generator=gen)
        return (words, torch.zeros(extra, device=dev, dtype=torch.int32))
    dt = getattr(torch, dtype.removeprefix("torch."))
    x = torch.randint(0x2000, 0x4200, shape, device=dev, dtype=torch.int32, generator=gen).to(dt)
    if kind == "ew" and extra is not None:
        return (x, torch.randint(0x2000, 0x4200, shape, device=dev, dtype=torch.int32, generator=gen)
                .to(getattr(torch, extra.removeprefix("torch."))))
    return (x,)


def time_kernel(fn, repeats):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    return statistics.median(ts)


def bench_kernels(calls, backends, repeats):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    rows = []
    for key, n in sorted(calls.items(), key=lambda kv: str(kv[0])):
        ops = operands(key, gen)
        kind, op = key[0], key[1]
        row = {"kind": kind, "op": op, "shape": key[2], "dtype": key[3], "extra": key[4], "launches_per_call": n}
        for name, dev in backends.items():
            k = dev.kernels
            if kind == "ipt":
                fn = lambda k=k: k.ipt_bits_batched(*ops, variant=op)          # noqa: E731
            elif kind == "pack_e4m3":
                fn = lambda k=k: k.pack_e4m3(*ops)                             # noqa: E731
            elif kind == "ew":
                fn = lambda k=k: k.lanes.ew(op, *ops)                          # noqa: E731
            else:
                fn = lambda k=k: k.lanes.row(op, *ops)                         # noqa: E731
            row[f"{name}_us"] = round(time_kernel(fn, repeats), 2)
        rows.append(row)
    return rows


def bench_calls(a, backend, feed_arrays, repeats):
    out = {}
    for graph in (False, True):
        ex = Executor(a.capture, a.routes, program=a.program, backend=backend)
        users = [n["id"] for n in ex.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
        d = inputs_from_arrays(ex, feed_arrays)
        feed = [d[u] for u in users]
        r = PhaseRunner(ex, cuda_graph=graph)
        for _ in range(3):
            r(feed)
        torch.cuda.synchronize()
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            r(feed)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        out["cuda_graph_ms" if graph else "eager_ms"] = round(statistics.median(ts), 2)
        out["cuda_graph_ms_all" if graph else "eager_ms_all"] = [round(x, 2) for x in ts]
        del r, ex
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", type=Path)
    ap.add_argument("routes", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--program", default="cc1128")
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    arrays = npz_arrays(a.inputs)
    exs, calls = {}, {}
    for backend in ("triton", "cuda"):
        ex = Executor(a.capture, a.routes, program=a.program, backend=backend)
        rec = Recorder(ex.dev)
        d = inputs_from_arrays(ex, arrays)
        with torch.no_grad():
            ex.run(inputs=d, defer=True, keep_env=False)
        torch.cuda.synchronize()
        exs[backend], calls[backend] = ex, rec.calls
    if calls["triton"] != calls["cuda"]:
        raise SystemExit("the two backends launched different kernel lists")
    rows = bench_kernels(calls["cuda"], {b: e.dev for b, e in exs.items()}, a.repeats)
    totals = {}
    for kind in sorted({r["kind"] for r in rows}) + ["all"]:
        sel = [r for r in rows if kind in ("all", r["kind"])]
        totals[kind] = {b: round(sum(r[f"{b}_us"] * r["launches_per_call"] for r in sel) / 1e3, 3) for b in exs}
        totals[kind]["launches_per_call"] = sum(r["launches_per_call"] for r in sel)
    del exs
    torch.cuda.empty_cache()
    per_call = {b: bench_calls(a, b, arrays, a.repeats) for b in ("triton", "cuda")}
    res = {"capture": str(a.capture), "inputs": str(a.inputs), "repeats": a.repeats,
           "device": torch.cuda.get_device_name(), "note": "shared GPU (another job ~90% util): contended timings",
           "kernel_ms_per_call": totals, "per_call": per_call, "kernels": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"kernel_ms_per_call": totals,
                      "per_call": {b: {k: v for k, v in p.items() if not k.endswith("_all")} for b, p in per_call.items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
