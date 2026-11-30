"""Speed of the GPU executor on atlascc-20261128's program (cc1128): per phase and per chunk, eager and CUDA graph,
plus a kernel-level profile. Run it under the shared timing lock (run_suite.sh does).

Timings (wall, torch.cuda.synchronize around each repeat; `warmup` untimed runs first, then `repeats` timed):
  prefix         Executor.run (deferred domain checks, values freed after last use) / GraphPhase replay
  denoise_step   the same for one step (the step capture's own inputs)
  chunk          run_chunk.timed_chunk / graph_chunk: prefix, K / V handed over on the GPU, 10 steps, f32 Euler;
                 the eager and graph chunks must give the same final x bit for bit
Every timing block records nvidia-smi samples of the GPU (utilization includes other users' jobs) and the load
average, because the GPU and CPU are shared.

Profile:
  node_class_sync   eager, synchronize after every node: wall time per node class (adds a sync per node)
  eager_kernels     torch.profiler on one eager run, each node wrapped in record_function(class): GPU kernel time and
                    launches per class, and per kernel family within each class. Triton kernels (IPT, VPU lane ops,
                    FP8 pack) launch through the driver API and are not tied to a node range: the report lists them
                    as the device total minus the attributed kernels
  graph_kernels     torch.profiler on one graph replay: kernel time per kernel family (the GPU-bound floor)

usage: python -m fx_executor.tests.bench CONFIG.json OUT_DIR
CONFIG: prefix_capture, prefix_routes, prefix_inputs (npz or null), step_capture, step_routes, host_inputs (npz with
        time_embedding), repeats (7), warmup (2), gpu_index (nvidia-smi index), profile (true)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fx_executor.bits import to_numpy_raw
from fx_executor.chunk import DT, STEP_KV_FIRST, capture_arrays
from fx_executor.executor import BINARY, PV, QACT, QCONV, QK, QLINEAR, SOFTMAX, Executor, load_inputs
from fx_executor.run_chunk import GraphPhase, graph_chunk, timed_chunk

HOST_COMPOSITES = SOFTMAX | {"aten.silu.default", "aten.gelu.default", "aten.layer_norm.default", "aten.mean.dim",
                             "aten.rsqrt.default"}
CLASSES = {
    "ipt_matmul": "IPT matmul: qlinear / qk / pv (IPT kernel + exponent-restore vmuls + code checks)",
    "quantize_device": "activation quantize on device (BF16 narrow, amax, FP8 pack)",
    "quantize_host": "activation quantize on host route (same arithmetic)",
    "host_f32_composite": "host binary32 composite (host_math_cc)",
    "host_f32_arith": "host binary32 add / sub / mul / pow (incl. staged promoted arithmetic)",
    "device_vpu": "device VPU pointwise (BF16 vmul)",
    "exact_casts": "exact-float device casts / adds",
    "layout": "layout (views, copies, cat, getitem, constructors, plain casts)",
    "placeholder": "placeholders (weights cached on the GPU, inputs)",
}


def node_class(node, route):
    if node["op"] in ("placeholder", "output"):
        return "placeholder"
    t, ex, r = node.get("target"), route.get("execution"), route.get("selected_routes") or []
    if t in (QLINEAR, QCONV, QK, PV):
        return "ipt_matmul"
    if t == QACT:
        return "quantize_device" if ex == "device" else "quantize_host"
    if ex == "host" and t in HOST_COMPOSITES:
        return "host_f32_composite:" + t.split(".")[1].lstrip("_")
    if "source_float_arithmetic" in r or route.get("stages") or (not route and t in BINARY):
        return "host_f32_arith"
    if "source_pointwise" in r:
        return "device_vpu"
    if "source_exact_float_device" in r:
        return "exact_casts"
    return "layout"


def kernel_family(name):
    n = name.lower()
    if "ipt_kernel" in n:
        return "IPT kernel (ipt_kernel)"
    if "pack_kernel" in n:
        return "FP8 pack (Triton)"
    if "_ew_kernel" in n:
        return "VPU lane ops (Triton _ew_kernel)"
    if "_row32_kernel" in n:
        return "VPU row reductions (Triton _row32_kernel)"
    if "memcpy" in n or "memset" in n:
        return "memcpy / memset"
    if "reduce_kernel" in n:
        return "torch reduce"
    if "cat" in n and "batched" in n:
        return "torch cat"
    if "elementwise" in n:
        return "torch elementwise"
    if "index" in n or "gather" in n or "scatter" in n:
        return "torch index"
    return "other"


class Smi:
    """nvidia-smi samples (every 200 ms) of one GPU and the load average while a block runs."""

    def __init__(self, idx):
        self.idx = idx

    def __enter__(self):
        self.load0 = os.getloadavg()
        self.p = subprocess.Popen(["nvidia-smi", "-i", str(self.idx), "--query-gpu=utilization.gpu,memory.used,power.draw",
                                   "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True)
        return self

    def __exit__(self, *exc):
        self.p.terminate()
        out = self.p.communicate()[0]
        rows = []
        for line in out.strip().splitlines():
            try:
                rows.append([float(x) for x in line.split(",")])
            except ValueError:
                pass
        a = np.array(rows) if rows else np.zeros((0, 3))
        self.summary = {"samples": len(rows), "gpu_index": self.idx,
                        "util_pct_median": float(np.median(a[:, 0])) if len(a) else None,
                        "util_pct_min": float(a[:, 0].min()) if len(a) else None,
                        "util_pct_max": float(a[:, 0].max()) if len(a) else None,
                        "mem_used_mib_median": float(np.median(a[:, 1])) if len(a) else None,
                        "power_w_median": float(np.median(a[:, 2])) if len(a) else None,
                        "loadavg_before": list(self.load0), "loadavg_after": list(os.getloadavg())}
        return False


def timeit(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    walls = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - t)
    return {"seconds": walls, "median": float(np.median(walls)), "min": float(min(walls)), "max": float(max(walls)),
            "repeats": repeats, "warmup": warmup}


def block(name, fn, cfg, res, reset_peak=True):
    if reset_peak:
        torch.cuda.reset_peak_memory_stats()
    with Smi(cfg["gpu_index"]) as smi:
        r = timeit(fn, cfg.get("warmup", 2), cfg.get("repeats", 7))
    r["gpu_load"] = smi.summary
    r["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    r["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    res["timings"][name] = r
    print(f"{name:22s} median {r['median']:.4f} s  min {r['min']:.4f}  max {r['max']:.4f}  "
          f"util {smi.summary['util_pct_median']}%  peak {r['peak_allocated_bytes'] / 1e9:.2f} GB", flush=True)


def wrap_classes(ex: Executor):
    """record_function(class) around every node call (for the eager profile)."""
    from torch.profiler import record_function
    orig = ex.call

    def call(node, args, kwargs):
        with record_function("nodecls::" + node_class(node, ex.routes.get(node["id"], {}))):
            return orig(node, args, kwargs)
    ex.call = call
    return orig


def class_kernels(prof):
    """Per class (from the record_function ranges): kernel time (us) and launches, split by kernel family."""
    out = defaultdict(lambda: {"kernel_us": 0.0, "launches": 0, "families": defaultdict(lambda: [0.0, 0])})
    for e in prof.events():
        if str(e.device_type) != "DeviceType.CPU" or not e.name.startswith("nodecls::"):
            continue
        row = out[e.name.removeprefix("nodecls::")]
        stack = [e]
        while stack:
            x = stack.pop()
            for k in x.kernels:
                fam = kernel_family(k.name)
                row["kernel_us"] += k.duration
                row["launches"] += 1
                row["families"][fam][0] += k.duration
                row["families"][fam][1] += 1
            stack.extend(x.cpu_children)
    return {c: {"kernel_us": round(v["kernel_us"], 1), "launches": v["launches"],
                "families": {f: {"kernel_us": round(a, 1), "launches": b} for f, (a, b) in
                             sorted(v["families"].items(), key=lambda kv: -kv[1][0])}}
            for c, v in sorted(out.items(), key=lambda kv: -kv[1]["kernel_us"])}


def device_kernels(prof):
    """GPU kernel events (no user annotations): per family time / launches, top kernels, busy time."""
    fam = defaultdict(lambda: [0.0, 0])
    names = defaultdict(lambda: [0.0, 0])
    spans = []
    for e in prof.events():
        if str(e.device_type) != "DeviceType.CUDA" or e.name.startswith("nodecls::") or e.is_user_annotation:
            continue
        d = e.time_range.elapsed_us()
        f = kernel_family(e.name)
        fam[f][0] += d
        fam[f][1] += 1
        names[e.name[:120]][0] += d
        names[e.name[:120]][1] += 1
        spans.append((e.time_range.start, e.time_range.end))
    spans.sort()
    busy, cur_s, cur_e = 0.0, None, None
    for s, t in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, t
        else:
            cur_e = max(cur_e, t)
    if cur_e is not None:
        busy += cur_e - cur_s
    total = sum(v[0] for v in fam.values())
    return {"kernel_us": round(total, 1), "launches": sum(v[1] for v in fam.values()), "busy_us": round(busy, 1),
            "first_to_last_us": round(spans[-1][1] - spans[0][0], 1) if spans else 0,
            "families": {f: {"kernel_us": round(a, 1), "launches": b, "share": round(a / total, 4) if total else None}
                         for f, (a, b) in sorted(fam.items(), key=lambda kv: -kv[1][0])},
            "top_kernels": [{"name": n, "kernel_us": round(a, 1), "launches": b}
                            for n, (a, b) in sorted(names.items(), key=lambda kv: -kv[1][0])[:15]]}


def node_class_sync(ex: Executor, inputs):
    """One eager run with a synchronize after every node: wall seconds and node counts per class."""
    acc = defaultdict(lambda: [0.0, 0])
    last = [None]

    def observer(node, value):
        torch.cuda.synchronize()
        t = time.perf_counter()
        c = node_class(node, ex.routes.get(node["id"], {}))
        acc[c][0] += t - last[0]
        acc[c][1] += 1
        last[0] = t

    torch.cuda.synchronize()
    t0 = last[0] = time.perf_counter()
    with torch.no_grad():
        ex.run(inputs=inputs, observer=observer, defer=True, keep_env=False)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    return {"total_seconds": total, "classes": {c: {"seconds": round(s, 4), "nodes": n, "share": round(s / total, 4)}
                                                for c, (s, n) in sorted(acc.items(), key=lambda kv: -kv[1][0])}}


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    res = {"config": cfg, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "contended": "shared GPU and CPU: see gpu_load per block (utilization includes other users' jobs)",
           "timings": {}}
    pre_routes = json.loads(Path(cfg["prefix_routes"]).read_text())
    stp_routes = json.loads(Path(cfg["step_routes"]).read_text())
    mk = lambda cap, r: Executor(cap, r, program="cc1128")                      # noqa: E731
    pre_e, stp_e = mk(cfg["prefix_capture"], pre_routes), mk(cfg["step_capture"], stp_routes)
    pre_g, stp_g = mk(cfg["prefix_capture"], pre_routes), mk(cfg["step_capture"], stp_routes)
    pin = Path(cfg["prefix_inputs"]) if cfg.get("prefix_inputs") else None
    pre_inputs = load_inputs(pre_e.capture, pre_e.nodes, pre_e.device, pin)
    step_base = load_inputs(stp_e.capture, stp_e.nodes, stp_e.device)
    users = [n["id"] for n in stp_e.nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    host = dict(np.load(cfg["host_inputs"]))
    emb = torch.from_numpy(host["time_embedding"].astype(np.float32)).to(stp_e.device)
    cap = capture_arrays(stp_e.capture)
    res["time_embedding_step0_equals_capture"] = bool(np.array_equal(
        host["time_embedding"][0].astype(np.float32).view(np.uint32), cap[2].reshape(-1).view(np.uint32)))
    x0 = step_base[users[0]]
    dt = torch.tensor(np.float32(DT), device=stp_e.device)
    run_e = lambda ex, inp: ex.run(inputs=inp, defer=True, keep_env=False)   # noqa: E731

    with torch.no_grad():
        block("prefix_eager", lambda: run_e(pre_e, pre_inputs), cfg, res)
        block("denoise_step_eager", lambda: run_e(stp_e, step_base), cfg, res)
        box = {}

        def chunk_e():
            box["x_eager"] = timed_chunk(pre_e, stp_e, pre_inputs, step_base, emb, x0)
        block("chunk_eager", chunk_e, cfg, res)
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        gpre = GraphPhase(pre_g, pre_inputs)
        gstp = GraphPhase(stp_g, step_base)
        torch.cuda.synchronize()
        res["graph_capture"] = {"seconds": time.perf_counter() - t, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                "prefix_checks": len(gpre.checks), "step_checks": len(gstp.checks)}
        block("prefix_graph", lambda: gpre(), cfg, res, reset_peak=False)
        res["prefix_graph_refusal"] = gpre.failed()
        block("denoise_step_graph", lambda: gstp(), cfg, res, reset_peak=False)
        res["step_graph_refusal"] = gstp.failed()

        def chunk_g():
            box["x_graph"] = graph_chunk(gpre, gstp, users, users[STEP_KV_FIRST:], emb, x0, dt)
        block("chunk_graph", chunk_g, cfg, res, reset_peak=False)
    xe, xg = to_numpy_raw(box["x_eager"]), to_numpy_raw(box["x_graph"])
    res["chunk_graph_equals_eager"] = {"words": int(xe.size), "mismatches": int(np.count_nonzero(xe != xg)),
                                       "x_sha256": __import__("hashlib").sha256(xe.tobytes()).hexdigest()}
    res["actions_first_row"] = xe.view(np.float32)[0, 0, :7].tolist()
    print("chunk graph == eager:", res["chunk_graph_equals_eager"], flush=True)
    (out / "bench.json").write_text(json.dumps(res, indent=1))

    if cfg.get("profile", True):
        from torch.profiler import ProfilerActivity, profile
        prof = {"classes": CLASSES}
        step_in = step_base
        prof["node_class_sync"] = {"prefix": node_class_sync(pre_e, pre_inputs),
                                   "denoise_step": node_class_sync(stp_e, step_in)}
        for name, ex, inp in (("prefix", pre_e, pre_inputs), ("denoise_step", stp_e, step_in)):
            orig = wrap_classes(ex)
            with torch.no_grad():
                run_e(ex, inp)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                with torch.no_grad():
                    run_e(ex, inp)
                torch.cuda.synchronize()
            ex.call = orig
            prof.setdefault("eager_kernels", {})[name] = {"by_class": class_kernels(p), "device": device_kernels(p)}
            del p
        for name, g in (("prefix", gpre), ("denoise_step", gstp)):
            g()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                t = time.perf_counter()
                g()
                torch.cuda.synchronize()
                wall = time.perf_counter() - t
            d = device_kernels(p)
            d["replay_wall_seconds_under_profiler"] = wall
            prof.setdefault("graph_kernels", {})[name] = d
            del p
        (out / "profile.json").write_text(json.dumps(prof, indent=1))
        for name, d in prof["graph_kernels"].items():
            print(f"graph replay {name}: kernels {d['launches']}, kernel time {d['kernel_us'] / 1e3:.1f} ms, "
                  f"busy {d['busy_us'] / 1e3:.1f} ms, first-to-last {d['first_to_last_us'] / 1e3:.1f} ms", flush=True)
            for f, v in d["families"].items():
                print(f"    {v['share'] * 100:5.1f}%  {v['kernel_us'] / 1e3:8.2f} ms  {v['launches']:6d}  {f}", flush=True)
    res["seconds"] = time.time() - t_start
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    ok = res["chunk_graph_equals_eager"]["mismatches"] == 0 and not res["prefix_graph_refusal"] \
        and not res["step_graph_refusal"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
