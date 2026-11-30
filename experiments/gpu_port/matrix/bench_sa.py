"""Time the systolic-array functional model on SmolVLA matmul shapes: the C model (CPU reference, code level),
systolic_torch (GPU, torch.compile'd step) and systolic_triton (GPU kernel); GPU results are checked bit-for-bit
against the C model where it was run, else against systolic_torch.

usage: CUDA_VISIBLE_DEVICES=1 python experiments/gpu_port/matrix/bench_sa.py OUT.json [--c-max-macs N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--c-max-macs", type=float, default=5e8)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--macs-per-chunk", type=float, default=260561402880)
a = ap.parse_args()

from func_models_sa.systolic_torch import sa_bits as sa_torch
from func_models_sa.systolic_triton import sa_bits as sa_triton
from func_models_sa.systolic_torch.test_sa_vs_c import c_sa_bits
from funct_models_ipt.ipt_torch.ipt_torch import encode_e4m3


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    best, y = None, None
    for _ in range(reps):
        t0 = time.perf_counter()
        y = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best, y


res = {"device": torch.cuda.get_device_name(0), "note": "best of reps; host shared with other jobs", "rows": []}
for (M, K, N) in [(50, 720, 2048), (177, 960, 2560), (1024, 768, 3072)]:
    torch.manual_seed(0)
    xc = encode_e4m3(torch.randn(M, K).cuda())
    wc = encode_e4m3((torch.randn(N, K) * 0.05).cuda())
    row = {"shape": [M, K, N], "macs": M * K * N}
    row["torch_s"], ref = timed(lambda: sa_torch(xc, wc), 1)
    for bm, bn in ((16, 32), (32, 32), (32, 64), (64, 64)):
        row[f"triton_{bm}x{bn}_s"], y = timed(lambda: sa_triton(xc, wc, block_m=bm, block_n=bn), a.reps)
        row[f"triton_{bm}x{bn}_exact_vs_torch"] = bool(torch.equal(y, ref))
    tri = [(row[k], k) for k in row if k.startswith("triton_") and k.endswith("_s")]
    row["triton_best_s"], row["triton_best"] = min(tri)
    if M * K * N <= a.c_max_macs:
        xn, wn = xc.cpu().numpy(), wc.cpu().numpy()
        t0 = time.perf_counter()
        c = c_sa_bits(xn, wn, None, 0, False)
        row["c_s"] = time.perf_counter() - t0
        row["torch_exact_vs_c"] = bool((c == (ref.cpu().numpy() & 0xFFFF)).all())
    res["rows"].append(row)
    print(json.dumps(row), flush=True)
for key in ("torch_s", "triton_best_s", "c_s"):
    rates = [r["macs"] / r[key] for r in res["rows"] if key in r]
    if rates:
        res[f"extrap_chunk_{key}"] = a.macs_per_chunk / min(rates)
print(json.dumps({k: v for k, v in res.items() if k.startswith("extrap")}))
json.dump(res, open(a.out, "w"), indent=1)
