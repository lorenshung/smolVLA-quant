"""Time the IPT functional model on SmolVLA matmul shapes: numba (CPU reference), ipt_torch (GPU, eager and
torch.compile) and ipt_triton (GPU kernel). Every GPU result is also checked bit-for-bit against ipt_torch eager.

usage: CUDA_VISIBLE_DEVICES=1 python experiments/gpu_port/matrix/bench_ipt.py OUT.json [--skip-numba] [--macs-per-chunk N]

The per-chunk figure extrapolates from the slowest measured MAC rate; a chunk of lerobot/smolvla_libero (prefix plus
10 denoising steps, batch 1) is 2.61e11 multiply-accumulates in its matmuls, counted with a dispatch mode.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--macs-per-chunk", type=float, default=260561402880)
ap.add_argument("--skip-numba", action="store_true")
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()

import funct_models_ipt.ipt_torch.ipt_torch as it
import funct_models_ipt.ipt_triton.ipt_triton as itr
from funct_models_ipt.ipt_numba.ipt_rtl_linear import IPTLinearRTLFunction


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        y = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best, y


shapes = [(50, 720, 2048), (177, 960, 2560), (1024, 768, 3072)]
res = {"device": torch.cuda.get_device_name(0), "note": "best of reps; host shared with other jobs", "rows": []}
compiled = torch.compile(it._tile_step, dynamic=True)
for (M, K, N) in shapes:
    torch.manual_seed(0)
    x = torch.randn(M, K)
    w = torch.randn(N, K) * 0.05
    xc, wc = it.encode_e4m3(x.cuda()), it.encode_e4m3(w.cuda())
    row = {"shape": [M, K, N], "macs": M * K * N}
    it._STEP = it._tile_step
    row["torch_eager_s"], ref = timed(lambda: it.ipt_bits(xc, wc), 1)
    it._STEP = compiled
    row["torch_compiled_s"], y = timed(lambda: it.ipt_bits(xc, wc), a.reps)
    row["torch_compiled_exact"] = bool(torch.equal(y, ref))
    for bm in (1, 2, 4, 8, 16):
        try:
            row[f"triton_bm{bm}_s"], y = timed(lambda: itr.ipt_bits(xc, wc, block_m=bm), a.reps)
            row[f"triton_bm{bm}_exact"] = bool(torch.equal(y, ref))
        except Exception as e:  # e.g. out of resources at a large block
            row[f"triton_bm{bm}_error"] = repr(e)[:120]
    tri = [(row[k], k) for k in row if k.startswith("triton_bm") and k.endswith("_s")]
    row["triton_best_s"], row["triton_best"] = min(tri)
    if not a.skip_numba:
        f = IPTLinearRTLFunction()
        f(x[:2], w)  # JIT + weight preparation outside the timing
        t0 = time.perf_counter()
        f(x, w)
        row["numba_s"] = time.perf_counter() - t0
    res["rows"].append(row)
    print(json.dumps(row), flush=True)

for key in ("torch_compiled_s", "triton_best_s", "numba_s"):
    rates = [r["macs"] / r[key] for r in res["rows"] if key in r]
    if rates:
        res[f"extrap_chunk_{key}"] = a.macs_per_chunk / min(rates)
print(json.dumps({k: v for k, v in res.items() if k.startswith("extrap")}))
json.dump(res, open(a.out, "w"), indent=1)
