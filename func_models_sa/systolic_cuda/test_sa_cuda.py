"""SA CUDA kernel (systolic_cuda) vs the Triton kernel (systolic_triton) vs the torch port (systolic_torch), zero
tolerance (the C model comparison is func_models_sa/systolic_torch/test_sa_vs_c.py --impl cuda):

  K=1 exhaustive   all 256 activation codes x all 65536 (weight code, bias code) lanes = 2^24 words, BF16 pop and
                   OutE4M3 pop (per-lane scale exponent in [-140, 140])
  K=2 sweep        all 2^16 (a0, a1) rows x 256 (w0, w1) lanes on a random lane set, bias or none: every addend the
                   second step can see from a first-step word
  random shapes    ragged M, N, K (K up to 300), uniform codes (subnormal, NaN, 0x7F), bias or none, either pop

Run: CUDA_VISIBLE_DEVICES=0 python -m func_models_sa.systolic_cuda.test_sa_cuda [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

from func_models_sa.systolic_cuda import sa_bits as cuda_bits
from func_models_sa.systolic_torch import sa_bits as torch_bits
from func_models_sa.systolic_triton import sa_bits as triton_bits
from nvrtc_kernels import launch_counts

DEV = "cuda"
ROWS = []
FAIL = [0]


def neq(x, y):
    return int((x.to(torch.int64) != y.to(torch.int64)).sum())


def record(name, words, **diffs):
    row = {"check": name, "words": int(words), **diffs}
    FAIL[0] += sum(diffs.values())
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def k1_exhaustive():
    a = torch.arange(256, device=DEV, dtype=torch.int32).to(torch.uint8).reshape(256, 1)
    lanes = torch.arange(65536, device=DEV, dtype=torch.int32)
    w = (lanes & 0xFF).to(torch.uint8).reshape(65536, 1)
    b = (lanes >> 8).to(torch.uint8)
    g = torch.Generator(device=DEV)
    g.manual_seed(3)
    se = torch.randint(-140, 141, (65536,), device=DEV, dtype=torch.int32, generator=g)
    for e4m3 in (False, True):
        s = se if e4m3 else 0
        cu, tr, to = cuda_bits(a, w, b, s, e4m3), triton_bits(a, w, b, s, e4m3), torch_bits(a, w, b, s, e4m3)
        record(f"K=1 all a x w x bias {'e4m3' if e4m3 else 'bf16'}", cu.numel(), cuda_vs_triton=neq(cu, tr),
               cuda_vs_torch=neq(cu, to), triton_vs_torch=neq(tr, to))


def k2_sweep():
    g = torch.Generator(device=DEV)
    g.manual_seed(4)
    idx = torch.arange(65536, device=DEV, dtype=torch.int32)
    a = torch.stack([idx & 0xFF, idx >> 8], 1).to(torch.uint8)
    for with_bias in (False, True):
        w = torch.randint(0, 256, (256, 2), device=DEV, dtype=torch.uint8, generator=g)
        b = torch.randint(0, 256, (256,), device=DEV, dtype=torch.uint8, generator=g) if with_bias else None
        cu, tr, to = cuda_bits(a, w, b), triton_bits(a, w, b), torch_bits(a, w, b)
        record(f"K=2 all (a0, a1) x 256 random lanes bias{int(with_bias)}", cu.numel(), cuda_vs_triton=neq(cu, tr),
               cuda_vs_torch=neq(cu, to), triton_vs_torch=neq(tr, to))


def random_shapes(n_cases, seed):
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    words, d = 0, {"cuda_vs_triton": 0, "cuda_vs_torch": 0}
    for _ in range(n_cases):
        M, N, K = int(rng.integers(1, 200)), int(rng.integers(1, 150)), int(rng.integers(1, 301))
        a = torch.randint(0, 256, (M, K), device=DEV, dtype=torch.uint8, generator=g)
        w = torch.randint(0, 256, (N, K), device=DEV, dtype=torch.uint8, generator=g)
        b = torch.randint(0, 256, (N,), device=DEV, dtype=torch.uint8, generator=g) if rng.random() < 0.5 else None
        e4m3 = bool(rng.random() < 0.3)
        s = int(rng.integers(-140, 141)) if e4m3 else 0
        cu = cuda_bits(a, w, b, s, e4m3)
        words += cu.numel()
        d["cuda_vs_triton"] += neq(cu, triton_bits(a, w, b, s, e4m3))
        d["cuda_vs_torch"] += neq(cu, torch_bits(a, w, b, s, e4m3))
    record(f"random shapes x{n_cases} (M<200, N<150, K<=300, bias/none, both pops)", words, **d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    k1_exhaustive()
    k2_sweep()
    random_shapes(200, 6)
    summary = {"checks": len(ROWS), "words": sum(r["words"] for r in ROWS), "failures": FAIL[0],
               "seconds": round(time.time() - t0, 1), "cuda_launches": launch_counts(),
               "device": torch.cuda.get_device_name()}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summary, "rows": ROWS}, f, indent=1)
    return 0 if FAIL[0] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
