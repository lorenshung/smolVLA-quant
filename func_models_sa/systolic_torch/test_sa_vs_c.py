"""Bit-exactness of func_models_sa/systolic_torch (torch ops) and func_models_sa/systolic_triton (Triton kernel)
against the systolic-array C model (func_models_sa/systolic_c, compiled at first use by systolic_array_rtl_linear).

The reference is called at the code level: E4M3 bytes in, raw uint16 output words out (sa_shim_linear_call, i.e.
systolic_array_linear.h:sa_linear_call), so no float rescale is involved. Also reports how often the IPT unit gives a
different word than the SA unit on the same operands.

Run:  CUDA_VISIBLE_DEVICES=1 python -m func_models_sa.systolic_torch.test_sa_vs_c --impl torch|triton|cuda
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time

import numpy as np
import torch

from func_models_sa.systolic_c.systolic_array_rtl_linear import _get_lib
from func_models_sa.systolic_torch import sa_bits as torch_sa_bits

IMPL = torch_sa_bits


def c_sa_bits(a, w, b, scale_exp, out_e4m3, rows=32, cols=32):
    lib = _get_lib()
    a = np.ascontiguousarray(a, dtype=np.uint8)
    w = np.ascontiguousarray(w, dtype=np.uint8)
    M, K = a.shape
    N = w.shape[0]
    P = ctypes.POINTER(ctypes.c_uint8)
    bp = ctypes.cast(None, P)
    if b is not None:
        b = np.ascontiguousarray(b, dtype=np.uint8)
        bp = b.ctypes.data_as(P)
    out = np.empty(M * N, dtype=np.uint16)
    lib.sa_shim_linear_call(rows, cols, a.ctypes.data_as(P), w.ctypes.data_as(P), bp, M, K, N, int(scale_exp),
                            1 if out_e4m3 else 0, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
    return out.reshape(M, N).astype(np.int32)


def ours(a, w, b, se, e4, device):
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.uint8, device=device)
    return IMPL(t(a), t(w), t(b) if b is not None else None, se, e4).cpu().numpy()


def compare(name, ref, got, results):
    mism = int(((ref.astype(np.int64) & 0xFFFF) != (got.astype(np.int64) & 0xFFFF)).sum())
    results.append({"case": name, "words": int(ref.size), "mismatches": mism})
    print(json.dumps(results[-1]), flush=True)


def enc(x):
    from funct_models_ipt.e4m3_input import float_to_e4m3_bytes_np
    return float_to_e4m3_bytes_np(np.asarray(x, dtype=np.float32))


def run_cases(device, results, rng):
    for (M, K, N) in [(1, 1, 1), (3, 31, 5), (4, 32, 32), (5, 33, 33), (7, 100, 70), (16, 257, 65), (4, 3072, 40)]:
        for has_b in (False, True):
            for e4 in (False, True):
                a = rng.integers(0, 256, (M, K))
                w = rng.integers(0, 256, (N, K))
                b = rng.integers(0, 256, N) if has_b else None
                se = int(rng.integers(-140, 140)) if e4 else 0
                compare(f"codes M{M} K{K} N{N} bias{int(has_b)} e4m3out{int(e4)} se{se}",
                        c_sa_bits(a, w, b, se, e4), ours(a, w, b, se, e4, device), results)
    a = np.arange(256)[:, None].repeat(256, 1)
    w = (np.arange(256)[None, :] + np.arange(64)[:, None]) % 256
    compare("codes all pairs 256x256x64", c_sa_bits(a, w, None, 0, False), ours(a, w, None, 0, False, device), results)
    K = 128

    def fl(name, x, wf, bf=None, se=0, e4=False):
        a, w = enc(x), enc(wf)
        b = enc(bf) if bf is not None else None
        compare(name, c_sa_bits(a, w, b, se, e4), ours(a, w, b, se, e4, device), results)

    for (M, K2, N) in [(8, 64, 48), (13, 333, 70), (50, 720, 96)]:
        x = rng.standard_normal((M, K2))
        wf = rng.standard_normal((N, K2)) * 0.1
        fl(f"randn M{M} K{K2} N{N}", x, wf)
        fl(f"randn+bias M{M} K{K2} N{N}", x, wf, rng.standard_normal(N))
        fl(f"randn e4m3out se3 M{M} K{K2} N{N}", x, wf, None, 3, True)
    fl("zeros", np.zeros((4, K)), np.zeros((8, K)))
    fl("saturation ~448 (overflow to max finite)", np.full((4, K), 440.0), np.full((8, K), 447.0))
    fl("underflow (products ~2^-12)", np.full((4, K), 0.0157), np.full((8, K), 0.0157))
    xc = rng.standard_normal((5, K))
    xc[:, K // 2:] = -xc[:, :K // 2]
    fl("cancellation", xc, np.ones((7, K)))
    fl("dynamic range 2^-8..2^8", rng.standard_normal((6, K)) * 2.0 ** rng.integers(-8, 9, (6, K)),
       rng.standard_normal((10, K)) * 2.0 ** rng.integers(-6, 7, (10, K)))
    a = np.full((4, K), 0x7F)
    w = np.full((6, K), 0xFF)
    compare("0x7F x 0xFF codes (read as 480)", c_sa_bits(a, w, None, 0, False), ours(a, w, None, 0, False, device), results)
    a = rng.integers(1, 8, (4, K)) | (rng.integers(0, 2, (4, K)) << 7)   # subnormal codes
    w = rng.integers(0, 256, (6, K))
    compare("subnormal act codes", c_sa_bits(a, w, None, 0, False), ours(a, w, None, 0, False, device), results)


def ipt_vs_sa(results, rng, device):
    """How often the two matrix units disagree (BF16 words) on Gaussian operands."""
    from funct_models_ipt.ipt_torch import ipt_bits
    x = rng.standard_normal((64, 960))
    wf = rng.standard_normal((256, 960)) * 0.05
    a = torch.tensor(enc(x), dtype=torch.uint8, device=device)
    w = torch.tensor(enc(wf), dtype=torch.uint8, device=device)
    sa = torch_sa_bits(a, w).cpu().numpy()
    ip = ipt_bits(a, w).cpu().numpy()
    f = lambda v: ((v.astype(np.uint32) & 0xFFFF) << 16).view(np.float32)
    rel = np.abs(f(sa) - f(ip)) / np.maximum(np.abs(f(sa)), 1e-30)
    out = {"case": "IPT vs SA, randn 64x960x256", "words": int(sa.size),
           "lanes_differ_frac": float((sa != ip).mean()), "median_rel_diff_where_differ": float(np.median(rel[sa != ip]))}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--impl", choices=["torch", "triton", "cuda"], default="torch")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.impl == "triton":
        from func_models_sa.systolic_triton import sa_bits as triton_sa_bits
        IMPL = triton_sa_bits
    elif a.impl == "cuda":
        from func_models_sa.systolic_cuda import sa_bits as cuda_sa_bits
        IMPL = cuda_sa_bits
    rng = np.random.default_rng(0)
    results = []
    t0 = time.time()
    run_cases(a.device, results, rng)
    diff = ipt_vs_sa(results, rng, a.device)
    total = sum(r["mismatches"] for r in results)
    summary = {"impl": a.impl, "cases": len(results), "words": sum(r["words"] for r in results), "mismatches": total,
               "device": a.device, "seconds": round(time.time() - t0, 1), "ipt_vs_sa": diff}
    print(json.dumps(summary))
    if a.out:
        json.dump({"summary": summary, "cases": results}, open(a.out, "w"), indent=1)
    sys.exit(1 if total else 0)
