"""Exhaustive check over all 2^32 binary32 inputs: fx_executor.host_math_cc's GPU functions vs their C references.

  expf / tanhf / erff   host_math_cc.{expf,tanhf,erff}_cr  vs merlin host-math (CORE-MATH cr_*, the deploy's x86 build)
                        NaN policy: candidate NaNs canonicalised to 0x7fc00000, then every word compared
  sleef_expf / silu     host_math_cc.{sleef_expf,silu_f32} vs the C transcription of host.py (exhaustive_cc.c)
                        NaN policy: NaN == NaN (payload not compared), every other word compared

usage: python -m fx_executor.tests.exhaustive_cc LIB.so OUT.json [FUNC ...]   (OMP_NUM_THREADS caps the C side)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import time

import numpy as np
import torch

from fx_executor import host_math_cc as H

CANDIDATES = {"expf": (H.expf_cr, "canonical"), "tanhf": (H.tanhf_cr, "canonical"), "erff": (H.erff_cr, "canonical"),
              "sleef_expf": (H.sleef_expf, "nan_equal"), "silu": (H.silu_f32, "nan_equal")}


def check(lib, func, chunk_log2=25):
    fn = getattr(lib, "batch_" + func)
    fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
    cand, policy = CANDIDATES[func]
    dev = torch.device("cuda")
    n = 1 << chunk_log2
    bad, first, h, t0 = 0, [], hashlib.sha256(), time.time()
    ref = np.empty(n, np.uint32)
    canon = torch.tensor(0x7FC00000, dtype=torch.int32, device=dev)
    for c in range((1 << 32) // n):
        fn(c * n, n, ref.ctypes.data)
        h.update(ref.tobytes())
        x = torch.arange(c * n, (c + 1) * n, dtype=torch.int64, device=dev).to(torch.int32).view(torch.float32)
        y = cand(x)
        r = torch.from_numpy(ref.view(np.int32)).to(dev)
        if policy == "canonical":
            yb = torch.where(torch.isnan(y), canon, y.view(torch.int32))
            m = yb != r
        else:
            yb = y.view(torch.int32)
            m = (yb != r) & ~(torch.isnan(y) & torch.isnan(r.view(torch.float32)))
        k = int(m.sum())
        if k:
            bad += k
            for i in torch.nonzero(m).flatten()[:5].cpu().numpy():
                first.append([hex((c * n + int(i)) & 0xFFFFFFFF), hex(int(r[i]) & 0xFFFFFFFF), hex(int(yb[i]) & 0xFFFFFFFF)])
    return {"function": func, "candidate": f"fx_executor.host_math_cc.{cand.__name__}", "nan_policy": policy,
            "inputs": 1 << 32, "mismatches": bad, "first": first[:20], "reference_table_sha256": h.hexdigest(),
            "seconds": round(time.time() - t0, 2)}


def main():
    lib = ctypes.CDLL(sys.argv[1])
    funcs = sys.argv[3:] or list(CANDIDATES)
    rows = []
    for f in funcs:
        rows.append(check(lib, f))
        print(json.dumps(rows[-1]), flush=True)
    out = {"functions": rows, "inputs": len(rows) << 32, "mismatches": sum(r["mismatches"] for r in rows),
           "ok": all(r["mismatches"] == 0 for r in rows), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0)}
    open(sys.argv[2], "w").write(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
