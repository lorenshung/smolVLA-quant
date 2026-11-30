"""Per-kernel timings of the CUDA and Triton kernels the phase benchmark (bench_backends) does not reach on the cc1128
program: row reduces, unary tables, add / max, FP8 pack / unpack, the systolic array, and the fused host softmax /
layer_norm against host_math_cc's torch versions. CUDA-event medians after warm-up, on representative shapes.

  flock /scratch/lorenhung/demo-out/.local-gpu-timing.lock python -m fx_executor.bench_micro OUT.json [--repeats 30]
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from .bench_backends import time_kernel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=30)
    a = ap.parse_args()
    from func_models_sa.systolic_cuda import sa_bits as sa_cuda
    from func_models_sa.systolic_triton import sa_bits as sa_triton
    from funct_models_vector.torch_port.vec_cuda import CudaLanes
    from funct_models_vector.torch_port.vec_triton import TritonLanes

    from . import host_math_cc as HM
    from . import host_math_cuda as HC
    g = torch.Generator(device="cuda")
    g.manual_seed(0)
    C, T = CudaLanes(), TritonLanes()
    w = lambda *s: torch.randint(0x2000, 0x4200, s, device="cuda", dtype=torch.int32, generator=g)  # noqa: E731
    big, big2 = w(1 << 20), w(1 << 20)
    rows = w(15 * 50, 1024)
    lo, hi, slots = w(1 << 16, 16), w(1 << 16, 16), w(1 << 16, 16)
    a8 = torch.randint(0, 0x7F, (50, 720), device="cuda", dtype=torch.uint8, generator=g)
    w8 = torch.randint(0, 0x7F, (720, 720), device="cuda", dtype=torch.uint8, generator=g)
    sc = torch.randn(15, 50, 1024, device="cuda", generator=g) * 4
    lnx = (torch.randn(1024, 768, device="cuda", generator=g) * 3).to(torch.bfloat16)
    lnw = torch.randn(768, device="cuda", generator=g).to(torch.bfloat16)
    cases = [
        ("ew add, 2^20 words", lambda L: L.ew("add", big, big2)),
        ("ew pairmax, 2^20 words", lambda L: L.ew("pairmax", big, big2)),
        ("ew exp table, 2^20 words", lambda L: L.ew("exp", big)),
        ("ew rcp table, 2^20 words", lambda L: L.ew("rcp", big)),
        ("row rsum [750, 1024] -> [750, 32]", lambda L: L.row("rsum", rows)),
        ("row rmax [750, 1024] -> [750, 32]", lambda L: L.row("rmax", rows)),
        ("fp8 pack 2^16 x 16 slots", lambda L: L.fp8_pack(lo, hi, 130)),
        ("fp8 unpack 2^16 x 16 slots", lambda L: L.fp8_unpack(slots, 130)),
    ]
    res = []
    for name, fn in cases:
        res.append({"kernel": name, "triton_us": round(time_kernel(lambda: fn(T), a.repeats), 2),
                    "cuda_us": round(time_kernel(lambda: fn(C), a.repeats), 2)})
    res.append({"kernel": "systolic array 50 x 720 x 720", "triton_us": round(time_kernel(lambda: sa_triton(a8, w8), a.repeats), 2),
                "cuda_us": round(time_kernel(lambda: sa_cuda(a8, w8), a.repeats), 2)})
    res.append({"kernel": "host softmax f32 [15, 50, 1024] (torch host_math_cc vs fused)",
                "torch_us": round(time_kernel(lambda: HM.softmax_f32(sc, -1), max(3, a.repeats // 5)), 2),
                "cuda_us": round(time_kernel(lambda: HC.softmax_f32(sc, -1), a.repeats), 2)})
    res.append({"kernel": "host BF16 layer_norm [1024, 768] (torch host_math_cc vs fused)",
                "torch_us": round(time_kernel(lambda: HM.layer_norm_bf16(lnx, 1, lnw, lnw, 1e-6), 3), 2),
                "cuda_us": round(time_kernel(lambda: HC.layer_norm_bf16(lnx, 1, lnw, lnw, 1e-6), a.repeats), 2)})
    out = {"device": torch.cuda.get_device_name(), "repeats": a.repeats,
           "note": "shared GPU (another user's job): contended timings", "kernels": res}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
