"""Bit-exactness of the GPU vector ports against the Python lane-box models.

usage: PYTHONPATH=. python experiments/gpu_port/vector/vector_bitexact.py OUT.json [--device cuda] [--quick] [--no-triton]

Reference: VectorEngineModel.execute (the lane boxes) on BF16 bit patterns, plus
AddSubSumVec.compute_now(isSum=True) and VectorRTLFunctions for the float adapters.
Implementations checked: TorchLanes (torch port), TritonLanes (Triton kernels), and the
float adapters TorchVectorRTLFunctions / TritonVectorRTLFunctions.

Each check is reported as {"cases": N, "mismatches": M}:
  unary/*        all 65536 BF16 patterns; reference rebuilt here with inputs in shuffled lane
                 positions (independent of the cached tables, and a lane-independence check)
  binary/*       add, sub, mul, pairmax, pairmin: every pattern against 32 fixed operands,
                 1M uniformly random pairs (NaN, inf, subnormals included), near-cancellation
                 pairs, the cross product of an edge set
  binary/mul_pow2  mul of every pattern by every power of two 2^-126..2^127, both signs (the
                 compiler restores exponents after matmuls with VPU mul by powers of two)
  row/*          rsum, rmax, rmin on 32-lane rows (random bits, normals with specials)
  lanebox/rsum16 AddSubSumVec's own 16-lane rsum (pairs i, i+8; raw slice)
  col/*          csum, cmax, cmin, streamed rows
  fp8/pack, fp8/unpack  every BF16 pattern / every slot value, across all 256 E8M0 scale bytes
                 (14 with --quick); pack is the compiler's activation quantization (bf16_to_fp8)
  vli/*          vliAll, vliRow, vliCol, vliOne
  adapter/*      float-tensor adapters vs VectorRTLFunctions (float32 and bfloat16 inputs)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import numpy as np
import torch

from funct_models_vector.lane_boxes.add_sub_sum_vec import AddSubSumReq
from funct_models_vector.vector_engine_model import VectorEngineModel
from funct_models_vector.vector_params import VectorParams
from funct_models_vector.vector_rtl_forward import VectorRTLFunctions
from funct_models_vector.torch_port import vec_torch as vt
from funct_models_vector.torch_port.luts import UNARY_OPS, build_tables

EDGES = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080, 0x0040, 0x3F80, 0xBF80, 0x3F81,
         0xBF81, 0x3FFF, 0x4000, 0xC000, 0x7F7F, 0xFF7F, 0x7F7E, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81,
         0xFF81, 0x5F80, 0x1F80, 0x2000, 0x6000, 0x0100, 0x3F00, 0x4B00, 0x3400, 0x3C00, 0x0081, 0x00FF,
         0xC2B2, 0xC2C8, 0xC300, 0xC400, 0xC780, 0x42B2, 0x42C8]   # ln-range edges for exp (+-89, +-100, ...)


def engine():
    return VectorEngineModel(dataclasses.replace(VectorParams(), num_lanes=16))


def ref_binary(model, op, a, b):
    out = np.empty(len(a), dtype=np.int64)
    for i in range(0, len(a), 16):
        ca = [int(v) for v in a[i:i + 16]]
        cb = [int(v) for v in b[i:i + 16]]
        pad = 16 - len(ca)
        r = model.execute(op, a_vec=ca + [0] * pad, b_vec=cb + [0] * pad)
        out[i:i + 16] = np.asarray(r[:16 - pad], dtype=np.int64) & 0xFFFF
    return out


def mism(ref, got):
    ref = np.asarray(ref, dtype=np.int64) & 0xFFFF
    got = np.asarray(got, dtype=np.int64) & 0xFFFF
    return {"cases": int(ref.size), "mismatches": int((ref != got).sum())}


def npy(t):
    return t.detach().cpu().numpy().astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-triton", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)
    rng = np.random.default_rng(0)
    model = engine()
    impls = {"torch": vt.TorchLanes()}
    if not a.no_triton and dev.type == "cuda":
        from funct_models_vector.torch_port.vec_triton import TritonLanes
        impls["triton"] = TritonLanes()
    res = {"device": str(dev), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None, "checks": {}}
    C = res["checks"]

    def save():
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)

    def log(k, v):
        C[k] = v
        print(k, json.dumps(v), flush=True)
        save()

    def T(x):
        return torch.from_numpy(np.asarray(x, dtype=np.int32)).to(dev)

    # ---- unary: exhaustive, reference rebuilt with shuffled lanes
    ref_tables = build_tables(perm_seed=12345)
    allbits = T(np.arange(65536))
    for op in UNARY_OPS:
        for name, L in impls.items():
            log(f"unary/{op}/{name}", mism(ref_tables[op], npy(L.execute(op, allbits))))
    x = vt.bf16_bits_to_f32(torch.arange(65536, dtype=torch.int32))
    neg = (x < -88) & torch.isfinite(x)
    res["exp_wrap_note"] = {"inputs_below_-88": int(neg.sum()),
                            "of_which_exp_nonzero": int((ref_tables["exp"][neg.numpy()] & 0x7FFF != 0).sum())}

    # ---- binary
    n_rand = 100_000 if a.quick else 1_000_000
    fixed = np.array(EDGES[:20] + list(rng.integers(0, 65536, 12)), dtype=np.int64)
    base_a = rng.integers(0, 65536, 4096) if a.quick else np.arange(65536)
    sweep_a = np.repeat(base_a, len(fixed))
    sweep_b = np.tile(fixed, len(base_a))
    edge_a = np.repeat(np.array(EDGES), len(EDGES))
    edge_b = np.tile(np.array(EDGES), len(EDGES))
    rand_a, rand_b = rng.integers(0, 65536, n_rand), rng.integers(0, 65536, n_rand)
    e = rng.integers(1, 255, n_rand // 4)
    near_a = (rng.integers(0, 2, e.size) << 15) | (e << 7) | rng.integers(0, 128, e.size)
    near_b = (rng.integers(0, 2, e.size) << 15) | (np.clip(e + rng.integers(-2, 3, e.size), 0, 255) << 7) | \
        rng.integers(0, 128, e.size)
    A = np.concatenate([sweep_a, edge_a, rand_a, near_a])
    B = np.concatenate([sweep_b, edge_b, rand_b, near_b])
    At, Bt = T(A), T(B)
    for op in ("add", "sub", "mul", "pairmax", "pairmin"):
        ref = ref_binary(model, op, A, B)
        for name, L in impls.items():
            got = npy(L.execute(op, At, Bt))
            r = mism(ref, got)
            if r["mismatches"]:
                bad = np.nonzero((ref & 0xFFFF) != (got & 0xFFFF))[0][:8]
                r["examples"] = [[hex(int(A[i])), hex(int(B[i])), hex(int(ref[i])), hex(int(got[i]))] for i in bad]
            log(f"binary/{op}/{name}", r)

    # mul by exact powers of two (exponent restoration after matmuls)
    pw = np.array([(s << 15) | (e << 7) for s in (0, 1) for e in range(1, 255)], dtype=np.int64)
    base = rng.integers(0, 65536, 2048) if a.quick else np.arange(65536)
    A2, B2 = np.repeat(base, len(pw)), np.tile(pw, len(base))
    ref = ref_binary(model, "mul", A2, B2)
    for name, L in impls.items():
        log(f"binary/mul_pow2/{name}", mism(ref, npy(L.execute("mul", T(A2), T(B2)))))
    del A2, B2, ref

    # ---- row reductions
    n_rows = 20_000 if a.quick else 100_000
    rows_bits = rng.integers(0, 65536, (n_rows // 2, 32))
    normals = npy(vt.f32_to_bf16_bits(torch.from_numpy(rng.standard_normal((n_rows // 2, 32)).astype(np.float32))))
    sp = rng.integers(0, n_rows // 2, n_rows // 20)
    normals[sp, rng.integers(0, 32, sp.size)] = rng.choice(np.array(EDGES), sp.size)
    rows = np.concatenate([rows_bits, normals])
    rows_t = T(rows)
    for op in ("rsum", "rmax", "rmin"):
        ref = np.array([model.execute(op, a_vec=[int(v) for v in r])[0] & 0xFFFF for r in rows])
        for name, L in impls.items():
            log(f"row/{op}/{name}", mism(ref, npy(L.execute(op, rows_t))))

    # AddSubSumVec's own rsum (16 lanes)
    rows16 = rows[:, :16]
    ref = np.array([model.add_sub_sum.compute_now(AddSubSumReq(aVec=[int(v) for v in r], isSum=True)).result[0]
                    for r in rows16])
    log("lanebox/rsum16/torch", mism(ref, npy(vt.rsum16_lanebox_bits(T(rows16)))))

    # ---- col reductions (streamed rows)
    for op in ("csum", "cmax", "cmin"):
        tot = {name: [0, 0] for name in impls}
        for trial in range(60):
            n = int(rng.integers(1, 200))
            blk = rows[rng.integers(0, len(rows), n), :16] if trial % 2 else \
                npy(vt.f32_to_bf16_bits(torch.from_numpy(
                    (rng.standard_normal((n, 16)) * 10 ** rng.uniform(-3, 3)).astype(np.float32))))
            ref = np.array(model.stream_col_reduce(op, [[int(v) for v in r] for r in blk]))
            for name, L in impls.items():
                got = npy(L.execute(op, T(blk)))
                tot[name][0] += ref.size
                tot[name][1] += int(((ref & 0xFFFF) != (got & 0xFFFF)).sum())
        for name, (c, m) in tot.items():
            log(f"col/{op}/{name}", {"cases": c, "mismatches": m})

    # ---- FP8 pack: every BF16 pattern, across scale bytes
    scales = [0, 1, 2, 64, 120, 126, 127, 128, 133, 140, 200, 253, 254, 255] if a.quick else list(range(256))
    lo_all = np.arange(65536).reshape(-1, 16)
    hi_all = np.roll(np.arange(65536), 12345).reshape(-1, 16)
    tot = {name: [0, 0] for name in impls}
    for s in scales:
        ref = np.array([model.execute("fp8pack", a_vec=[int(v) for v in l], b_vec=[int(v) for v in h],
                                      scale_e8m0=s) for l, h in zip(lo_all, hi_all)])
        for name, L in impls.items():
            got = npy(L.execute("fp8pack", T(lo_all), T(hi_all), scale_e8m0=s))
            tot[name][0] += ref.size
            tot[name][1] += int(((ref & 0xFFFF) != (got & 0xFFFF)).sum())
    for name, (c, m) in tot.items():
        log(f"fp8/pack/{name}", {"cases": c, "mismatches": m, "scale_bytes": len(scales)})

    # ---- FP8 unpack: every 16-bit slot value, across scale bytes
    slots = np.arange(65536).reshape(-1, 16)
    tot = {name: [0, 0] for name in impls}
    for s in scales:
        ref = np.array([model.execute("fp8unpack", a_vec=[int(v) for v in r], scale_e8m0=s) for r in slots])
        for name, L in impls.items():
            got = npy(L.execute("fp8unpack", T(slots), scale_e8m0=s))
            tot[name][0] += ref.size
            tot[name][1] += int(((ref & 0xFFFF) != (got & 0xFFFF)).sum())
    for name, (c, m) in tot.items():
        log(f"fp8/unpack/{name}", {"cases": c, "mismatches": m, "scale_bytes": len(scales)})

    # ---- vli
    for op in ("vliAll", "vliRow", "vliCol", "vliOne"):
        mm = c = 0
        for imm in [0, 1, 0x3F80, 0x7FFF, 0x8000, 0xFFFF, -1, -32768, 70000]:
            for row_idx in (0, 1, 31):
                ref = np.array(model.execute(op, imm=imm, row_idx=row_idx))
                got = npy(vt.TorchLanes.execute(impls["torch"], op, imm=imm, row_idx=row_idx))
                c += ref.size
                mm += int(((ref & 0xFFFF) != (got & 0xFFFF)).sum())
        log(f"vli/{op}/torch", {"cases": c, "mismatches": mm})

    # ---- float adapters vs VectorRTLFunctions
    vrf = VectorRTLFunctions(16)
    adapters = {"torch": vt.TorchVectorRTLFunctions(16)}
    if "triton" in impls:
        from funct_models_vector.torch_port.vec_triton import TritonVectorRTLFunctions
        adapters["triton"] = TritonVectorRTLFunctions(16)
    g = torch.Generator().manual_seed(0)
    xf = torch.cat([torch.randn(8192, generator=g) * 3, vt.bf16_bits_to_f32(torch.tensor(EDGES, dtype=torch.int32)),
                    torch.tensor([1e-40, -1e-40, 3.4e38, -3.4e38, float("nan")])])
    xf = xf[: (xf.numel() // 32) * 32]
    yf = xf.flip(0) * 0.7
    for dt in (torch.float32, torch.bfloat16):
        xa, ya = xf.to(dt), yf.to(dt)
        for meth, args in [("add", 2), ("sub", 2), ("mul", 2), ("exp", 1), ("rcp", 1), ("sqrt", 1), ("tanh", 1),
                           ("log2", 1), ("sin", 1), ("square", 1), ("rsum", 1), ("rmax", 1)]:
            ref = getattr(vrf, meth)(*(xa, ya)[:args])
            for name, ad in adapters.items():
                got = getattr(ad, meth)(*(t.to(dev) for t in (xa, ya)[:args]))
                log(f"adapter/{meth}/{str(dt).split('.')[-1]}/{name}",
                    mism(npy(vt.f32_to_bf16_bits(ref)), npy(vt.f32_to_bf16_bits(got))))

    tot = sum(v["mismatches"] for v in C.values())
    res["total_mismatches"] = tot
    res["total_cases"] = sum(v["cases"] for v in C.values())
    save()
    print("TOTAL CASES", res["total_cases"], "MISMATCHES", tot)
    return 0 if tot == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
