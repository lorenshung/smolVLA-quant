"""Cross-check the lane boxes (and the GPU ports) against npu_model's RtlNumerics, and run the
atlascc instruction sequences on every implementation.

usage: PYTHONPATH=. python experiments/gpu_port/vector/npu_model_crosscheck.py OUT.json [--quick]
       NPU_MODEL_ROOT=/path/to/npu_model (default: this repo's npu_model submodule; needs npu_model/configs/rtl_math.py)

npu_model's RtlNumerics (npu_model/configs/numerics.py) is described as checked against the
RTL; its unary tables (configs/data/*.bin.gz) are exhaustive RTL outputs. npu_model needs
Python >= 3.14, so rtl_math.py is loaded on its own and the few RtlNumerics one-liners are
restated in NpuLanes below (numerics.py lines cited).

Reported:
  unary/<op>        lane-box table vs RTL table, all 65536 inputs (mismatches, ranges, examples)
  binary/<op>       port (bit-exact with the lane boxes) vs RtlNumerics on 1.3M bit pairs
  row/, col/        rsum, rmax, rmin, csum, cmax, cmin
  fp8/pack|unpack   every input x 256 scale bytes
  seq/<name>/<impl> atlascc sequences: ReferenceLanes (lane boxes), TorchLanes, TritonLanes,
                    NpuLanes, each against ReferenceLanes
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from funct_models_vector.torch_port import sequences as S
from funct_models_vector.torch_port import vec_torch as vt
from funct_models_vector.torch_port.luts import build_tables
from funct_models_vector.torch_port.reference import ReferenceLanes

NM_ROOT = Path(os.environ.get("NPU_MODEL_ROOT", Path(__file__).resolve().parents[3] / "npu_model"))
if not (NM_ROOT / "npu_model/configs/rtl_math.py").is_file():
    sys.exit(f"NPU_MODEL_ROOT={NM_ROOT} has no npu_model/configs/rtl_math.py: set NPU_MODEL_ROOT to an npu_model "
             "checkout that has it (e.g. at b97b2f5)")
_spec = importlib.util.spec_from_file_location("npu_rtl_math", NM_ROOT / "npu_model/configs/rtl_math.py")
rtl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rtl)

RTL_UNARY = ("rcp", "sqrt", "exp", "exp2", "log", "sin", "cos", "tanh", "square", "cube", "relu")


def bf(bits):
    return (bits.to(torch.int32) & 0xFFFF).to(torch.int16).view(torch.bfloat16)


def bits(x):
    return x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


class NpuLanes:
    """RtlNumerics on bit tensors (CPU). numerics.py: add/sub :22-27, mul :30-31,
    min/max :34-38, unary :41-44, row_sum :47-52, column_sum :55-60, amax/amin :62-66,
    to_fp8 / from_fp8 :68-76."""

    def execute(self, op, a=None, b=None, imm=0, scale_e8m0=0, row_idx=0):
        dev = a.device
        a = a.cpu()
        b = b.cpu() if b is not None else None
        if op == "add":
            r = rtl._truncated_bf16(bf(a).float() + bf(b).float())
        elif op == "sub":
            r = rtl._truncated_bf16(bf(a).float() - bf(b).float())
        elif op == "mul":
            r = rtl.canonical_nan(bf(a) * bf(b))
        elif op in ("pairmax", "pairmin"):
            r = rtl.minmax(bf(a), bf(b), op == "pairmax")
        elif op in RTL_UNARY:
            r = rtl.unary(op, bf(a))
        elif op == "mov":
            r = bf(a)
        elif op == "rsum":
            v = bf(a).float()
            while v.shape[-1] > 1:
                v = v[..., ::2] + v[..., 1::2]
            r = rtl.canonical_nan(v.to(torch.bfloat16))[..., 0]
        elif op in ("rmax", "rmin"):
            r = rtl.extremum(bf(a), -1, op == "rmax")[..., 0]
        elif op == "csum":
            x = bf(a)
            t = x[0].float()
            for row in x[1:]:
                t = t + row.float()
            r = rtl._truncated_bf16(t)
        elif op in ("cmax", "cmin"):
            r = rtl.extremum(bf(a), 0, op == "cmax")[0]
        elif op == "fp8pack":
            lo = rtl.pack_row(bf(a).flatten(), scale_e8m0).to(torch.int32).reshape(a.shape)
            hi = rtl.pack_row(bf(b).flatten(), scale_e8m0).to(torch.int32).reshape(b.shape)
            pk = lambda q: (q[..., 1::2] << 8) | q[..., 0::2]
            return torch.cat([pk(lo), pk(hi)], dim=-1).to(dev)
        elif op == "fp8unpack":
            sl = a & 0xFFFF
            n = sl.shape[-1]
            by = lambda x: torch.stack([x & 0xFF, (x >> 8) & 0xFF], -1).reshape(*x.shape[:-1], 2 * x.shape[-1])
            parts = [bits(rtl.unpack_row(by(sl[..., :n // 2]).flatten().to(torch.uint8), scale_e8m0)),
                     bits(rtl.unpack_row(by(sl[..., n // 2:]).flatten().to(torch.uint8), scale_e8m0))]
            return torch.cat([p.reshape(*sl.shape[:-1], n) for p in parts], -1).to(dev)
        else:
            raise ValueError(op)
        return bits(r).to(dev)


def describe_diff(ref, got, inputs):
    ref, got = np.asarray(ref) & 0xFFFF, np.asarray(got) & 0xFFFF
    bad = np.nonzero(ref != got)[0]
    out = {"cases": int(ref.size), "mismatches": int(bad.size)}
    if bad.size:
        x = vt.bf16_bits_to_f32(torch.from_numpy(inputs[bad].astype(np.int32))).numpy()
        out["inputs_min_max"] = [float(np.nanmin(x)), float(np.nanmax(x))] if np.isfinite(x).any() else None
        out["examples"] = [[hex(int(inputs[i])), hex(int(ref[i])), hex(int(got[i]))] for i in bad[:6]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(0)
    res = {"npu_model": str(NM_ROOT), "checks": {}}
    C = res["checks"]
    npu, ref_l, port = NpuLanes(), ReferenceLanes(), vt.TorchLanes()

    def log(k, v):
        C[k] = v
        print(k, json.dumps(v), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)

    # unary: lane-box tables vs RTL tables
    tables = build_tables(perm_seed=99)
    allb = np.arange(65536)
    for op in RTL_UNARY:
        rtl_t = bits(rtl.unary(op, bf(torch.arange(65536, dtype=torch.int32)))).numpy()
        log(f"unary/{op}", describe_diff(rtl_t, tables[op], allb))

    def T(x):
        return torch.from_numpy(np.asarray(x, dtype=np.int32))

    # binary
    n = 200_000 if a.quick else 1_000_000
    A = np.concatenate([rng.integers(0, 65536, n), np.repeat(np.arange(0, 65536, 3), 1)])
    B = np.concatenate([rng.integers(0, 65536, n), rng.integers(0, 65536, A.size - n)])
    for op in ("add", "sub", "mul", "pairmax", "pairmin"):
        r = npu.execute(op, T(A), T(B)).numpy()
        g = port.execute(op, T(A), T(B)).numpy()
        d = describe_diff(r, g, A)
        if d["mismatches"]:
            d["examples"] = [[hex(int(A[i])), hex(int(B[i])), hex(int(r[i])), hex(int(g[i]))]
                             for i in np.nonzero((r & 0xFFFF) != (g & 0xFFFF))[0][:6]]
        log(f"binary/{op}", d)

    # rows, cols
    rows = rng.integers(0, 65536, (50_000, 32))
    rows[::5, rng.integers(0, 32)] = 0x7F80
    rows[::5, rng.integers(0, 32)] = 0xFF80          # +inf and -inf in one row
    normals = vt.f32_to_bf16_bits(torch.from_numpy(rng.standard_normal((50_000, 32)).astype(np.float32))).numpy()
    rows = np.concatenate([rows, normals])
    for op in ("rsum", "rmax", "rmin"):
        r = npu.execute(op, T(rows)).numpy()
        g = port.execute(op, T(rows)).numpy()
        d = describe_diff(r, g, rows[:, 0])
        if d["mismatches"]:
            bad = np.nonzero((r & 0xFFFF) != (g & 0xFFFF))[0]
            has_both_inf = [bool(((rows[i] == 0x7F80).any() and (rows[i] == 0xFF80).any())) for i in bad]
            d["mismatch_rows_with_+inf_and_-inf"] = int(sum(has_both_inf))
        log(f"row/{op}", d)
    for op in ("csum", "cmax", "cmin"):
        mm = c = 0
        for _ in range(100):
            blk = rows[rng.integers(0, len(rows), int(rng.integers(1, 100))), :16]
            r = npu.execute(op, T(blk)).numpy()
            g = port.execute(op, T(blk)).numpy()
            c += r.size
            mm += int(((r & 0xFFFF) != (g & 0xFFFF)).sum())
        log(f"col/{op}", {"cases": c, "mismatches": mm})

    # fp8
    lo = np.arange(65536).reshape(-1, 16)
    hi = np.roll(np.arange(65536), 4321).reshape(-1, 16)
    scales = [0, 1, 100, 127, 128, 133, 254, 255] if a.quick else range(256)
    mp = mu = c = 0
    for s in scales:
        mp += int((npu.execute("fp8pack", T(lo), T(hi), scale_e8m0=s).numpy()
                   != port.execute("fp8pack", T(lo), T(hi), scale_e8m0=s).numpy()).sum())
        mu += int((npu.execute("fp8unpack", T(lo), scale_e8m0=s).numpy()
                   != port.execute("fp8unpack", T(lo), scale_e8m0=s).numpy()).sum())
        c += lo.size
    log("fp8/pack", {"cases": c, "mismatches": mp, "scale_bytes": len(list(scales))})
    log("fp8/unpack", {"cases": 2 * c, "mismatches": mu, "scale_bytes": len(list(scales))})

    # sequences
    impls = {"torch": port, "npu_model": npu}
    if dev.type == "cuda":
        from funct_models_vector.torch_port.vec_triton import TritonLanes
        impls["triton"] = TritonLanes()
    g = torch.Generator().manual_seed(1)

    def b16(x):
        return vt.f32_to_bf16_bits(x)

    R = 8 if a.quick else 32
    seqs = {}
    # silu: admitted inputs 0 or |x| in [2^-63, 32]; plus unrestricted values
    xs = torch.cat([torch.randn(R * 720, generator=g) * 4, torch.tensor([0.0, 2.0 ** -63, -32.0, 32.0, 31.9])])
    seqs["silu"] = (lambda L, x: S.silu(L, x), (b16(xs),))
    seqs["rsqrt"] = (lambda L, x: S.rsqrt(L, x), (b16(torch.rand(R * 64, generator=g) * 50 + 1e-4),))
    xr = b16(torch.randn(R, 720, generator=g) ** 2)
    seqs["tiled_row_sum_720"] = (lambda L, x: S.tiled_row_sum(L, x), (xr,))
    # softmax over 227 keys (prefix 177 + 50 actions), rowspan80 domain, a masked tail
    sc = (torch.rand(R, 227, generator=g) * 60 - 20)
    keep = torch.ones(R, 227)
    keep[:, 200:] = 0
    keep[0, :] = 0                                     # a fully masked row
    scb = torch.where(keep > 0, b16(sc), torch.full_like(b16(sc), S.SOFTMAX_PAD))
    keepb = torch.where(keep > 0, S.BF16_ONE, S.BF16_ZERO).to(torch.int32)
    seqs["masked_softmax_227"] = (lambda L, s, k: S.masked_softmax(L, s, k), (scb, keepb))
    seqs["restore_exponent"] = (lambda L, x: torch.cat([S.restore_exponent(L, x, e) for e in (-50, -7, 0, 9, 47)]),
                                (b16(torch.randn(4096, generator=g) * 100),))
    for name, (fn, args) in seqs.items():
        ref = fn(ref_l, *args).numpy()
        for iname, L in impls.items():
            got = fn(L, *(t.to(dev) if iname == "triton" else t for t in args)).cpu().numpy()
            log(f"seq/{name}/{iname}", {"cases": int(ref.size), "mismatches": int(((ref & 0xFFFF) != (got & 0xFFFF)).sum())})

    print("done")


if __name__ == "__main__":
    sys.exit(main())
