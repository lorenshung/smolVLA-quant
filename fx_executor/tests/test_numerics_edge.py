"""Edge numerics of the executor's device arithmetic against npu_model b97b2f5 (the commit atlascc-20261128's
reference_eval pins) and reference_eval itself, both kernel backends (cuda, triton) and the torch port, zero tolerance.
These are the cases where the ports used to follow the RTL or refuse instead of following npu_model:

  ipt      every variant x every BF16 partial seed (2^16 lanes) x three activation rows (no products, one 2^-12
           product, random codes), and every single E4M3 product (2^16 code pairs), vs rtl_math.ipt_row (b97b2f5;
           model47 vs 47b8599). BF16 underflow gives +0 in every variant (seed 0x8001 with no products: 0x0000).
  rsum     rows with +inf and -inf and no NaN, rows whose subtrees overflow to +inf and -inf, random and special rows,
           vs RtlNumerics.row_sum: +inf + -inf is NaN (0x7fc0), not the RTL's -inf.
  pack     FP8Pack of every BF16 word x every E8M0 byte 0..255 (shift byte - 127; byte 255 clamps to +127), the
           device quantizer's pack_e4m3, the torch encoder and the vector engine's fp8_pack, vs rtl_math.pack_row.
  restore  Device.restore over every readout word x every exponent sum in [-300, 300] plus int32 extremes, vs
           reference_eval device.readout_bf16(acc, lhs + rhs) (no refusal outside [-50, 47] any more).

The activation-scale nc rule has its own test (tests/test_quantize_scale.py).

Needs NPU_MODEL_GIT (an npu_model clone with b97b2f5 and 47b8599; default this repo's npu_model submodule) and ATLASCC_PY
(atlascc-20261128's atlas-mlir python; default $ATLASCC/.atlascc/src/atlas-mlir/python). Run:
  CUDA_VISIBLE_DEVICES=0 python -m fx_executor.tests.test_numerics_edge [--backends cuda,triton] [--out r.json]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

NPU = os.environ.get("NPU_MODEL_GIT", os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "npu_model")))


def _atlascc_py():
    """ATLASCC_PY, else $ATLASCC/.atlascc/src/atlas-mlir/python (ATLASCC: the atlascc-20261128 install root)."""
    if os.environ.get("ATLASCC_PY"):
        return os.environ["ATLASCC_PY"]
    if os.environ.get("ATLASCC"):
        return os.path.join(os.environ["ATLASCC"], ".atlascc/src/atlas-mlir/python")
    sys.exit("ATLASCC is not set: point it at the atlascc-20261128 install root (/path/to/atlascc-20261128), "
             "or ATLASCC_PY at its .atlascc/src/atlas-mlir/python")


sys.path.insert(0, _atlascc_py())
from atlas_mlir_native.reference_eval import device as ref_device  # noqa: E402

from fx_executor.device_ops import Device  # noqa: E402

DEV = "cuda"
WORDS = np.arange(65536, dtype=np.int64)
ROWS, FAIL = [], [0]


def _npu_git():
    """NPU_MODEL_GIT, checked: git -C on an uninitialised submodule would silently use the superproject."""
    if not os.path.exists(os.path.join(NPU, ".git")):
        raise RuntimeError(f"NPU_MODEL_GIT={NPU} is not a git checkout: set NPU_MODEL_GIT to an npu_model clone with "
                           "b97b2f5 and 47b8599, or run `git submodule update --init npu_model`")
    return NPU


def npu_package(rev):
    """npu_model's configs/{rtl_math,numerics}.py at `rev`, imported as a standalone package (git show; no checkout)."""
    root = tempfile.mkdtemp(prefix=f"npu_{rev}_")
    pkg = os.path.join(root, f"npu_{rev}")
    os.makedirs(os.path.join(pkg, "configs"))
    open(os.path.join(pkg, "__init__.py"), "w").close()
    open(os.path.join(pkg, "configs", "__init__.py"), "w").close()
    for name in ("rtl_math.py", "numerics.py"):
        src = subprocess.run(["git", "-C", _npu_git(), "show", f"{rev}:npu_model/configs/{name}"], check=True,
                             capture_output=True, text=True).stdout
        open(os.path.join(pkg, "configs", name), "w").write(src)
    sys.path.insert(0, root)
    return (importlib.import_module(f"npu_{rev}.configs.rtl_math"),
            importlib.import_module(f"npu_{rev}.configs.numerics").NUMERICS["rtl"])


def record(check, words, mismatches, **extra):
    row = {"check": check, "words": int(words), "mismatches": int(mismatches), **extra}
    FAIL[0] += int(mismatches)
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def bf16(words):
    return torch.from_numpy(np.asarray(words, np.int64).astype(np.uint16).view(np.int16)).view(torch.bfloat16)


def u16(t):
    return t.contiguous().view(torch.int16).cpu().numpy().astype(np.int64) & 0xFFFF


def examples(mask, *cols, k=4):
    return [[f"0x{int(c[i]):x}" for c in cols] for i in np.flatnonzero(mask)[:k]]


# ----------------------------------------------------------------------------------------------------------- IPT
def ipt_seeded(impl, a, w, seed, variant):
    """One K32 tile, every lane n seeded with its own BF16 partial word seed[n] (the kernels' SEED operand)."""
    a = torch.as_tensor(np.ascontiguousarray(a, np.uint8), device=DEV)
    w = torch.as_tensor(np.ascontiguousarray(w, np.uint8), device=DEV)
    s = torch.as_tensor(np.asarray(seed, np.int64).astype(np.int32), device=DEV)
    M, K = a.shape
    N = w.shape[0]
    if impl == "torch":
        from funct_models_ipt.ipt_torch.ipt_torch import _lut, _tile_step
        lut = _lut("mul", DEV)
        prod = lut[(a.to(torch.int32).unsqueeze(1) << 8) | w.to(torch.int32).unsqueeze(0)]
        out = _tile_step(prod, s.to(torch.int64).expand(M, N), torch.zeros(N, dtype=torch.int64, device=DEV), 2, False,
                         torch.zeros(N, dtype=torch.int64, device=DEV), variant)
        return out.cpu().numpy().astype(np.int64) & 0xFFFF
    out = torch.empty(M, N, dtype=torch.int32, device=DEV)
    if impl == "cuda":
        from funct_models_ipt.ipt_cuda.ipt_cuda import _launch
        _launch(variant, False, a, w, s, s, out, M, N, K, 1, (a.stride(0), w.stride(0), out.stride(0), 0, 0, 0), 1, 2)
    else:
        import triton
        from funct_models_ipt.ipt_triton.ipt_triton import VARIANTS, ipt_kernel
        ipt_kernel[(triton.cdiv(M, 2), triton.cdiv(N, 32))](a, w, s, s, out, M, N, K, 1, a.stride(0), w.stride(0),
                                                           out.stride(0), 0, 0, 0, OUT_E4M3=False, BM=2, BN=32, V=32,
                                                           **VARIANTS[variant])
    return out.cpu().numpy().astype(np.int64) & 0xFFFF


def ipt_row(rtl, a_row, w, seeds):
    return u16(rtl.ipt_row(torch.tensor(np.asarray(a_row, np.int64), dtype=torch.uint8),
                           torch.tensor(np.asarray(w, np.int64), dtype=torch.uint8), bf16(seeds)))


def check_ipt(impls, npu):
    rng = np.random.default_rng(6)
    wrow = rng.integers(0, 256, 32)
    rows = {"no products": (np.zeros(32, np.int64), np.broadcast_to(wrow, (65536, 32))),
            "one product 2^-12": (np.r_[0x08, np.zeros(31, np.int64)], np.broadcast_to(np.r_[0x08, np.zeros(31, np.int64)], (65536, 32))),
            "random codes": (rng.integers(0, 256, 32), np.broadcast_to(wrow, (65536, 32)))}
    single_a = np.zeros((256, 32), np.int64)
    single_a[:, 0] = np.arange(256)
    refs = {}
    for rev in ("b97b2f5", "47b8599"):
        rtl = npu[rev][0]
        refs[rev] = {name: ipt_row(rtl, ar, w, WORDS) for name, (ar, w) in rows.items()}
        refs[rev]["single"] = np.stack([ipt_row(rtl, single_a[m], single_a, np.zeros(256)) for m in range(256)])
    assert refs["b97b2f5"]["no products"][0x8001] == 0, "npu_model b97b2f5 gives +0 for seed 0x8001"
    for impl in impls:
        for v in ("b97b2f5", "numba", "model47"):
            rev = "47b8599" if v == "model47" else "b97b2f5"
            for name, (ar, w) in rows.items():
                got = ipt_seeded(impl, ar[None, :], w, WORDS, v)[0]
                ref = refs[rev][name]
                d = got != ref
                record(f"ipt {impl} {v}: every partial seed, {name}", 65536, d.sum(),
                       signed_zero=int((d & (((got | ref) & 0x7FFF) == 0)).sum()),
                       seed_0x8001=f"0x{int(got[0x8001]):04x}", examples_seed_ours_npu=examples(d, WORDS, got, ref))
            got = ipt_seeded(impl, single_a, single_a, np.zeros(256), v)
            record(f"ipt {impl} {v}: every single product (2^16 code pairs)", 65536, (got != refs[rev]["single"]).sum())


# ----------------------------------------------------------------------------------------------------------- rsum
def rsum_rows():
    rng = np.random.default_rng(3)
    g = {}
    r = rng.integers(0x3000, 0x4800, (4000, 32)) | (rng.integers(0, 2, (4000, 32)) << 15)
    for i in range(4000):
        j, k = rng.choice(32, 2, replace=False)
        r[i, j], r[i, k] = 0x7F80, 0xFF80
    g["+inf and -inf, no NaN"] = r
    r = np.empty((1000, 32), np.int64)                   # finite subtrees that overflow to +inf and -inf
    r[:, :16] = 0x7F7F
    r[:, 16:] = 0xFF7F
    r[500:] = r[500:, rng.permutation(32)]
    g["finite overflow to +inf and -inf"] = r
    g["random finite"] = rng.choice(WORDS[((WORDS >> 7) & 0xFF) != 0xFF], (20000, 32))
    pool = np.array([0x7F80, 0xFF80, 0x7FC1, 0xFFA1, 0x3F80, 0xBF80, 0, 0x8000, 0x7F7F, 0xFF7F, 1, 0x8001])
    g["special mixes"] = rng.choice(pool, (20000, 32))
    return g


def check_rsum(backends, row_sum):
    from funct_models_vector.torch_port import vec_torch as vt
    for name, rows in rsum_rows().items():
        ref = u16(row_sum(bf16(rows))).reshape(-1)
        t = torch.as_tensor(rows.astype(np.int32), device=DEV)
        outs = {b: Device(backend=b).lanes.row("rsum", t).cpu().numpy().astype(np.int64).reshape(-1) & 0xFFFF for b in backends}
        outs["torch"] = vt.rsum32_bits(torch.as_tensor(rows.astype(np.int32))).numpy().astype(np.int64) & 0xFFFF
        for impl, got in outs.items():
            d = got != ref
            record(f"rsum {impl}: {name}", len(rows), d.sum(), values=sorted({f"0x{v:04x}" for v in got[:200]})[:4])
    # the lane-box model the ports are tested against (VectorEngineModel), on a slice
    import dataclasses
    from funct_models_vector.vector_engine_model import VectorEngineModel
    from funct_models_vector.vector_params import VectorParams
    model = VectorEngineModel(dataclasses.replace(VectorParams(), num_lanes=16))
    rows = rsum_rows()["+inf and -inf, no NaN"][:200]
    got = np.array([int(model.execute("rsum", a_vec=[int(v) for v in r[:16]], b_vec=[int(v) for v in r[16:]])[0]) & 0xFFFF
                    for r in rows])
    record("rsum VectorEngineModel: +inf and -inf, no NaN", len(rows), (got != u16(row_sum(bf16(rows))).reshape(-1)).sum())


# ----------------------------------------------------------------------------------------------------------- pack
def check_pack(backends, rtl):
    from funct_models_vector.torch_port import vec_torch as vt
    words = torch.arange(65536, dtype=torch.int32, device=DEV)
    ref = np.stack([rtl.pack_row(bf16(WORDS), code).numpy().astype(np.int64) for code in range(256)])
    for b in backends:
        dev = Device(backend=b)
        got = np.stack([dev.kernels.pack_e4m3(words, torch.tensor(code - 127, dtype=torch.int32, device=DEV))
                        .cpu().numpy().astype(np.int64) for code in range(256)])
        d = got != ref
        record(f"pack {b}: pack_e4m3, every word x E8M0 byte 0..255", d.size, d.sum(),
               byte_255=int(d[255].sum()), examples_byte_word=[[int(i), f"0x{int(j):04x}"] for i, j in np.argwhere(d)[:4]])
        # the vector engine's fp8_pack (slot layout, e8m0 byte), every word at bytes 0, 127, 254, 255
        lo = words.view(-1, 16)[0::2].contiguous()
        hi = words.view(-1, 16)[1::2].contiguous()
        bad = 0
        for code in (0, 127, 254, 255):
            slots = dev.lanes.fp8_pack(lo, hi, code).cpu().numpy().astype(np.int64)
            ours = np.stack([slots & 0xFF, (slots >> 8) & 0xFF], -1).reshape(slots.shape[0], 16, 2)
            # slot j < 8: bytes (2j, 2j+1) of the low row; j >= 8: of the high row
            ln, hn = lo.cpu().numpy(), hi.cpu().numpy()
            exp = np.concatenate([ref[code][ln].reshape(-1, 8, 2), ref[code][hn].reshape(-1, 8, 2)], 1)
            bad += int((ours != exp).sum())
        record(f"pack {b}: vector engine fp8_pack, every word x bytes 0/127/254/255", 4 * 65536, bad)
    got = np.stack([vt.bf16_to_e4m3_bits(torch.arange(65536, dtype=torch.int32), code - 127).numpy().astype(np.int64)
                    for code in range(256)])
    record("pack torch: bf16_to_e4m3_bits, every word x E8M0 byte 0..255", got.size, (got != ref).sum())


# ----------------------------------------------------------------------------------------------------------- restore
def check_restore(backends):
    W16 = WORDS.astype(np.uint16)
    sums = np.arange(-300, 301)
    extremes = [(-2**31, -2**31), (-2**31, 2**31 - 1), (2**31 - 1, 2**31 - 1), (-1000, -5), (999, 2), (-50, 47),
                (47, 47), (-50, -50), (48, 0), (0, -51), (-1001, 0), (1001, 0), (-133, 0), (-134, 0), (127, 0), (128, 0)]
    for b in backends:
        dev = Device(backend=b)
        acc = torch.arange(65536, dtype=torch.int32, device=DEV)
        bad = n = 0
        ex = []
        for s0 in range(0, len(sums), 50):
            e = sums[s0:s0 + 50]
            lhs = torch.as_tensor((e // 2)[:, None], dtype=torch.int64, device=DEV)
            rhs = torch.as_tensor((e - e // 2)[:, None], dtype=torch.int64, device=DEV)
            got = dev.restore(acc[None, :].expand(len(e), 65536).contiguous(), lhs, rhs).cpu().numpy().astype(np.int64) & 0xFFFF
            ref = ref_device.readout_bf16(np.broadcast_to(W16, (len(e), 65536)), e[:, None].astype(np.int64)).astype(np.int64)
            d = got != ref
            n += d.size
            bad += int(d.sum())
            if d.any() and len(ex) < 4:
                i, j = np.argwhere(d)[0]
                ex.append({"exp": int(e[i]), "word": f"0x{j:04x}", "ours": f"0x{got[i, j]:04x}", "ref": f"0x{ref[i, j]:04x}"})
        record(f"restore {b}: every readout word x lhs + rhs in [-300, 300]", n, bad, examples=ex)
        lhs = torch.as_tensor([[l] for l, _ in extremes], dtype=torch.int64, device=DEV)
        rhs = torch.as_tensor([[r] for _, r in extremes], dtype=torch.int64, device=DEV)
        got = dev.restore(acc[None, :].expand(len(extremes), 65536).contiguous(), lhs, rhs).cpu().numpy().astype(np.int64) & 0xFFFF
        ref = ref_device.readout_bf16(np.broadcast_to(W16, (len(extremes), 65536)),
                                      np.array([[l + r] for l, r in extremes], np.int64)).astype(np.int64)
        record(f"restore {b}: every readout word x int32 extremes and range edges", got.size, (got != ref).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="cuda,triton")
    ap.add_argument("--only", default="ipt,rsum,pack,restore")
    ap.add_argument("--out")
    args = ap.parse_args()
    backends = args.backends.split(",")
    only = args.only.split(",")
    npu = {rev: npu_package(rev) for rev in ("b97b2f5", "47b8599")}
    rtl, numerics = npu["b97b2f5"]
    if "ipt" in only:
        check_ipt(backends + ["torch"], npu)
    if "rsum" in only:
        check_rsum(backends, numerics.row_sum)
    if "pack" in only:
        check_pack(backends, rtl)
    if "restore" in only:
        check_restore(backends)
    summary = {"checks": len(ROWS), "words": sum(r["words"] for r in ROWS), "failures": FAIL[0], "backends": backends}
    print(json.dumps(summary))
    if args.out:
        json.dump({"summary": summary, "checks": ROWS}, open(args.out, "w"), indent=1)
    return 1 if FAIL[0] else 0


if __name__ == "__main__":
    sys.exit(main())
