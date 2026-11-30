"""IPT CUDA kernel (ipt_cuda) vs the Triton kernel (ipt_triton) vs the torch port (ipt_torch) vs npu-model, zero
tolerance, every variant (numba, model47, b97b2f5), both pops (BF16, OutE4M3), both block heights (2, 8):

  K=1 exhaustive   all 256 activation codes x all 65536 (weight code, bias code) lanes = 2^24 words per
                   (variant, pop, block); OutE4M3 with a per-lane scale exponent in [-140, 140] (clamping included).
                   The BF16 pop is also compared with npu-model ipt_row (b97b2f5 / 47b8599) seeded with the bias word,
                   and the no-bias half with reference_eval device.matmul_codes(unit="mxu1").
  random shapes    ragged M, N, K (K up to 300: up to 10 tiles of continuation), uniform codes (subnormal, NaN, 0x7F),
                   bias or none, either pop
  cancellation     funct_models_ipt.ipt_torch.test_ipt_vs_npu_model.cases (short tile totals) at both block heights
  batched          ipt_bits_batched over random [B, M, K] x [B, N, K], including non-contiguous inputs

Needs NPU_MODEL_GIT and ATLASCC_PY as fx_executor/tests/test_ipt_variants.py.
Run: CUDA_VISIBLE_DEVICES=0 python -m funct_models_ipt.ipt_cuda.test_ipt_cuda [--out results.json] [--no-npu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from funct_models_ipt.ipt_cuda import ipt_bits as cuda_bits, ipt_bits_batched as cuda_batched
from funct_models_ipt.ipt_cuda.ipt_cuda import bias_seed
from funct_models_ipt.ipt_torch import ipt_bits as torch_bits
from funct_models_ipt.ipt_triton.ipt_triton import ipt_bits as triton_bits, ipt_bits_batched as triton_batched
from nvrtc_kernels import launch_counts

DEV = "cuda"
VARIANTS = ("numba", "model47", "b97b2f5")
ROWS = []
FAIL = [0]


def neq(x, y):
    return int((torch.as_tensor(x).to(torch.int64).cpu() != torch.as_tensor(y).to(torch.int64).cpu()).sum())


def record(name, words, **diffs):
    row = {"check": name, "words": int(words), **diffs}
    FAIL[0] += sum(v for k, v in diffs.items() if not k.endswith("_info"))
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def k1_exhaustive(npu, ref_device):
    a = torch.arange(256, device=DEV, dtype=torch.int32).to(torch.uint8).reshape(256, 1)
    lanes = torch.arange(65536, device=DEV, dtype=torch.int32)
    w = (lanes & 0xFF).to(torch.uint8).reshape(65536, 1)
    b = (lanes >> 8).to(torch.uint8)
    g = torch.Generator(device=DEV)
    g.manual_seed(11)
    se = torch.randint(-140, 141, (65536,), device=DEV, dtype=torch.int32, generator=g)
    for v in VARIANTS:
        for e4m3 in (False, True):
            s = se if e4m3 else 0
            tor = torch_bits(a, w, b, s, e4m3, variant=v)
            tri = triton_bits(a, w, b, s, e4m3, variant=v)
            for bm in (2, 8):
                cu = cuda_bits(a, w, b, s, e4m3, block_m=bm, variant=v)
                record(f"K=1 all a x w x bias {v} {'e4m3' if e4m3 else 'bf16'} bm{bm}", cu.numel(),
                       cuda_vs_triton=neq(cu, tri), cuda_vs_torch=neq(cu, tor), triton_vs_torch=neq(tri, tor))
            if not e4m3 and npu is not None:
                ref = npu_seeded(npu["model47" if v == "model47" else "b97b2f5"], a, w, bias_seed(b, 65536, DEV))
                diff = (cu.to(torch.int64).cpu() & 0xFFFF) != ref
                record(f"K=1 all a x w x bias {v} bf16 vs npu-model {'47b8599' if v == 'model47' else 'b97b2f5'}",
                       cu.numel(), cuda_vs_npu=int(diff.sum()))
    if ref_device is not None:
        an = a.cpu().numpy().astype(np.uint8)
        wn = w[:256].cpu().numpy().astype(np.uint8)             # lanes 0..255: bias code 0, every weight code
        ref = ref_device.matmul_codes(an, wn.T.copy(), unit="mxu1").astype(np.int64)
        for v in ("b97b2f5", "numba"):
            cu = cuda_bits(a, w[:256], None, variant=v).cpu().numpy().astype(np.int64) & 0xFFFF
            record(f"K=1 all a x w no bias {v} vs reference_eval matmul_codes", cu.size,
                   cuda_vs_reference_eval=int((cu != ref).sum()))


def npu_seeded(rtl, a, w, seed_words):
    """npu-model ipt_row on every row, one K32 tile, psum seeded with the bias's BF16 word."""
    an = np.zeros((a.shape[0], 32), np.uint8)
    an[:, :a.shape[1]] = a.cpu().numpy()
    wn = np.zeros((w.shape[0], 32), np.uint8)
    wn[:, :w.shape[1]] = w.cpu().numpy()
    seed = seed_words.cpu().to(torch.int32).to(torch.int16).view(torch.bfloat16)
    out = torch.zeros(a.shape[0], w.shape[0], dtype=torch.int64)
    wt = torch.from_numpy(wn)
    for m in range(a.shape[0]):
        r = rtl.ipt_row(torch.from_numpy(an[m].copy()), wt, seed.clone())
        out[m] = r.view(torch.int16).to(torch.int64) & 0xFFFF
    return out


def random_shapes(n_cases, seed):
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    words = 0
    diffs = {"cuda_vs_triton": 0, "cuda_vs_torch": 0}
    for _ in range(n_cases):
        M, N, K = int(rng.integers(1, 200)), int(rng.integers(1, 150)), int(rng.integers(1, 301))
        a = torch.randint(0, 256, (M, K), device=DEV, dtype=torch.uint8, generator=g)
        w = torch.randint(0, 256, (N, K), device=DEV, dtype=torch.uint8, generator=g)
        b = torch.randint(0, 256, (N,), device=DEV, dtype=torch.uint8, generator=g) if rng.random() < 0.5 else None
        e4m3 = bool(rng.random() < 0.3)
        s = torch.randint(-140, 141, (N,), device=DEV, dtype=torch.int32, generator=g) if e4m3 else 0
        v = VARIANTS[int(rng.integers(0, 3))]
        tri = triton_bits(a, w, b, s, e4m3, variant=v)
        tor = torch_bits(a, w, b, s, e4m3, variant=v)
        for bm in (2, 8):
            cu = cuda_bits(a, w, b, s, e4m3, block_m=bm, variant=v)
            words += cu.numel()
            diffs["cuda_vs_triton"] += neq(cu, tri)
            diffs["cuda_vs_torch"] += neq(cu, tor)
    record(f"random shapes x{n_cases} (M<200, N<150, K<=300, bias/none, both pops, all variants, bm 2 and 8)",
           words, **diffs)


def cancellation():
    from funct_models_ipt.ipt_torch.test_ipt_vs_npu_model import cases
    for name, a, w in cases(np.random.default_rng(1)):
        ta = torch.tensor(np.asarray(a, np.uint8), device=DEV)
        tw = torch.tensor(np.asarray(w, np.uint8), device=DEV)
        ta = ta.repeat(16, 1)                                     # 64+ rows: the bm8 kernel's full blocks
        for v in VARIANTS:
            tri = triton_bits(ta, tw, variant=v)
            tor = torch_bits(ta, tw, variant=v)
            for bm in (2, 8):
                cu = cuda_bits(ta, tw, block_m=bm, variant=v)
                record(f"{name} x16 rows {v} bm{bm}", cu.numel(), cuda_vs_triton=neq(cu, tri), cuda_vs_torch=neq(cu, tor))


def batched(n_cases, seed):
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    words = 0
    diffs = {"cuda_vs_triton": 0, "cuda_vs_torch": 0}
    for i in range(n_cases):
        B, M, N, K = (int(rng.integers(1, 17)), int(rng.integers(1, 120)), int(rng.integers(1, 200)),
                      int(rng.integers(1, 200)))
        a = torch.randint(0, 256, (B, M, K), device=DEV, dtype=torch.uint8, generator=g)
        w = torch.randint(0, 256, (B, N, K), device=DEV, dtype=torch.uint8, generator=g)
        if i % 2:                                                 # non-contiguous views of the same codes
            a = a.transpose(0, 1).contiguous().transpose(0, 1)
            w = w.transpose(0, 1).contiguous().transpose(0, 1)
        v = VARIANTS[i % 3]
        tri = triton_batched(a, w, variant=v)
        tor = torch.stack([torch_bits(a[j], w[j], variant=v) for j in range(B)])
        for bm in (2, 8):
            cu = cuda_batched(a, w, variant=v, block_m=bm)
            words += cu.numel()
            diffs["cuda_vs_triton"] += neq(cu, tri)
            diffs["cuda_vs_torch"] += neq(cu, tor)
    record(f"batched x{n_cases} (B<=16, M<120, N<200, K<200, half non-contiguous)", words, **diffs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--no-npu", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    npu = ref_device = None
    if not a.no_npu:
        from funct_models_ipt.ipt_torch.test_ipt_vs_npu_model import load_rtl_math
        npu = {"model47": load_rtl_math("47b8599"), "b97b2f5": load_rtl_math("b97b2f5")}
        cc_py = os.environ.get("ATLASCC_PY") or (os.environ.get("ATLASCC") and
                                                 os.path.join(os.environ["ATLASCC"], ".atlascc/src/atlas-mlir/python"))
        if not cc_py:
            sys.exit("ATLASCC is not set: point it at the atlascc-20261128 install root (/path/to/atlascc-20261128), "
                     "or ATLASCC_PY at an atlascc install's atlas-mlir python (or pass --no-npu)")
        sys.path.insert(0, cc_py)
        from atlas_mlir_native.reference_eval import device as ref_device
    k1_exhaustive(npu, ref_device)
    random_shapes(300, 5)
    cancellation()
    batched(60, 9)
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
