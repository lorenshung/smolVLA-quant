"""The IPT ports against npu-model's rtl_math.ipt_row (ucb-ee194-tapeout/npu_model), at two commits:

  47b8599  the arithmetic atlascc 3e52f0fd pins ("model47"): short tile totals are not normalised
  HEAD     after 19caa5c ("normalize IPT sums that cancel below eight bits", from silicon / RTL vectors)

ipt_row is one 32-wide K tile for one activation row and every lane; the tiles are chained here through the BF16
readout as atlascc schedules them (first tile from reset, later tiles seeded with the previous readout).
Expected: variant "model47" == 47b8599 and variant "numba" == HEAD everywhere, including +0 on BF16 underflow (every
port variant gives +0 there, as ipt_row does; the RTL can give -0, which the lane model's underflow tail reproduces).
Signed zeros are reported separately and also counted as mismatches. Needs a git checkout of npu_model (NPU_MODEL_GIT, default this repo's npu_model submodule).

Run:  CUDA_VISIBLE_DEVICES=1 python -m funct_models_ipt.ipt_torch.test_ipt_vs_npu_model [--impl torch|triton]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

NPU = os.environ.get("NPU_MODEL_GIT", os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "npu_model")))


def _npu_git():
    """NPU_MODEL_GIT, checked: git -C on an uninitialised submodule would silently use the superproject."""
    if not os.path.exists(os.path.join(NPU, ".git")):
        raise RuntimeError(f"NPU_MODEL_GIT={NPU} is not a git checkout: set NPU_MODEL_GIT to an npu_model clone with "
                           "b97b2f5 and 47b8599, or run `git submodule update --init npu_model`")
    return NPU


def load_rtl_math(rev: str):
    src = subprocess.run(["git", "-C", _npu_git(), "show", f"{rev}:npu_model/configs/rtl_math.py"], check=True,
                         capture_output=True, text=True).stdout
    d = tempfile.mkdtemp(prefix=f"rtl_math_{rev}_")
    path = os.path.join(d, "rtl_math.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(f"rtl_math_{rev}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ref_bits(rtl, a, w, vec_len=32):
    """Chain ipt_row over K tiles for every row. a [M, K], w [N, K] uint8 numpy -> [M, N] uint16 words."""
    M, K = a.shape
    N = w.shape[0]
    T = (K + vec_len - 1) // vec_len
    ap = np.zeros((M, T * vec_len), np.uint8)
    ap[:, :K] = a
    wp = np.zeros((N, T * vec_len), np.uint8)
    wp[:, :K] = w
    out = np.zeros((M, N), np.int64)
    for m in range(M):
        psum = torch.zeros(N, dtype=torch.bfloat16)
        for t in range(T):
            sl = slice(t * vec_len, (t + 1) * vec_len)
            psum = rtl.ipt_row(torch.from_numpy(ap[m, sl].copy()), torch.from_numpy(wp[:, sl].copy()), psum)
        out[m] = psum.view(torch.int16).numpy().astype(np.int64) & 0xFFFF
    return out


def cases(rng):
    yield "random codes M6 K100 N40", rng.integers(0, 256, (6, 100)), rng.integers(0, 256, (40, 100))
    yield "random codes M4 K257 N33", rng.integers(0, 256, (4, 257)), rng.integers(0, 256, (33, 257))
    from funct_models_ipt.e4m3_input import float_to_e4m3_bytes_np as enc
    yield "randn M8 K96 N64", enc(rng.standard_normal((8, 96))), enc(rng.standard_normal((64, 96)) * 0.1)
    # Short tile totals: 15 big products cancel 15 negated copies exactly, and one tiny residue product lands
    # 25..31 bits below the anchor, so the tile total has fewer than 8 significant bits (where 47b8599 and HEAD
    # differ). Big products ~2^8 (exponent fields 10..12), residues ~2^-12 (exponent fields 1..3).
    for i in range(4):
        M, N = 8, 48
        big_a = rng.integers(10 << 3, 13 << 3, (M, 15)) | (rng.integers(0, 2, (M, 15)) << 7)
        big_w = rng.integers(10 << 3, 13 << 3, (N, 15)) | (rng.integers(0, 2, (N, 15)) << 7)
        res_a = rng.integers(1 << 3, 4 << 3, (M, 1)) | (rng.integers(0, 2, (M, 1)) << 7)
        res_w = rng.integers(1 << 3, 4 << 3, (N, 1)) | (rng.integers(0, 2, (N, 1)) << 7)
        a = np.concatenate([big_a, big_a, res_a, np.zeros((M, 1), np.int64)], 1)
        w = np.concatenate([big_w, big_w ^ 0x80, res_w, np.zeros((N, 1), np.int64)], 1)
        yield f"cancellation to short totals #{i}", np.concatenate([a, a], 1), np.concatenate([w, w], 1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["torch", "triton"], default="torch")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.impl == "triton":
        from funct_models_ipt.ipt_triton import ipt_bits
    else:
        from funct_models_ipt.ipt_torch import ipt_bits
    revs = {"model47": load_rtl_math("47b8599"), "numba": load_rtl_math("HEAD")}
    head = subprocess.run(["git", "-C", NPU, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    rng = np.random.default_rng(1)
    results = []
    for name, a, w in cases(rng):
        a = np.asarray(a, np.uint8)
        w = np.asarray(w, np.uint8)
        refs = {v: ref_bits(r, a, w) for v, r in revs.items()}
        from funct_models_ipt.ipt_torch.test_ipt_torch_vs_numba import numba_bits_from_codes
        hers = numba_bits_from_codes(a, w, None, np.zeros(w.shape[0], np.int64), False).astype(np.int64) & 0xFFFF
        row = {"case": name, "words": int(a.shape[0] * w.shape[0]),
               "npu47_vs_npuHEAD_differ": int((refs["model47"] != refs["numba"]).sum()),
               "lane_model_numba_vs_npuHEAD_differ": int((hers != refs["numba"]).sum()),
               "lane_model_numba_vs_npu47_differ": int((hers != refs["model47"]).sum())}
        for v in ("model47", "numba"):
            got = ipt_bits(torch.tensor(a, device="cuda"), torch.tensor(w, device="cuda"), variant=v).cpu().numpy()
            got = got.astype(np.int64) & 0xFFFF
            ref = refs[v]
            diff = got != ref
            signed_zero = diff & ((got | ref) & 0x7FFF == 0)
            row[f"{v}_mismatches"] = int(diff.sum())
            row[f"{v}_signed_zero_only"] = int(signed_zero.sum())
        results.append(row)
        print(json.dumps(row), flush=True)
    total = sum(r["model47_mismatches"] + r["numba_mismatches"] for r in results)
    summary = {"impl": args.impl, "npu_model_head": head, "cases": len(results), "mismatches": total,
               "words_where_npu47_and_head_differ": sum(r["npu47_vs_npuHEAD_differ"] for r in results),
               "lane_model_numba_vs_npuHEAD_differ": sum(r["lane_model_numba_vs_npuHEAD_differ"] for r in results),
               "lane_model_numba_vs_npu47_differ": sum(r["lane_model_numba_vs_npu47_differ"] for r in results)}
    print(json.dumps(summary))
    if args.out:
        json.dump({"summary": summary, "cases": results}, open(args.out, "w"), indent=1)
    sys.exit(1 if total else 0)
