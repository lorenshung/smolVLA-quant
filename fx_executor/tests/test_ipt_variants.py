"""IPT ports, all three variants, against npu-model's ipt_row and atlascc reference_eval's MXU1 integer chain.

  model47  == npu-model 47b8599 rtl_math.ipt_row (chained over K32 tiles through the BF16 readout)
  b97b2f5  == npu-model b97b2f5 rtl_math.ipt_row == reference_eval device.matmul_codes(unit="mxu1")
  numba    == b97b2f5 (every variant gives +0 on BF16 underflow, as npu-model does; signed zeros count as mismatches)
and the Triton and CUDA kernels == the torch port for every variant (--impl triton|cuda|both; cuda alone does not
import Triton). Cases: random codes (including subnormal, NaN and 0x7F
codes), Gaussian operands, ragged K, and tiles whose total cancels below 8 significant bits (where 47b8599 differs).

Needs a git checkout of npu_model with both commits (NPU_MODEL_GIT) and atlascc's atlas-mlir python
(ATLASCC_PY, default $ATLASCC/.atlascc/src/atlas-mlir/python; ATLASCC = the atlascc-20261128 install root).
Run: CUDA_VISIBLE_DEVICES=0 python -m fx_executor.tests.test_ipt_variants [--impl triton|cuda|both]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

from funct_models_ipt.ipt_torch.test_ipt_vs_npu_model import cases, load_rtl_math, ref_bits


def _atlascc_py():
    """ATLASCC_PY, else $ATLASCC/.atlascc/src/atlas-mlir/python (ATLASCC: the atlascc-20261128 install root)."""
    if os.environ.get("ATLASCC_PY"):
        return os.environ["ATLASCC_PY"]
    if os.environ.get("ATLASCC"):
        return os.path.join(os.environ["ATLASCC"], ".atlascc/src/atlas-mlir/python")
    sys.exit("ATLASCC is not set: point it at the atlascc-20261128 install root (/path/to/atlascc-20261128), "
             "or ATLASCC_PY at an atlascc install's atlas-mlir python")


sys.path.insert(0, _atlascc_py())
from atlas_mlir_native.reference_eval import device as ref_device  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["triton", "cuda", "both"], default="triton")
    impls = {"both": ("triton", "cuda")}.get(ap.parse_args().impl) or (ap.parse_args().impl,)
    from funct_models_ipt.ipt_torch import ipt_bits as torch_bits
    kernels = {}
    if "triton" in impls:
        from funct_models_ipt.ipt_triton import ipt_bits as triton_bits
        kernels["triton"] = triton_bits
    if "cuda" in impls:
        from funct_models_ipt.ipt_cuda import ipt_bits as cuda_bits
        kernels["cuda"] = cuda_bits
    npu = {"model47": load_rtl_math("47b8599"), "b97b2f5": load_rtl_math("b97b2f5")}
    rng = np.random.default_rng(7)
    all_cases = list(cases(np.random.default_rng(1)))
    all_cases.append(("randn M40 K720 N96", *[np.asarray(x) for x in (
        __import__("funct_models_ipt.e4m3_input", fromlist=["x"]).float_to_e4m3_bytes_np(rng.standard_normal((40, 720))),
        __import__("funct_models_ipt.e4m3_input", fromlist=["x"]).float_to_e4m3_bytes_np(rng.standard_normal((96, 720)) * 0.05))]))
    rows, bad = [], 0
    for name, a, w in all_cases:
        a = np.asarray(a, np.uint8)
        w = np.asarray(w, np.uint8)
        refs = {v: ref_bits(m, a, w) for v, m in npu.items()}
        refs["reference_eval"] = ref_device.matmul_codes(a, w.T.copy(), unit="mxu1").astype(np.int64)
        row = {"case": name, "words": int(a.shape[0] * w.shape[0]),
               "npu47_vs_b97_differ": int((refs["model47"] != refs["b97b2f5"]).sum()),
               "b97_vs_reference_eval": int((refs["b97b2f5"] != refs["reference_eval"]).sum())}
        bad += row["b97_vs_reference_eval"]
        ta, tw = torch.tensor(a, device="cuda"), torch.tensor(w, device="cuda")
        for v in ("model47", "b97b2f5", "numba"):
            tor = torch_bits(ta, tw, variant=v).cpu().numpy().astype(np.int64) & 0xFFFF
            outs = {}
            for impl, fn in kernels.items():
                got = outs[impl] = fn(ta, tw, variant=v).cpu().numpy().astype(np.int64) & 0xFFFF
                tag = "" if impl == "triton" else "cuda_"           # the Triton keys keep their original names
                row[f"{v}_{impl}_vs_torch"] = int((got != tor).sum())
                ref = refs["model47" if v == "model47" else "b97b2f5"]
                diff = got != ref
                sz = diff & (((got | ref) & 0x7FFF) == 0)
                row[f"{v}_{tag}mismatch"] = int(diff.sum())
                row[f"{v}_{tag}signed_zero_only"] = int(sz.sum())      # included in the mismatch count
                bad += row[f"{v}_{tag}mismatch"] + row[f"{v}_{impl}_vs_torch"]
            if len(outs) == 2:
                row[f"{v}_cuda_vs_triton"] = int((outs["cuda"] != outs["triton"]).sum())
                bad += row[f"{v}_cuda_vs_triton"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps({"cases": len(rows), "words": sum(r["words"] for r in rows), "failures": bad, "impls": list(kernels),
                      "cuda_launches": __import__("nvrtc_kernels").launch_counts()}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
