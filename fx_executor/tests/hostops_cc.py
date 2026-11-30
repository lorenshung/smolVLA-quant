"""Host binary32 ops of atlascc-20261128's program: GPU port (fx_executor.host_math_cc) vs reference_eval host.py.

  gen INPUTS.npz                  unit inputs (numpy only; seed 1128, the cc1128 step-01 inputs)
  compare INPUTS.npz REF.npz OUT  GPU port on the inputs, word comparison with REF.npz (hostops_cc_ref.py, run under
                                  the atlascc-20261128 install's Python)

Cases: softmax over a masked band, a fully masked row and a flat row; SiLU; GELU tanh and erf; BF16 layer_norm with and
without affine; torch-order f32 mean (two shapes); f32 rsqrt.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def gen(path):
    rng = np.random.default_rng(1128)

    def bf16(a):
        return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)  # truncation is fine for inputs
    z = {}
    s = rng.normal(0, 6, (2, 15, 50, 227)).astype(np.float32)
    s[..., 177:] += np.float32(-3.3895314e38)                                         # additive mask band
    s[1, 3, 7, :] = np.float32(-3.3895314e38)                                         # one fully masked row
    s[0, 0, 0, :] = np.float32(0)
    s[0, 0, 1, 5] = np.float32(95.75)                                                 # flat row, wide span
    z["softmax_x"] = s.view(np.uint32)
    z["silu_x"] = bf16(rng.normal(0, 3, (50, 2048)))
    z["gelu_x"] = bf16(rng.normal(0, 2.5, (1024, 3072)))
    z["ln_x"] = bf16(rng.normal(0.3, 4, (1024, 768)))
    z["ln_w"] = bf16(rng.normal(1, 0.2, 768))
    z["ln_b"] = bf16(rng.normal(0, 0.1, 768))
    z["ln2_x"] = bf16(rng.normal(-1, 30, (64, 720)))
    z["mean_x"] = rng.normal(0, 9, (1, 50, 720)).astype(np.float32).view(np.uint32)
    z["mean2_x"] = (rng.normal(0, 1, (1, 177, 960)) ** 2).astype(np.float32).view(np.uint32)
    z["rsqrt_x"] = np.abs(rng.normal(0, 50, (1, 177, 1))).astype(np.float32).view(np.uint32)
    np.savez(path, **z)


def compare(inputs, ref, out):
    import torch
    from fx_executor import host_math_cc as H
    from fx_executor.bits import narrow_rne_words
    dev = torch.device("cuda")
    z, r = np.load(inputs), np.load(ref)

    def f32(k):
        return torch.from_numpy(z[k].view(np.float32).copy()).to(dev)

    def b16(k):
        return torch.from_numpy((z[k].astype(np.uint32) << 16).view(np.float32)).to(dev)

    def to16(t):
        return narrow_rne_words(t).cpu().numpy().astype(np.uint16)

    def to32(t):
        return t.contiguous().view(torch.int32).cpu().numpy().view(np.uint32)
    g = {"softmax": to32(H.softmax_f32(f32("softmax_x"), -1)),
         "silu": to16(H.silu_f32(b16("silu_x"))),
         "gelu": to16(H.gelu_f32(b16("gelu_x"), "tanh")),
         "gelu_none": to16(H.gelu_f32(b16("gelu_x"), "none")),
         "ln": to16(H.layer_norm_bf16(b16("ln_x"), 1, b16("ln_w"), b16("ln_b"), 1e-6)),
         "ln2": to16(H.layer_norm_bf16(b16("ln2_x"), 1, None, None, 1e-5)),
         "mean": to32(H.mean_torch_order(f32("mean_x"), [-1], True)),
         "mean2": to32(H.mean_torch_order(f32("mean2_x"), [-1], True)),
         "rsqrt": to32(H.rsqrt_f32(f32("rsqrt_x")))}
    res = {}
    for k in r.files:
        a, b = r[k], g[k]
        same = a.shape == b.shape
        res[k] = {"words": int(a.size), "shape_equal": same,
                  "mismatches": int((a.reshape(-1) != b.reshape(-1)).sum()) if same else None}
    missing = sorted(set(g) - set(r.files))
    summary = {"ops": res, "ops_missing_in_reference": missing, "words": sum(v["words"] for v in res.values()),
               "mismatches": sum(v["mismatches"] or 0 for v in res.values()),
               "ok": not missing and all(v["shape_equal"] and v["mismatches"] == 0 for v in res.values())}
    open(out, "w").write(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2])
    else:
        sys.exit(compare(*sys.argv[2:5]))
