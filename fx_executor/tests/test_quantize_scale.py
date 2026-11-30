"""Activation quantizer scale selection and codes vs atlascc reference_eval's quantizer (device._scale_exp,
device.quantize_act), both rules (ref, nc), both kernel backends, zero tolerance:

  scale      Device._scale_exp on every non-negative finite BF16 magnitude (32,640) x {ref, nc}
  per word   Device.quantize_act(reduce="token") on a [n, 1] tensor of every finite BF16 word (both signs) whose
             scale is admitted (|exp| <= 127), BF16 and F32 sources: codes and exponents; plus single-word tensors at
             the admitted range's edges, which must be refused or accepted exactly as reference_eval does
  random     tensors with every reduce mode and both rules (normal, inf/NaN, subnormal, huge entries, row maxima
             forced to 1.75 * 2^k, the nc boundary), refusals compared

The nc rule bumps the exponent when amax > 448 * 2^s. With s = frexp exponent - 9 this is frexp mantissa > 0.875,
which _scale_exp now tests directly; the old limit, torch.ldexp(448, s) on a CUDA float64 tensor, is inexact on this
GPU (448 * 2^-4 = 27.999999999999996) and gave 1.75 * 2^k maxima an exponent one too high.

Needs ATLASCC_PY (atlascc-20261128's atlas-mlir python; default $ATLASCC/.atlascc/src/atlas-mlir/python). Run:
  CUDA_VISIBLE_DEVICES=0 python -m fx_executor.tests.test_quantize_scale [--out r.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from fx_executor.bits import DomainError
from fx_executor.device_ops import Device


def _atlascc_py():
    """ATLASCC_PY, else $ATLASCC/.atlascc/src/atlas-mlir/python (ATLASCC: the atlascc-20261128 install root)."""
    if os.environ.get("ATLASCC_PY"):
        return os.environ["ATLASCC_PY"]
    if os.environ.get("ATLASCC"):
        return os.path.join(os.environ["ATLASCC"], ".atlascc/src/atlas-mlir/python")
    sys.exit("ATLASCC is not set: point it at the atlascc-20261128 install root (/path/to/atlascc-20261128), "
             "or ATLASCC_PY at an atlascc install's atlas-mlir python")


sys.path.insert(0, _atlascc_py())
from atlas_mlir_native.reference_eval import device as ref  # noqa: E402

ROWS = []
FAIL = [0]


def record(name, words, mismatches, **extra):
    row = {"check": name, "words": int(words), "mismatches": int(mismatches), **extra}
    FAIL[0] += int(mismatches) + int(extra.get("refusal_disagreements", 0))
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def bf16_words_to_f32(w):
    return (np.asarray(w, np.uint32) << 16).view(np.float32)


def check_scale():
    W = np.arange(0x7F80, dtype=np.uint32)                       # every non-negative finite BF16 magnitude
    mags = bf16_words_to_f32(W)
    for rule in ("ref", "nc"):
        want = ref._scale_exp(mags[:, None], (-1,), rule).reshape(-1)
        got = Device._scale_exp(torch.as_tensor(mags, device="cuda"), rule).cpu().numpy()
        edge = (W & 0x7F) == 0x60                                  # 1.75 * 2^k: the nc boundary
        record(f"_scale_exp every BF16 magnitude rule={rule}", len(W), (got != want).sum(),
               boundary_words=int(edge.sum()), boundary_mismatches=int((got != want)[edge].sum()))


def run_both(dev, x_np, mode, reduce, rule, static, rows, as_bf16):
    xt = torch.from_numpy(x_np)
    if as_bf16:
        xt = xt.to(torch.bfloat16)
        raw = xt.view(torch.int16).numpy().view(np.uint16)
    else:
        raw = x_np
    try:
        rc, rs = ref.quantize_act(raw, mode, reduce, rule, static, rows)
        rerr = None
    except ValueError as e:
        rerr = str(e)
    try:
        dev.defer = False
        codes, scale = dev.quantize_act(xt.cuda(), mode, reduce, rule, static, rows)
        gerr = None
    except DomainError as e:
        gerr = str(e)
    if (rerr is None) != (gerr is None):
        return None, 0, 1
    if rerr is not None:
        return None, 0, 0
    c = codes.cpu().numpy()
    s = scale.cpu().numpy().reshape(np.asarray(rs).shape) if np.asarray(rs).size == scale.numel() else scale.cpu().numpy()
    bad = int((c != np.asarray(rc)).sum()) + int((np.broadcast_to(s, np.asarray(rs).shape) != np.asarray(rs)).sum())
    return c.size, bad, 0


def check_per_word(dev, tag):
    W = np.arange(65536, dtype=np.uint32)
    finite = ((W >> 7) & 0xFF) != 0xFF
    for rule in ("ref", "nc"):
        mags = bf16_words_to_f32(W & 0x7FFF)
        s = ref._scale_exp(mags[:, None], (-1,), rule).reshape(-1)
        ok = finite & (s >= -127) & (s <= 127)
        words = W[ok]
        for as_bf16 in (True, False):
            x = bf16_words_to_f32(words)[:, None].copy()
            n, bad, dis = run_both(dev, x, "dynamic", "token", rule, None, 32, as_bf16)
            record(f"[{tag}] quantize_act token, every admitted finite BF16 word as its own row, rule={rule}, "
                   f"{'BF16' if as_bf16 else 'F32'} source", n or 0, bad, rows=int(ok.sum()), refusal_disagreements=dis)
        # range edges: single-word tensors just inside / outside the admitted exponents, and nonfinite words
        edge = W[finite & (((s >= 126) & (s <= 128)) | ((s >= -128) & (s <= -126)))]
        extra = W[~finite][::64]
        bad = dis = n_all = 0
        for w in np.concatenate([edge[::7], extra]):
            n, b, d = run_both(dev, bf16_words_to_f32([w])[:, None].copy(), "dynamic", "token", rule, None, 32, True)
            n_all += n or 0
            bad += b
            dis += d
        record(f"[{tag}] quantize_act single words at the exponent range edges and nonfinite, rule={rule}", n_all, bad,
               refusal_disagreements=dis)


def check_random(dev, tag):
    rng = np.random.default_rng(29)
    shapes = [(64, 96), (3, 40, 64), (2, 4, 33, 32), (1, 70, 48)]
    words = bad = dis = refused = 0
    for trial in range(480):
        shape = shapes[trial % len(shapes)]
        kind = trial % 7
        x = (rng.standard_normal(shape) * np.exp(rng.uniform(-20, 20))).astype(np.float32)
        if kind == 1:
            x.flat[rng.integers(0, x.size, 5)] = rng.choice([np.inf, -np.inf, np.nan, 3e38, -3e38], 5)
        if kind == 2:
            x = (x * np.float32(1e-38)).astype(np.float32)
        if kind == 3:
            x.flat[rng.integers(0, x.size, 3)] = rng.choice([1e30, -1e30, 6e4], 3)
        if kind == 5:                                              # row maxima exactly 1.75 * 2^k (nc boundary)
            k = rng.integers(-60, 60, x.shape[:-1])
            x = np.clip(x, -1, 1).astype(np.float32) * np.float32(1.5)
            x[..., 0] = np.ldexp(np.float32(1.75), k) * rng.choice([-1, 1], k.shape)
        mode = "static" if kind == 4 else "dynamic"
        reduce = ["tensor", "token", "head", "block", "head_block"][trial % 5] if mode == "dynamic" else "tensor"
        rule = "nc" if trial % 2 else "ref"
        static = int(rng.choice([-128, -127, -9, 0, 7, 127, 128])) if mode == "static" else None
        rows = int(rng.choice([32, 16, 7]))
        n, b, d = run_both(dev, x, mode, reduce, rule, static, rows, trial % 3 != 0)
        words += n or 0
        bad += b
        dis += d
        refused += n is None and d == 0
    record(f"[{tag}] quantize_act 480 random tensors (all reduce modes, both rules, nc boundary maxima)", words, bad,
           refusal_disagreements=dis, both_refused=refused)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    check_scale()
    for backend in ("cuda", "triton"):
        dev = Device(backend=backend)
        check_per_word(dev, backend)
        check_random(dev, backend)
    summary = {"checks": len(ROWS), "words": sum(r["words"] for r in ROWS), "failures": FAIL[0]}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summary, "rows": ROWS}, f, indent=1)
    return 0 if FAIL[0] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
