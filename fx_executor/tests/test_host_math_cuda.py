"""Fused CUDA host-math kernels (fx_executor/host_math_cuda) vs the torch versions in host_math_cc, zero tolerance on
binary32 words:

  expf_cr     all 2^32 binary32 inputs (binary64 exp rounded once, as torch.exp(x.double()).float())
  fma32       random words: uniform over all 2^32 patterns (NaN / inf / subnormal), exponents clustered so products
              and sums land in the subnormal range, near-cancellations, results at binary32 midpoints
  softmax     every dim of 2-4-d tensors; scores scaled 1..2^7, -inf masked bands, fully masked rows, +inf, NaN,
              subnormal and +-0 entries, BF16 sources, lengths 1..1100
  layer_norm  widths 1..8193 (no vector, partial chunk, every merge-stack depth up to 5), 1-3 trailing dims, BF16
              rows from random words (incl. inf / NaN / subnormal), constant rows, large magnitudes, weight and bias
              present / absent, eps 1e-5 / 1e-6 / 0

NaN payloads. Binary32 arithmetic returns the canonical NaN on the GPU and binary64 arithmetic propagates an input's
payload; the kernels write fma32's binary64 adds as fma(+-1, b, a), the instruction torch's add / sub kernels use, so
fma32 matches torch's payload choice too (the uniform-pattern fma32 check is strict). torch itself is not consistent,
though: its elementwise kernels pick the payload differently in the vectorized body and the tail of a tensor (seen
on layer_norm rows of random words with NaN inputs: only the tensor's last row differs, the torch side keeping the
input's payload). layer_norm checks therefore count NaN-vs-NaN payload differences separately. They cannot reach an
executor result: the layer_norm result is packed with to_bf16_checked, which refuses any non-finite value, on both
backends alike. Every other difference, and every difference in expf / fma32 / softmax, is a failure.

Run: CUDA_VISIBLE_DEVICES=0 python -m fx_executor.tests.test_host_math_cuda [--out r.json] [--no-exhaustive]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from fx_executor import host_math_cc as HM
from fx_executor import host_math_cuda as HC
from nvrtc_kernels import launch_counts

DEV = "cuda"
ROWS = []
FAIL = [0]


def words(t):
    return t.contiguous().view(torch.int32)


def record(name, a, b, nan_payload_ok=False):
    """Zero tolerance on words. nan_payload_ok (layer_norm only): words where both sides are NaN with different
    payloads are counted separately, not as mismatches (see the module docstring)."""
    if a.shape != b.shape:
        bad, nan_only = -1, 0
    else:
        diff = words(a) != words(b)
        both_nan = torch.isnan(a) & torch.isnan(b)
        nan_only = int((diff & both_nan).sum()) if nan_payload_ok else 0
        bad = int(diff.sum()) - nan_only
    row = {"check": name, "words": int(a.numel()), "mismatches": bad}
    if nan_payload_ok:
        row["nan_payload_only"] = nan_only
    FAIL[0] += abs(bad)
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def check_expf(exhaustive):
    chunk = 1 << 26
    total = (1 << 32) if exhaustive else (1 << 28)
    bad = 0
    for start in range(0, total, chunk):
        u = torch.arange(start, start + chunk, device=DEV, dtype=torch.int64).to(torch.int32)   # wraps past 2^31
        x = u.view(torch.float32)
        bad += int((words(HC.expf_cr(x)) != words(HM.expf_cr(x))).sum())
    row = {"check": f"expf_cr all {'2^32' if exhaustive else '2^28 (quick)'} binary32 inputs", "words": total,
           "mismatches": bad}
    FAIL[0] += bad
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def rand_words(n, g):
    return torch.randint(-(1 << 31), 1 << 31, (n,), device=DEV, dtype=torch.int64, generator=g).to(torch.int32)


def clustered(n, g, lo, hi):
    """binary32 values with biased exponents in [lo, hi], random sign and mantissa."""
    e = torch.randint(lo, hi + 1, (n,), device=DEV, generator=g)
    m = torch.randint(0, 1 << 23, (n,), device=DEV, generator=g)
    s = torch.randint(0, 2, (n,), device=DEV, generator=g)
    return ((s << 31) | (e << 23) | m).to(torch.int32).view(torch.float32)


def check_fma(g):
    n = 1 << 24
    a, b, c = (rand_words(n, g).view(torch.float32) for _ in range(3))
    record("fma32 uniform 2^32 patterns (NaN, inf, subnormal)", HC.fma32(a, b, c), HM.fma32(a, b, c))
    a, b, c = clustered(n, g, 40, 90), clustered(n, g, 40, 90), clustered(n, g, 0, 30)
    record("fma32 products and sums near the subnormal range", HC.fma32(a, b, c), HM.fma32(a, b, c))
    a, b = clustered(n, g, 110, 140), clustered(n, g, 110, 140)
    c = -(a.double() * b.double()).float() * (1 + torch.randint(-4, 5, (n,), device=DEV, generator=g) * 2.0 ** -23)
    record("fma32 near-cancellation (c ~ -a*b)", HC.fma32(a, b, c), HM.fma32(a, b, c))
    # c = binary32 midpoint construction: a*b exact small, c large so that a*b + c sits at half an ulp of c
    c = clustered(n, g, 140, 150)
    ulp = torch.ldexp(torch.ones(n, device=DEV, dtype=torch.float64), (torch.frexp(c.double())[1] - 24))
    a = (ulp / 2).float() * (1 + torch.randint(-2, 3, (n,), device=DEV, generator=g) * 2.0 ** -20)
    b = torch.ones(n, device=DEV) + torch.randint(-3, 4, (n,), device=DEV, generator=g) * 2.0 ** -23
    record("fma32 results at binary32 rounding midpoints", HC.fma32(a, b, c), HM.fma32(a, b, c))
    a, b, c = clustered(n, g, 230, 254), clustered(n, g, 120, 140), clustered(n, g, 200, 254)
    record("fma32 overflow range", HC.fma32(a, b, c), HM.fma32(a, b, c))


def score_tensor(shape, g, kind):
    scale = 2.0 ** int(torch.randint(0, 8, (1,), device=DEV, generator=g).item())
    x = torch.randn(shape, device=DEV, generator=g) * scale
    if kind == "masked":
        L = shape[-1]
        cut = torch.randint(0, L + 1, shape[:-1], device=DEV, generator=g)
        x = torch.where(torch.arange(L, device=DEV) >= cut[..., None], float("-inf"), x)
    elif kind == "specials":
        r = torch.rand(shape, device=DEV, generator=g)
        x = torch.where(r < 0.01, float("inf"), x)
        x = torch.where((r >= 0.01) & (r < 0.02), float("nan"), x)
        x = torch.where((r >= 0.02) & (r < 0.05), 1e-40, x)
        x = torch.where((r >= 0.05) & (r < 0.08), -0.0, x)
        x = torch.where((r >= 0.08) & (r < 0.1), float("-inf"), x)
    elif kind == "large":
        x = x * 1e3
    return x


def check_softmax(g):
    cases = [((15, 50, 227), "plain"), ((15, 50, 227), "masked"), ((15, 50, 227), "specials"), ((1, 4, 1100), "masked"),
             ((3, 1), "plain"), ((2, 3, 5, 7), "specials"), ((64, 33), "large"), ((5, 1024), "masked"),
             ((7, 2, 9), "plain")]
    for shape, kind in cases:
        x = score_tensor(shape, g, kind)
        for dim in range(len(shape)):
            record(f"softmax {kind} {list(shape)} dim {dim}", HC.softmax_f32(x, dim), HM.softmax_f32(x, dim))
    x = score_tensor((15, 50, 227), g, "masked").to(torch.bfloat16)
    record("softmax BF16 source [15,50,227] masked", HC.softmax_f32(x, -1), HM.softmax_f32(x, -1))
    x = torch.full((4, 300), float("-inf"), device=DEV)
    record("softmax fully masked rows", HC.softmax_f32(x, -1), HM.softmax_f32(x, -1))


def bf16_rows(R, W, g, kind):
    if kind == "words":
        return rand_words(R * W, g).to(torch.int16).view(torch.bfloat16).reshape(R, W)
    if kind == "finite_words":                       # random BF16 words with finite exponents
        w = rand_words(R * W, g) & 0xFFFF
        w = torch.where(((w >> 7) & 0xFF) == 0xFF, w & 0x807F, w)
        return w.to(torch.int16).view(torch.bfloat16).reshape(R, W)
    if kind == "constant":
        return torch.full((R, W), 1.5, device=DEV).to(torch.bfloat16)
    if kind == "large":
        return (torch.randn(R, W, device=DEV, generator=g) * 1e18).to(torch.bfloat16)
    if kind == "offset":                             # large mean, small spread (cancellation in the variance)
        return (1000 + torch.randn(R, W, device=DEV, generator=g)).to(torch.bfloat16)
    if kind == "subnormal":
        return (torch.randn(R, W, device=DEV, generator=g) * 1e-39).to(torch.bfloat16)
    return (torch.randn(R, W, device=DEV, generator=g) * 3 + 0.5).to(torch.bfloat16)


def check_layer_norm(g):
    widths = [1, 2, 7, 15, 16, 17, 31, 32, 100, 255, 256, 257, 511, 512, 513, 720, 768, 960, 1023, 1024, 2048, 4097,
              8193]
    for W in widths:
        for kind in ("randn", "finite_words", "words", "constant", "large", "offset", "subnormal"):
            R = 23 if W > 1000 else 61
            x = bf16_rows(R, W, g, kind)
            affine = kind in ("randn", "words", "offset")
            w = torch.randn(W, device=DEV, generator=g).to(torch.bfloat16) if affine else None
            b = torch.randn(W, device=DEV, generator=g).to(torch.bfloat16) if affine else None
            eps = {"randn": 1e-6, "constant": 0.0}.get(kind, 1e-5)
            record(f"layer_norm W={W} {kind} affine={affine} eps={eps}", HC.layer_norm_bf16(x, 1, w, b, eps),
                   HM.layer_norm_bf16(x, 1, w, b, eps), nan_payload_ok=True)
    x = bf16_rows(50, 15 * 64, g, "randn").reshape(2, 25, 15, 64)
    w = torch.randn(15, 64, device=DEV, generator=g).to(torch.bfloat16)
    record("layer_norm 2 trailing dims [2,25,15,64] BF16 weight", HC.layer_norm_bf16(x, 2, w, None, 1e-5),
           HM.layer_norm_bf16(x, 2, w, None, 1e-5))
    for W in (16, 720, 4097):                                     # binary32 sources (any value, not BF16-exact)
        xf = torch.randn(40, W, device=DEV, generator=g) * 7 + 3
        record(f"layer_norm binary32 source W={W}", HC.layer_norm_bf16(xf, 1, None, None, 1e-5),
               HM.layer_norm_bf16(xf, 1, None, None, 1e-5))
    x = bf16_rows(30, 3 * 5 * 64, g, "randn").reshape(30, 3, 5, 64)
    wf, bf = torch.randn(3, 5, 64, device=DEV, generator=g), torch.randn(3, 5, 64, device=DEV, generator=g)
    record("layer_norm 3 trailing dims, f32 weight and bias", HC.layer_norm_bf16(x, 3, wf, bf, 1e-5),
           HM.layer_norm_bf16(x, 3, wf, bf, 1e-5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--no-exhaustive", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    g = torch.Generator(device=DEV)
    g.manual_seed(1128)
    check_expf(not a.no_exhaustive)
    check_fma(g)
    check_softmax(g)
    check_layer_norm(g)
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
