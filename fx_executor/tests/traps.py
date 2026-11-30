"""Negative controls: plausible-but-wrong implementations, run through the teacher-forced comparison.

Each trap swaps one piece of the executor for a near miss and reports how many words then differ from
reference_eval on the real bundle. A trap with nonzero mismatches shows the comparison catches it; a trap with zero
shows that real data does not reach the difference (reported, not assumed).

usage: python -m fx_executor.tests.traps CAPTURE REF_DIR OUT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from fx_executor import device_ops, host_ops
from fx_executor.bits import from_bits16, narrow_rne_words, widen
from fx_executor.executor import Executor
from fx_executor.verify import Reference, isolated


def trap_scalar_div(ex):
    """mean's host f32_div as torch's x / python_scalar (CUDA: multiply by the reciprocal)."""
    orig = host_ops.binary

    def binary(op, a, b, alpha=1, device=None):
        if op == "div" and isinstance(b, (int, float)):
            return a / b
        return orig(op, a, b, alpha, device)
    return host_ops, "binary", binary


def trap_vadd_rne(ex):
    """vadd rounding to nearest even instead of the AddSubSumVec chop (tiled sums, softmax denominators)."""
    orig = ex.dev.ew

    def ew(op, a, b=None):
        if op == "add":
            a, b = torch.broadcast_tensors(a, b)
            return narrow_rne_words(widen(a) + widen(b))
        return orig(op, a, b)
    return ex.dev, "ew", ew


def trap_one_restore_mul(ex):
    """exponent restoration as one multiply by BF16(2^(lhs+rhs)), reference_eval's form, instead of two vmuls."""
    orig = ex.dev.ew

    def restore(words, lhs, rhs):
        e = (lhs + rhs).expand(words.shape)
        scale = narrow_rne_words(torch.ldexp(torch.ones_like(e, dtype=torch.float32), e.clamp(-1000, 1000).to(torch.float32)))
        return orig("mul", words, scale)
    return ex.dev, "restore", restore


def trap_silu_vsub(ex):
    """sequences.silu's vsub(0, x) instead of reference_eval's sign flip for -x (differs only at x = +0)."""
    d = ex.dev

    def silu(w):
        d.bounded(w)
        n = d.ew("sub", torch.zeros_like(w), w)
        e = d.ew("exp", d.bounded(n, exponential=True))
        dd = d.pointwise("add", [torch.full_like(e, device_ops.BF16_ONE), e])
        return d.pointwise("div", [w, dd])
    return d, "silu", silu


def trap_variant(name):
    def make(ex):
        return ex.dev, "variant", name
    make.__doc__ = f"IPT variant {name} instead of b97b2f5"
    return make


def trap_torch_softmax(ex):
    """softmax as torch.softmax in f32 (no chip numerics)."""
    def masked_softmax(value, declared):
        return torch.softmax(value, -1)
    return ex.dev, "masked_softmax", masked_softmax


TRAPS = {"scalar_div": trap_scalar_div, "vadd_rne": trap_vadd_rne, "one_restore_mul": trap_one_restore_mul,
         "silu_vsub": trap_silu_vsub, "ipt_model47": trap_variant("model47"), "ipt_numba": trap_variant("numba"),
         "torch_softmax": trap_torch_softmax}


def main():
    capture, refdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    ref = Reference(refdir)
    res = {}
    for name, make in TRAPS.items():
        ex = Executor(capture, refdir / "routes.json")
        obj, attr, new = make(ex)
        old = getattr(obj, attr)
        setattr(obj, attr, new)
        try:
            rows = isolated(ex, ref)
        finally:
            setattr(obj, attr, old)
        bad = [r for r in rows if r["bad"] or r["problem"]]
        kinds = sorted({r["kind"] for r in bad})
        res[name] = {"doc": (make.__doc__ or "").strip(), "mismatched_words": sum(r["bad"] for r in rows),
                     "nodes": len(bad), "kinds": kinds, "first": bad[0]["id"] if bad else None}
        print(name, json.dumps(res[name]), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
