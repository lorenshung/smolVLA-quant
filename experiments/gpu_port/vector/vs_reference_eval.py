"""sequences.py against atlascc's reference_eval, bit for bit, on real SmolVLA activations and on
adversarial inputs.

usage: PYTHONPATH=. python experiments/gpu_port/vector/vs_reference_eval.py OUT.json
           [--real REAL.safetensors] [--quick] [--lanebox-rows N]

  --real   inputs of every softmax / silu / mean / rsqrt node of the SmolVLA denoise-step FX
           graph, captured by running the bundle's model.pt2 on its 4 fixture cases (keys
           case<i>.<node>, graph dtypes). Without it only the synthetic sets run.
Needs atlascc (ATLASCC_ROOT) and npu_model at b97b2f5 (ATLAS_NPU_MODEL_ROOT); see
funct_models_vector/torch_port/atlascc_reference.py.

Tiers:
  real         captured activations through the routes the SmolVLA plan selects
  adversarial  synthetic: every BF16 code, random F32 words (narrowing), row lengths that are not
               multiples of 32, long rows, masked / single-kept / all-masked rows, signed zeros,
               domain edges. Words reference_eval refuses are counted as refused, not compared.
  unbounded    reference_eval with its operand/result domain guards disabled, so NaN, inf,
               subnormals and out-of-range words run through its instruction sequence. atlascc
               itself refuses these; this tier shows where npu_model and the lane boxes differ.
Backends: TorchLanes (cuda if available, else cpu), TritonLanes (cuda), ReferenceLanes (the
Python lane boxes; first --lanebox-rows rows of each set only).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from funct_models_vector.torch_port import atlascc_reference as A
from funct_models_vector.torch_port.vec_torch import TorchLanes


def f32_raw(x):
    return np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32)


def bf16_raw_from_f32(x):
    return (A.narrow(f32_raw(x)).numpy() & 0xFFFF).astype(np.uint16)


# ---- input sets -------------------------------------------------------------------------------

def real_sets(path):
    from safetensors import safe_open
    meta = json.loads(Path(path).with_suffix(".json").read_text())
    f = safe_open(path, "pt")
    sets = defaultdict(list)
    for key in sorted(f.keys()):
        node = key.split(".", 1)[1]
        target = meta[node]["target"]
        t = f.get_tensor(key)
        raw = (t.view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16
               else t.numpy().view(np.uint32))
        shape = "x".join(map(str, t.shape)) + ("/bf16" if t.dtype == torch.bfloat16 else "/f32")
        if target == "aten.softmax.int":
            sets[("softmax", shape)].append(raw)
        elif target == "aten.silu.default":
            sets[("silu", shape)].append(raw)
        elif target == "aten.rsqrt.default":
            sets[("rsqrt", shape)].append(raw)
        elif target == "aten.mean.dim":
            sets[("row_sum", shape)].append(raw)
            sets[("mean", shape)].append(raw)
    return [(op, label, np.stack(v)) for (op, label), v in sets.items()]


def softmax_rows(rng, K, n, *, span=79.5, lo=-32.0, hi=48.0, keep_p=None, absolute=False):
    """F32 scores with the additive-mask sentinel in excluded lanes."""
    if absolute:
        s = rng.uniform(-32, 32, (n, K)).astype(np.float32)
    else:
        m = rng.uniform(lo, hi, (n, 1))
        s = (m - rng.uniform(0, span, (n, K))).astype(np.float32)
        s[np.arange(n), rng.integers(0, K, n)] = m[:, 0]
    raw = f32_raw(s).copy()
    if keep_p is not None:
        keep = rng.random((n, K)) < keep_p
        keep[np.arange(n), np.argmax(s, axis=1)] = True      # the row maximum stays kept
        raw[~keep] = A.EXCLUSION_F32
    return raw


def adversarial_sets(rng, quick=False):
    sets = []
    every = np.arange(65536, dtype=np.uint16)
    nrand = 4096 if quick else 65536
    # random F32 words around the admitted range: exercises the RNE narrowing, incl. ties
    e = rng.integers(127 - 70, 127 + 70, nrand).astype(np.uint32)
    words = (rng.integers(0, 2, nrand).astype(np.uint32) << 31) | (e << 23) | rng.integers(0, 1 << 23, nrand).astype(np.uint32)
    ties = (words & ~np.uint32(0xFFFF)) | np.uint32(0x8000)
    f32_words = np.concatenate([words, ties[: nrand // 4]])
    sets += [("rsqrt", "every-bf16-code", every), ("rsqrt", "f32-words", f32_words),
             ("silu", "every-bf16-code", every), ("silu", "f32-words", f32_words)]

    # sums / means: row lengths around tile boundaries, long rows, scales, zeros, cancellation
    lengths = [1, 2, 31, 32, 33, 63, 64, 65, 100, 177, 227, 720, 1000, 2048] + ([] if quick else [4097, 65536])
    for K in lengths:
        n = 4 if K >= 4097 else 64
        scale = np.exp2(rng.integers(-50, 50, (n, 1))).astype(np.float32)
        x = (rng.standard_normal((n, K)) * scale).astype(np.float32)
        x[1] = np.abs(x[1])
        x[2] = -0.0
        x[3, ::2] = -0.0
        if n > 8:
            x[4, : K // 2 * 2] = np.repeat(rng.standard_normal(K // 2), 2) * np.tile([1, -1], K // 2)
            x[5] = np.float32(2.0 ** 62) * np.sign(x[5])          # near the 2^63 domain edge
            x[6] = np.float32(2.0 ** -62)
            x[7] = np.where(rng.random(K) < 0.5, 0.0, x[7])
        sets.append(("row_sum", f"K={K}/bf16", bf16_raw_from_f32(x)))
        sets.append(("row_sum", f"K={K}/f32", f32_raw(x)))
        sets.append(("mean", f"K={K}/f32", f32_raw(x)))

    # softmax, masked route, rowspan80 (the SmolVLA declaration)
    for K in [1, 2, 17, 31, 32, 33, 64, 100, 177, 227, 500, 1024]:
        n = 64
        sets.append(("softmax", f"K={K}/rowspan80/all-kept", softmax_rows(rng, K, n)))
        sets.append(("softmax", f"K={K}/rowspan80/p=0.5", softmax_rows(rng, K, n, keep_p=0.5)))
        sets.append(("softmax", f"K={K}/rowspan80/single-kept", softmax_rows(rng, K, n, keep_p=0.0)))
        edge = softmax_rows(rng, K, n, keep_p=0.7)
        edge[0, :] = f32_raw(np.float32(-32.0))            # kept scores equal to the pad value
        edge[1, 0], edge[1, 1:] = f32_raw(np.float32(48.0))[()], f32_raw(np.float32(-32.0))[()]   # span 80
        edge[2, :] = f32_raw(np.float32(-0.0))
        edge[3, :] = f32_raw(np.where(np.arange(K) % 2, np.float32(2.0 ** -100), np.float32(0.0)))
        edge[4, :] = A.EXCLUSION_F32                          # every key masked: refused
        sets.append(("softmax", f"K={K}/rowspan80/edges", edge))
    for K in [1025, 2048, 4096] + ([] if quick else [65536]):
        n = 4 if K == 65536 else 16
        sets.append(("softmax", f"K={K}/absolute32/p=0.5", softmax_rows(rng, K, n, keep_p=0.5, absolute=True)))
    # plain route (no mask): keeps every key and masks only the partial tile
    for K in [1, 33, 177, 227]:
        sets.append(("softmax-plain", f"K={K}/rowspan80", softmax_rows(rng, K, 32)))
    return sets


def unbounded_sets(rng):
    every = np.arange(65536, dtype=np.uint16)
    sets = [("rsqrt", "every-bf16-code", every), ("silu", "every-bf16-code", every)]
    specials = np.array([0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0x0001, 0x8001, 0x007F, 0x8000, 0x0000,
                         0x7F7F, 0xFF7F], np.uint16)
    for K in [32, 33, 100, 720]:
        x = bf16_raw_from_f32(rng.standard_normal((256, K)).astype(np.float32))
        hit = rng.random((256, K)) < 0.05
        x[hit] = rng.choice(specials, hit.sum())
        x[0, :2] = [0x7F80, 0xFF80]                         # +inf and -inf in one row
        x[1, :] = 0x0001                                    # all subnormal
        sets.append(("row_sum", f"K={K}/bf16/specials", x))
    return sets


def classify(op, raw2d, r_out, ok, s_out):
    """Name each mismatching row. The one known class: a row-sum tile holding both +inf and
    -inf, where npu_model's row_sum gives NaN and the lane box (and the RTL) -inf."""
    out = Counter()
    m32 = 0xFFFFFFFF if op == "mean" else 0xFFFF
    for i in np.flatnonzero(ok & np.any((r_out.astype(np.int64) & m32) != (s_out.astype(np.int64) & m32), axis=1)):
        row = raw2d[i]
        pad = (-row.size) % 32
        tiles = np.concatenate([row, np.zeros(pad, row.dtype)]).reshape(-1, 32)
        mixed = np.any(np.any(tiles == 0x7F80, axis=1) & np.any(tiles == 0xFF80, axis=1))
        if op == "row_sum" and mixed and r_out[i, 0] == 0x7FC0 and (s_out[i, 0] & 0xFFFF) in (0xFF80, 0x7FC0):
            out["rsum tile with +inf and -inf: npu_model NaN, lane box -inf (known)"] += 1
        else:
            out["unclassified"] += 1
    return out


# ---- run ---------------------------------------------------------------------------------------

def backends(lanebox_rows):
    out = []
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out.append((f"torch-{dev}", TorchLanes(), dev, None))
    if torch.cuda.is_available():
        from funct_models_vector.torch_port.vec_triton import TritonLanes
        out.append(("triton-cuda", TritonLanes(), "cuda", None))
    if lanebox_rows:
        from funct_models_vector.torch_port.reference import ReferenceLanes
        out.append(("lanebox", ReferenceLanes(), "cpu", lanebox_rows))
    return out


def run_set(ref, bks, tier, op, label, raw, results):
    kw = {}
    seq_op = op
    if op == "softmax-plain":
        seq_op, kw = "softmax", {"masked": False}
    elif op == "softmax" and "absolute32" in label:
        kw = {"domain": A.ABSOLUTE32}
    row_op = A.OPS[seq_op][2]
    raw2d = raw.reshape(-1, raw.shape[-1]) if row_op else raw.reshape(-1, 1)
    t0 = time.time()
    ref_kw = dict(kw)
    seq_kw = {"masked": kw["masked"]} if "masked" in kw else {}
    r_out, r_ok, reasons = A.reference_outputs(ref, seq_op, raw2d if row_op else raw2d[:, 0],
                                               unbounded=tier == "unbounded", **ref_kw)
    t_ref = time.time() - t0
    for name, lanes, dev, max_rows in bks:
        n = raw2d.shape[0]
        m = n if max_rows is None else min(n, max_rows if row_op else max_rows * 256)
        sub = np.unique(np.linspace(0, n - 1, m).astype(np.int64)) if m < n else np.arange(n)
        s_out = A.sequence_outputs(lanes, seq_op, raw2d[sub], dev, **seq_kw)
        rr = r_out[sub] if r_out is not None else None
        words, bad, ex = A.compare_outputs(rr, r_ok[sub], s_out, seq_op)
        refused_rows = np.flatnonzero(~r_ok[sub])
        width = s_out.shape[1]
        rec = results[(tier, op, name)]
        rec["sets"] += 1
        rec["tensors"] += raw.shape[0] if tier == "real" else 1
        rec["rows"] += int(s_out.shape[0])
        rec["words"] += words
        rec["mismatches"] += bad
        rec["refused_words"] += int(refused_rows.size * width)
        if name == bks[0][0]:
            rec["refused_reasons"].update(reasons)
        if bad:
            rec["mismatch_classes"].update(classify(seq_op, raw2d[sub], rr, r_ok[sub], s_out))
            rec["examples"].append({"set": label, "row_col_ref_seq": ex[:4],
                                    "inputs": [hex(int(v)) for v in raw2d[sub[ex[0][0]]][:8]]})
        if refused_rows.size and len(rec["refused_examples"]) < 6:
            r0 = int(refused_rows[0])
            rec["refused_examples"].append({"set": label, "row": int(sub[r0]),
                                            "seq_out_head": [hex(int(v) & 0xFFFFFFFF) for v in s_out[r0][:4]]})
    print(f"  [{tier}] {op:13s} {label:34s} rows={raw2d.shape[0]:7d} ref_ok={int(r_ok.sum()):7d} "
          f"ref {t_ref:5.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--real")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lanebox-rows", type=int, default=16)
    args = ap.parse_args()
    ref = A.AtlasccReference()
    bks = backends(args.lanebox_rows)
    rng = np.random.default_rng(20261127)
    results = defaultdict(lambda: {"sets": 0, "tensors": 0, "rows": 0, "words": 0, "mismatches": 0, "refused_words": 0,
                                   "refused_reasons": Counter(), "mismatch_classes": Counter(),
                                   "examples": [], "refused_examples": []})
    tiers = []
    if args.real:
        tiers.append(("real", real_sets(args.real)))
    tiers.append(("adversarial", adversarial_sets(rng, args.quick)))
    tiers.append(("unbounded", unbounded_sets(rng)))
    for tier, sets in tiers:
        for op, label, raw in sets:
            if tier == "unbounded":
                with ref.unbounded():
                    run_set(ref, bks, tier, op, label, raw, results)
            else:
                run_set(ref, bks, tier, op, label, raw, results)
    rows = []
    for (tier, op, name), r in sorted(results.items()):
        rows.append({"tier": tier, "op": op, "backend": name, **{k: v for k, v in r.items()
                                                                if k not in ("refused_reasons", "mismatch_classes")},
                     "refused_reasons": dict(r["refused_reasons"]), "mismatch_classes": dict(r["mismatch_classes"])})
    meta = {"atlascc_root": str(ref.root), "npu_model_root": str(ref.npu_model_root),
            "real_inputs": args.real, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    Path(args.out).write_text(json.dumps({"meta": meta, "results": rows}, indent=1))
    print(f"\n{'tier':12s} {'op':13s} {'backend':12s} {'tensors':>7s} {'words':>11s} {'mismatch':>9s} {'refused':>10s}")
    for r in rows:
        print(f"{r['tier']:12s} {r['op']:13s} {r['backend']:12s} {r['tensors']:7d} {r['words']:11d} "
              f"{r['mismatches']:9d} {r['refused_words']:10d}")
    for r in rows:
        if r["examples"]:
            print("MISMATCH", r["tier"], r["op"], r["backend"], json.dumps(r["mismatch_classes"]),
                  json.dumps(r["examples"][:1]))
    empty = [(r["tier"], r["op"], r["backend"]) for r in rows if r["words"] == 0]
    if empty:
        print("NO WORDS COMPARED:", empty)
    unknown = [r for r in rows if r["mismatch_classes"].get("unclassified")
               or (r["tier"] != "unbounded" and r["mismatches"])]
    sys.exit(1 if unknown or empty else 0)


if __name__ == "__main__":
    main()
