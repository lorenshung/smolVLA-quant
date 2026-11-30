"""CUDA vector kernels (vec_cuda) vs the Triton kernels (vec_triton, fx_executor.kernels) vs the torch port (vec_torch),
zero tolerance, exhaustive where the input space allows:

  unary tables     all 2^16 codes, every op, every input kind (int16/int32/int64 bits, bfloat16, float32), int32 and
                   int16 outputs; float32 inputs also 2^24 random words (RNE narrowing, NaN payloads, subnormals)
  add/sub/mul,     all 2^32 (a, b) BF16 pairs (int32 bits), plus mixed input kinds on random words
  pairmax/pairmin
  rsum/rmax/rmin   random rows, rows of edge codes (+-0, subnormals, +-inf mixes, NaNs, max finite), all kinds
  fp8 pack         all 2^16 words in both rows x all 256 E8M0 scales; bfloat16 and float32 rows
  fp8 unpack       all 2^16 slots x all 256 E8M0 scales
  pack_e4m3        all 2^16 words x shifts -160..160 (one shift per row group), and a per-tensor shift

Words = output words compared per implementation pair. Run (GPU, light):
  CUDA_VISIBLE_DEVICES=0 python -m funct_models_vector.torch_port.test_vec_cuda [--out results.json] [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from funct_models_vector.torch_port import vec_torch as vt
from funct_models_vector.torch_port.luts import UNARY_OPS
from funct_models_vector.torch_port.vec_cuda import CudaLanes, pack_e4m3 as cuda_pack
from funct_models_vector.torch_port.vec_triton import TritonLanes
from fx_executor.kernels import pack_e4m3 as triton_pack
from nvrtc_kernels import launch_counts

DEV = "cuda"
EDGES = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80,
         0x7FC0, 0xFFC0, 0x7F81, 0x5F80, 0x1F80, 0xC2C8, 0xC400, 0x42B2, 0x0040, 0x8040, 0x7FFF, 0xFFFF]

ROWS = []
FAIL = [0]


def neq(x, y):
    return int((x.to(torch.int64) != y.to(torch.int64)).sum())


def record(name, cuda, triton, torch_ref=None):
    row = {"check": name, "words": int(cuda.numel()), "cuda_vs_triton": neq(cuda, triton)}
    if torch_ref is not None:
        row["cuda_vs_torch"] = neq(cuda, torch_ref)
        row["triton_vs_torch"] = neq(triton, torch_ref)
    FAIL[0] += row["cuda_vs_triton"] + row.get("cuda_vs_torch", 0) + row.get("triton_vs_torch", 0)
    ROWS.append(row)
    print(json.dumps(row), flush=True)


def merge(name, parts):
    """Sum chunked rows of one check into one row."""
    out = {"check": name, "words": 0}
    for p in parts:
        for k, v in p.items():
            out[k] = out.get(k, 0) + v
    FAIL[0] += out.get("cuda_vs_triton", 0) + out.get("cuda_vs_torch", 0) + out.get("triton_vs_torch", 0)
    ROWS.append(out)
    print(json.dumps(out), flush=True)


def as_kind(bits, kind):
    """int32 BF16 bits -> a tensor of the input kind holding those words."""
    if kind == "int32":
        return bits
    if kind == "int16":
        return bits.to(torch.int16)
    if kind == "int64":
        return bits.to(torch.int64) | (bits.to(torch.int64) << 40)       # high garbage: only the low 16 bits count
    if kind == "bfloat16":
        return bits.to(torch.int16).view(torch.bfloat16)
    if kind == "float32":
        return (bits << 16).view(torch.float32)
    raise ValueError(kind)


def torch_bits(x):
    """What the kernels read from a tensor (vec_triton._load_bits)."""
    if x.dtype == torch.bfloat16:
        return vt.f32_to_bf16_bits(x.float())
    if x.dtype == torch.float32:
        return vt.f32_to_bf16_bits(x)
    return x.to(torch.int32) & 0xFFFF


def f32_words(n, gen):
    u = torch.randint(-(1 << 31), 1 << 31, (n,), device=DEV, dtype=torch.int64, generator=gen).to(torch.int32)
    special = torch.tensor([0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7F800001, 0x00000001, 0x807FFFFF,
                            0x7F7FFFFF, 0xFF7FFFFF, 0x3F808000, 0x3F818000, 0x3F80FFFF, 0x7F7F8000, 0x7F7FFFFF,
                            0x00008000, 0x80018000], device=DEV, dtype=torch.int64).to(torch.int32)
    return torch.cat([special, u]).view(torch.float32)


def check_unary(C, T, gen, quick):
    codes = torch.arange(65536, device=DEV, dtype=torch.int32)
    kinds = ["int32", "int16", "int64", "bfloat16", "float32"]
    for op in UNARY_OPS:
        table = C.table(op, DEV)
        for kind in kinds:
            x = as_kind(codes, kind)
            for od in (torch.int32, torch.int16):
                c, t = C.ew(op, x, out_dtype=od), T.ew(op, x, out_dtype=od)
                ref = table[torch_bits(x).long()].to(od)
                record(f"unary {op} in={kind} out={str(od)[6:]} all 2^16", c, t, ref)
        if not quick:
            x = f32_words(1 << 24, gen)
            c, t = C.ew(op, x), T.ew(op, x)
            record(f"unary {op} in=float32 random 2^24 words", c, t, table[torch_bits(x).long()])


def check_binary_exhaustive(C, T, quick):
    fns = {"add": vt.add_bits, "sub": vt.sub_bits, "mul": vt.mul_bits, "pairmax": vt.pairmax_bits,
           "pairmin": vt.pairmin_bits}
    chunk = 1 << 25
    total = (1 << 32) if not quick else (1 << 28)
    for op, fn in fns.items():
        parts = []
        for start in range(0, total, chunk):
            idx = torch.arange(start, start + chunk, device=DEV, dtype=torch.int64)
            a = (idx >> 16).to(torch.int32)
            b = (idx & 0xFFFF).to(torch.int32)
            c, t, r = C.ew(op, a, b), T.ew(op, a, b), fn(a, b)
            parts.append({"words": c.numel(), "cuda_vs_triton": neq(c, t), "cuda_vs_torch": neq(c, r),
                          "triton_vs_torch": neq(t, r)})
            del idx, a, b, c, t, r
        merge(f"binary {op} all {'2^32' if not quick else '2^28 (quick)'} pairs int32", parts)


def check_binary_kinds(C, T, gen):
    fns = {"add": vt.add_bits, "sub": vt.sub_bits, "mul": vt.mul_bits, "pairmax": vt.pairmax_bits,
           "pairmin": vt.pairmin_bits}
    n = (1 << 22) + 77
    for ka in ("int16", "int64", "bfloat16", "float32"):
        for kb in ("int32", "bfloat16", "float32"):
            if ka == "float32":
                a = f32_words(n, gen)[:n]
            else:
                a = as_kind(torch.randint(0, 65536, (n,), device=DEV, dtype=torch.int32, generator=gen), ka)
            if kb == "float32":
                b = f32_words(n, gen)[:n]
            else:
                b = as_kind(torch.randint(0, 65536, (n,), device=DEV, dtype=torch.int32, generator=gen), kb)
            for op, fn in fns.items():
                for od in (torch.int32, torch.int16):
                    c, t = C.ew(op, a, b, out_dtype=od), T.ew(op, a, b, out_dtype=od)
                    record(f"binary {op} a={ka} b={kb} out={str(od)[6:]} random", c, t,
                           fn(torch_bits(a), torch_bits(b)).to(od))


def row_cases(gen):
    yield "random codes", torch.randint(0, 65536, (1 << 22, 32), device=DEV, dtype=torch.int32, generator=gen)
    e = torch.tensor(EDGES, device=DEV, dtype=torch.int32)
    yield "edge codes", e[torch.randint(0, len(EDGES), (1 << 20, 32), device=DEV, generator=gen)]
    pool = torch.tensor([0x7F80, 0xFF80, 0x3F80, 0xBF80, 0x0000, 0x8000, 0x7F7F, 0xFF7F, 0x0001, 0x8001],
                        device=DEV, dtype=torch.int32)
    yield "inf/max/subnormal mixes", pool[torch.randint(0, len(pool), (1 << 20, 32), device=DEV, generator=gen)]
    # cancellation: a row and its negation, shuffled per row
    v = torch.randint(0, 0x7F80, (1 << 18, 16), device=DEV, dtype=torch.int32, generator=gen)
    r = torch.cat([v, v ^ 0x8000], -1)
    perm = torch.argsort(torch.rand(r.shape, device=DEV, generator=gen), -1)
    yield "cancelling rows", torch.gather(r, -1, perm)


def check_rows(C, T, gen):
    refs = {"rsum": vt.rsum32_bits, "rmax": vt.rmax32_bits, "rmin": vt.rmin32_bits}
    for name, bits in row_cases(gen):
        for kind in ("int32", "bfloat16", "float32"):
            x = as_kind(bits, kind).reshape(-1, 64)          # two tiles per row: [rows, 2]
            for op, fn in refs.items():
                for od in (torch.int32, torch.int16):
                    c, t = C.row(op, x, out_dtype=od), T.row(op, x, out_dtype=od)
                    ref = fn(torch_bits(x).reshape(-1, 2, 32)).to(od)
                    record(f"row {op} {name} in={kind} out={str(od)[6:]}", c, t, ref)


def check_fp8(C, T, gen):
    words = torch.arange(65536, device=DEV, dtype=torch.int32)
    lo = words.reshape(-1, 16)
    hi = words[torch.randperm(65536, device=DEV, generator=gen)].reshape(-1, 16)
    for kind in ("int32", "bfloat16", "float32"):
        cs, ts, rs = [], [], []
        for scale in range(256):
            a, b = as_kind(lo, kind), as_kind(hi, kind)
            cs.append(C.fp8_pack(a, b, scale))
            ts.append(T.fp8_pack(a, b, scale))
            rs.append(vt.fp8_pack_bits(torch_bits(a), torch_bits(b), scale))
        record(f"fp8 pack all 2^16 words x 256 scales in={kind}", torch.stack(cs), torch.stack(ts), torch.stack(rs))
    x = f32_words(1 << 20, gen)[:1 << 20].reshape(-1, 2, 16)
    cs, ts, rs = [], [], []
    for scale in (0, 1, 100, 127, 128, 200, 254, 255):
        cs.append(C.fp8_pack(x[:, 0], x[:, 1], scale))
        ts.append(T.fp8_pack(x[:, 0], x[:, 1], scale))
        rs.append(vt.fp8_pack_bits(torch_bits(x[:, 0]), torch_bits(x[:, 1]), scale))
    record("fp8 pack random float32 words x 8 scales", torch.stack(cs), torch.stack(ts), torch.stack(rs))
    slots = words.reshape(-1, 16)
    cs, ts, rs = [], [], []
    for scale in range(256):
        cs.append(C.fp8_unpack(slots, scale))
        ts.append(T.fp8_unpack(slots, scale))
        rs.append(vt.fp8_unpack_bits(slots, scale))
    record("fp8 unpack all 2^16 slots x 256 scales", torch.stack(cs), torch.stack(ts), torch.stack(rs))


def check_pack_e4m3(gen):
    words = torch.arange(65536, device=DEV, dtype=torch.int32)
    shifts = torch.arange(-160, 161, device=DEV, dtype=torch.int32)
    w = words.expand(len(shifts), 65536).contiguous()
    s = shifts[:, None]
    ref = vt.bf16_to_e4m3_bits(w, s) & 0xFF
    record("pack_e4m3 all 2^16 words x shifts -160..160 (per-row group)", cuda_pack(w, s), triton_pack(w, s), ref)
    w3 = w.reshape(len(shifts), 256, 256)
    s3 = shifts[:, None, None]
    record("pack_e4m3 per-head shift [H,1,1]", cuda_pack(w3, s3), triton_pack(w3, s3), ref.reshape(w3.shape))
    for sc in (-127, -9, 0, 5, 127):
        st = torch.tensor(sc, device=DEV, dtype=torch.int32)
        record(f"pack_e4m3 per-tensor shift {sc}", cuda_pack(words, st), triton_pack(words, st),
               vt.bf16_to_e4m3_bits(words, sc) & 0xFF)
    odd = torch.randint(0, 65536, (37, 113), device=DEV, dtype=torch.int32, generator=gen)
    so = torch.randint(-40, 40, (37, 1), device=DEV, dtype=torch.int32, generator=gen)
    record("pack_e4m3 ragged [37,113] per-row", cuda_pack(odd, so), triton_pack(odd, so),
           vt.bf16_to_e4m3_bits(odd, so) & 0xFF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true", help="2^28 of the 2^32 binary pairs, no 2^24 float32 sweeps")
    a = ap.parse_args()
    t0 = time.time()
    gen = torch.Generator(device=DEV)
    gen.manual_seed(20261129)
    C, T = CudaLanes(), TritonLanes()
    check_unary(C, T, gen, a.quick)
    check_binary_exhaustive(C, T, a.quick)
    check_binary_kinds(C, T, gen)
    check_rows(C, T, gen)
    check_fp8(C, T, gen)
    check_pack_e4m3(gen)
    summary = {"checks": len(ROWS), "words_per_pair": sum(r["words"] for r in ROWS), "failures": FAIL[0],
               "seconds": round(time.time() - t0, 1), "cuda_launches": launch_counts(), "quick": a.quick,
               "device": torch.cuda.get_device_name()}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summary, "rows": ROWS}, f, indent=1)
    return 0 if FAIL[0] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
