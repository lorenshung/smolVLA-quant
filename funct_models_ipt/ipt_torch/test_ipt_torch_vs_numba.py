"""Bit-exactness of funct_models_ipt/ipt_torch (torch ops) and funct_models_ipt/ipt_triton (Triton kernel) against funct_models_ipt/ipt_numba (the audited reference).

Compares raw output words (uint16), not decoded floats, so E4M3 codes that decode to the same float still count.
Run:  CUDA_VISIBLE_DEVICES=1 python -m funct_models_ipt.ipt_torch.test_ipt_torch_vs_numba --impl torch|triton [--smolvla]
--smolvla needs an atlas-arm-sim checkout on ARMSIM_ROOT.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from funct_models_ipt.ipt_numba import ipt_rtl_linear as nb
from funct_models_ipt.ipt_numba._numba_kernels import MUL_LUT, compute_lanes_batch
from funct_models_ipt.ipt_numba.fp_formats import AddendSel, OutputFmtSel
from funct_models_ipt.ipt_torch import ipt_bits as torch_ipt_bits

IMPL = torch_ipt_bits   # set by --impl
REF_C = False           # --also-c: also check the IPT C model against numba on the code cases


def numba_bits_from_codes(a, w, b, scale_exp, out_e4m3, vec_len=32, lanes=32):
    """ipt_rtl_linear.__call__'s tiling loop, fed codes directly (so every byte, incl. subnormal and NaN codes, is
    reachable) and returning the raw words. scale_exp: [N] int array."""
    a = a.astype(np.uint8)
    w = w.astype(np.uint8)
    M, K = a.shape
    N = w.shape[0]
    T = (K + vec_len - 1) // vec_len
    acts = np.zeros((T, M, vec_len), np.uint8)
    for k in range(T):
        k0, k1 = k * vec_len, min((k + 1) * vec_len, K)
        acts[k, :, :k1 - k0] = a[:, k0:k1]
    y = np.zeros((M, N), np.int32)
    for ob in range(0, N, lanes):
        lc = min(lanes, N - ob)
        sexp = np.zeros(lanes, np.int32)
        sexp[:lc] = scale_exp[ob:ob + lc]
        bias = np.zeros(lanes, np.uint8)
        if b is not None:
            bias[:lc] = b[ob:ob + lc]
        psum = np.zeros((M, lanes), np.int32)
        for k in range(T):
            wb = np.zeros((lanes, vec_len), np.uint8)
            k0, k1 = k * vec_len, min((k + 1) * vec_len, K)
            wb[:lc, :k1 - k0] = w[ob:ob + lc, k0:k1]
            if k == 0:
                sel = AddendSel.UseBias.value if b is not None else AddendSel.UseAct.value
                cb = bias if b is not None else np.zeros(lanes, np.uint8)
            else:
                sel, cb = AddendSel.UsePsum.value, np.zeros(lanes, np.uint8)
            fmt = OutputFmtSel.OutE4M3.value if (out_e4m3 and k == T - 1) else OutputFmtSel.OutBF16.value
            psum = compute_lanes_batch(acts[k], wb, wb, cb, psum, sexp, False, np.int32(sel), np.int32(fmt), MUL_LUT)
        y[:, ob:ob + lc] = psum[:, :lc]
    return y


def c_bits_from_codes(a, w, b, scale_exp, out_e4m3, vec_len=32, lanes=32):
    """The IPT C model (funct_models_ipt/ipt_c, ipt_linear.h) at the code level. Its pop exponent is one scalar per
    call, so per-lane exponents are run lane by lane."""
    import ctypes
    from funct_models_ipt.ipt_c.ipt_rtl_linear_c import _get_lib
    lib = _get_lib()
    a = np.ascontiguousarray(a, dtype=np.uint8)
    M, K = a.shape
    N = w.shape[0]
    P = ctypes.POINTER(ctypes.c_uint8)
    out = np.zeros((M, N), np.int32)
    groups = [(0, N, int(scale_exp[0]))] if len(set(np.asarray(scale_exp).tolist())) == 1 else \
        [(j, j + 1, int(scale_exp[j])) for j in range(N)]
    for j0, j1, se in groups:
        wj = np.ascontiguousarray(w[j0:j1], dtype=np.uint8)
        bj = np.ascontiguousarray(b[j0:j1], dtype=np.uint8) if b is not None else None
        o = np.empty(M * (j1 - j0), dtype=np.uint16)
        lib.shim_ipt_linear_call(lanes, vec_len, 1, a.ctypes.data_as(P), wj.ctypes.data_as(P),
                                 bj.ctypes.data_as(P) if bj is not None else ctypes.cast(None, P), M, K, j1 - j0, se,
                                 1 if out_e4m3 else 0, o.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        out[:, j0:j1] = o.reshape(M, j1 - j0)
    return out


def numba_bits_from_floats(x, w, b, scale_exp, out_e4m3):
    """The real wrapper (IPTLinearRTLFunction.__call__) with the decode step replaced by identity."""
    orig = nb.decode_model_output_bits
    nb.decode_model_output_bits = lambda bits, fmt: bits.to(torch.int64).to(torch.float64)
    try:
        f = nb.IPTLinearRTLFunction(out_fmt_sel=OutputFmtSel.OutE4M3 if out_e4m3 else OutputFmtSel.OutBF16)
        return f(x, w, b, scale_exp=scale_exp).to(torch.int64).numpy().astype(np.int32)
    finally:
        nb.decode_model_output_bits = orig


def torch_bits_from_floats(x, w, b, scale_exp, out_e4m3, device):
    from funct_models_ipt.ipt_torch.ipt_torch import encode_e4m3
    dev = torch.device(device)
    a = encode_e4m3(x.reshape(-1, x.shape[-1]).to(dev))
    wc = encode_e4m3(w.to(dev))
    bc = encode_e4m3(b.to(dev)) if b is not None else None
    return IMPL(a, wc, bc, scale_exp, out_e4m3).cpu().numpy()


def compare(name, ref, got, results):
    mism = int((ref.astype(np.int64) & 0xFFFF != got.astype(np.int64) & 0xFFFF).sum())
    results.append({"case": name, "words": int(ref.size), "mismatches": mism})
    print(json.dumps(results[-1]), flush=True)
    return mism


def code_cases(rng, device, results):
    shapes = [(1, 1, 1), (3, 31, 5), (4, 32, 32), (5, 33, 33), (7, 100, 70), (16, 257, 65), (9, 720, 40)]
    for (M, K, N) in shapes:
        for has_b in (False, True):
            for e4 in (False, True):
                a = rng.integers(0, 256, (M, K))
                w = rng.integers(0, 256, (N, K))
                b = rng.integers(0, 256, N) if has_b else None
                se = rng.integers(-140, 140, N) if e4 else np.zeros(N, np.int64)
                ref = numba_bits_from_codes(a, w, b, se, e4)
                if REF_C:
                    compare(f"C vs numba M{M} K{K} N{N} bias{int(has_b)} e4m3out{int(e4)}", ref,
                            c_bits_from_codes(a, w, b, se, e4), results)
                got = IMPL(torch.tensor(a, dtype=torch.uint8, device=device),
                               torch.tensor(w, dtype=torch.uint8, device=device),
                               torch.tensor(b, dtype=torch.uint8, device=device) if b is not None else None,
                               torch.tensor(se, device=device), e4).cpu().numpy()
                compare(f"codes M{M} K{K} N{N} bias{int(has_b)} e4m3out{int(e4)}", ref, got, results)
    # every (a, w) code pair once, K = 256 so each row walks all weight codes
    a = np.arange(256)[:, None].repeat(256, 1)
    w = (np.arange(256)[None, :] + np.arange(64)[:, None]) % 256
    ref = numba_bits_from_codes(a, w, None, np.zeros(64, np.int64), False)
    got = IMPL(torch.tensor(a, dtype=torch.uint8, device=device), torch.tensor(w, dtype=torch.uint8, device=device)).cpu().numpy()
    compare("codes all pairs 256x256x64", ref, got, results)


def float_cases(rng, device, results):
    def run(name, x, w, b=None, se=0, e4=False):
        ref = numba_bits_from_floats(x, w, b, se, e4)
        got = torch_bits_from_floats(x, w, b, se, e4, device)
        compare(name, ref, got, results)

    for (M, K, N) in [(8, 64, 48), (13, 333, 70), (50, 720, 96)]:
        x = torch.randn(M, K)
        w = torch.randn(N, K) * 0.1
        run(f"randn M{M} K{K} N{N}", x, w)
        run(f"randn+bias M{M} K{K} N{N}", x, w, torch.randn(N))
        run(f"randn e4m3out se3 M{M} K{K} N{N}", x, w, None, 3, True)
        run(f"randn e4m3out se-5 bias M{M} K{K} N{N}", x, w, torch.randn(N), -5, True)
    K = 128
    run("zeros", torch.zeros(4, K), torch.zeros(8, K))
    run("flush range 1e-3", torch.full((4, K), 1e-3) * torch.randn(4, K), torch.randn(8, K) * 1e-3)
    run("saturation ~448", torch.full((4, K), 440.0) + torch.randn(4, K), torch.full((8, K), 447.0))
    run("over 448 + inf", torch.cat([torch.full((2, K), 1e4), torch.full((2, K), float("inf"))]), torch.randn(8, K))
    xr = torch.randn(6, K) * torch.exp2(torch.randint(-8, 9, (6, K)).float())
    run("dynamic range 2^-8..2^8", xr, torch.randn(10, K) * torch.exp2(torch.randint(-6, 7, (10, K)).float()))
    xc = torch.randn(5, K)
    wc = torch.ones(7, K)
    xc[:, K // 2:] = -xc[:, :K // 2]
    run("cancellation", xc, wc)
    big_b = torch.full((7,), 400.0)
    run("tiny products + big bias (anchor far above products)", torch.full((5, K), 0.02), torch.full((7, K), 0.02), big_b)
    run("nan inputs", torch.where(torch.rand(4, K) < 0.1, torch.nan, torch.randn(4, K)), torch.randn(6, K))


def smolvla_cases(device, results, n_layers=6):
    """Operands captured from one BF16 action chunk of lerobot/smolvla_libero (atlas-arm-sim LeRobot backend)."""
    armsim = os.environ.get("ARMSIM_ROOT")
    if not armsim:
        raise RuntimeError("ARMSIM_ROOT is not set: point it at an atlas-arm-sim checkout (/path/to/atlas-arm-sim)")
    sys.path.insert(0, armsim)
    from tools.capture_obs import load
    from armsim.policy.lerobot_backend import LeRobotPolicy
    obs = load(os.path.join(armsim, "tests/data/libero_obs.npz"))[0][1]
    pol = LeRobotPolicy(device="cuda", dtype="bfloat16")
    caught = {}
    hooks = []
    for name, mod in pol.policy.named_modules():
        if isinstance(mod, torch.nn.Linear):
            def hook(m, inp, out, name=name):
                if name not in caught:
                    caught[name] = (inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu(), m.weight.detach().float().cpu(),
                                    None if m.bias is None else m.bias.detach().float().cpu())
            hooks.append(mod.register_forward_hook(hook))
    pol.reset(obs["task"], seed=7)
    pol.act(obs)
    for h in hooks:
        h.remove()
    names = list(caught)
    pick = [n for n in names if "vision" in n][:2] + [n for n in names if "text_model" in n][:2] + \
           [n for n in names if "lm_expert" in n][:2] + [n for n in names if "action" in n][:2]
    for n in pick[:n_layers + 2]:
        x, w, b = caught[n]
        x = x[:64]
        # her QuantLinear normalizes with a per-tensor po2 scale first; do the same so codes are in range
        from smolvla_inout.hw_float_ops import quantize_bf16_to_e4m3
        xq, _ = quantize_bf16_to_e4m3(x.to(torch.bfloat16))
        wq, _ = quantize_bf16_to_e4m3(w.to(torch.bfloat16))
        xn = xq.view(torch.float8_e4m3fn).float()
        wn = wq.view(torch.float8_e4m3fn).float()
        ref = numba_bits_from_floats(xn, wn, None, 0, False)
        got = torch_bits_from_floats(xn, wn, None, 0, False, device)
        compare(f"smolvla {n} x{tuple(xn.shape)} w{tuple(wn.shape)}", ref, got, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smolvla", action="store_true")
    ap.add_argument("--impl", choices=["torch", "triton"], default="torch")
    ap.add_argument("--also-c", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.impl == "triton":
        from funct_models_ipt.ipt_triton import ipt_bits as triton_ipt_bits
        IMPL = triton_ipt_bits
    REF_C = a.also_c
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    results = []
    t0 = time.time()
    code_cases(rng, a.device, results)
    float_cases(rng, a.device, results)
    if a.smolvla:
        smolvla_cases(a.device, results)
    total = sum(r["mismatches"] for r in results)
    words = sum(r["words"] for r in results)
    print(json.dumps({"impl": a.impl, "cases": len(results), "words": words, "mismatches": total, "device": a.device,
                      "seconds": round(time.time() - t0, 1)}))
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
    sys.exit(1 if total else 0)
