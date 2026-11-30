"""Run an atlas-torchao SmolVLA FX phase bundle with its quantized linears on the IPT functional model (GPU).

The bundle (fx_export --native-fp8) carries every quantized Linear as atlas::quantize_act + atlas::qlinear (and
atlas::qconv2d for the patch embedding). This script executes the saved graph with a torch.fx.Interpreter that sends
each qlinear / qconv2d to the IPT kernel on the export's own E4M3 codes, and leaves every other node as captured:

The sequence is the one atlascc 3e52f0fd lowers these ops to (all on MXU1, the inner product trees):
  matmul       per output tile, K ascending in 32s, the first tile from reset, each later tile seeded with the
               previous BF16 readout; one RNE BF16 rounding per K-32 instruction; M / N / K padded with +0 codes;
               BF16 pop with scale 0 (no scaling in the MXU)
  exponents    after the readout, two BF16 VPU multiplies by exact powers of two:
               (readout * 2^lhs_exp) * 2^rhs_exp, the activation (row / scalar / head) factor first, then the weight
               (per output column) factor; each multiply is an exponent-field add here, and exponents outside
               atlascc's [-50, 47] and results leaving the BF16 normal range are counted (none expected)
  bias         never in the MXU: the op body's separate add (left on torch, BF16)
  qlinear / qconv2d / qk_matmul / pv_matmul  all four go through that sequence (pv's pop_shift is one more 2^k)
  quantize_act unchanged (atlas-torchao ref_numerics.e4m3_vpack); --check-encoder compares it with this repo's
               FP8Pack model (funct_models_vector.fp8_e4m3.bf16_to_e4m3_byte) on every BF16 pattern
  softmax, scaling, masks, norms, activations: unchanged torch ops. The chip's attention is an online softmax with
               static scales and truncating accumulation that needs the compiler's sequence; not modelled here.

usage (from the repo root; needs atlas-torchao's src on ATLAS_TORCHAO_SRC, atlas-arm-sim on ARMSIM_ROOT (--chunk) and
       the fx-bundles-v2 folder on FX_BUNDLES):
  CUDA_VISIBLE_DEVICES=1 python experiments/gpu_port/matrix/fx_bundle_run.py OUT.json [--unit ipt|sa] [--impl triton|torch]
         [--chunk] [--check-encoder]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.fx

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def need_env(var, what):
    """A required location: exits naming the variable when it is unset."""
    if not os.environ.get(var):
        sys.exit(f"{var} is not set: point it at {what}")
    return os.environ[var]


TORCHAO = need_env("ATLAS_TORCHAO_SRC", "atlas-torchao's src folder (/path/to/atlas-torchao/src)")
sys.path.insert(0, TORCHAO)

import exporter.atlas_fx_ops  # noqa: E402,F401  registers atlas.* before torch.export.load

QLINEAR = torch.ops.atlas.qlinear.default
QCONV = torch.ops.atlas.qconv2d.default
QK = torch.ops.atlas.qk_matmul.default
PV = torch.ops.atlas.pv_matmul.default
EXP_RANGE = (-50, 47)   # atlascc's direct VPU route


def matmul_words(unit, impl, variant="numba"):
    if unit == "ipt":
        if impl == "triton":
            from funct_models_ipt.ipt_triton import ipt_bits
        else:
            from funct_models_ipt.ipt_torch import ipt_bits
        return lambda a, w: ipt_bits(a, w, variant=variant)
    if impl == "triton":
        from func_models_sa.systolic_triton import sa_bits
    else:
        from func_models_sa.systolic_torch import sa_bits
    return sa_bits


def bf16_mul_pow2(words: torch.Tensor, e: torch.Tensor, stats: dict) -> torch.Tensor:
    """BF16 word x 2^e by adding e to the exponent field. Zero stays zero; a result outside the normal range is
    flushed (underflow) or saturated to max finite (overflow) and counted, as are exponents outside EXP_RANGE."""
    e = e.to(torch.int64)
    stats["exp_outside_range"] = stats.get("exp_outside_range", 0) + int(((e < EXP_RANGE[0]) | (e > EXP_RANGE[1])).sum())
    w = words.to(torch.int64) & 0xFFFF
    ex = (w >> 7) & 0xFF
    ne = ex + e.to(torch.int64)
    zero = ex == 0
    under = (~zero) & (ne <= 0)
    over = (~zero) & (ne >= 255)
    stats["vmul_underflow"] = stats.get("vmul_underflow", 0) + int(under.sum())
    stats["vmul_overflow"] = stats.get("vmul_overflow", 0) + int(over.sum())
    out = (w & ~(0xFF << 7)) | (ne.clamp(0, 255) << 7)
    out = torch.where(under, w & 0x8000, out)
    out = torch.where(over, (w & 0x8000) | 0x7F7F, out)
    return torch.where(zero, w, out)


def words_to(words: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    f = ((words.to(torch.int32) & 0xFFFF) << 16).view(torch.float32)   # exact
    return f.to(dtype)                                                   # exact for bfloat16 and float32


class MXUInterpreter(torch.fx.Interpreter):
    def __init__(self, gm, words_fn, stats):
        super().__init__(gm)
        self.words_fn = words_fn
        self.stats = stats

    def _words(self, a, b):
        """[..., M, K] x [..., N, K] codes -> [..., M, N] BF16 readout words (batch dims looped)."""
        a = a.view(torch.uint8) if a.dtype != torch.uint8 else a
        b = b.view(torch.uint8) if b.dtype != torch.uint8 else b
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = a.expand(*batch, *a.shape[-2:]).reshape(-1, *a.shape[-2:])
        b = b.expand(*batch, *b.shape[-2:]).reshape(-1, *b.shape[-2:])
        out = torch.stack([self.words_fn(a[i].contiguous(), b[i].contiguous()) for i in range(a.shape[0])])
        self.stats["macs"] = self.stats.get("macs", 0) + a.numel() * b.shape[1]
        return out.reshape(*batch, a.shape[1], b.shape[1])

    def _scale(self, words, lhs_exp, rhs_exp, out_shape):
        """(readout * 2^lhs) * 2^rhs. lhs: [] / [..., M, 1] / [..., 1, 1]; rhs: [] / [N, 1] (weight, per column) or
        [..., N, 1] / [..., 1, 1] (attention operand, per column after transposing)."""
        le = lhs_exp.to(torch.int64)
        re_ = rhs_exp.to(torch.int64)
        if re_.dim() >= 2:
            re_ = re_.transpose(-1, -2)                       # per output column
        words = bf16_mul_pow2(words, le.expand(out_shape) if le.dim() else le, self.stats)
        return bf16_mul_pow2(words, re_.expand(out_shape) if re_.dim() else re_, self.stats)

    def _linear(self, x_codes, x_exp, w_codes, w_exp, out_dtype):
        lead = x_codes.shape[:-1]
        x2 = x_codes.reshape(-1, x_codes.shape[-1])
        words = self._words(x2.unsqueeze(0), w_codes.unsqueeze(0))[0]
        xe = x_exp.reshape(-1, 1) if x_exp.dim() else x_exp
        words = self._scale(words, xe, w_exp, words.shape)
        self.stats["qlinear_calls"] = self.stats.get("qlinear_calls", 0) + 1
        return words_to(words, getattr(torch, out_dtype)).reshape(*lead, w_codes.shape[0])

    def call_function(self, target, args, kwargs):
        if target is QLINEAR:
            x_codes, x_exp, w_codes, w_exp, bias, out_dtype, wf = args
            y = self._linear(x_codes, x_exp, w_codes, w_exp, out_dtype)
            return y if bias is None else y + bias
        if target is QCONV:
            x_codes, x_exp, w_codes, w_exp, bias, out_dtype, wf, B, oh, ow = args
            y = self._linear(x_codes, x_exp, w_codes, w_exp, out_dtype)
            oc = w_codes.shape[0]
            y = y.reshape(B, oh * ow, oc).permute(0, 2, 1).reshape(B, oc, oh, ow)
            return y if bias is None else y + bias.view(1, -1, 1, 1).to(dtype=y.dtype, device=y.device)
        if target in (QK, PV):
            a_codes, a_exp, b_codes, b_exp = args[:4]
            pop_shift = (args[4] if len(args) > 4 else kwargs.get("pop_shift", 0)) if target is PV else 0
            words = self._words(a_codes, b_codes)
            words = self._scale(words, a_exp, b_exp, words.shape)
            if pop_shift:
                words = bf16_mul_pow2(words, torch.tensor(int(pop_shift), device=words.device), self.stats)
            self.stats["attn_calls"] = self.stats.get("attn_calls", 0) + 1
            return words_to(words, torch.float32)
        return super().call_function(target, args, kwargs)


class Runner:
    """Callable stand-in for an exported module: the graph through MXUInterpreter."""

    def __init__(self, gm, words_fn, stats):
        self.gm, self.words_fn, self.stats = gm, words_fn, stats

    def __call__(self, *inputs):
        out = MXUInterpreter(self.gm, self.words_fn, self.stats).run(*inputs)
        while isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        return tuple(out) if isinstance(out, list) else out


def to_device(gm, device):
    gm = gm.to(device)
    for name, val in list(vars(gm).items()):
        if isinstance(val, torch.Tensor) and val.device != device:
            setattr(gm, name, val.to(device))
    swap = lambda v: device if isinstance(v, torch.device) and v.type == "cpu" else v  # noqa: E731
    for node in gm.graph.nodes:
        node.args = tuple(swap(v) for v in node.args)
        node.kwargs = {k: swap(v) for k, v in node.kwargs.items()}
    gm.recompile()
    return gm


def load(bundle, device):
    ep = torch.export.load(str(bundle / "fx" / "model.pt2"))
    return to_device(ep.module(), device)


def check_encoder(res):
    """atlas-torchao e4m3_vpack vs this repo's FP8Pack model, every BF16 bit pattern, shifts -16..16."""
    import reference.ref_numerics as rn
    from funct_models_vector.fp8_e4m3 import bf16_to_e4m3_byte
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = torch.isfinite(bits.float())
    rows = []
    for s in range(-16, 17):
        ours = rn.e4m3_vpack(bits, torch.tensor(s, dtype=torch.int32)).view(torch.uint8).to(torch.int32)
        hers = torch.tensor([bf16_to_e4m3_byte(b, s) for b in range(65536)], dtype=torch.int32)
        m = ours != hers
        rows.append({"shift": s, "mismatch_all": int(m.sum()), "mismatch_finite": int((m & finite).sum())})
    res["encoder_check"] = {"patterns_per_shift": 65536, "shifts": [-16, 16],
                            "mismatch_all": sum(r["mismatch_all"] for r in rows),
                            "mismatch_finite": sum(r["mismatch_finite"] for r in rows), "per_shift": rows}
    print(json.dumps({k: v for k, v in res["encoder_check"].items() if k != "per_shift"}), flush=True)


def step_fixtures(res, device, words_fn):
    from safetensors import safe_open
    bundle = Path(need_env("FX_BUNDLES", "the FX bundles folder (/path/to/fx-bundles-v2)")) / "smolvla_libero_denoise_step_hostall"
    gm = load(bundle, device)
    f = safe_open(str(bundle / "fx" / "fixtures.safetensors"), "pt")
    keys = list(f.keys())
    cases = sorted({k.split(".")[0] for k in keys})
    stats = {}
    run = Runner(gm, words_fn, stats)
    rows = []
    for c in cases:
        n_in = len([k for k in keys if k.startswith(c + ".input_")])
        ins = [f.get_tensor(f"{c}.input_{i}").to(device) for i in range(n_in)]
        fixture = f.get_tensor(f"{c}.output_0").float()
        with torch.no_grad():
            gm(*ins)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            plain = gm(*ins)
            while isinstance(plain, (list, tuple)):
                plain = plain[0]
            torch.cuda.synchronize()
            t_plain = time.perf_counter() - t0
            t0 = time.perf_counter()
            torch.fx.Interpreter(gm).run(*ins)                      # interpreter overhead alone
            torch.cuda.synchronize()
            t_interp = time.perf_counter() - t0
            t0 = time.perf_counter()
            mx = run(*ins)
            torch.cuda.synchronize()
            t_mx = time.perf_counter() - t0
        mx, plain = mx.float().cpu(), plain.float().cpu()
        d = (mx - plain).abs()
        rows.append({"case": c, "plain_s": t_plain, "plain_interpreter_s": t_interp, "mxu_s": t_mx,
                     "max_abs_vs_plain": float(d.max()), "mean_abs_vs_plain": float(d.mean()),
                     "plain_rms": float(plain.pow(2).mean().sqrt()),
                     "rel_rms_vs_plain": float(((mx - plain).pow(2).mean() / plain.pow(2).mean()).sqrt()),
                     "plain_gpu_vs_fixture_max_abs": float((plain - fixture).abs().max())})
        print(json.dumps(rows[-1]), flush=True)
    res["denoise_step"] = {"bundle": str(bundle), "cases": rows, "stats_total": stats}


def chunk(res, device, words_fn):
    """One action chunk through atlas-arm-sim's host loop (prefix once, 10 denoising steps), plain vs MXU."""
    ARMSIM = need_env("ARMSIM_ROOT", "an atlas-arm-sim checkout (/path/to/atlas-arm-sim)")
    sys.path.insert(0, ARMSIM)
    os.environ.setdefault("ARMSIM_ATLAS_TORCHAO_SRC", TORCHAO)
    from tools.capture_obs import load as load_obs
    from armsim.policy.hostloop import PhasesPolicy
    obs = load_obs(f"{ARMSIM}/tests/data/libero_obs.npz")[0][1]
    pol = PhasesPolicy(device=str(device))
    pol.reset(obs["task"], seed=7)
    t0 = time.perf_counter()
    plain = pol.act(obs)
    t_plain = time.perf_counter() - t0
    stats = {}
    pol.ex.prefix_mod = Runner(pol.ex.prefix_mod, words_fn, stats)
    pol.ex.step_mod = Runner(pol.ex.step_mod, words_fn, stats)
    pol.reset(obs["task"], seed=7)
    t0 = time.perf_counter()
    mx = pol.act(obs)
    t_mx = time.perf_counter() - t0
    calls = pol.info["last"]["calls"]
    d = np.abs(mx.astype(np.float64) - plain.astype(np.float64))
    res["chunk"] = {"obs": "atlas-arm-sim tests/data/libero_obs.npz case 0", "plain_s": t_plain, "mxu_s": t_mx,
                    "per_call_s": {c["op"]: c["wall_s"] for c in calls[:2]},
                    "actions_shape": list(mx.shape), "max_abs_vs_plain": float(d.max()),
                    "mean_abs_vs_plain": float(d.mean()), "max_abs_per_dim": d.reshape(-1, d.shape[-1]).max(0).tolist(),
                    "stats": stats}
    print(json.dumps({k: v for k, v in res["chunk"].items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--unit", choices=["ipt", "sa"], default="ipt")
    ap.add_argument("--impl", choices=["triton", "torch"], default="triton")
    ap.add_argument("--variant", choices=["numba", "model47"], default="numba")
    ap.add_argument("--chunk", action="store_true")
    ap.add_argument("--check-encoder", action="store_true")
    ap.add_argument("--skip-step", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda")
    res = {"unit": a.unit, "impl": a.impl, "variant": a.variant, "gpu": torch.cuda.get_device_name(0)}
    words_fn = matmul_words(a.unit, a.impl, a.variant)
    if a.check_encoder:
        check_encoder(res)
    if not a.skip_step:
        step_fixtures(res, device, words_fn)
    if a.chunk:
        chunk(res, device, words_fn)
    json.dump(res, open(a.out, "w"), indent=1)
