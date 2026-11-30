"""
test_patching.py
----------------
Three-section comprehensive verification of SmolVLA quantization infrastructure.

Section 1 — Op Coverage
  Runs one forward pass with a counting dispatcher active.
  For every op in TARGET_OPS reports: fires (y/n) and accumulated call count.

Section 2 — Kernel RMSE  (per layer, per module type)
  Hooks the forward output of every distinct kernel module instance and
  measures RMSE against an unpatched baseline.

  Forward passes:
    baseline  — unpatched model (pure PyTorch)
    identity  — all patches in passthrough mode (BF16/passthrough VRF)
                Identity RMSE must be ≈ 0; non-zero means stitching is broken.
    <fm>…     — one pass per --functional-model entry; uses IPT MXU for every
                matmul and VRF for every vector op.

  Multiple FMs compared in one run:
      --functional-model ipt_numba,systolic_c

  Kernels tracked (comprehensive):
    vision.patch_embedding          Conv2d → QuantConv2d  (1 call)
    vision.embeddings               SmolVLMVisionEmbeddings  (1 call)
    vision.SmolVLMEncoderLayer.NN   12 layers × 1 pass
    vision.SmolVLMVisionAttention.NN  12 layers × 1 pass
    vision.SmolVLMVisionMLP.NN      12 layers × 1 pass
    connector                       SmolVLMConnector  (1 call)
    text.LlamaDecoderLayer.NN       16 layers × 1 pass
    text.LlamaAttention.NN          16 layers × 1 pass
    text.LlamaMLP.NN                16 layers × 1 pass
    expert.LlamaDecoderLayer.NN     16 layers × num_steps calls
    expert.LlamaAttention.NN        16 layers × num_steps calls
    expert.LlamaMLP.NN              16 layers × num_steps calls
    action_head.state_proj          (1 call)
    action_head.action_in_proj      (num_steps calls)
    action_head.action_out_proj     (num_steps calls)
    action_head.time_mlp_in         (num_steps calls)
    action_head.time_mlp_out        (num_steps calls)
    model_output                    final actions tensor  (1)

Section 3 — HW Coverage
  Static table listing every SmolVLA computation and whether it is
  covered by IPT (MXU) or VRF (VPU), or falls through to PyTorch.

Usage:
    CUDA_VISIBLE_DEVICES=0 \\
    /path/to/venv/bin/python experiments/test_patching.py \\
        [--section ops|kernels|coverage|all] \\
        [--functional-model ipt_numba]            # default
        [--functional-model ipt_numba,systolic_c] # compare multiple FMs
        [--gpu 0]  [--pretrained lerobot/smolvla_base]
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

_lr = os.environ.get("LEROBOT_ROOT")   # optional: a lerobot checkout; otherwise lerobot must be installed
_lr_src = Path(_lr) / "src" if _lr else None
if _lr_src is not None and _lr_src.exists() and str(_lr_src) not in sys.path:
    sys.path.insert(0, str(_lr_src))

_FIXED_SEED = 42


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    with torch.no_grad():
        return (a.float() - b.float()).flatten().pow(2).mean().sqrt().item()


def _make_synthetic_batch(device, policy) -> dict:
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    cfg  = policy.config
    proc = policy.model.vlm_with_expert.processor
    batch = {}
    enc = proc.tokenizer(
        "pick and place the object",
        return_tensors="pt", padding="max_length", max_length=64, truncation=True,
    )
    batch[OBS_LANGUAGE_TOKENS]         = enc["input_ids"].to(device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = enc["attention_mask"].bool().to(device)
    for key, feat in cfg.input_features.items():
        if feat.type == "VISUAL":
            c, h, w = feat.shape
            batch[key] = torch.rand(1, c, h, w, device=device)
        elif feat.type == "STATE":
            batch[key] = torch.zeros(1, *feat.shape, device=device)
    for key, feat in cfg.output_features.items():
        if feat.type == "ACTION":
            batch[key] = torch.zeros(1, *feat.shape, device=device)
    return batch


def _forward(policy, batch, ctx=None) -> torch.Tensor:
    cm = ctx if ctx is not None else contextlib.nullcontext()
    torch.manual_seed(_FIXED_SEED)
    with torch.no_grad(), cm:
        return policy.predict_action_chunk(batch).detach().clone().float().cpu()


# ─────────────────────────────────────────────────────────────────────────────
# Section 1: Op Coverage
# ─────────────────────────────────────────────────────────────────────────────

class _OpCounter(TorchDispatchMode):
    """Counts every TARGET_OP call without modifying outputs."""
    def __init__(self, target_ops):
        super().__init__()
        self._target = target_ops
        self.counts: dict[str, int] = defaultdict(int)
        self._guard = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if not self._guard and func in self._target:
            first = next((a for a in args if isinstance(a, torch.Tensor)), None)
            if first is None or first.is_floating_point():
                pkt = getattr(func, "_overloadpacket", None)
                op  = getattr(pkt, "_qualified_op_name", str(func))
                self._guard = True
                self.counts[op.split("::")[-1]] += 1
                self._guard = False
        return func(*args, **kwargs)


def run_op_coverage(policy, batch) -> None:
    from smolvla_inout.quant_vector import TARGET_OPS

    counter = _OpCounter(TARGET_OPS)
    _forward(policy, batch, ctx=counter)

    all_ops: list[str] = sorted({
        getattr(getattr(f, "_overloadpacket", None), "_qualified_op_name", str(f)).split("::")[-1]
        for f in TARGET_OPS
    })
    n_firing = sum(1 for op in all_ops if counter.counts.get(op, 0) > 0)

    print()
    print("=" * 60)
    print("SECTION 1: Op Coverage")
    print("=" * 60)
    print(f"  {'op':<38}  fires   calls")
    print(f"  {'-'*38}  -----   -----")
    for op in all_ops:
        count = counter.counts.get(op, 0)
        print(f"  {op:<38}  {'YES' if count else 'NO '  }   {count:>7}")
    print(f"\n  {n_firing}/{len(all_ops)} ops fire during a single forward pass.")


# ─────────────────────────────────────────────────────────────────────────────
# Section 2: Kernel RMSE
# ─────────────────────────────────────────────────────────────────────────────

# Container classes that carry a layers.N index in their path.
# Value is the fixed group string, or None to infer from "lm_expert" in path.
_PER_LAYER_CLASSES: dict[str, str | None] = {
    "SmolVLMEncoderLayer":    "vision",
    "SmolVLMVisionAttention": "vision",
    "SmolVLMVisionMLP":       "vision",
    "LlamaDecoderLayer":      None,
    "LlamaAttention":         None,
    "LlamaMLP":               None,
}

# Single-instance modules matched by class name → hook key.
_FIXED_CLASS_KEYS: dict[str, str] = {
    "SmolVLMVisionEmbeddings": "vision.embeddings",
    "SmolVLMConnector":        "connector",
}

# Modules matched by their exact named_modules() path → hook key.
# These are used for leaf modules that get replaced by patching (so class name
# changes between passes) and for top-level action-head linears.
_NAMED_KEYS: dict[str, str] = {
    "vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding":
        "vision.patch_embedding",
    "state_proj":          "action_head.state_proj",
    "action_in_proj":      "action_head.action_in_proj",
    "action_out_proj":     "action_head.action_out_proj",
    "action_time_mlp_in":  "action_head.time_mlp_in",
    "action_time_mlp_out": "action_head.time_mlp_out",
}


def _build_hook_map(model: nn.Module) -> dict[int, str]:
    """
    Map each tracked module's id() → string capture key.
    Called fresh before every _run_capture so that replaced modules
    (QuantLinear, QuantConv2d) are correctly resolved by their new id().
    """
    result: dict[int, str] = {}
    for name, mod in model.named_modules():
        cls = type(mod).__name__

        # Named-path match takes highest priority (handles replaced leaf modules)
        if name in _NAMED_KEYS:
            result[id(mod)] = _NAMED_KEYS[name]
            continue

        # Per-layer container classes with layer index
        if cls in _PER_LAYER_CLASSES:
            fixed_group = _PER_LAYER_CLASSES[cls]
            group = fixed_group if fixed_group is not None else (
                "expert" if "lm_expert" in name else "text"
            )
            parts = name.split(".")
            layer_idx = next(
                (int(parts[i + 1])
                 for i, p in enumerate(parts[:-1])
                 if p == "layers" and parts[i + 1].isdigit()),
                None,
            )
            key = (f"{group}.{cls}.{layer_idx:02d}"
                   if layer_idx is not None else f"{group}.{cls}")
            result[id(mod)] = key
            continue

        # Fixed single-instance class keys
        if cls in _FIXED_CLASS_KEYS:
            result[id(mod)] = _FIXED_CLASS_KEYS[cls]

    return result


def _run_capture(policy, batch, ctx=None) -> dict[str, list[torch.Tensor]]:
    """
    Run one forward pass.  Hooks every module in the current hook map and
    records its first output tensor.  hook_map is rebuilt from policy.model
    so that replaced modules (post-patching) are found by their new id().
    """
    model   = policy.model
    hook_map = _build_hook_map(model)
    outputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    handles = []

    for name, mod in model.named_modules():
        key = hook_map.get(id(mod))
        if key is None:
            continue
        def _make_hook(k):
            def _hook(m, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                if isinstance(t, torch.Tensor):
                    outputs[k].append(t.detach().clone().float().cpu())
            return _hook
        handles.append(mod.register_forward_hook(_make_hook(key)))

    actions = _forward(policy, batch, ctx=ctx)
    for h in handles:
        h.remove()

    outputs["model_output"] = [actions]
    return dict(outputs)


def _kernel_stats(baseline: dict, patched: dict) -> dict[str, tuple]:
    """Returns {key: (calls, max_rmse, mean_rmse)}.  NaN on call-count mismatch."""
    stats = {}
    for key in set(baseline) | set(patched):
        refs = baseline.get(key, [])
        qnts = patched.get(key, [])
        if not refs or not qnts or len(refs) != len(qnts):
            stats[key] = (max(len(refs), len(qnts)), float("nan"), float("nan"))
            continue
        rmses = [_rmse(r, q) for r, q in zip(refs, qnts)]
        stats[key] = (len(rmses), max(rmses), sum(rmses) / len(rmses))
    return stats


def _run_fm_pass(policy, batch, fm_name: str, all_groups,
                 attn_fm: bool = True) -> dict:
    """
    Apply all patches with the named functional model and capture outputs.

    attn_fm=True  — IPT for attention Q@K^T / attn@V (slow: head-by-head loop
                    on full sequence lengths, can take hours for vision 729-tok)
    attn_fm=False — passthrough attention (original SDPA); still uses IPT for
                    all Linear/Conv2d and VRF for all vector ops (fast)
    """
    from smolvla_inout import (
        patch_model, unpatch_model,
        patch_conv2d, unpatch_conv2d,
        patch_attn_smolvla, unpatch_attn_smolvla,
        patch_attn_idefics3_eager, unpatch_attn_idefics3_eager,
        patch_vector_ops, unpatch_vector_ops,
        QuantFormat,
        get_functional_model_factory,
    )
    from funct_models_vector.vector_rtl_forward import VectorRTLFunctions

    model      = policy.model
    fm_factory = get_functional_model_factory(fm_name)
    vrf        = VectorRTLFunctions(num_lanes=16)
    attn_factory = fm_factory if attn_fm else None

    patch_model(model, mx_input_fmt=QuantFormat.FLOAT8_E4M3,
                mx_output_fmt=QuantFormat.BFLOAT16,
                active_groups=all_groups, functional_model_factory=fm_factory)
    patch_conv2d(model, mx_input_fmt=QuantFormat.FLOAT8_E4M3,
                 mx_output_fmt=QuantFormat.BFLOAT16,
                 active_groups=all_groups, functional_model_factory=fm_factory)
    patch_attn_smolvla(model, active_groups=all_groups,
                       functional_model_factory=attn_factory)
    patch_attn_idefics3_eager(model, active_groups=all_groups,
                              functional_model_factory=attn_factory)
    h, ctx, _ = patch_vector_ops(model, active_groups=all_groups,
                                 functional_model=vrf)

    captures = _run_capture(policy, batch, ctx=ctx)

    unpatch_model(model);           unpatch_conv2d(model)
    unpatch_attn_smolvla(model);    unpatch_attn_idefics3_eager()
    unpatch_vector_ops(h)

    return captures


def run_kernel_rmse(policy, batch, fm_names: list[str],
                    attn_fm: bool = True) -> bool:
    from smolvla_inout import (
        patch_model, unpatch_model,
        patch_conv2d, unpatch_conv2d,
        patch_attn_smolvla, unpatch_attn_smolvla,
        patch_attn_idefics3_eager, unpatch_attn_idefics3_eager,
        patch_vector_ops, unpatch_vector_ops,
        QuantFormat, QuantGroup,
    )

    model      = policy.model
    all_groups = set(QuantGroup)

    # ── Pass 1: baseline ─────────────────────────────────────────────────────
    print("\n[kernel_rmse] Pass 1: baseline (unpatched PyTorch) ...")
    baseline = _run_capture(policy, batch)

    # ── Pass 2: identity (all patches in passthrough / BF16) ─────────────────
    print("[kernel_rmse] Pass 2: identity patches (BF16 / passthrough VRF) ...")
    patch_model(model, mx_input_fmt=QuantFormat.BFLOAT16,
                mx_output_fmt=QuantFormat.BFLOAT16, active_groups=all_groups)
    patch_conv2d(model, mx_input_fmt=QuantFormat.BFLOAT16,
                 mx_output_fmt=QuantFormat.BFLOAT16, active_groups=all_groups)
    patch_attn_smolvla(model, active_groups=all_groups, functional_model_factory=None)
    patch_attn_idefics3_eager(model, active_groups=all_groups, functional_model_factory=None)
    h_id, ctx_id, _ = patch_vector_ops(model, active_groups=all_groups, functional_model=None)

    identity = _run_capture(policy, batch, ctx=ctx_id)

    unpatch_model(model);           unpatch_conv2d(model)
    unpatch_attn_smolvla(model);    unpatch_attn_idefics3_eager()
    unpatch_vector_ops(h_id)

    # ── Passes 3+: one per FM ────────────────────────────────────────────────
    fm_captures: dict[str, dict] = {}
    for i, fm_name in enumerate(fm_names):
        attn_label = "IPT attn" if attn_fm else "passthrough attn"
        print(f"[kernel_rmse] Pass {3 + i}: fm={fm_name}  ({attn_label} + VRF) ...")
        fm_captures[fm_name] = _run_fm_pass(policy, batch, fm_name, all_groups,
                                            attn_fm=attn_fm)

    # ── Compute stats ─────────────────────────────────────────────────────────
    id_stats = _kernel_stats(baseline, identity)
    fm_stats = {n: _kernel_stats(baseline, caps) for n, caps in fm_captures.items()}
    all_keys = sorted(set(id_stats) | set().union(*(set(s) for s in fm_stats.values())))

    # ── Print table ──────────────────────────────────────────────────────────
    KW = 46   # kernel column width
    CW = 10   # data column width

    header  = f"  {'kernel':<{KW}}  {'calls':>6}  {'id_max':>{CW}}  {'id_mean':>{CW}}"
    divider = f"  {'-'*KW}  {'-'*6}  {'-'*CW}  {'-'*CW}"
    for nm in fm_names:
        short = nm[:8]
        header  += f"  {short+'_max':>{CW}}  {short+'_mn':>{CW}}"
        divider += f"  {'-'*CW}  {'-'*CW}"
    header  += "  status"
    divider += "  ------"

    print()
    print("=" * len(header))
    print("SECTION 2: Kernel RMSE  (PyTorch baseline vs functional models)")
    print("=" * len(header))
    print(header)
    print(divider)

    # Group rows with blank lines between top-level sections
    def _section(key: str) -> str:
        return key.split(".")[0]

    all_pass   = True
    prev_sec   = None
    for key in all_keys:
        sec = _section(key)
        if prev_sec and sec != prev_sec:
            print()
        prev_sec = sec

        id_s  = id_stats.get(key, (0, float("nan"), float("nan")))
        calls, id_max, id_mean = id_s

        id_ok  = math.isfinite(id_max) and id_max < 1e-4
        status = "OK" if id_ok else "FAIL(id)"
        if not id_ok:
            all_pass = False

        row = f"  {key:<{KW}}  {calls:>{6}}  {id_max:>{CW}.2e}  {id_mean:>{CW}.2e}"
        for nm in fm_names:
            s = fm_stats[nm].get(key, (0, float("nan"), float("nan")))
            row += f"  {s[1]:>{CW}.2e}  {s[2]:>{CW}.2e}"
        row += f"  {status}"
        print(row)

    print()
    if all_pass:
        print("  All identity RMSEs < 1e-4  — operation stitching is correct.")
    else:
        print("  WARNING: one or more kernels have non-zero identity RMSE.")
        print("  This means a patch path is not numerically transparent at BF16.")
    print("  FM columns show max/mean RMSE of unpatched PyTorch vs each functional model.")

    return all_pass


# ─────────────────────────────────────────────────────────────────────────────
# Section 3: HW Coverage
# ─────────────────────────────────────────────────────────────────────────────

_COVERAGE_TABLE = [
    # comp              operation                           count    mechanism                    hw
    ("VISION",        "patch_embedding (Conv2d)",           "1",    "QuantConv2d / IPT (im2col)", True),
    ("VISION",        "vision embeddings (position + proj)","1",    "VRF (add), rest PyTorch",   True),
    ("VISION",        "q/k/v/out_proj (Linear × 48)",      "48",   "QuantLinear / IPT",          True),
    ("VISION",        "fc1, fc2 (Linear × 24)",            "24",   "QuantLinear / IPT",          True),
    ("VISION",        "Q@K^T, attn@V",                     "12×2", "patch_attn_idefics3 / IPT",  True),
    ("VISION",        "softmax (_softmax fused)",           "12",   "VRF",                        True),
    ("VISION",        "LayerNorm (native_layer_norm)",      "24",   "VRF",                        True),
    ("VISION",        "GELU (fused gelu)",                  "12",   "VRF",                        True),
    ("VISION",        "residual add",                       "24",   "VRF",                        True),
    ("CONNECTOR",     "modality_projection (Linear)",       "1",    "QuantLinear / IPT",          True),
    ("LANGUAGE",      "q/k/v/o_proj (Linear × 64)",        "64",   "QuantLinear / IPT",          True),
    ("LANGUAGE",      "gate/up/down_proj (Linear × 48)",   "48",   "QuantLinear / IPT",          True),
    ("LANGUAGE",      "Q@K^T, attn@V",                     "16×2", "patch_attn_smolvla / IPT",   True),
    ("LANGUAGE",      "softmax, RMSNorm",                    "16×3", "VRF",                        True),
    ("LANGUAGE",      "RoPE (sin, cos, mul)",                "16",   "VRF",                        True),
    ("LANGUAGE",      "residual add_ (in-place +=)",         "32",   "VRF (add_.Tensor)",          True),
    ("LANGUAGE",      "RMSNorm weight mul_ (in-place *=)",   "16",   "VRF (mul_.Tensor)",          True),
    ("LANGUAGE",      "SiLU, gate*up",                       "16×2", "VRF",                        True),
    ("ACTION_EXPERT", "q/k/v/o_proj (Linear × 64)",         "64",   "QuantLinear / IPT",          True),
    ("ACTION_EXPERT", "gate/up/down_proj (Linear × 48)",    "48",   "QuantLinear / IPT",          True),
    ("ACTION_EXPERT", "Q@K^T, attn@V",                      "16×2", "patch_attn_smolvla / IPT",   True),
    ("ACTION_EXPERT", "softmax, RMSNorm",                   "16×3", "VRF",                        True),
    ("ACTION_EXPERT", "RoPE (sin, cos, mul)",                "16",   "VRF",                        True),
    ("ACTION_EXPERT", "residual add_ (in-place +=)",         "320",  "VRF (add_.Tensor)",          True),
    ("ACTION_EXPERT", "RMSNorm weight mul_ (in-place *=)",   "160",  "VRF (mul_.Tensor)",          True),
    ("ACTION_EXPERT", "SiLU, gate*up",                       "16×2", "VRF",                        True),
    ("ACTION_HEAD",   "state_proj, action_in/out_proj",     "3",    "QuantLinear / IPT",          True),
    ("ACTION_HEAD",   "time_mlp_in, time_mlp_out",          "2",    "QuantLinear / IPT",          True),
    ("ACTION_HEAD",   "SiLU (time MLP)",                    "10×2", "VRF",                        True),
    ("ACTION_HEAD",   "sinusoidal embed (sin, cos)",         "10",   "VRF",                        True),
    ("—",             "Euler step (x_t + dt·v_t)",          "10",   "VRF (add.Tensor + mul.Scalar)", True),
    ("—",             "denoising cumsum",                    "10",   "VRF (cumsum)",               True),
    # Intentional gaps — no floating-point arithmetic content
    ("ALL",           "vocab embedding (nn.Embedding)",     "1",    "PyTorch — table lookup",     False),
    ("ALL",           "KV cache concat (torch.cat)",        "N",    "PyTorch — data movement",    False),
    ("ALL",           "GQA expand / reshape",               "N",    "PyTorch — data movement",    False),
    ("ALL",           "image resize (upsample_bilinear2d)", "3",    "PyTorch — preprocessing",    False),
    ("ALL",           "position bucketing (bucketize)",     "6",    "PyTorch — integer index op", False),
]


def print_coverage() -> None:
    CW, OW, NW, MW = 16, 46, 6, 32
    width = CW + OW + NW + MW + 16 + 5
    print()
    print("=" * width)
    print("SECTION 3: Hardware-Accurate Coverage")
    print("=" * width)
    print(f"  {'component':<{CW}}  {'operation':<{OW}}  {'#':>{NW}}  {'mechanism':<{MW}}  covered")
    print(f"  {'-'*CW}  {'-'*OW}  {'-'*NW}  {'-'*MW}  -------")

    n_cov = n_tot = 0
    prev = None
    for comp, op, count, mech, hw in _COVERAGE_TABLE:
        if prev and comp != prev:
            print()
        print(f"  {comp:<{CW}}  {op:<{OW}}  {count:>{NW}}  {mech:<{MW}}  {'YES' if hw else 'NO '}")
        n_tot += 1
        n_cov += int(hw)
        prev = comp

    print()
    print(f"  {n_cov}/{n_tot} operation categories covered by HW-accurate functional models.")
    print()
    print("  IPT (MXU):  all nn.Linear (306), nn.Conv2d (1),")
    print("              attention Q@K^T and attn@V for all 44 attention heads")
    print("  VRF (VPU):  all element-wise ops (functional + in-place),")
    print("              norms (LayerNorm, RMSNorm incl. weight mul_),")
    print("              activations (SiLU, GELU), softmax, RoPE,")
    print("              residual add_ (in-place), Euler step, cumsum")
    print("  Gaps (no float arithmetic): embedding lookup, KV cache cat,")
    print("              GQA expand/reshape, image preprocessing, pos bucketing")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SmolVLA comprehensive patching verification")
    parser.add_argument("--gpu",        type=int, default=0)
    parser.add_argument("--pretrained", default="lerobot/smolvla_base")
    parser.add_argument("--section",    default="all",
                        choices=["ops", "kernels", "coverage", "all"],
                        help="Which section(s) to run  (default: all)")
    parser.add_argument("--functional-model", default="ipt_numba", dest="fm",
                        help="Comma-separated FM names: ipt | ipt_numba | ipt_c | systolic_c"
                             "  (default: ipt_numba)")
    parser.add_argument("--num-steps", type=int, default=None, dest="num_steps",
                        help="Override denoising steps for faster testing "
                             "(default: model config, typically 10). "
                             "Use 1 for a quick smoke-test.")
    parser.add_argument("--no-attn-fm", action="store_true", dest="no_attn_fm",
                        help="Skip IPT inside attention patchers for the FM pass "
                             "(uses original SDPA instead). Much faster — IPT attn "
                             "on 729-token vision sequences takes hours. "
                             "Linears and VRF are still fully active.")
    args = parser.parse_args()

    fm_names = [n.strip() for n in args.fm.split(",") if n.strip()]

    if args.section == "coverage":
        print_coverage()
        return

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device           = {device}")
    print(f"functional models = {fm_names}")

    from smolvla_inout.serve_smolvla import load_smolvla
    policy, model = load_smolvla(device, pretrained=args.pretrained)

    if args.num_steps is not None:
        policy.config.num_steps = args.num_steps
        policy.model.config.num_steps = args.num_steps
        print(f"num_steps overridden → {args.num_steps}")

    print("\nBuilding synthetic batch ...")
    batch = _make_synthetic_batch(device, policy)
    print("Batch ready.")

    ok = True
    if args.section in ("ops", "all"):
        run_op_coverage(policy, batch)
    if args.section in ("kernels", "all"):
        ok = run_kernel_rmse(policy, batch, fm_names,
                             attn_fm=not args.no_attn_fm)
    if args.section in ("coverage", "all"):
        print_coverage()

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
