"""
run_eval.py
-----------
Flexible evaluation runner for SmolVLA: patches the model with any combination
of quantization settings and logs per-layer RMSE to a results folder.

Op scope selection — --ops OP1,OP2,...  (default: linear)
  linear      nn.Linear weight-activation matmuls: Q/K/V/O projections,
              MLP gate/up/down_proj, action-head projections.
  conv2d      nn.Conv2d patch embedding in the Idefics3 vision encoder.
  attention   Attention score matmuls Q@K^T and attn_weights@V:
                - VLM text + expert layers: via SmolVLMWithExpertModel.eager_attention_forward
                  (patch_attn_smolvla — instance method patch)
                - Vision encoder: via modeling_idefics3.eager_attention_forward
                  (patch_attn_idefics3_eager — module-level patch)
              Softmax runs in BF16 and is always intercepted by VRF.

Together, --ops linear,conv2d,attention covers all active matmuls in SmolVLA inference.

Matrix path:
  --functional-model NAME   hardware-accurate simulation via functional model
                            available: ipt_numba, ipt_c, python_ipt_base
  (default: passthrough — format-flag quantization only)

Vector path (independent of matrix path):
  --vec-functional-model vector   route all vector ops through VectorRTLFunctions

Component selection:
  --active-groups vision,transformer,language,action_expert,action_head  (default: all)

Dataset:
  --dataset   HF Hub dataset ID or local path (default: lerobot/droid_1.0.1)

Benchmark compatibility (mutually exclusive with --dataset):
  --benchmark {vlabench,vlaarena}   run against a VLA benchmark environment

Output — written to <results-dir>/<label>/:
  config.json        exact parameters used
  chronological.csv  one row per op call in execution order
  grouped.csv        same rows sorted by (component, layer_name)
  summary.csv        per-component aggregate stats
  worst_layers.csv   top-20 layers by local rel RMSE
  per_layer.csv      combined matrix + vector RMSE per transformer layer

Usage:
    LEROBOT_ROOT=/path/to/lerobot \\
    CUDA_VISIBLE_DEVICES=0 \\
    /path/to/venv/bin/python experiments/run_eval.py \\
        --label smolvla_full_v1 \\
        --functional-model ipt_numba \\
        --vec-functional-model vector \\
        --ops linear,conv2d,attention \\
        --dataset lerobot/droid_1.0.1 \\
        --steps 10
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

# Ensure lerobot is importable
import os
_lr = os.environ.get("LEROBOT_ROOT")   # optional: a lerobot checkout; otherwise lerobot must be installed
_lr_src = Path(_lr) / "src" if _lr else None
if _lr_src is not None and _lr_src.exists() and str(_lr_src) not in sys.path:
    sys.path.insert(0, str(_lr_src))

from smolvla_inout import (
    QuantFormat, QuantGroup,
    StatsTracker,
    patch_model, unpatch_model,
    patch_conv2d, unpatch_conv2d,
    patch_attn_smolvla, unpatch_attn_smolvla,
    patch_attn_idefics3_eager, unpatch_attn_idefics3_eager,
    patch_vector_ops, unpatch_vector_ops,
    get_functional_model_factory, list_functional_models,
    set_fp8_mode,
)
from smolvla_inout.model_patcher import OpScope, ALL_SCOPES
from smolvla_inout.reference_store import ReferenceStore
from smolvla_inout.serve_smolvla import load_smolvla


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_lerobot_batches(
    dataset_id: str,
    n_batches: int,
    device: torch.device,
    policy,
) -> list[dict]:
    """
    Load `n_batches` observation batches from a LeRobot dataset.

    Each batch is a dict with keys understood by SmolVLAPolicy:
      observation.images.*          — image tensors [1, C, H, W]
      observation.state             — robot state [1, state_dim]
      observation.language_tokens   — tokenized task [1, max_len]
      observation.language_attention_mask — [1, max_len]

    If the dataset does not have pre-computed language tokens, falls back to
    tokenizing the task description with the SmolVLM2 processor.
    """
    from torch.utils.data import DataLoader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    print(f"[dataset] Loading {dataset_id}  (n_batches={n_batches}) ...")
    ds = LeRobotDataset(dataset_id)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    batches = []
    for i, raw in enumerate(loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in raw.items()}

        # If language tokens are missing, tokenize the task description
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        if OBS_LANGUAGE_TOKENS not in batch:
            task = raw.get("task", ["pick and place"])[0]
            proc = policy.model.vlm_with_expert.processor
            enc = proc.tokenizer(
                str(task),
                return_tensors="pt",
                padding="max_length",
                max_length=64,
                truncation=True,
            )
            batch[OBS_LANGUAGE_TOKENS]         = enc["input_ids"].to(device)
            batch[OBS_LANGUAGE_ATTENTION_MASK] = enc["attention_mask"].bool().to(device)

        batches.append(batch)
        print(f"  [dataset] batch {i+1}/{n_batches} loaded")

    if not batches:
        raise RuntimeError(f"Dataset {dataset_id!r} is empty or no batches available.")
    return batches


# ---------------------------------------------------------------------------
# Benchmark adapters (lazy import)
# ---------------------------------------------------------------------------

def _run_benchmark(benchmark_name: str, policy, model, device, args,
                   mx_tracker, vec_tracker) -> None:
    """Run policy against a VLA benchmark environment."""
    if benchmark_name == "vlabench":
        from experiments.benchmark_adapters.vlabench_adapter import VLABenchAdapter
        adapter_cls = VLABenchAdapter
    elif benchmark_name == "vlaarena":
        from experiments.benchmark_adapters.vlaarena_adapter import VLAArenaAdapter
        adapter_cls = VLAArenaAdapter
    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name!r}")

    adapter = adapter_cls(device=device)
    obs = adapter.reset()
    done = False
    step = 0
    while not done and step < args.steps:
        with torch.no_grad():
            action = policy.predict_action_chunk(obs)
        obs, done, info = adapter.step(action)
        step += 1
    print(f"[benchmark] {benchmark_name} done in {step} steps  info={info}")


# ---------------------------------------------------------------------------
# CSV writers (identical to pi0-quant run_eval.py)
# ---------------------------------------------------------------------------

_CHRON_FIELDS = [
    "seq", "tag", "layer_name", "component",
    "rmse", "ref_rms", "rel_rmse",
    "cumulative_rmse", "cumulative_rel_rmse",
]
_SUMMARY_FIELDS = [
    "tag", "component", "n_layers",
    "mean_rmse", "std_rmse", "max_rmse", "min_rmse",
    "mean_rel_rmse", "std_rel_rmse", "max_rel_rmse", "max_rel_rmse_layer",
    "total_calls",
    "mean_cumulative_rmse", "mean_cumulative_rel_rmse",
]
_WORST_LAYERS_FIELDS = ["rank", "tag", "component", "layer_name", "rel_rmse", "rmse", "n_calls"]


def _rel_rmse(rmse: float, ref_rms: float) -> float:
    if ref_rms > 0 and math.isfinite(rmse):
        return rmse / ref_rms
    return float("nan")


def _calls_to_rows(calls: list[dict], tag: str) -> list[dict]:
    rows = []
    for rec in calls:
        cum_rmse = rec.get("cumulative_rmse", float("nan"))
        cum_ref  = rec.get("cumulative_ref_rms", float("nan"))
        rows.append({
            "seq":                 rec["seq"],
            "tag":                 tag,
            "layer_name":          rec["name"],
            "component":           rec["component"],
            "rmse":                rec["rmse"],
            "ref_rms":             rec["ref_rms"],
            "rel_rmse":            _rel_rmse(rec["rmse"], rec["ref_rms"]),
            "cumulative_rmse":     cum_rmse,
            "cumulative_rel_rmse": _rel_rmse(cum_rmse, cum_ref),
        })
    return rows


def _write_chronological(path: Path, mx_calls, vec_calls) -> None:
    mx_rows  = _calls_to_rows(mx_calls,  "mx")
    vec_rows = _calls_to_rows(vec_calls, "vec")
    all_rows = sorted(mx_rows + vec_rows, key=lambda r: r["seq"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CHRON_FIELDS)
        w.writeheader(); w.writerows(all_rows)


def _write_grouped(path: Path, mx_calls, vec_calls) -> None:
    mx_rows  = _calls_to_rows(mx_calls,  "mx")
    vec_rows = _calls_to_rows(vec_calls, "vec")
    all_rows = sorted(mx_rows + vec_rows, key=lambda r: (r["component"], r["layer_name"], r["tag"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CHRON_FIELDS)
        w.writeheader(); w.writerows(all_rows)


def _write_worst_layers(path: Path, mx_tracker: StatsTracker, vec_tracker: StatsTracker, top_n: int = 20) -> None:
    rows = []
    for tag, tracker in [("mx", mx_tracker), ("vec", vec_tracker)]:
        for layer in tracker.layer_rows():
            rel = layer.get("rel_rmse", float("nan"))
            if math.isfinite(rel):
                rows.append({"tag": tag, **layer})
    rows.sort(key=lambda r: r["rel_rmse"], reverse=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_WORST_LAYERS_FIELDS)
        w.writeheader()
        for rank, r in enumerate(rows[:top_n], 1):
            w.writerow({
                "rank":       rank,
                "tag":        r["tag"],
                "component":  r["component"],
                "layer_name": r["layer"],
                "rel_rmse":   r["rel_rmse"],
                "rmse":       r["rmse"],
                "n_calls":    r["n_calls"],
            })


def _parse_vec_name(name: str) -> tuple[str, str] | None:
    """
    Parse a vec record name into (layer_tag, op_short).
    Format: "vec.{layer_tag}.{aten::op}.{seq}"
    """
    if not name.startswith("vec."):
        return None
    rest  = name[4:]
    parts = rest.split(".")
    for i, p in enumerate(parts):
        if "::" in p:
            layer_tag = ".".join(parts[:i])
            op_short  = p.split("::")[-1]
            return layer_tag, op_short
    return None


def _mx_layer_tag(layer_name: str, comp_str: str) -> str:
    """Extract display layer tag from a QuantLinear module path and component string."""
    if comp_str == "vision":
        return "vision"
    if comp_str == "action_head":
        return "action_head"
    parts = layer_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            idx = parts[i + 1]
            if comp_str == "language":
                return f"language.{idx}"
            if comp_str == "action_expert":
                return f"expert.{idx}"
    return comp_str


def _write_per_layer_csv(path: Path, mx_tracker: StatsTracker, vec_tracker: StatsTracker) -> None:
    from collections import defaultdict
    mx_by_tag:  dict[str, list[float]] = defaultdict(list)
    vec_by_tag: dict[str, list[float]] = defaultdict(list)

    for call in mx_tracker.calls:
        tag  = _mx_layer_tag(call["name"], call["component"])
        rmse = call["rmse"]
        if math.isfinite(rmse):
            mx_by_tag[tag].append(rmse)

    for call in vec_tracker.calls:
        parsed = _parse_vec_name(call["name"])
        if parsed is None:
            continue
        tag  = parsed[0]
        rmse = call["rmse"]
        if math.isfinite(rmse):
            vec_by_tag[tag].append(rmse)

    all_tags = sorted(set(list(mx_by_tag.keys()) + list(vec_by_tag.keys())))
    fields = ["layer_tag", "n_mx", "mx_mean_rmse", "n_vec", "vec_mean_rmse"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for tag in all_tags:
            mx_vals  = mx_by_tag.get(tag,  [])
            vec_vals = vec_by_tag.get(tag, [])
            w.writerow({
                "layer_tag":     tag,
                "n_mx":          len(mx_vals),
                "mx_mean_rmse":  sum(mx_vals) / len(mx_vals) if mx_vals else float("nan"),
                "n_vec":         len(vec_vals),
                "vec_mean_rmse": sum(vec_vals) / len(vec_vals) if vec_vals else float("nan"),
            })


def _write_summary(path: Path, mx_tracker: StatsTracker, vec_tracker: StatsTracker) -> None:
    rows = []
    for tag, tracker in [("mx", mx_tracker), ("vec", vec_tracker)]:
        for comp_row in tracker.component_rows():
            rows.append({"tag": tag, **comp_row})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS)
        w.writeheader(); w.writerows(rows)


_COMPONENTS = ["vision", "language", "action_expert", "action_head"]

_TOP_LEVEL_FIELDS = (
    ["timestamp", "label", "elapsed_seconds", "elapsed_human",
     "vec_functional_model", "functional_model", "active_groups", "ops", "dataset"]
    + [f"mx_{c}_mean_rmse"                for c in _COMPONENTS]
    + [f"mx_{c}_mean_rel_rmse"            for c in _COMPONENTS]
    + [f"mx_{c}_std_rel_rmse"             for c in _COMPONENTS]
    + [f"mx_{c}_max_rel_rmse"             for c in _COMPONENTS]
    + [f"mx_{c}_max_rel_rmse_layer"       for c in _COMPONENTS]
    + [f"mx_{c}_mean_cumulative_rel_rmse" for c in _COMPONENTS]
    + [f"vec_{c}_mean_rmse"               for c in _COMPONENTS]
    + [f"vec_{c}_mean_rel_rmse"           for c in _COMPONENTS]
    + [f"vec_{c}_std_rel_rmse"            for c in _COMPONENTS]
    + [f"vec_{c}_max_rel_rmse"            for c in _COMPONENTS]
    + [f"vec_{c}_max_rel_rmse_layer"      for c in _COMPONENTS]
)


def _append_top_level_summary(results_dir: Path, config_record: dict,
                               mx_tracker: StatsTracker, vec_tracker: StatsTracker) -> None:
    path = results_dir / "all_runs_summary.csv"
    write_header = not path.exists()

    comp_lookup: dict[str, dict[str, dict]] = {"mx": {}, "vec": {}}
    for tag, tracker in [("mx", mx_tracker), ("vec", vec_tracker)]:
        for row in tracker.component_rows():
            comp_lookup[tag][row["component"]] = row

    mp = config_record["matrix_path"]
    vp = config_record["vector_path"]
    elapsed_s = config_record.get("elapsed_seconds", float("nan"))
    elapsed_td = str(datetime.timedelta(seconds=int(elapsed_s))) if math.isfinite(elapsed_s) else ""

    row: dict = {
        "timestamp":            datetime.datetime.now().isoformat(timespec="seconds"),
        "label":                config_record["label"],
        "elapsed_seconds":      elapsed_s,
        "elapsed_human":        elapsed_td,
        "vec_functional_model": vp.get("vec_functional_model") or "passthrough",
        "functional_model":     mp.get("functional_model") or "",
        "active_groups":        "|".join(config_record.get("active_groups", [])),
        "ops":                  "|".join(config_record.get("ops", [])),
        "dataset":              config_record.get("dataset", ""),
    }
    for c in _COMPONENTS:
        mx_row  = comp_lookup["mx"].get(c,  {})
        vec_row = comp_lookup["vec"].get(c, {})
        row[f"mx_{c}_mean_rmse"]                = mx_row.get("mean_rmse",                float("nan"))
        row[f"mx_{c}_mean_rel_rmse"]            = mx_row.get("mean_rel_rmse",            float("nan"))
        row[f"mx_{c}_std_rel_rmse"]             = mx_row.get("std_rel_rmse",             float("nan"))
        row[f"mx_{c}_max_rel_rmse"]             = mx_row.get("max_rel_rmse",             float("nan"))
        row[f"mx_{c}_max_rel_rmse_layer"]       = mx_row.get("max_rel_rmse_layer",       "")
        row[f"mx_{c}_mean_cumulative_rel_rmse"] = mx_row.get("mean_cumulative_rel_rmse", float("nan"))
        row[f"vec_{c}_mean_rmse"]               = vec_row.get("mean_rmse",               float("nan"))
        row[f"vec_{c}_mean_rel_rmse"]           = vec_row.get("mean_rel_rmse",           float("nan"))
        row[f"vec_{c}_std_rel_rmse"]            = vec_row.get("std_rel_rmse",            float("nan"))
        row[f"vec_{c}_max_rel_rmse"]            = vec_row.get("max_rel_rmse",            float("nan"))
        row[f"vec_{c}_max_rel_rmse_layer"]      = vec_row.get("max_rel_rmse_layer",      "")

    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_TOP_LEVEL_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# Progress helpers
# ---------------------------------------------------------------------------

def _vec_op_breakdown(vec_tracker: StatsTracker) -> list[tuple[str, str, float, int]]:
    from collections import defaultdict
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    counts:  dict[tuple[str, str], int]         = defaultdict(int)
    for call in vec_tracker.calls:
        parsed = _parse_vec_name(call.get("name", ""))
        if parsed is None:
            continue
        layer_tag, op_short = parsed
        ref_rms = call.get("ref_rms", 0.0)
        rmse    = call.get("rmse",    0.0)
        rel = (rmse / ref_rms) if (ref_rms and not math.isnan(ref_rms) and ref_rms > 0) else float("nan")
        if not math.isnan(rel):
            buckets[(layer_tag, op_short)].append(rel)
        counts[(layer_tag, op_short)] += 1
    rows = []
    for (layer_tag, op), vals in sorted(buckets.items()):
        mean_rel = sum(vals) / len(vals) if vals else float("nan")
        rows.append((layer_tag, op, mean_rel, counts[(layer_tag, op)]))
    return rows


def _print_intermediate(label: str, mx_tracker: StatsTracker, vec_tracker: StatsTracker,
                         elapsed_s: float, hook_fires: Optional[dict] = None) -> None:
    total_calls = mx_tracker._seq + vec_tracker._seq
    elapsed_str = str(datetime.timedelta(seconds=int(elapsed_s)))
    print(f"\n  elapsed={elapsed_str}  layer_calls={total_calls}", end="")
    if hook_fires:
        fires_str = "  hooks: " + "  ".join(f"{k}={v}" for k, v in sorted(hook_fires.items()) if v > 0)
        print(fires_str, end="")
    print()

    print(f"  {'component':<14} {'mx_rel_rmse':>12}  {'mx_rmse':>12}  {'vec_rel_rmse':>13}  {'vec_rmse':>12}")
    print(f"  {'-'*14} {'-'*12}  {'-'*12}  {'-'*13}  {'-'*12}")
    mx_by_comp  = {r["component"]: r for r in mx_tracker.component_rows()}
    vec_by_comp = {r["component"]: r for r in vec_tracker.component_rows()}
    for c in _COMPONENTS:
        mx  = mx_by_comp.get(c,  {})
        vec = vec_by_comp.get(c, {})
        print(
            f"  {c:<14} {mx.get('mean_rel_rmse', float('nan')):>12.4e}  "
            f"{mx.get('mean_rmse', float('nan')):>12.4e}  "
            f"{vec.get('mean_rel_rmse', float('nan')):>13.4e}  "
            f"{vec.get('mean_rmse', float('nan')):>12.4e}"
        )

    op_rows = _vec_op_breakdown(vec_tracker)
    if op_rows:
        print(f"\n  Vec op breakdown:")
        print(f"  {'layer_tag':<20} {'op':<24} {'mean_rel_rmse':>13}  {'calls':>6}")
        print(f"  {'-'*20} {'-'*24} {'-'*13}  {'-'*6}")
        cur_tag = None
        for tag, op, rel, n in op_rows:
            tag_label = tag if tag != cur_tag else ""
            cur_tag = tag
            print(f"  {tag_label:<20} {op:<24} {rel:>13.4e}  {n:>6}")


def _start_heartbeat(mx_tracker, vec_tracker, t0, stop_event, hook_fires=None, interval_s=30):
    def _loop():
        while not stop_event.wait(timeout=interval_s):
            elapsed = time.monotonic() - t0
            calls   = mx_tracker._seq + vec_tracker._seq
            fires_str = ""
            if hook_fires:
                fires_str = "  hooks: " + "  ".join(f"{k}={v}" for k, v in sorted(hook_fires.items()) if v > 0)
            print(
                f"  [heartbeat] elapsed={datetime.timedelta(seconds=int(elapsed))}  "
                f"mx={mx_tracker._seq}  vec={vec_tracker._seq}{fires_str}",
                flush=True,
            )
    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run(
    policy,
    model: nn.Module,
    batches: list[dict],
    device: torch.device,
    active_groups: set[QuantGroup],
    op_scopes: set[OpScope],
    functional_model_name: Optional[str],
    vec_functional_model_name: Optional[str],
    num_steps: int,
    t0: float,
    trace: bool = False,
) -> tuple[StatsTracker, StatsTracker]:
    """Patch model, run batches, unpatch.  Returns (mx_tracker, vec_tracker)."""
    mx_tracker  = StatsTracker()
    vec_tracker = StatsTracker()

    fm_factory = None
    if functional_model_name is not None:
        fm_factory = get_functional_model_factory(functional_model_name)

    vec_fm = None
    if vec_functional_model_name is not None:
        from funct_models_vector.vector_rtl_forward import VectorRTLFunctions
        vec_fm = VectorRTLFunctions(num_lanes=16)

    # Capture unpatched reference outputs for cumulative RMSE
    ref_store = ReferenceStore()
    layer_names = {
        name for name, m in model.named_modules()
        if type(m) is nn.Linear or type(m) is nn.Conv2d
    }
    ref_hooks = ref_store.register_hooks(model, layer_names)

    with torch.no_grad():
        for i, batch in enumerate(batches):
            torch.manual_seed(i)
            ref_store.reset_counters()
            policy.predict_action_chunk(batch)
    for h in ref_hooks:
        h.remove()

    print(f"[reference_store] Captured {len(ref_store)} reference layer outputs.")

    patch_model(
        model,
        mx_input_fmt=QuantFormat.BFLOAT16,
        mx_output_fmt=QuantFormat.BFLOAT16,
        tracker=mx_tracker,
        active_groups=active_groups,
        functional_model_factory=fm_factory,
        op_scopes=op_scopes,
        reference_store=ref_store,
        trace=trace,
    )
    from smolvla_inout.quant_linear import QuantLinear as _QL
    _n_mx = sum(1 for _, m in model.named_modules() if isinstance(m, _QL))
    _estimated_total = _n_mx * (1 + num_steps) * len(batches) * 2
    if trace:
        print(f"[trace] estimated_total={_estimated_total}  (n_mx={_n_mx})", flush=True)
    for _, m in model.named_modules():
        if isinstance(m, _QL):
            m.estimated_total = _estimated_total

    if OpScope.CONV2D in op_scopes:
        patch_conv2d(
            model,
            mx_input_fmt=QuantFormat.BFLOAT16,
            mx_output_fmt=QuantFormat.BFLOAT16,
            tracker=mx_tracker,
            active_groups=active_groups,
            functional_model_factory=fm_factory,
            reference_store=ref_store,
        )

    if OpScope.ATTENTION in op_scopes:
        patch_attn_smolvla(
            model,
            active_groups=active_groups,
            tracker=mx_tracker,
            functional_model_factory=fm_factory,
        )
        patch_attn_idefics3_eager(
            model,
            active_groups=active_groups,
            tracker=mx_tracker,
            functional_model_factory=fm_factory,
        )

    vec_handles, vec_ctx, hook_fires = patch_vector_ops(
        model,
        active_groups=active_groups,
        tracker=vec_tracker,
        functional_model=vec_fm,
        verbose=trace,
        estimated_total=_estimated_total,
    )

    n_batches = len(batches)
    stop_heartbeat = threading.Event()
    _start_heartbeat(mx_tracker, vec_tracker, t0, stop_heartbeat, hook_fires=hook_fires)

    with torch.no_grad(), vec_ctx:
        for i, batch in enumerate(batches):
            print(f"\n[batch {i + 1}/{n_batches}] running ({num_steps} diffusion steps)...", flush=True)
            batch_t0 = time.monotonic()
            torch.manual_seed(i)
            policy.predict_action_chunk(batch)
            batch_elapsed = time.monotonic() - batch_t0
            print(f"[batch {i + 1}/{n_batches}] done in {batch_elapsed:.1f}s", flush=True)
            _print_intermediate(
                f"batch {i + 1}/{n_batches}",
                mx_tracker, vec_tracker,
                elapsed_s=time.monotonic() - t0,
                hook_fires=hook_fires,
            )

    stop_heartbeat.set()
    unpatch_model(model)
    if OpScope.CONV2D in op_scopes:
        unpatch_conv2d(model)
    if OpScope.ATTENTION in op_scopes:
        unpatch_attn_smolvla(model)
        unpatch_attn_idefics3_eager()
    unpatch_vector_ops(vec_handles)

    return mx_tracker, vec_tracker


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch SmolVLA with quantization settings and log per-layer RMSE.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--label", required=True,
                        help="Run label — used as the output folder name")
    parser.add_argument("--pretrained", default="lerobot/smolvla_base",
                        help="HF Hub model ID for SmolVLA weights")
    parser.add_argument("--gpu", type=int, default=0)

    # Data source (mutually exclusive)
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--dataset", default="lerobot/droid_1.0.1",
                             help="HF Hub dataset ID or local path")
    data_group.add_argument("--benchmark", choices=["vlabench", "vlaarena"],
                             help="Run against a VLA benchmark environment instead of a dataset")

    parser.add_argument("--n-batches", type=int, default=4,
                        help="Number of observation batches to run from the dataset")
    parser.add_argument("--steps", type=int, default=10,
                        help="Diffusion steps per sample_actions call")

    # Matrix path
    parser.add_argument("--functional-model", metavar="NAME",
                        help=f"Hardware-accurate model for matmuls. "
                             f"Available: {list_functional_models()}")

    # Vector path
    parser.add_argument("--vec-functional-model", metavar="NAME",
                        choices=["vector"], default=None,
                        help="Route all vector ops through VectorRTLFunctions.")

    # Op scope
    all_scope_names = [s.value for s in ALL_SCOPES]
    parser.add_argument("--ops", metavar="OP1,OP2,...", default="linear",
                        help=f"Comma-separated op types. Choices: {all_scope_names}")

    # Component selection
    all_group_names = [g.value for g in QuantGroup]
    parser.add_argument("--active-groups", metavar="G1,G2,...",
                        default=",".join(all_group_names),
                        help=f"Comma-separated groups. Choices: {all_group_names}")

    # Output
    parser.add_argument("--results-dir",
                        default=str(_REPO / "experiments" / "results"),
                        help="Root directory for results")
    parser.add_argument("--fp8-mode", default="po2", choices=["po2"])
    parser.add_argument("--trace", action="store_true",
                        help="Print one line per op as it fires (MX and VEC).")
    parser.add_argument("--rmse-threshold", type=float, default=0.5,
                        help="FP8 RMSE threshold for test_patching.py checks (not used in run_eval)")

    args = parser.parse_args()

    op_scopes: set[OpScope] = set()
    for s in args.ops.split(","):
        s = s.strip()
        try:
            op_scopes.add(OpScope(s))
        except ValueError:
            parser.error(f"Unknown op scope '{s}'. Choices: {all_scope_names}")

    active_groups: set[QuantGroup] = set()
    for g in args.active_groups.split(","):
        g = g.strip()
        try:
            active_groups.add(QuantGroup(g))
        except ValueError:
            parser.error(f"Unknown group '{g}'. Choices: {all_group_names}")

    if args.functional_model is None or args.vec_functional_model is None or not {OpScope.CONV2D, OpScope.ATTENTION} <= op_scopes:
        print("WARNING: not fully hardware-accurate (unset parts run native). Full: --functional-model ipt_numba "
              "--vec-functional-model vector --ops linear,conv2d,attention", file=sys.stderr)

    set_fp8_mode(args.fp8_mode)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    policy, model = load_smolvla(device, pretrained=args.pretrained)

    torch.manual_seed(0)

    if args.benchmark:
        # Benchmark mode — not dataset-based
        mx_tracker  = StatsTracker()
        vec_tracker = StatsTracker()
        t0 = time.monotonic()
        _run_benchmark(args.benchmark, policy, model, device, args, mx_tracker, vec_tracker)
        elapsed_s = time.monotonic() - t0
        batches = []
        dataset_id = f"benchmark:{args.benchmark}"
    else:
        batches = _load_lerobot_batches(args.dataset, args.n_batches, device, policy)
        print(f"Batches: {len(batches)}  steps: {args.steps}")
        dataset_id = args.dataset

        config_record = {
            "label":         args.label,
            "pretrained":    args.pretrained,
            "dataset":       dataset_id,
            "n_batches":     len(batches),
            "steps":         args.steps,
            "gpu":           args.gpu,
            "fp8_mode":      args.fp8_mode,
            "active_groups": [g.value for g in active_groups],
            "ops":           [s.value for s in op_scopes],
            "matrix_path":   {"functional_model": args.functional_model},
            "vector_path":   {"vec_functional_model": args.vec_functional_model or "passthrough"},
        }

        print(f"\nRunning config: {args.label}")
        t0 = time.monotonic()
        mx_tracker, vec_tracker = run(
            policy=policy,
            model=model,
            batches=batches,
            device=device,
            active_groups=active_groups,
            op_scopes=op_scopes,
            functional_model_name=args.functional_model,
            vec_functional_model_name=args.vec_functional_model,
            num_steps=args.steps,
            t0=t0,
            trace=args.trace,
        )
        elapsed_s = time.monotonic() - t0
        config_record["elapsed_seconds"] = round(elapsed_s, 2)

    # Write outputs
    out_dir = Path(args.results_dir) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.benchmark:
        (out_dir / "config.json").write_text(
            json.dumps(config_record, indent=2, default=str)
        )
        _write_chronological(out_dir / "chronological.csv", mx_tracker.calls, vec_tracker.calls)
        _write_grouped(out_dir / "grouped.csv", mx_tracker.calls, vec_tracker.calls)
        _write_summary(out_dir / "summary.csv", mx_tracker, vec_tracker)
        _write_worst_layers(out_dir / "worst_layers.csv", mx_tracker, vec_tracker, top_n=20)
        _write_per_layer_csv(out_dir / "per_layer.csv", mx_tracker, vec_tracker)
        _append_top_level_summary(Path(args.results_dir), config_record, mx_tracker, vec_tracker)

    elapsed_td = datetime.timedelta(seconds=int(elapsed_s))
    print(f"\n{'='*60}")
    print(f"Elapsed: {elapsed_td} ({elapsed_s:.1f}s)")
    print(f"Results: {out_dir}")
    print("\n-- Matrix path --")
    mx_tracker.summary().print()
    print("\n-- Vector path --")
    vec_tracker.summary().print()


if __name__ == "__main__":
    main()
