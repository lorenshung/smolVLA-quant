"""
serve_smolvla.py
----------------
Model loading utilities for SmolVLA quantization eval.

Uses weights from lerobot/smolvla_base (HF Hub) with backbone
HuggingFaceTB/SmolVLM2-500M-Video-Instruct.

Usage:
    policy, model = load_smolvla(device)
    # policy = SmolVLAPolicy (handles preprocessing)
    # model  = VLAFlowMatching (the patchable nn.Module)

LEROBOT_ROOT must be in sys.path before importing this module, or set via:
    export LEROBOT_ROOT=/path/to/lerobot
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


def _ensure_lerobot_importable() -> None:
    """Add the lerobot src directory to sys.path if not already importable."""
    try:
        import lerobot  # noqa: F401
    except ImportError:
        lerobot_root = Path(__file__).resolve()
        # Try environment variable first
        import os
        lr = os.environ.get("LEROBOT_ROOT")
        if lr:
            src = Path(lr) / "src"
            if src.exists() and str(src) not in sys.path:
                sys.path.insert(0, str(src))
            return
        raise ImportError(
            "Cannot import lerobot. Set LEROBOT_ROOT to a lerobot checkout (/path/to/lerobot) "
            "or add lerobot/src to PYTHONPATH."
        )


def load_smolvla(
    device: torch.device,
    pretrained: str = "lerobot/smolvla_base",
) -> tuple[nn.Module, nn.Module]:
    """
    Load SmolVLAPolicy from HF Hub.

    Returns:
        (policy, model) where:
          policy — SmolVLAPolicy (handles image preprocessing, tokenization)
          model  — VLAFlowMatching (the patchable nn.Module; = policy.model)

    The policy object should be used for inference (predict_action_chunk) so
    that image preprocessing (resize, normalize to [-1,1]) is applied correctly.
    The model object is what gets patched with QuantLinear / attention patchers.
    """
    _ensure_lerobot_importable()
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print(f"[serve_smolvla] Loading {pretrained} onto {device} ...")
    policy = SmolVLAPolicy.from_pretrained(pretrained)
    policy.to(device).eval()
    model = policy.model  # VLAFlowMatching
    print(f"[serve_smolvla] Model loaded.  VLAFlowMatching on {next(model.parameters()).device}")
    return policy, model
