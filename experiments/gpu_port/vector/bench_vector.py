"""Speed of the torch vector port against the Python lane-box models, per op and per SmolVLA chunk.

usage: PYTHONPATH=. python experiments/gpu_port/vector/bench_vector.py OUT.json [--chunk] [--ref-chunk]

  per op      VectorRTLFunctions (CPU, Python lanes) on 64k elements vs the torch port and the
              Triton kernels on 16M BF16 elements (elements per second, median of 5)
  --chunk     one action chunk of lerobot/smolvla_libero (prefix + 10 denoising steps) on the GPU,
              BF16 matmuls, every vector op routed through VectorQuantMode (vpu_decomp sequences):
              plain BF16, the torch port, the Triton kernels
  --ref-chunk the same chunk with the Python lane models (slow), and the actions compared bit for bit
              with the port's

The chunk runs use atlas-arm-sim's LeRobot backend and saved LIBERO observation
(ARMSIM_DIR = /path/to/atlas-arm-sim, required); atlas-arm-sim needs ARMSIM_ATLAS_TORCHAO_SRC.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from funct_models_vector.vector_rtl_forward import VectorRTLFunctions
from funct_models_vector.torch_port import TorchVectorRTLFunctions
from funct_models_vector.torch_port.vec_triton import TritonVectorRTLFunctions


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timeit(fn, dev, reps=5):
    fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def per_op(dev):
    ref = VectorRTLFunctions(16)
    ports = {"torch": TorchVectorRTLFunctions(16), "triton": TritonVectorRTLFunctions(16)}
    out = []
    n_ref, n_port = 65536, 16 * 2**20
    g = torch.Generator().manual_seed(0)
    xr, yr = torch.randn(n_ref, generator=g), torch.randn(n_ref, generator=g)
    xp = torch.randn(n_port, generator=g).to(dev).bfloat16()
    yp = torch.randn(n_port, generator=g).to(dev).bfloat16()
    ops = [("add", 2), ("sub", 2), ("mul", 2), ("exp", 1), ("rcp", 1), ("sqrt", 1), ("tanh", 1), ("square", 1),
           ("rsum", 1), ("rmax", 1)]
    for op, arity in ops:
        tr = timeit(lambda: getattr(ref, op)(*(xr, yr)[:arity]), torch.device("cpu"), reps=2)
        row = {"op": op, "ref_elems_per_s": n_ref / tr}
        for name, port in ports.items():
            tp = timeit(lambda: getattr(port, op)(*(xp, yp)[:arity]), dev)
            row[f"{name}_elems_per_s"] = n_port / tp
            row[f"{name}_speedup"] = (n_port / tp) / (n_ref / tr)
        out.append(row)
        print(json.dumps(row), flush=True)
    return out


class _MaskFillTorch:
    """Stands in for `torch` inside lerobot's smolvlm_with_expert so that
    `torch.finfo(float32).min`, the attention mask fill, is the most negative finite BF16.
    finfo(float32).min rounds to -inf in BF16, and then every fully masked (padded) query row
    of the routed softmax is -inf - -inf = NaN, which spreads to the actions."""

    BF16_MIN = -3.3895313892515355e38          # 0xFF7F

    def __getattr__(self, k):
        return getattr(torch, k)

    def finfo(self, dt):
        fi = torch.finfo(dt)
        if dt == torch.float32:
            import types
            return types.SimpleNamespace(min=self.BF16_MIN, max=fi.max, eps=fi.eps, tiny=fi.tiny)
        return fi


def chunk(dev, with_ref, bf16_mask=True):
    if not os.environ.get("ARMSIM_DIR"):
        sys.exit("ARMSIM_DIR is not set: point it at an atlas-arm-sim checkout (/path/to/atlas-arm-sim)")
    sys.path.insert(0, os.environ["ARMSIM_DIR"])
    from tools.capture_obs import load
    from armsim.policy.lerobot_backend import LeRobotPolicy
    from smolvla_inout.quant_vector import patch_vector_ops, unpatch_vector_ops

    if bf16_mask:
        import lerobot.policies.smolvla.smolvlm_with_expert as swe
        swe.torch = _MaskFillTorch()
    obs = load(os.path.join(sys.path[0], "tests/data/libero_obs.npz"))[0][1]
    pol = LeRobotPolicy(device=str(dev), dtype="bfloat16")

    def act():
        pol.reset(obs["task"], seed=7)
        sync(dev)
        t0 = time.perf_counter()
        a = pol.act(obs)
        sync(dev)
        return a, time.perf_counter() - t0

    act()
    a_bf16, t_bf16 = act()
    res = {"bf16_mask_fill": bf16_mask, "bf16_s": t_bf16}

    def routed(fm):
        handles, ctx, _ = patch_vector_ops(pol.policy.model, active_groups=None, functional_model=fm)
        try:
            with ctx:
                return act()
        finally:
            unpatch_vector_ops(handles)

    def same(x, y):
        return bool(np.array_equal(x, y, equal_nan=True) and x.tobytes() == y.tobytes())

    acts = {}
    for name, port in (("torch", TorchVectorRTLFunctions(16)), ("triton", TritonVectorRTLFunctions(16))):
        routed(port)
        acts[name], t = routed(port)
        again, _ = routed(port)
        res[f"{name}_s"] = t
        res[f"{name}_repeat_bytes_equal"] = same(acts[name], again)
        res[f"{name}_actions_finite"] = bool(np.isfinite(acts[name]).all())
    res["triton_vs_torch_bytes_equal"] = same(acts["triton"], acts["torch"])
    res["port_vs_bf16_max_abs"] = float(np.abs(acts["torch"].astype(np.float64) - a_bf16).max())
    print(json.dumps(res), flush=True)
    if with_ref:
        a_ref, t_ref = routed(VectorRTLFunctions(16))
        res.update({"ref_s": t_ref, "ref_actions_finite": bool(np.isfinite(a_ref).all()),
                    "ref_vs_torch_bytes_equal": same(a_ref, acts["torch"]),
                    "ref_vs_triton_bytes_equal": same(a_ref, acts["triton"])})
        print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", action="store_true")
    ap.add_argument("--ref-chunk", action="store_true")
    ap.add_argument("--skip-ops", action="store_true")
    ap.add_argument("--fp32-mask-fill", action="store_true",
                    help="keep lerobot's finfo(float32).min mask fill (routed actions become NaN)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    res = {"gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}
    if not a.skip_ops:
        res["per_op"] = per_op(dev)
        json.dump(res, open(a.out, "w"), indent=1)
    if a.chunk or a.ref_chunk:
        res["chunk"] = chunk(dev, a.ref_chunk, bf16_mask=not a.fp32_mask_fill)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
