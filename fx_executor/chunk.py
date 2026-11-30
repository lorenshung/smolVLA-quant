"""One action chunk = prefix once + 10 denoise steps, glued by the host loop (loop_manifest.json `loop`).

Host glue (not chip work, identical bytes on both sides because both use these functions):
  * step i inputs: x_t (noise at i = 0, else the previous Euler output), time = euler.times[i] (f32),
    time_embedding(time) (lerobot create_sinusoidal_pos_embedding in float64, then float32: precomputed once by
    `hostinputs`, since the atlasc Python has no lerobot), attention mask and RoPE tables from the step capture
    (they depend only on the prefix pad mask; the capture is step 0 of the same observation), and the 32 K / V
    tensors = the prefix phase's outputs
  * Euler: x = x + float32(dt) * v in float32 (loop_manifest: reproduced with a float32 dt)
Pure numpy except `hostinputs` (torch + lerobot). Shared by refeval/run_chunk_ref.py and the GPU chunk runner.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TIMES = [1.0, 0.8999999761581421, 0.800000011920929, 0.699999988079071, 0.6000000238418579, 0.5,
         0.4000000059604645, 0.30000001192092896, 0.20000000298023224, 0.10000000149011612]
DT = np.float32(-0.1)
STEP_KV_FIRST = 8          # step inputs: x_t, time, rest_0 (time emb), rest_1 (mask), rest_2..5 (RoPE), rest_6.. KV


def euler(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    assert x.dtype == np.float32 and v.dtype == np.float32
    return np.add(x, np.multiply(DT, v, dtype=np.float32), dtype=np.float32)


def capture_arrays(capture: Path) -> list[np.ndarray]:
    """The capture's user inputs in order, as raw words (BF16 uint16, F32 float32)."""
    nodes = json.loads((capture / "frontend-trace.json").read_text())["graphs"]["quantized"]["nodes"]
    users = [n for n in nodes if n["op"] == "placeholder" and n.get("input_kind") == "USER_INPUT"]
    arrays = np.load(capture / "inputs.npz")
    out = []
    for i, n in enumerate(users):
        raw = np.ascontiguousarray(arrays[f"in{i}"])
        if n["results"][0]["dtype"] == "bfloat16":
            assert raw.dtype == np.float32 and not np.any(raw.view(np.uint32) & 0xFFFF)
            raw = (raw.view(np.uint32) >> 16).astype(np.uint16)
        out.append(raw)
    return out


def step_inputs(step_capture_arrays, i: int, x_t: np.ndarray, kv: list[np.ndarray], host: dict) -> dict:
    a = list(step_capture_arrays)
    assert len(kv) == len(a) - STEP_KV_FIRST == 32
    a[0] = x_t.astype(np.float32)
    a[1] = np.array([TIMES[i]], np.float32)
    a[2] = host["time_embedding"][i].reshape(1, -1).astype(np.float32)
    for j, t in enumerate(kv):
        assert t.dtype == np.uint16 and t.shape == a[STEP_KV_FIRST + j].shape
        a[STEP_KV_FIRST + j] = t
    return {f"input_{k:03d}": v for k, v in enumerate(a)}


def hostinputs(step_capture: Path, out: Path):
    """Precompute the 10 time embeddings with lerobot's function; check step 0 against the capture's bytes."""
    import torch
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding
    emb = []
    for t in TIMES:
        tt = torch.full((1,), t, dtype=torch.float32)
        emb.append(create_sinusoidal_pos_embedding(tt, 720, 0.004, 4.0, device=torch.device("cpu"))
                   .to(torch.float32).numpy()[0])
    emb = np.stack(emb)
    cap = capture_arrays(step_capture)
    same = np.array_equal(emb[0].view(np.uint32), cap[2].reshape(-1).view(np.uint32))
    if not same:
        raise ValueError("time embedding of t=1 differs from the step capture's input")
    np.savez(out, time_embedding=emb, times=np.array(TIMES, np.float32))
    return {"time_embedding_step0_matches_capture": same}


if __name__ == "__main__":
    import sys
    print(hostinputs(Path(sys.argv[1]), Path(sys.argv[2])))
