"""reference_eval over one action chunk: the prefix reference's K / V feed 10 denoise-step references chained by
the host loop in fx_executor/chunk.py. Each step is a separate run_ref.py process (atlasc Python).

usage: python run_chunk_ref.py PREFIX_REF|KV.npz STEP_CAPTURE STEP_PLAN HOST_INPUTS.npz OUT [run_ref flags...]
A KV.npz (kv_00..kv_31) instead of a prefix reference lets the step chain start before the (hours-long) prefix
reference finishes; chunk.json records its sha256, to be checked against the prefix reference's outputs.
OUT/step_NN/ (run_ref output), OUT/step_NN.inputs.npz, OUT/chunk.json (x after every step, actions).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fx_executor.chunk import capture_arrays, euler, step_inputs  # noqa: E402


def outputs(ref: Path):
    index = json.loads((ref / "index.json").read_text())
    nodes = json.loads((ref / "record.json").read_text())
    values = np.load(ref / "values.npz")
    out_id = nodes["output_node"]
    return [values[e["key"]].reshape(e["shape"]) for e in index[out_id]["keys"]], out_id, nodes["status"]


def main():
    prefix_ref, step_capture, step_plan, host_npz, out = map(Path, sys.argv[1:6])
    extra = sys.argv[6:]
    out.mkdir(parents=True, exist_ok=False)
    if prefix_ref.suffix == ".npz":
        z = np.load(prefix_ref)
        kv, kv_id, status = [z[f"kv_{i:02d}"] for i in range(32)], "kv.npz", "EXPECTED"
    else:
        kv, kv_id, status = outputs(prefix_ref)
    if status != "EXPECTED" or len(kv) != 32:
        raise SystemExit(f"prefix reference {status}, {len(kv)} outputs")
    host = dict(np.load(host_npz))
    cap = capture_arrays(step_capture)
    x = cap[0].astype(np.float32)
    record = {"prefix_ref": str(prefix_ref), "prefix_output_node": kv_id, "run_ref_flags": extra,
              "kv_sha256": __import__("hashlib").sha256(b"".join(k.tobytes() for k in kv)).hexdigest(), "steps": []}
    for i in range(10):
        npz = out / f"step_{i:02d}.inputs.npz"
        np.savez(npz, **step_inputs(cap, i, x, kv, host))
        rc = subprocess.run([sys.executable, "-B", str(HERE / "run_ref.py"), str(step_capture), str(step_plan),
                             str(out / f"step_{i:02d}"), "--inputs", str(npz), *extra], capture_output=True, text=True)
        (out / f"step_{i:02d}.log").write_text(rc.stdout + rc.stderr)
        v, _, status = outputs(out / f"step_{i:02d}")
        record["steps"].append({"step": i, "status": status, "returncode": rc.returncode})
        if status != "EXPECTED":
            break
        x = euler(x, v[0].view(np.float32))
        record["steps"][-1]["x_sha"] = __import__("hashlib").sha256(x.tobytes()).hexdigest()
        np.save(out / f"x_after_{i:02d}.npy", x)
    record["actions"] = x[:, :, :7].tolist()
    (out / "chunk.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "actions"}, indent=1))


if __name__ == "__main__":
    main()
