"""Capture the inputs of every softmax / silu / mean / rsqrt node of the SmolVLA denoise-step FX graph.

usage: PYTHONDONTWRITEBYTECODE=1 python experiments/gpu_port/vector/capture_vector_inputs.py BUNDLE OUT.safetensors
       BUNDLE = an fx bundle such as fx-bundles-v2/smolvla_libero_denoise_step_hostall
       ATLAS_TORCHAO_SRC = atlas-torchao/src (registers the atlas.* ops for torch.export.load)

Runs BUNDLE/fx/model.pt2 on the bundle's fixture cases (CPU, eager) through an FX interpreter,
checks each output is byte-identical to the fixture, and saves each node's input tensor in its
graph dtype as case<i>.<node> (+ OUT.json with targets and shapes). The result is the --real
input of vs_reference_eval.py and VECSEQ_REAL_INPUTS of test_vs_reference_eval.py.
"""
import json, os, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

if not os.environ.get("ATLAS_TORCHAO_SRC"):
    sys.exit("ATLAS_TORCHAO_SRC is not set: point it at atlas-torchao's src folder "
             "(e.g. /path/to/atlascc-3e52f0f/src/atlas-torchao/src)")
sys.path.insert(0, os.environ["ATLAS_TORCHAO_SRC"])
import exporter.atlas_fx_ops  # noqa: F401  registers atlas.* for torch.export.load

bundle, out = Path(sys.argv[1]), sys.argv[2]
ep = torch.export.load(bundle / "fx" / "model.pt2")
gm = ep.module()
TARGETS = {"aten.softmax.int", "aten.silu.default", "aten.mean.dim", "aten.rsqrt.default"}
captured, meta = {}, {}

class Cap(torch.fx.Interpreter):
    case = 0
    def run_node(self, n):
        if n.op == "call_function" and str(n.target) in TARGETS:
            a = self.map_nodes_to_values(n.args, n)
            x = a[0]
            captured[f"case{self.case}.{n.name}"] = x.detach().contiguous().clone()
            meta[n.name] = {"target": str(n.target), "shape": list(x.shape), "dtype": str(x.dtype),
                            "args": [str(v) for v in n.args[1:]]}
        return super().run_node(n)

f = safe_open(bundle / "fx" / "fixtures.safetensors", "pt")
keys = f.keys()
ncase = len({k.split(".")[0] for k in keys})
for c in range(ncase):
    n_in = len([k for k in keys if k.startswith(f"case_{c}.input_")])
    args = [f.get_tensor(f"case_{c}.input_{i}") for i in range(n_in)]
    it = Cap(gm); it.case = c
    with torch.no_grad():
        y = it.run(*args)
    ref = f.get_tensor(f"case_{c}.output_0")
    y0 = y[0] if isinstance(y, (tuple, list)) else y
    print("case", c, "output byte-identical to fixture:", torch.equal(y0.view(torch.int32), ref.view(torch.int32)), flush=True)
save_file(captured, out)
Path(out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
print(len(captured), "tensors")
