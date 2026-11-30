"""reference_eval host.py on the hostops_cc unit inputs. Runs under the atlascc-20261128 install's Python.

usage: python3 -B hostops_cc_ref.py INPUTS.npz REF.npz TARGET_RULES.json
"""
import json
import sys

import numpy as np
from atlas_mlir_native.reference_eval import host
from atlas_mlir_native.reference_eval.evaluator import Tensor

rules = json.load(open(sys.argv[3]))
z = np.load(sys.argv[1])
o = {}


def T(k, d):
    return Tensor(z[k], d)


o["softmax"] = host._composite("aten.softmax.int", [T("softmax_x", "f32"), -1], {}, rules).raw
o["silu"] = host._composite("aten.silu.default", [T("silu_x", "bf16")], {}, rules).raw
o["gelu"] = host._composite("aten.gelu.default", [T("gelu_x", "bf16"), "tanh"], {}, rules).raw
o["gelu_none"] = host._composite("aten.gelu.default", [T("gelu_x", "bf16")], {}, rules).raw
o["ln"] = host._composite("aten.layer_norm.default", [T("ln_x", "bf16"), [768], T("ln_w", "bf16"), T("ln_b", "bf16"),
                                                       1e-6], {}, rules).raw
o["ln2"] = host._composite("aten.layer_norm.default", [T("ln2_x", "bf16"), [720], None, None, 1e-5], {}, rules).raw
o["mean"] = host.call("aten.mean.dim", [T("mean_x", "f32"), [-1], True], {}, rules).raw
o["mean2"] = host.call("aten.mean.dim", [T("mean2_x", "f32"), [-1], True], {}, rules).raw
o["rsqrt"] = host.call("aten.rsqrt.default", [T("rsqrt_x", "f32")], {}, rules).raw
np.savez(sys.argv[2], **o)
print(json.dumps({"host_py": host.__file__, "outputs": {k: [v.dtype.str, list(v.shape)] for k, v in o.items()}}))
