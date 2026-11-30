"""Run atlascc's application planner on a capture and write its selected plan with buffer edges.

Runs under the atlasc install's Python (source its `activate`). Same calls as Merlin's native-compile
(merlin/targetgen/native_application.py:72-114) under the CodegenOptions `atlasc deploy` passes for
--application-deployment onchip (atlas_mlir/driver.py:157-187); stops after planning (no native compile).

Writes to OUT:
  selected-plan.json   plan.to_dict(), the file native compile writes (schema global_plan_v1)
  source-request.json  {"nodes": [{id, op, effect}]}: the prepared source request, for region membership
  plan-summary.json    region counts and the adapter's masked-softmax declaration

usage: python plan_dump.py CAPTURE_DIR PRECISION_POLICY.json OUT
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from merlin.frontends.compile_inputs import stage_compile_inputs, load_compile_inputs, load_lifted_argument_bytes
from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.source_preparation import prepare_source
from merlin.compile.application_plan import application_plan
from merlin.semantic_compiler.codegen import codegen_options
from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.options import CodegenOptions

capture, policy_path, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=False)
OPTS = CodegenOptions(application_deployment="onchip", application_buffer_views=True,
                      io_memory_base=0x200C0000, io_memory_bytes=786432,
                      io_memory_capacity_base=0x200C0000, io_memory_capacity_bytes=786432)
with codegen_options(OPTS), tempfile.TemporaryDirectory(dir=str(out)) as tmp:
    staged_dir = Path(tmp) / "staged"
    stage_compile_inputs(capture, staged_dir, precision_policy=policy_path)
    staged = load_compile_inputs(staged_dir)
    policy = staged.precision_policy or json.loads(policy_path.read_text())
    adapter = AtlasApplicationAdapter(policy, original_source_sha256=staged.original_source_sha256)
    params = load_lifted_argument_bytes(staged_dir, staged, kinds=("constant", "buffer"), max_bytes=64 * 1024 * 1024)
    source = translate_linalg_text(staged.program, entry=staged.entry, target_identity=policy["target_identity"],
                                   lowering_policy="diagnostic", argument_constants=params,
                                   source_operation_translators=adapter.source_operation_translators).request
    source, _folding = prepare_source(source, constant_math_policy=policy.get("source_constant_math"))
    plan = application_plan(source, adapter)
    (out / "selected-plan.json").write_text(json.dumps(plan.to_dict(), indent=1, default=str))
    (out / "source-request.json").write_text(json.dumps(
        {"nodes": [{"id": n.id, "op": n.op, "effect": n.effect} for n in source.nodes]}, indent=0))
    counts = Counter((r.placement, r.implementation) for r in plan.selected)
    summary = {"options": repr(OPTS), "regions": {f"{p} {i}": c for (p, i), c in sorted(counts.items())},
               "masked_softmax": {"policy": getattr(adapter, "masked_softmax", None),
                                  "score_domain": getattr(adapter, "already_quantized_score_domain", None),
                                  "exclusion_bits": getattr(adapter, "already_quantized_mask_sentinel", None)},
               "adapter_attrs": {k: v for k, v in vars(adapter).items() if isinstance(v, (str, int, bool, type(None)))}}
    (out / "plan-summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary["regions"], indent=1))
    print(json.dumps(summary["masked_softmax"]))
