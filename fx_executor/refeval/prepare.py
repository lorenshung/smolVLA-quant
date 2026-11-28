"""atlasc deploy's capture and policy derivation (atlas_mlir.export_intake.prepare) for one FX bundle.

Runs under the atlasc install's Python. Writes OUT/capture/ and OUT/precision-policy.json and prints the
`atlasc build` arguments deploy would continue with. usage: python prepare.py BUNDLE OUT
"""
import json
import sys
from pathlib import Path

from atlas_mlir.export_intake import prepare

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
print(json.dumps([str(a) for a in prepare(Path(sys.argv[1]), None, out)]))
