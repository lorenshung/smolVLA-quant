"""The plan the executor's routes come from (plan_dump.py: selected-plan.json + source-request.json) against the plan
atlas-ft's fx_export.sh step 4 hashes (scripts/fx/probe_plan.py: plan.json). Both run atlascc's application planner
with the same options on the same capture; this checks that they selected the same regions: per region id the
placement, implementation and member node ids, in order. Plain Python (no atlasc install needed).

usage: python plan_match.py PLAN_DUMP_DIR PROBE_PLAN_DIR [--out OUT.json]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("probe", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sel = json.loads((a.dump / "selected-plan.json").read_text())["selected"]
    pure = [n["id"] for n in json.loads((a.dump / "source-request.json").read_text())["nodes"] if n["effect"] == "pure"]
    probe = json.loads((a.probe / "plan.json").read_text())
    mine = [(r["id"], r["placement"], r["implementation"], [pure[i] if isinstance(i, int) else i for i in r.get("nodes", [])])
            for r in sel]
    theirs = [(r["id"], r["placement"], r["implementation"], [n[0] for n in r["nodes"]]) for r in probe]
    diff = [i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y]
    res = {"plan_dump": str(a.dump), "probe_plan": str(a.probe),
           "probe_plan_json_sha256": hashlib.sha256((a.probe / "plan.json").read_bytes()).hexdigest(),
           "selected_plan_json_sha256": hashlib.sha256((a.dump / "selected-plan.json").read_bytes()).hexdigest(),
           "regions": [len(mine), len(theirs)], "differing_regions": len(diff) + abs(len(mine) - len(theirs)),
           "first_differences": [{"i": i, "plan_dump": mine[i], "probe": theirs[i]} for i in diff[:5]]}
    res["identical"] = res["differing_regions"] == 0
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
