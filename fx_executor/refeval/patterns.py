"""Print each (target, plan routes) pattern of a capture under a planner dump, with the plan ops of multi-route ones.
usage (atlasc Python): python patterns.py CAPTURE PLAN_DIR"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ref import PlanDecisions  # noqa: E402
from fx_executor.functionalize import functionalize  # noqa: E402

cap, plan = Path(sys.argv[1]), Path(sys.argv[2])
nodes, rec = functionalize(json.load(open(cap / "frontend-trace.json"))["graphs"]["quantized"]["nodes"])
d = PlanDecisions(plan, cap, rec["synthetic_of"])
reqn = json.load(open(plan / "source-request.json"))["nodes"]
req = {n["id"]: n["op"] for n in reqn}
pure = [n["id"] for n in reqn if n["effect"] == "pure"]
rows_by_id = {r["id"]: r for r in json.load(open(plan / "selected-plan.json"))["selected"]}
pat, ex = collections.Counter(), {}
for n in nodes:
    if n["op"] != "call_function":
        continue
    rows = d.rows(n["id"])
    if rows is None:
        key = (n["target"], ("AMBIGUOUS",))
    else:
        ar = [r for r in rows if not r["implementation"].startswith("source_layout") and r["implementation"] != "merlin.dense_buffer_view"]
        key = (n["target"], tuple(sorted({(r["placement"][:4], r["implementation"].replace("source_", "")) for r in ar})))
        if key not in ex:
            ex[key] = (n["id"].split(":")[-1], [(r["implementation"].replace("source_", ""), [req[pure[i]] for i in rows_by_id[r["id"]]["nodes"]]) for r in ar])
    pat[key] += 1
for k, v in sorted(pat.items(), key=lambda x: x[0][0]):
    e = ex.get(k, ("", ""))
    print(v, k[0], k[1], e[0], e[1] if len(k[1]) > 1 or len(e[1]) > 1 else "")
