"""Tabulate verify / run_chunk result JSONs: nodes and words compared (computed nodes vs weights and inputs),
mismatches, and the strict-verified / diagnostic-only split.  usage: python -m fx_executor.report NAME=FILE ..."""
import json
import sys


def phase_row(r):
    ph = {k: v for k, v in r["per_kind"].items() if k.startswith("placeholder")}
    pw = sum(v["words"] for v in ph.values())
    pn = sum(v["nodes"] for v in ph.values())
    sp = r.get("split", {})
    return {"nodes": r["nodes_compared"], "computed_nodes": r["nodes_compared"] - pn,
            "words": r["words_compared"], "computed_words": r["words_compared"] - pw,
            "mismatched_words": r["mismatched_words"], "ok": r["ok"],
            "strict_words": sp.get("strict_verified", {}).get("words"),
            "diagnostic_words": sp.get("diagnostic_only", {}).get("words"),
            "relaxed_nodes": len(sp.get("relaxed_nodes", {})), "refusal_agreement": r.get("refusal_agreement")}


def main():
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        r = json.load(open(path))
        if "phases" in r:
            rows = {k: phase_row(v) for k, v in r["phases"].items() if k != "kv_handoff"}
            tot = {k: sum(v[k] for v in rows.values()) for k in ("nodes", "computed_nodes", "words", "computed_words",
                                                                  "mismatched_words")}
            print(name, json.dumps({**tot, "ok": r["ok"], "split": r.get("totals_split"),
                                    "kv_handoff": r["phases"].get("kv_handoff", {}).get("equal")}))
        else:
            print(name, json.dumps(phase_row(r)))


if __name__ == "__main__":
    main()
