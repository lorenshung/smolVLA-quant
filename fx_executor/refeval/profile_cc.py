"""cProfile of check_cc units: where stock reference_eval spends its time on chosen source nodes.

usage (atlascc Python): profile_cc.py DEPLOY DUMP OUT_DIR NODE... [--inputs NPZ] [--selection-only RULES] [--app APP]
Each NODE's unit is evaluated in this process (as check_cc's workers do) under cProfile; OUT_DIR gets
NODE.prof, NODE.txt (top functions by cumulative and internal time) and profile.json (seconds, peak RSS growth).
"""
import argparse
import cProfile
import io
import json
import pstats
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_cc as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deploy", type=Path)
    ap.add_argument("dump", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("nodes", nargs="+")
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--selection-only")
    ap.add_argument("--app", type=Path)
    a = ap.parse_args()
    setup = C.Setup(a.deploy, a.inputs, a.selection_only, a.app)
    graph = C.Graph(setup.nodes)
    units = graph.units()
    dump = json.loads((a.dump / "index.json").read_text())["index"]
    C.G.update(setup=setup, graph=graph, units=units, dump=dump, dump_dir=a.dump, heavy=[False] * len(units))
    a.out.mkdir(parents=True, exist_ok=False)
    record = {}
    for node in a.nodes:
        node = node if node.startswith("g:") else "g:quantized:root:" + node
        ui = next(i for i, u in enumerate(units) if node in u)
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        prof = cProfile.Profile()
        t0 = time.time()
        prof.enable()
        row = C.run_unit(ui)
        prof.disable()
        secs = time.time() - t0
        safe = node.split(":")[-1]
        prof.dump_stats(str(a.out / f"{safe}.prof"))
        s = io.StringIO()
        st = pstats.Stats(prof, stream=s)
        st.sort_stats("cumulative").print_stats(25)
        st.sort_stats("tottime").print_stats(15)
        (a.out / f"{safe}.txt").write_text(s.getvalue())
        record[node] = {"unit_targets": row["targets"], "seconds": secs, "words": row["words"],
                        "mismatches": row["mismatches"], "problems": row["problems"],
                        "node_seconds": row.get("node_seconds"),
                        "max_rss_kb_before": rss0, "max_rss_kb_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        print(node, json.dumps(record[node]), flush=True)
    (a.out / "profile.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
