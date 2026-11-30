#!/bin/bash
# Sharded reference check of a chunk_dump directory (atlasc Python already active).
# usage: check_chunk.sh PREFIX_CAPTURE PREFIX_PLAN STEP_CAPTURE STEP_PLAN DUMP NSHARDS [diag flags...]
set -u
PC=$1; PP=$2; SC=$3; SP=$4; D=$5; N=$6; shift 6
HERE=$(dirname "$0")
for k in $(seq 0 $((N-1))); do
  python3 -B $HERE/check_all.py $PC $PP $D/prefix $k $N $D/prefix/check_$k.json "$@" > $D/prefix/check_$k.log 2>&1 &
done
wait
for i in 00 01 02 03 04 05 06 07 08 09; do
  for k in $(seq 0 $((N-1))); do
    python3 -B $HERE/check_all.py $SC $SP $D/step_$i $k $N $D/step_$i/check_$k.json --inputs $D/step_$i.inputs.npz "$@" > $D/step_$i/check_$k.log 2>&1 &
  done
  wait
done
python3 - "$D" <<'PY'
import glob, json, sys
d = sys.argv[1]
tot = {}
for phase in ["prefix"] + [f"step_{i:02d}" for i in range(10)]:
    r = [json.load(open(f)) for f in glob.glob(f"{d}/{phase}/check_*.json")]
    tot[phase] = {"shards": len(r), "nodes": sum(x["nodes"] for x in r), "words": sum(x["words"] for x in r),
                  "mismatches": sum(x["mismatches"] for x in r), "refused": sum(len(x["refused"]) for x in r)}
s = {k: sum(v[k] for v in tot.values()) for k in ("nodes", "words", "mismatches", "refused")}
json.dump({"phases": tot, "total": s}, open(f"{d}/check_summary.json", "w"), indent=1)
print(json.dumps(s))
PY
