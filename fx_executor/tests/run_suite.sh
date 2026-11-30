#!/usr/bin/env bash
# Exactness + speed suite of the GPU executor on atlascc-20261128's program (cc1128). One command:
#   fx_executor/tests/run_suite.sh [RUN_DIR] [--only STEP,...] [--skip STEP,...]
# RUN_DIR defaults to a new /scratch/lorenhung/demo-out/exactness-suite/run-<date>-<time>; an existing folder is
# refused. Steps and knobs: fx_executor/tests/suite.py. Exit status 1 if any gate FAILs (PENDING does not fail).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${SUITE_PY:-/scratch/lorenhung/vla/.venv/bin/python}"
RUN="/scratch/lorenhung/demo-out/exactness-suite/run-$(date +%Y%m%d-%H%M%S)"
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then RUN="$1"; shift; fi
case "$RUN" in /*) ;; *) RUN="$PWD/$RUN" ;; esac
cd "$REPO"
# git-ignored dependency of funct_models_vector (lane_boxes/exp.py); copy it from another smolVLA-quant checkout
FPEX="$REPO/dependencies/fpex/model/bf16_exp_model.py"
[ -f "$FPEX" ] || { echo "missing $FPEX (git-ignored): cp /scratch/lorenhung/smolVLA-quant-cc1128/dependencies/fpex/model/bf16_exp_model.py $FPEX" >&2; exit 2; }
exec "$PY" -m fx_executor.tests.suite "$RUN" "$@"
