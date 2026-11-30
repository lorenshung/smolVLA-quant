#!/usr/bin/env bash
# Exactness + speed suite of the GPU executor on atlascc-20261128's program (cc1128). One command:
#   fx_executor/tests/run_suite.sh [RUN_DIR] [--only STEP,...] [--skip STEP,...]
# RUN_DIR defaults to a new $SUITE_OUT/run-<date>-<time> (SUITE_OUT default: ./exactness-suite); an existing folder
# is refused. SUITE_PY picks the Python (default python3: the env with torch, CUDA and this repo's requirements). Steps and knobs: fx_executor/tests/suite.py. Exit status 1 if any gate FAILs (PENDING does not fail).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${SUITE_PY:-python3}"
RUN="${SUITE_OUT:-$PWD/exactness-suite}/run-$(date +%Y%m%d-%H%M%S)"
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then RUN="$1"; shift; fi
case "$RUN" in /*) ;; *) RUN="$PWD/$RUN" ;; esac
cd "$REPO"
# untracked dependency of funct_models_vector (lane_boxes/exp.py): scripts/fetch_fpex_model.sh installs it
FPEX="$REPO/dependencies/fpex/model/bf16_exp_model.py"
[ -f "$FPEX" ] || { echo "missing $FPEX: run scripts/fetch_fpex_model.sh" >&2; exit 2; }
exec "$PY" -m fx_executor.tests.suite "$RUN" "$@"
