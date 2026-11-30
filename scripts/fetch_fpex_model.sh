#!/usr/bin/env bash
# Install the one dependency this repo does not track: dependencies/fpex/model/bf16_exp_model.py, the bit-exact BF16
# exp model of the fpEX RTL that funct_models_vector (lane_boxes/exp.py, torch_port/luts.py) loads. fpEX has no
# license file, so it is fetched rather than vendored.
#   scripts/fetch_fpex_model.sh          download it from github.com/Sh-Anand/fpEX at ab0cf6f (the Atlas RTL's pin)
#   scripts/fetch_fpex_model.sh FILE     copy FILE instead (e.g. another checkout's copy)
# Either way the file must have the sha256 below, the one every executor result so far was produced with.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SHA=384a3c07f1a01b4517d22f120403445417f3ca0b96ca79632404ee956c4991c1
URL=https://raw.githubusercontent.com/Sh-Anand/fpEX/ab0cf6f5b0690538f9ebb1d6af46f7caf97837d4/model/bf16_exp_model.py
DST="$REPO/dependencies/fpex/model/bf16_exp_model.py"
have() { [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$SHA" ]; }
if have "$DST"; then echo "$DST present, sha256 ok"; exit 0; fi
[ -e "$DST" ] && { echo "$DST exists with a different sha256: not overwritten" >&2; exit 3; }
mkdir -p "$(dirname "$DST")"
TMP="$(mktemp "$DST.XXXXXX")"; trap 'rm -f "$TMP"' EXIT
if [ $# -gt 0 ]; then cp "$1" "$TMP"; else curl -fsSL "$URL" -o "$TMP"; fi
have "$TMP" || { echo "sha256 $(sha256sum "$TMP" | cut -d' ' -f1) != $SHA (${1:-$URL}): not installed" >&2; exit 4; }
chmod 644 "$TMP"; mv "$TMP" "$DST"; trap - EXIT
echo "installed $DST (sha256 ok, from ${1:-$URL})"
