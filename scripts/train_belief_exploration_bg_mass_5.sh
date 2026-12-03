#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

steps="${1:-10000000}"
out="${2:-runs/belief_exploration_bg_mass_5}"
config="$(mktemp "${TMPDIR:-/tmp}/belief_exploration_bg_mass_5.XXXXXX.json")"
trap 'rm -f "$config"' EXIT

"${PYTHON_BIN:-python}" - "$config" <<'PY'
import json
import sys

with open("configs/belief_exploration.json", encoding="utf-8") as handle:
    config = json.load(handle)
config["belief_background_mass"] = 5.0
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
    handle.write("\n")
PY

CONFIG="$config" bash scripts/train_belief_exploration.sh "$steps" "$out"
