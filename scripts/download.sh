#!/usr/bin/env bash
# Downloads the attention datasets of every pruning level (see config.sh) to data/$MODEL/{local prefix}{experts kept},
# where compare_prunings.r looks for them.
#
# Usage: MODEL=ernie REVERSE=1 scripts/download.sh     (DRY_RUN=1 to only print the commands)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

for kept in "${EXPERTS_KEPT[@]}"; do
  run_cmd hf download --repo-type dataset --local-dir "$DATA_DIR/${LOCAL_PREFIX}${kept}" "${REPO_PREFIX}_${kept}"
done
