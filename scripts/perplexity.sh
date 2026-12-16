#!/usr/bin/env bash
# C4 perplexity at every pruning level (see config.sh), all in one Modal call so the model is loaded once.
# Writes data_analysis/results/$MODEL/perplexity_c4.csv (results/${MODEL}_rev/ with REVERSE=1), where
# compare_prunings.r reads it.
# The unpruned model is not evaluated; to include it in the CSV pass EXTRA_KEPT=128 (Qwen) or EXTRA_KEPT=64
# (Ernie, DeepSeek).
#
# Usage: MODEL=ernie REVERSE=1 scripts/perplexity.sh [extra perplexity.py args, e.g. --no-wandb]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

levels=("${EXPERTS_KEPT[@]}" ${EXTRA_KEPT:-})
kept_csv=$(IFS=,; echo "${levels[*]}")
mkdir -p "$LOG_DIR"

cmd=(uv run perplexity.py
  --model "$MODEL_ID"
  --experts-kept "$kept_csv"
  --n-samples "${N_SAMPLES:-256}"
  --importance "$IMPORTANCE"
  --importance-file "$IMPORTANCE_FILE"
  "${REVERSE_FLAG[@]}"
  "$@")
echo ">>> ${cmd[*]}"
if [[ "$DRY_RUN" == 1 ]]; then exit 0; fi
"${cmd[@]}" 2>&1 | tee "$LOG_DIR/perplexity.log"
