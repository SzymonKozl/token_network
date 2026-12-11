#!/usr/bin/env bash
# Attention datasets on HF for every pruning level: ${REPO_PREFIX}_{experts kept} (see config.sh).
#
# The first pruned run computes expert importance on C4 and caches it in $IMPORTANCE_FILE; it runs alone, the rest
# reuse the cache (same ranking => nested pruned sets). Set PARALLEL=1 to run the rest concurrently on Modal.
#
# Usage: MODEL=ernie REVERSE=1 scripts/get_attention.sh     (DRY_RUN=1 to only print the commands)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

PARALLEL="${PARALLEL:-0}"
mkdir -p "$LOG_DIR"

run() {
  local kept=$1
  local cmd=(uv run attention_topk.py
    --model "$MODEL_ID"
    --repo "${REPO_PREFIX}_${kept}"
    --file "$FILE"
    --top-k 1000 --top-p 0.5 --layers all
    --experts-to-prune $((TOTAL_EXPERTS - kept))
    --importance "$IMPORTANCE"
    --importance-file "$IMPORTANCE_FILE"
    "${REVERSE_FLAG[@]}")
  if [[ -n "$MAX_TOKENS" ]]; then cmd+=(--max-tokens "$MAX_TOKENS"); fi
  echo ">>> ${cmd[*]}"
  if [[ "$DRY_RUN" == 1 ]]; then return 0; fi
  "${cmd[@]}" 2>&1 | tee "$LOG_DIR/${kept}.log"
}

first="${EXPERTS_KEPT[0]}"
rest=("${EXPERTS_KEPT[@]:1}")

if [[ ! -f "$IMPORTANCE_FILE" ]]; then
  echo "no $IMPORTANCE_FILE yet: running $first experts alone to compute it"
  run "$first"
  rest_to_run=("${rest[@]}")
else
  rest_to_run=("${EXPERTS_KEPT[@]}")
fi

if [[ "$PARALLEL" == 1 && "$DRY_RUN" != 1 ]]; then
  pids=()
  for kept in "${rest_to_run[@]}"; do
    run "$kept" > /dev/null &
    pids+=($!)
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if [[ $failed == 1 ]]; then echo "some runs failed, see $LOG_DIR/"; exit 1; fi
else
  for kept in "${rest_to_run[@]}"; do run "$kept"; done
fi

echo "done. download with: MODEL=$MODEL REVERSE=$REVERSE scripts/download.sh"
