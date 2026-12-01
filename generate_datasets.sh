#!/usr/bin/env bash
# Generates attention datasets on HF for models with importance-pruned experts.
# Repos: ${REPO_PREFIX}_{experts kept}. The unpruned model (128 experts) does not depend on the pruning method,
# so it is not regenerated (SzymonKozl/romeo_juliet_en).
#
# The first pruned run computes expert importance on C4 and caches it in $IMPORTANCE_FILE; it runs alone, the rest
# reuse the cache (same ranking => nested pruned sets). Set PARALLEL=1 to run the rest concurrently on Modal.
#
# Usage: ./generate_datasets.sh            (DRY_RUN=1 to only print the commands)
set -euo pipefail
cd "$(dirname "$0")"

REPO_PREFIX="${REPO_PREFIX:-SzymonKozl/romeo_juliet_en_c4prob}"
FILE="${FILE:-data/romeo_juliet_en.txt}"
IMPORTANCE="${IMPORTANCE:-prob}"
IMPORTANCE_FILE="${IMPORTANCE_FILE:-expert_importance.json}"
# attention is causal, so truncating to the native context does not change the scores of the kept tokens
MAX_TOKENS="${MAX_TOKENS:-32768}"
EXPERTS_KEPT=(${EXPERTS_KEPT:-16 32 48 64 80 96 112})
TOTAL_EXPERTS=128
PARALLEL="${PARALLEL:-0}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="${LOG_DIR:-logs}"

mkdir -p "$LOG_DIR"

run() {
  local kept=$1
  local cmd=(uv run attention_topk.py
    --repo "${REPO_PREFIX}_${kept}"
    --file "$FILE"
    --top-k 1000 --top-p 0.5 --layers all
    --max-tokens "$MAX_TOKENS"
    --experts-to-prune $((TOTAL_EXPERTS - kept))
    --importance "$IMPORTANCE"
    --importance-file "$IMPORTANCE_FILE")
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

echo "done. download with e.g.:"
for kept in "${EXPERTS_KEPT[@]}"; do
  echo "  hf download --repo-type dataset --local-dir data/rj_c4prob_${kept} ${REPO_PREFIX}_${kept}"
done
