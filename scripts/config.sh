# Shared settings for get_attention.sh, perplexity.sh and download.sh; sourced, not run.
#   MODEL=qwen|ernie|deepseek   (default qwen)
#   REVERSE=0|1         prune the most important experts first (default 0)
#   EXPERTS_KEPT="..."  override the pruning levels (experts kept per MoE layer)
#   DRY_RUN=1           only print the commands
# The unpruned run is not part of the levels: it does not depend on the pruning, so it is reused.
# Paths are relative to the repo root (the scripts cd there).
MODEL="${MODEL:-deepseek}"
REVERSE="${REVERSE:-0}"
DRY_RUN="${DRY_RUN:-0}"
HF_USER="${HF_USER:-SzymonKozl}"
FILE="${FILE:-data/romeo_juliet_en.txt}"
IMPORTANCE="${IMPORTANCE:-prob}"

case "$MODEL" in
  qwen)
    MODEL_ID="Qwen/Qwen3-30B-A3B-FP8"
    TOTAL_EXPERTS=128
    DEFAULT_LEVELS="16 32 48 64 80 96 112"
    REPO_BASE="$HF_USER/romeo_juliet_en"
    FWD_LOCAL_PREFIX="rj_c4prob_"
    DEFAULT_IMPORTANCE_FILE="expert_importance.json"
    # Qwen3 native context; attention is causal, so truncating does not change the scores of the kept tokens
    MAX_TOKENS="${MAX_TOKENS-32768}"
    ;;
  ernie)
    MODEL_ID="baidu/ERNIE-4.5-21B-A3B-PT"
    TOTAL_EXPERTS=64
    DEFAULT_LEVELS="8 16 24 32 40 48 56"
    REPO_BASE="$HF_USER/ernie_romeo_juliet_en"
    FWD_LOCAL_PREFIX="rj_"
    DEFAULT_IMPORTANCE_FILE="expert_importance_ernie.json"
    MAX_TOKENS="${MAX_TOKENS-}" # whole text fits in the native context
    ;;
  deepseek)
    MODEL_ID="deepseek-ai/DeepSeek-V2-Lite"
    TOTAL_EXPERTS=64
    DEFAULT_LEVELS="8 16 24 32 40 48 56"
    REPO_BASE="$HF_USER/deepseek_romeo_juliet_en"
    FWD_LOCAL_PREFIX="rj_c4prob_"
    DEFAULT_IMPORTANCE_FILE="expert_importance_deepseek.json"
    # DeepSeek-V2-Lite native context (config allows 163,840 through YaRN); attention is causal, so truncating
    # does not change the scores of the kept tokens
    MAX_TOKENS="${MAX_TOKENS-32768}"
    ;;
  *)
    echo "unknown MODEL=$MODEL (expected qwen, ernie or deepseek)" >&2
    exit 1
    ;;
esac

EXPERTS_KEPT=(${EXPERTS_KEPT:-$DEFAULT_LEVELS})
# same importance (and its cache) in both orders: only the ranking is reversed
IMPORTANCE_FILE="${IMPORTANCE_FILE:-$DEFAULT_IMPORTANCE_FILE}"

if [[ "$REVERSE" == 1 ]]; then
  REPO_PREFIX="${REPO_BASE}_c4probrev"
  LOCAL_PREFIX="rj_c4probrev_"
  REVERSE_FLAG=(--reverse-pruning)
  RUN_TAG="${MODEL}_rev"
else
  REPO_PREFIX="${REPO_BASE}_c4prob"
  LOCAL_PREFIX="$FWD_LOCAL_PREFIX"
  REVERSE_FLAG=()
  RUN_TAG="$MODEL"
fi
DATA_DIR="data/$MODEL"
LOG_DIR="${LOG_DIR:-logs/$RUN_TAG}"

for kept in "${EXPERTS_KEPT[@]}"; do
  if (( kept <= 0 || kept >= TOTAL_EXPERTS )); then
    echo "experts kept must be in (0, $TOTAL_EXPERTS), got $kept (the unpruned model is reused, not rerun)" >&2
    exit 1
  fi
done

# prints the command, runs it unless DRY_RUN=1
run_cmd() {
  echo ">>> $*"
  if [[ "$DRY_RUN" != 1 ]]; then "$@"; fi
}
