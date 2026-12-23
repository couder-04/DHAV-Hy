#!/usr/bin/env bash
# The checks still to run, for when the OpenRouter daily free-model quota is
# available (it resets at 00:00 UTC). Waits for the quota if it is used up,
# then runs, in order:
#   1. qualify.py on each real model behind the tiers, one by one
#   2. long-context checks: big_prompt and recall_mid on t-code and t-long,
#      then 200K tokens on t-long and 400K on the 512K model
#   3. golden.sh (all tasks)
#
#   harness/pending-checks.sh            # all of it, ~150 requests plus golden
#   SKIP_GOLDEN=1 harness/pending-checks.sh
#
# Needs the public gateway running. Keep the machine awake and plugged in;
# waiting for the reset can take hours. Output: harness/results/pending-<time>/.
# Afterwards: reorder the tier deployments in litellm/config.public.yaml by
# the per-model scores (most reliable gets order: 1), restart the gateway,
# and run one parallel-worktree task (see README, "Still to run").
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/harness/results/pending-$(date -u +%Y-%m-%dT%H%M%SZ)"
mkdir -p "$OUT"
log() { echo "$(date '+%H:%M:%S') $*" | tee -a "$OUT/progress.log"; }
KEY="${LITELLM_MASTER_KEY:-$(grep '^LITELLM_MASTER_KEY=' "$HOME/.config/claude-supervisor-router/gateway.env" | cut -d= -f2-)}"

# Every model the public config lists for a tier.
# OpenRouter models only; for every pool use: scripts/pools.py --probe
MODELS=$(grep -E '^[[:space:]]+model: openrouter/.+:free' "$REPO/litellm/config.public.yaml" |
  sed -E 's/^[[:space:]]*model:[[:space:]]*//' | sort -u)

probe() {
  local model
  model="$(echo "$MODELS" | head -1)"
  curl -s --max-time 120 http://127.0.0.1:4000/v1/messages -H "x-api-key: $KEY" \
    -H "anthropic-version: 2023-06-01" -H "content-type: application/json" \
    -d "{\"model\":\"$model\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}]}" |
    python3 -c "import sys,json; d=json.load(sys.stdin); sys.exit(0 if d.get('content') else 1)" 2>/dev/null
}

curl -s --max-time 5 http://127.0.0.1:4000/health/liveliness >/dev/null ||
  { echo "pending-checks: the public gateway is not running (scripts/start-gateway.sh public)" >&2; exit 1; }

log "checking the quota"
until probe; do log "daily cap still in force; next try in 10 minutes"; sleep 600; done
log "quota available"

cd "$REPO" || exit 1
log "1/3 per-model qualify: $(echo "$MODELS" | wc -l | tr -d ' ') models"
# shellcheck disable=SC2086
python3 harness/qualify.py --models $MODELS \
  --checks tool_roundtrip stream_tool parallel_tools delegation 2>&1 | tee "$OUT/qualify-models.txt"

log "2/3 long-context checks"
python3 harness/qualify.py --models t-code t-long --checks big_prompt recall_mid 2>&1 | tee "$OUT/long-30k-60k.txt"
python3 harness/qualify.py --models t-long --checks big_prompt --big-tokens 200000 --timeout 600 2>&1 | tee "$OUT/long-200k.txt"
python3 harness/qualify.py --models "openrouter/dots-studio/dots-3-note-preview:free" --checks big_prompt \
  --big-tokens 400000 --timeout 900 2>&1 | tee "$OUT/long-400k.txt"

if [ -z "${SKIP_GOLDEN:-}" ]; then
  log "3/3 golden tasks"
  harness/golden.sh 2>&1 | tee "$OUT/golden.txt"
fi

log "done. Route summary for today:"
python3 scripts/route-stats.py 2>&1 | tee "$OUT/route-stats.txt"
log "results in $OUT"
