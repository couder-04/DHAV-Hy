#!/bin/bash
# Usage: run_codex.sh repo1 repo2 ...  (runs Codex read-only reviews one after another)
R=${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s4_policy_review_2026-11-29
C=/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/71e0c988-4538-476d-a72b-540b5220987d/scratchpad/s4_clean
for repo in "$@"; do
  echo "=== $repo $(date +%H:%M)"
  bili codex -- exec -s read-only --skip-git-repo-check -C "$C/$repo" -o "$R/codex/$repo.md" - < "$R/prompts/$repo.md" > "$R/codex/$repo.log" 2>&1
  echo "=== $repo done rc=$? $(date +%H:%M) $(wc -l < "$R/codex/$repo.md" 2>/dev/null) lines"
done
