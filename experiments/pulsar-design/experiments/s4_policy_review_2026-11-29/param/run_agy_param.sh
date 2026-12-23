#!/bin/bash
# Runs the three param-run reviews on agy (neon) in parallel and waits for all.
R=${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s4_policy_review_2026-11-29/param
cd "$R"
for tag in t18-sf t18-rc own_param; do
  ( bili antigravity -- -p "$(cat pack_$tag.md)" --model gemini-4-neon-high < /dev/null > agy_$tag.md 2> agy_$tag.log
    echo "=== $tag done rc=$? $(wc -l < agy_$tag.md) lines $(date +%H:%M)" ) &
done
wait
