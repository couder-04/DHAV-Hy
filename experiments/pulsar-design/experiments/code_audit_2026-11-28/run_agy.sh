#!/usr/bin/env bash
# agy neon audit chunks through bili, 4 at a time; agy resolved to ~/.gemini/bin/agy (the snap copy is blocked by AppArmor).
cd ${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/code_audit_2026-11-28 && mkdir -p out
ls prompts | xargs -P 4 -I{} sh -c 'PATH=${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/code_audit_2026-11-28/bin:$PATH bili antigravity -- -p "$(cat prompts/{})" --model gemini-4-neon-high < /dev/null > out/{} 2> out/{}.log; echo "{} exit $? size $(wc -c < out/{}) $(date +%T)"'
echo ALL DONE
