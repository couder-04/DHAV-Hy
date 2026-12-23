#!/bin/bash
L=${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s4_policy_review_2026-11-29/literature
cd "$L"
bili codex -- --search exec -s read-only --skip-git-repo-check -o codex_lit.md - < prompt_lit_codex.md > codex_lit.log 2>&1
echo "codex lit done rc=$? $(wc -l < codex_lit.md) lines"
