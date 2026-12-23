#!/usr/bin/env bash
# Codex step s0-fix, then step s1, in the deep repo (write mode, no commits). One log per step.
O=/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/oop
mkdir -p "$O/s0fix" "$O/s1"
cd ${PULSAR_LOCAL}/deep || exit 1
for step in s0_fix s1; do
    bili codex -- exec -s workspace-write --skip-git-repo-check -C ${PULSAR_LOCAL}/deep \
        --add-dir /tmp/claude-1000 -o "$O/${step}_out.md" - < "$O/step_${step}.md" 2>&1 | tee "$O/${step}_log.txt"
    status=${PIPESTATUS[0]}
    echo "CODEX ${step} EXIT ${status}" | tee -a "$O/${step}_log.txt"
    if [ "$status" -ne 0 ]; then echo "stopping: ${step} failed"; exit "$status"; fi
done
echo "CODEX S0FIX_S1 ALL DONE"
