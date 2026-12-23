# S4-0 policy reviews, 29 Nov 2026 — index and common findings

| Repo | Owner | Review | Reviewer |
|---|---|---|---|
| hybrid_gait | Ajhithesh | codex/hybrid_gait.md | Codex |
| stable_mk7 | Deepak | codex/stable_mk7.md | Codex |
| deepak_HIM-PPO | Deepak | claude/deepak_HIM-PPO.md | Claude |
| s2r_beta8, s2r_main | Sai | claude/s2r_beta8.md, claude/s2r_main.md | Claude |
| stage2-policy, saipipeline1, quadruped-1106-submission | Sai | claude/*.md | Claude |
| RMA, sim2real-policy, thou_shall_move_laterally | Rudraneel | claude/*.md | Claude |
| part_train, train_fast | Parth | claude/*.md | Claude |
| dark_62d9c6a (21 Nov submission) | team lead | claude/dark_62d9c6a.md | Claude |
| param runs t18 + own PARAM | team | param/t18_why.md, param/own_param_summary.md, param/agy_*.md | design session + agy |
| literature | - | literature/claude_lit.md (Q1-Q11), literature/agy_lit.md | Claude helper, agy |
Not reviewed: thou-shall-climb / -not-drift / -not-fall (nime-chronicles; owner not confirmed).

## Problems found in several policies (cross-cutting)
1. No reset between rollouts (the evaluator loads once): HIM-PPO, part_train (next run starts at 1.15 m/s ref),
   train_fast (7.95 m/s ref); RMA-line reset detector needs bit-identical frames.
2. Gains differ from the organiser values (rule: do not change gains): dark deploy.yaml kd 1.15/0.2/0.05/0.9 vs
   1.0/1.0/1.0/0.5 (verified); 1106 wheel kd 0.6; s2r main / beta8 dash path acts like kp 44.8-50.6.
3. Not reproducible from the repo (rule): trainer, exporter or warm-start missing in hybrid_gait, stable_mk7, beta8,
   s2r_main, HIM-PPO, stage2-policy, RMA line, dark, 1106.
4. Gait phase computed as f(cmd) x t (jumps when the stick moves): RMA, sim2real-policy, lateral.
5. Train / deploy mismatch: last-action fed back differently (sim2real-policy); heading hold on at deploy, off in
   training (part_train); hard-coded wheel kd 0.5 in limiters.
6. Robustness switched off or below the rules in training: saipipeline1 (push 0-1 N, payload 0, no delay), t18 push
   kick 0.6 m/s, many with no 10 kg payload; knee / leg hits not punished (saipipeline1, 1106).
7. Claims without logs: most READMEs; the honest ones: train_fast, part_train (partly).
