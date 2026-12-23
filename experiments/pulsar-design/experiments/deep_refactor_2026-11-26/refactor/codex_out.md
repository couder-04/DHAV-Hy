**151 checks passed, 0 failed**, matching the reference counts of 75 + 14 + 14 + 12 + 17 + 19. The aggregate runner exited 0. [Test log](/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/refactor/run1.log)

- The dry run printed `E2E OK` and `LOADER PATH OK`. The CPU screen completed both runs on the synthetic pack.
- All five scheduler test commands passed and wrote separate logs. The isolated `python -I` check found both installed packages.
- All 13 cluster scripts passed `bash -n`. Their scheduler directives match the reference.

**Files changed**

- Added [README.md](${PULSAR_LOCAL}/deep/README.md), [.gitignore](${PULSAR_LOCAL}/deep/.gitignore), and [tests/run_all.py](${PULSAR_LOCAL}/deep/tests/run_all.py).
- Updated entry points and path references in `deep/s1`, `deep/s2`, `deep/data`, `deep/training`, and the existing test modules.
- Updated `param/{fetch,fetch_drivers}.sh`, `param/{full,s2_node,smoke,train}.sbatch`, the six Garuda shell and PBS scripts, and `kaggle/{make_sessions,run}.py`.

The legacy-name scan found only `test_s2data` and `test_s2job`, retained as the requested test module names and scheduler suite IDs. The sole `sys.path.insert` is the collector’s external driver-scripts path.

No refactor failures remain. Live cluster execution is unverified. Verification used synthetic data, and the repository still has no commits.