Repo: ${PULSAR_LOCAL}/deep (local, no commits; never commit). Python: ${PULSAR_LOCAL}/deep/.venv/bin/python.
Task: write param/s2_screen.sbatch: the PARAM (param_iuac: 1 node, 2x A100 80 GB, all CPUs) job for the screen
job `python -m deep.training.job.screen --pack DIR --split split.json --out DIR [--config base.json] [--arms ...]
[--seeds 3] [--updates N] [--devices cuda:0,cuda:1] [--per-device K]` (read deep/training/job/screen.py first).
Copy the header and setup style of param/s2_node.sbatch exactly (SBATCH lines without inline comments, --exclusive,
--mem=0, --gres=gpu:2, time 06:00:00, --signal=B:TERM@900, job name pulsar_s2_screen, the account note, SRC made
absolute, PYTHONPATH export, PY env check that exits on failure, nvidia-smi check that both GPUs are visible,
mkdir OUT || exit 1, the log lines with date). Required env: SRC, PACK, SPLIT, OUT. Optional: CONFIG, ARMS, SEEDS (default 3),
UPDATES, PER_DEVICE (default 1). Devices: cuda:0,cuda:1. Run the python in the background and forward TERM to it
(same pattern as s2_node.sbatch), print the exit code and where screen_summary.json is.
Also: a usage line at the top. Then check: bash -n; and run the same python command locally on CPU on fake data to
prove the arguments are right: build the fake pack with `from tests.data import test_s2data as TS; f = TS.build(<dir>)`
(gives f["pack"], f["split"]), then run screen with --devices cpu --arms mlp5,tcn --seeds 1 --updates 4. Scratch dir:
/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/refactor/screen_dry
Add one line about it to README.md (how to submit). Touch nothing else. Report: the file, the dry-run output line, any problem.
