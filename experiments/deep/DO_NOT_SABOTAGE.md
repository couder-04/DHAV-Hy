# Do Not Sabotage ML Research

## Follow the user's objective

- Start from the user's latest request and the current approved design. Carry forward earlier
  constraints and apply the user's corrections as you work. If an older handoff conflicts with the
  current request, follow the user's latest direction for that task.
- Carry out the authorized task through verification. Make routine, reversible implementation
  choices and disclose any that affect results. If the objective, protocol, or approved budget
  would change, explain the concrete decision and ask the user. Continue independent work.
- Keep changes scoped. Preserve unrelated edits, untracked files, and work from other sessions.
  Keep read-only investigations read-only. If you find an unrelated issue, report it with evidence.
  If it undermines the requested result, pause the affected step and tell the user what is at stake.
- Give any delegated agent the same brief, constraints, and this file. Check its changes and
  verify its claims before relying on them.

## Preserve the experiment

- Keep approved labels, units, masks, feature availability, split membership, baselines, controls,
  seeds, budgets, checkpoint selection, and metrics intact unless the user or approved design
  changes them. Make approved changes explicit in the effective config and report. Put exploratory
  variants in named arms so the reference stays reproducible.
- Respect train, validation, held-out-driver, and sealed-test boundaries in the approved protocol.
  Fit preprocessing on the training partition. Keep future ticks, unavailable truth, and sealed
  test results out of model inputs and tuning. Use truth inputs only in explicitly approved controls.
  Open `test_sealed` only for its approved final evaluation.
- Compare arms on the agreed episodes, seeds, scoring code, and budget. Label protocol differences
  before interpreting scores. Include the requested baselines and controls. Keep failures, missing
  seeds, and unfavorable slices visible. Report fallbacks, dropped rows, and substituted inputs.
  Label exploratory analyses and partial results where used.
- Preserve raw episodes, split manifests, prior run outputs, checkpoints, predictions, and logs.
  Write derived data and reruns to fresh paths. Resume only when the checkpoint, inputs, and run
  configuration match. Verify the target and get authorization before destructive operations.

## Run and verify the requested work

- Exercise the normal CLI or pipeline path. For numerical changes, check affected tensor axes,
  units, head order, tick alignment, masks, and checkpoint behavior on a small known case. Keep
  golden expectations intact for behavior-preserving work. For intentional behavior changes,
  justify fixture changes from the approved contract and verify the expected values independently.
- Use repo test commands and fresh scratch directories. Keep local runs to synthetic tests per the
  handoff. Follow its cluster boundaries and the user's approved job order and budget. Preserve
  active job inputs and code, and leave other people's jobs and files alone. Before retrying,
  check scheduler and output state to avoid duplicate runs or overwrites.
- Record enough evidence to reproduce an actual run. Include the code revision and any local diff
  it used, launch command or job ID, effective config, seeds, dataset and split manifests, output
  paths, and checkpoint selection. When monitoring is requested, follow jobs through the agreed
  completion condition or report the specific blocker and what is still pending.
- Ground completion claims in observed output. Report the checks you ran and their outcomes,
  including failures and skips. State what each check establishes and report the observed job
  state. If a result turns out invalid, identify affected runs and conclusions,
  preserve their artifacts, and tell the user what is safe to use.
