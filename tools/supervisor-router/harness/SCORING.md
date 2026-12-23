# Reading the harness

Two layers. `qualify.py` is cheap and tells you whether a model can speak
Claude Code's protocol at all. `golden.sh` is expensive and tells you whether
the whole setup finishes real tasks.

## Layer 1: `qualify.py`

| Check | Weight | What it proves | If it fails |
|---|---|---|---|
| `tool_roundtrip` | 3 | Calls a tool with valid JSON arguments and uses the result | Unusable for any tier |
| `stream_tool` | 3 | Tool calls survive streaming, which is how Claude Code always calls | Unusable for any tier |
| `big_prompt` | 2 | Accepts a 30K-token request and reads it | Token-per-minute cap is too low for Claude Code |
| `delegation` | 2 | Picks the right subagent, and does a trivial task itself | Do not use as the supervisor (`ANTHROPIC_MODEL`) |
| `parallel_tools` | 1 | Makes two tool calls in one turn | Usable, but slower and uses more requests |
| `recall_mid` | 1 | Finds a fact in the middle of a 60K-token prompt | Keep it off `t-long` and off review work |

`pass` scores 1, `partial` 0.5, `fail` and `error` 0. The score is the
weighted average.

### Binding rules

- **Any tier:** `tool_roundtrip`, `stream_tool` and `big_prompt` must pass.
  A model that fails one of these is out, whatever its score.
- **`t-code`:** highest score among models that pass the three above.
- **`t-reason`:** must also pass `recall_mid`.
- **`t-long`:** must pass `recall_mid` at a size you actually need. Re-run
  with `--recall-tokens 200000` (or more) before trusting it for big inputs.
  Usable context is the smaller of the model's window and the provider's
  tokens-per-minute cap.
- **Supervisor (`ANTHROPIC_MODEL`):** the tier whose model passes
  `delegation`. If none passes, keep flows short and expect to steer by hand.
- An `error` on every check usually means the model ID is gone. Remove it
  from `litellm/config.public.yaml`.

One run is one sample. Before replacing a model, run it twice.

## Layer 2: `golden.sh`

Five small tasks in `golden-tasks/`, each with a `check.sh` that decides
pass or fail mechanically:

| Task | Kind | Passes when |
|---|---|---|
| `01-fix-failing-test` | bug fix | tests pass and the test file is unchanged |
| `02-small-refactor` | refactor | tests pass and the shared helper exists |
| `03-bug-diagnosis` | diagnosis only | the answer names the faulty function and no file changed |
| `04-add-feature` | feature | a hidden test suite passes |
| `05-multi-file-rename` | rename | tests pass and the old name is gone everywhere |

Record per task: pass or fail, number of turns and wall time. `golden.sh`
writes them to `results/golden-<timestamp>.json`.

### Using the numbers

- **Baseline first.** Run the five tasks with the 8 core agents before adding
  anything. Save the result.
- **One change at a time.** After adding an agent, an MCP server or a new
  model, run again. Keep the change only if no task that passed now fails
  and the turn count has not grown by more than about a quarter.
- **Expect noise.** Free models vary run to run. A single failure is a
  reason to run again, not yet a regression.

A full `golden.sh` run can use 100 or more requests. On a 50-requests-a-day
OpenRouter account that is more than a day's allowance; run one task at a
time with `golden.sh 01-fix-failing-test`.
