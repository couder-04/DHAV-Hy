# Working in deep

Read and follow [Do Not Sabotage ML Research](DO_NOT_SABOTAGE.md) at the start of each task.
Read [STYLE.md](STYLE.md) before code changes and use [README.md](README.md) for repo commands.
For pipeline work, read the current implementation handoff at
`../pulsar-design-wt/design/handoff/IMPLEMENTER.md` and record handoff results in its sibling
`REPORTS.md` as directed. If the handoff is unavailable, continue work that can be verified from the
user's brief and flag any decision that depends on it.

Follow the user's current scope. Preserve existing work, experiment controls, and the sealed test
set. Verify changes through the normal entry point and report failed or skipped checks alongside
passing checks. Use scratch directories for test outputs. Commit only when the user asks.
