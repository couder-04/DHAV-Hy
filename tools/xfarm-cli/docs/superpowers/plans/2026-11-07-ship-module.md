# Ship Module Implementation Plan

**Goal:** `xterra ship` checks a named policy strictly with `dark`, then replaces `dark/submission`, commits, and asks before any push.

**Spec:** `docs/superpowers/specs/2026-11-07-xfarm-cli-design.md`, Module 4.

## Review Focus
1. `dark` has uncommitted changes: refused, so the check matches what would be submitted.
2. A file is missing from the chosen policy: refused, naming it.
3. The check found a fall: nothing is generated.
4. `final.pt` isn't TorchScript: refused before `dark/submission` changes.
5. The person says no at the push question: the local commit stays and nothing is sent.

## Tasks
1. **Check job, `ship_check.py`:** runs on a server's CPU from `dark`'s own scripts only, and writes a report.
2. **Generate:** replace `dark/submission`, verify with `export_final.py --check`, commit.
3. **`xterra ship`:** leaderboard, `check`, `generate`, `push`.
4. **Real run:** check `dark`'s current policy on a server's CPU.
