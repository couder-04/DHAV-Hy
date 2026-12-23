# Train Module Implementation Plan

**Goal:** `xterra train` takes a filled-in card to a named GPU job with a finish-time estimate, and keeps logs, graphs, docs and checkpoints.

**Spec:** `docs/superpowers/specs/2026-11-07-xfarm-cli-design.md`, Module 2.

## Review Focus
1. An incomplete card: refused before a job exists, listing everything missing.
2. Nothing free: the estimate includes the queue and says it's waiting.
3. A course with no matching training terrain (marble's friction): said plainly, not silently dropped.
4. A resume file that doesn't exist: refused before training starts.
5. Comparing runs where one has no metrics: says which.

## Tasks
1. **Time model and estimates:** seconds per iteration from `templates/defaults.yaml`, and queue wait from the published board.
2. **Job bundle:** the experiment, a small config and a wrapper that keeps the exported policy and checkpoint.
3. **`xterra train new|card|terrains|run|compare`.**
4. **Resume, warm start, and courses as training terrains** in `xfarm`.
5. **Real run:** a short real training on a GPU through the whole route.
