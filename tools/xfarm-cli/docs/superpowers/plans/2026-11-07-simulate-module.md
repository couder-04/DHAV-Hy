# Simulate Module Implementation Plan

**Goal:** `xterra simulate` smoke tests a policy on CPU, copies it to the Pi over SSH, then runs it on the Pi, with MuJoCo and live frames on the laptop and a USB gamepad on the Pi, ending in PASS or FAIL.

**Spec:** `docs/superpowers/specs/2026-11-07-xfarm-cli-design.md`, Module 3.

## Review Focus
1. The smoke test fails: nothing is sent to the Pi.
2. The copied file's checksum differs: FAIL, naming the file.
3. The Pi can't load the policy, or has no gamepad: FAIL with the Pi's own message.
4. The network drops mid-run: FAIL, not a hang.
5. Wi-Fi is slow: no effect on the result, because physics waits for each action and only the Pi's own compute time counts.

## Tasks
1. **`pi_agent.py`:** self-contained, for the Pi: policy, gamepad, network.
2. **`pi_client.py`:** laptop: physics, frames, and the PASS or FAIL rules.
3. **`xterra simulate`:** smoke test, SSH copy, checksum, start, run.
4. **Real loop:** `dark`'s policy over a real local connection, as there's no Pi here.
