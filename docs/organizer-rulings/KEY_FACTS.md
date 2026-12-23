# Aerofreak — key hardware / eval / ops facts

Extracted from `aerofreak_all_2026-12-05.pdf` (organizer Discord capture). Training-only tips omitted.

## Hardware / plant
- Speed–torque curve (dyno, drive side), `0 ≤ ω ≤ 24.3` rad/s:
  `τ(ω) = min( 38.71 ,  53.34 − 0.9759·ω − 0.04997·ω² )`
- That curve is used in evaluation; braking side has no experimental data — flip motor / use theory.
- Final eval will lock: actuator blocks, effort limit, wheel-vel clip, `policy_dt`.
- Organizer baseline gains mentioned: **kp 40, kd 1** (stiffness/damping tied to how policy was trained).
- Policy outputs are **not** clipped; joint-limit / self-collision / fall ⇒ fail in his checks.
- Real-robot joint-limit behavior: safety can derate when a joint hits its limit.
- **3 Dec hardware change:** vary max wheel speed (**actual, not no-load**) between **33 and 35 rad/s**.
- URDF was wrong (organizer: “URDF is wrong / my bad”, 18 Nov).
- Wheel motor model: not available (2 Dec).
- Actuators cannot hold arbitrary torque continuously (30 Nov).
- Private-thread feedback (5709): cannot stand on **25°** ramp; improve with 25° standing / low-speed commands; payload / self-contact notes in same write-up.

## Pi / runtime
- Board: **Raspberry Pi 4B**.
- Hard timing: policy step must finish within **0.02 s** for true **50 Hz** with other onboard work.
- RPi RAM limit; teams tried history length up to **50**.
- Organizer asked for measured RPi runtime and discussed missed control loops.

## Deploy / eval contract
- Pipeline: `.pt` + `deploy.yaml` → converted format; `agent.yaml` = sanity check.
- Keep architecture / `runner.py` matched to the `.pt`.
- TorchScript submissions; update the full fork codebase.
- `deploy.yaml`: correct max speed; **no privileged fields**; `num_one_step_obs` should be **60**.
- Public leaderboard = stability aid only, **not** final scoring; no sandbox env for that check; sim2real gap remains (esp. high-speed boundaries).
- Don’t overfit his limited intermediate evals.

## Ops / docs
- Channels: `#xterra_mp1` + thread `IIT_5709` (Mid_Prep).
- Fork and grant **Mehul0x** access (read access in some cases).
- Final report: research-paper style; Crisp / Concise / Clear; final PPT includes novelty.
- Failed-testcase feedback on private channel when available.

## Files in this folder
- `AEROFREAK_FILTERED.md` — full kept messages by category

The raw captures (`messages_by_category.json`, `raw_full_text.txt`) are kept locally and are not stored in this repository.
