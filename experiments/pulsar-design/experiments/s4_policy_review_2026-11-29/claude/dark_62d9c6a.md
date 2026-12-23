# Review: dark_62d9c6a (20/21 Nov submission, ranked 8th at 7.28 m/s)

Reviewer: Claude (Opus), read-only, 29 Nov 2026. No network. TorchScript was inspected with
`torch.jit.load` (read-only) from the `deep` venv. Paths are relative to the repo root.

Labels: **FACT** = seen in code, TorchScript or logs. **CLAIM** = only in a README or doc.
**GUESS** = my inference.

## 1. Summary

- FACT: `submission/final.pt` is one TorchScript `TerrainSwitch` module. It holds three networks: a
  fast MLP with a hand-written gait generator (`T24LungePolicy`), a lateral RMA net (`LatWrap`) and a
  stair MLP (`StairWrap`). A hand-written switch blends them. Total 997,472 parameters
  (TorchScript count). Built by `hybrid_gait/tactics/lateral_switch.py` and `hybrid_gait/tactics/stair_switch.py`.
- FACT: its sha256 `9ee5866b…` equals `hybrid_gait/candidates/F3v11_lat_stair_desc/final.pt` and matches
  `submission/MODEL_CARD.md:5`.
- CLAIM (`submission/MODEL_CARD.md:37-41`, `hybrid_gait/README.md:46-56`): 100 m in 15.92-16.26 s, peak
  7.51 m/s, 0 falls in 6 dashes, the 39-run battery, 78 pushes and 30 command switches.
- FACT: `hybrid_gait/results/verify_submission/verify_summary.json` backs these numbers. But it ran with
  declared vx_max 7.0 (`"declared_vx_max": 7.0`), while `submission/deploy.yaml:329` declares 7.5. Inside
  the file the command saturates at 6.8 m/s for any stick input of about 6.33 m/s or more (section 3), so the
  two should behave the same. That last point is a GUESS from the code, not tested.
- FACT: the code that trained the three deployed networks is not in the repo (`hybrid_gait/README.md:154`,
  `hybrid_gait/sim/local.env.example:7` "private training package"). The READMEs of `aux_ppo/`, `distill/` and
  `sprint_router/` say they describe `submission/final.pt`. They describe an older conv+GRU submission, not this one.
- FACT: the deploy file changes the leg and wheel damping away from the organiser values (section 8). This is the
  largest rule and sim-to-real risk.

## 2. Map of the repo

| Role | Files | Status |
|---|---|---|
| Builds deployed final.pt | `hybrid_gait/tactics/lateral_switch.py` (fast + lateral = `Combo`), `hybrid_gait/tactics/stair_switch.py` (adds stair = `TerrainSwitch`) | FACT: live. Commands at `hybrid_gait/README.md:121-124` |
| Builds the fast part | `hybrid_gait/scripts/export_t22.py` (`T22GaitPolicy`) | FACT: the T22 ancestor only. The deployed class is `T24LungePolicy` (lunge, abort, calm counters). No `lunge` string exists in any `.py` in the repo. **The deployed fast exporter is missing.** |
| Trains any deployed net | none | FACT: not in the repo. Needs `teacher_src/` and `TEACHER_PKG` (`export_t22.py:24-39`) |
| Evaluates | `hybrid_gait/sim/copykit/*.py`, `hybrid_gait/scripts/probe_stairs.py`, `probe_world.py`, `drive_world.py`, `scripts/eval_hs_dhav1w.sh` (organiser) | Skimmed. They wrap the organisers' simulator, which was removed from this copy |
| Results | `hybrid_gait/results/verify_submission/`, `results/tables/`, `results/raw/`, `RECORD_F3v7_F3v9.md` | Read the verify summary and the push file |
| Dead / old | `aux_ppo/` (MJX Aux-PPO; `checkpoints/model_1600.pt`, `ft_a_700.pt`), `distill/fast_aux/` (DAgger conv+GRU), `sprint_router/` (ES tuner, router), `hybrid_gait/tactics/handwritten_layer.py` (F3v7 era), `pulsar_loco/` + `scripts/` (organiser starter kit with team reward edits) | FACT: none of their classes appear in the deployed graph (no GRU in it) |

Checkpoints and TorchScripts:

| File | What | Deployed? |
|---|---|---|
| `submission/final.pt` | TerrainSwitch, 997,472 params | **yes** |
| `submission/final_weights.pt` | state dict of the whole module, 83 keys, 1,001,346 numbers (includes buffers) | copy of the deployed weights |
| `hybrid_gait/candidates/F3v11_lat_stair_desc/final.pt` | same sha256 as submission | same file |
| `candidates/F3v11_lat_stair`, `F3v11_lat`, `F3v9_lat`, `F3v9_vkp_w09`, `F3v7`, `F3v7_cap5` | earlier builds | no |
| `hybrid_gait/policies/fast/final.pt`, `lateral/final.pt`, `stair/final.pt` | the three parts alone | inputs to the build |
| `hybrid_gait/policies/stair/final_weights.pt` | rsl_rl checkpoint, iter 2300, actor 360 in, critic 414 in | source of the stair net |
| `aux_ppo/checkpoints/model_1600.pt`, `ft_a_700.pt` | Aux-PPO low-speed nets (494,405 numbers in model_1600) | no |

## 3. Deployed inference graph

All facts below are from the TorchScript code and attributes of `submission/final.pt`, cross-checked
with the builder source.

**Input.** 360 numbers. Term-major, 6 frames, oldest first (`submission/deploy.yaml:309-313`). Blocks
(`stair_switch.py:165`): command 0:18, gyro 18:36 (scale 0.25), gravity 36:54, joint pos rel 54:150, joint
vel 150:246 (scale 0.05), last action 246:342, pose command 342:360 (`deploy.yaml:246-305`). No
normaliser.

**Step 1: terrain probe** (`stair_switch.py:222-244`). Forward kinematics of each leg from the newest joint
angles plus `q0`, rotated by the newest gravity vector. Link lengths 0.25 and 0.2209 m, hip offsets
±0.2235 / ±0.0535 m. It gives `d_fr` = lowest front wheel minus lowest rear wheel, and `d_lr` = lowest left minus lowest right.

**Step 2: stair switch** (`stair_switch.py:247-260`). Values read from the file: `up_on 0.07`,
`down_on 0.07` (descent trigger on), `cmd_min 0.3`, `n_enter 30` (0.6 s), `n_reenter 5` within
`reenter_window 150` steps (3 s) after an exit, `flat_tol 0.03`, `tilt_flat 0.9945` (about 6 deg), `n_exit 15`
(0.3 s), `n_fade 5` (0.1 s linear crossfade).
- Enter: forward command above 0.3 and |d_fr| above 7 cm for 30 steps in a row.
- Exit: both |d_fr| and |d_lr| under 3 cm and tilt under about 6 deg for 15 steps.
- In stair mode (`:262-266`), vx is clamped to [-0.6, 1.2], vy to ±0.3 and wz to ±0.8. The fast branch also gets this clamped command in all 6 history frames.

**Step 3: Combo (fast + lateral)** (`lateral_switch.py:64-97`). Lateral mode is wanted when (|vy| > 0.15 and |vx| < 2) or
(|wz| > 0.15 and |vx| < 0.5). It can start only if the wheel rim speed is below 1.5 m/s and `v_est` is below 1.5. `v_est` is the commanded |vx|,
decaying by 0.06 per step (3 m/s²). Hold 15 steps, crossfade 0.1 per step (0.2 s). Each branch sees its own previous
action in its last-action slots, through the `foreign` and `*_last` buffers (`lateral_switch.py:67-72`, `stair_switch.py:267-271`).

**Step 4: fast branch `T24LungePolicy`.**
- Network: MLP 420 → 512 → 256 → 128 → 16, ELU, 381,840 params. The 420 inputs are the 360 plus 6 frames × 10 of the
  gait generator's state (sin/cos of 4 phases, `on`, `g`) (`export_t22.py:293-300`, `:443`).
- Before the net (`export_t22.py:413-441`, same in T24):
  - The feed-forward part of past actions is removed from the last-action slots.
  - vx is remapped: above 4.0 it becomes 4 + 1.2(v−4), capped at 6.8, with a floor of −0.5. So any v ≥ 6.33 gives 6.8.
  - Heading hold: when |wz_cmd| < 0.02 and v_ref > 0.5, it integrates a yaw-rate estimate
    −(wy·gy + wz·gz)/max(gy²+gz², 0.25). The fed wz is clamp(−1.0·ψ − 0.25·∫ψ, ±0.6), then clamped to ±0.5.
  - vy is clamped to ±0.5.
- Gait generator (CPG) (`export_t22.py:478-515`):
  - 4 coupled phase oscillators (coupling 10, 5 sub-steps per call) and an amplitude r with second-order dynamics.
  - Speed reference v_ref ramps at 4 m/s². A launch latch raises this to 12 m/s² from standstill when the command is above 1.5.
  - Feed-forward foot trajectories go through 2-link inverse kinematics (`:340-407`): calf clamped to [−2.80, −0.86] rad,
    hip clamp +0.2 / −0.5 rad scaled (`:457-461`).
- Virtual stiffness (`export_t22.py:462-474`): above v_ref 4.0-5.2 (smoothstep), thigh and calf targets are rescaled so that
  kp acts like 43 and 58 instead of 40. This uses the newest observed q.
- Lunge (TorchScript only, no source in the repo). Runs when v_ref and the raw command are ≥ 6.4, after 50 calm steps.
  Calm means pitch < 0.22, roll < 0.28 and |w_xy| < 4. Each burst lasts 18 steps, at most 4 per run, with a 55-step cool-down.
  It aborts when pitch > 0.32, roll > 0.28 or |w_xy| > 6.
  - It adds 0.8 m/s to the command and 20 rad/s to the wheel targets.
  - It subtracts −0.25 / −0.10 kd on thigh and calf, through `out −= env·kd_add/(kp·scale)·dq` with dq from the observation.
  - The lunge counter resets after 10 steps of command below 3 m/s.

**Step 5: lateral branch `LatWrap` → `Deploy` → `_RMA2Actor`.**
- It rebuilds a 25 × 60 history from the newest frame. On the first call it copies that frame 25 times (`lateral_switch.py:28-41`).
- Networks:
  - Adaptation `phi`: Conv1d, Conv1d, MLP → 16, Tanh. 52,880 params.
  - Actor MLP 76 (60 + 16) → 512 → 256 → 128 → 16. 205,712 params.
  - The `mu` privileged encoder (10 → 64 → 64 → 16, 5,904 params) is inside the file but unused at deploy (GUESS from the forward code: only `phi` is called).
- The inner `Deploy` adds its own sine gait, gated by vx > 3. That gate is never open in lateral mode, because lateral mode needs vx < 2.
- Wheel clamp ±36 rad/s.
- Reset detection: if the oldest and newest gravity and q frames are exactly equal, the phase counter is zeroed.
- Damping compensation (`lateral_switch.py:44-49`): legs a' = a − (kd_lat − kd_file)/(kp·scale)·dq. Wheels v' = dq + (kd_lat/kd_file)(v* − dq).
  File buffers: g = −0.03 (hip), 0.08 (thigh), 0.095 (calf); wheel r = 0.556.

**Step 6: stair branch `StairWrap`** (`stair_switch.py:182-196`). MLP 360 → 512 → 256 → 128 → 16, 351,120 params. It has its own 6-frame command
history and action history, the same damping compensation, and a wheel clamp of ±45.

**Output.** (1 − w)·base + w·stair. In the evaluator: legs = default + scale·a (scales 0.125 / 0.25 / 0.25), wheels = 5·a,
clipped to ±45 rad/s (`deploy.yaml:36-124`). `raw_action_clip 100`.

**State and reset.** The file has many buffers. `reset()` exists at every level (TorchScript `reset` code). The
fast part re-inits when its batch size changes. Without a reset, it relies on `stop_rst_cnt` and on the lateral
equal-frame check. The stair `act_hist` starts at zero after a reset.

## 4. Training

- FACT: there is no training code for any deployed net in the repo.
- Fast actor. FACT (`submission/agent.yaml`): rsl_rl PPO fine-tune "T23_rl_sprint2 / t23_s4".
  - max_iterations 100, 24 steps per env, 5 epochs, 8 minibatches.
  - lr 1e-4 fixed, γ 0.995, λ 0.95, entropy 0, clip 0.2, desired_kl 0.01, max_grad_norm 1.0, seed 42.
  - Actor and critic MLP 512-256-128 ELU, init std 1.0 scalar.
  - Critic input size: not found in the repo.
  - CLAIM (`policies/fast/README.md:11`): PPO, then an RL sprint fine-tune.
  - Base checkpoint: GUESS `runs/t18/ck/t18_B3s2/model_499.pt` (`export_t22.py:602`), which is not included.
- Stair net. FACT (`policies/stair/agent.yaml`): resumed from run `2026-11-20_19-50-00_s4` model_2000, then to 2500.
  - lr 1e-3 adaptive, γ 0.99, entropy 0.01. Checkpoint iter 2300.
  - Critic input 414 vs actor 360 (`policies/stair/final_weights.pt`), so 54 privileged numbers. What they are is not found in the repo.
  - CLAIM (`policies/stair/README.md:8-18`): 2048 envs, mirror loss from iteration 2000, recipe from an MIT open-source stair policy (not named).
- Lateral net. CLAIM only (`policies/lateral/README.md:8-14`): RMA in two phases, 10 privileged values, chain of fine-tunes,
  checkpoint 1200. No agent.yaml.
- Simulator settings. FACT (`deploy.yaml:306-308`): policy dt 0.02, decimation 4, sim dt 0.005.
  - Actuator: `dc_motor` with linear torque-speed droop to the no-load speed (`dhav1w_constants.py:65-91`, starter kit).
  - Wheel: 14 N·m stall, 45 rad/s no-load.
  - Delay: lateral and stair trained with other settings (CLAIM). Fast: not found.

## 5. Rewards

Not found in the repo for any deployed network. `pulsar_loco/mjlab/tasks/velocity/mdp/rewards.py` (2057 lines)
and `go2_parity_rewards.py` (1468 lines) exist. They belong to the starter-kit env, which has no gait observation.
The deployed fast actor needs a 60-number gait observation. So these files did not train it (FACT: no `gait`
observation in `pulsar_loco/`, grep; the fast actor's first layer is 420 wide). The stair recipe in
`policies/stair/README.md:13-15` is CLAIM only.

What can be said:
- FACT: much of the speed comes from hand-written parts, not from reward: remap ×1.2, virtual kp, lunge,
  lowered kd. So the reward design was not what set top speed.
- FACT: `verify_summary.json` `tau_gt80_total_max_s 17.04` over a dash of about 16 s. At least one joint stays above 80 % torque
  almost the whole run, and `tau_max_ratio 1.0` means saturation. No reward or guard limits this.

## 6. Domain randomisation and curriculum

- Not found in the repo for the deployed nets.
- CLAIM only:
  - Stair: friction 0.4-1.2, payload −1 to +10 kg, commands 0.6-1.2 m/s (`policies/stair/README.md:16`).
  - Lateral: payload, CoM, voltage, gains, delays, friction, pushes, terrain, no ranges given (`policies/lateral/README.md:14`).
- FACT (observation noise in `submission/deploy.yaml:260-293`): projected gravity ±0.05, joint pos ±0.01 (biased),
  joint vel ±0.5 (on the scaled value or not: not stated), gyro `GyroNoiseModelCfg`.
- Missing or unknown for the rules:
  - payload ≥ 10 kg with CoM ±7 / +14 cm at speed
  - 250 N push while running (only standing pushes were tested: `results/raw/standing_push_250N_0.1s_F3v7.txt`;
    `push_100_120N_battery_*.json` are empty files)
  - soft ground (grass, mud, sand)
  - friction below the tested patches for the fast policy
  - gyro bias
  - the official damping values

## 7. Evaluation evidence

FACT (`hybrid_gait/results/verify_submission/verify_summary.json`, policy `F3v11_lat_stair_desc`, no reset
between runs, organisers' physics):

| Test | n | Falls | Notes |
|---|---|---|---|
| Dash at 7.0 cmd | 6 (3 seeds × suite / human driver) | 0 | t100 15.92-16.26 s, peak 7.514, sustained 6.625-6.836, tau >80 % up to 17.04 s |
| Stops | 4 | 0 | |
| Command switches | 30 | 0 | peak pitch 11.02 deg, 7→0 stop 2.69 m |
| Organiser battery | 39 | 0 | vx max achieved 6.557 |
| Standing pushes | 78 | 0 | max pitch 6.14 deg |

- FACT: the 95 % upper bounds are given honestly ("0/6 (<=39.3 %)"). Six dashes do not show the fall rate is low.
- FACT: the contract check warns "non-default leg_kd (kd free per evaluator guidance)". So the tests ran at the
  team's kd, not at the organiser actuator settings (kd 1.0 legs, 0.5 wheel, `dhav1w_constants.py:28,33,40`).
- CLAIM only (no logs found for them): stairs table, temple track, lateral tracking numbers
  (`hybrid_gait/README.md:61-94`). Mostly one deterministic run per row (`:13`, `:137`).
- Pushes while running at speed, payload at speed with CoM shift, and the real 0.1 s 250 N push at 7 m/s: not found.

## 8. Rule check

- **Single policy.** FACT: one file, but three separately trained networks selected by a hand-written switch from the
  command (lateral) and a terrain probe (stair). The rules say "switching policies during a run" is not
  allowed. The team relies on all nets running every step and on a crossfade. GUESS: this is a strong rule risk,
  even though the leaderboard ranked it. The stair switch never fired on flat runs (CLAIM, `hybrid_gait/README.md:58`).
- **Gains.** FACT: `submission/deploy.yaml:160-176` sets kd hip 1.15, thigh 0.2, calf 0.05, wheel 0.9. The organiser
  values are 1.0 / 1.0 / 1.0 / 0.5 (`dhav1w_constants.py:28,33,40`). The organiser README says gains are
  "characterisations, not hyperparameters" and asks teams to "ask us" (`README.md:317-320`). The fast file also adds
  virtual kp up to 58 and a lunge with negative virtual kd. These change the effective controller from inside the
  policy. CLAIM in `verify_summary.json`: "kd free per evaluator guidance". I found no organiser text in the repo saying this.
- **Interface.** FACT: 360 in, 16 out, 50 Hz. Model files unchanged (not checkable here: assets removed).
- **Detecting the evaluation.** No code reads hidden-test signals. The lateral reset check (equal oldest/newest frames)
  detects the evaluator's backfill. That is a reset detector, not test detection. GUESS: low risk.
- **Reproducibility.** FACT: final.pt cannot be rebuilt.
  - Missing: the training package, all three training configs and env files, rewards, DR, seeds, logs, the base checkpoints
    (`runs/t18/...`), the T24 exporter, and the lateral `agent.yaml`.
  - `aux_ppo/README.md:3`, `distill/README.md:3`, `sprint_router/README.md:3` wrongly claim to reproduce `submission/final.pt`.
- **Licences.** FACT: Apache-2.0 repo; mjlab, rsl_rl, MuJoCo licences listed (`licenses/README.md`). The stair recipe is
  "adapted from an MIT-licensed open-source wheel-leg stair policy" (`policies/stair/README.md:11`) but the source is not named.
  This is a declaration gap.

## 9. Bugs and risks (deployed path)

1. **Official gains break the compensation.** `lateral_switch.py:23-24`, `stair_switch.py:175-176`,
   `submission/deploy.yaml:160-176`.
   - The lateral and stair outputs are corrected from their training kd (1.0 / 0.5) to the file kd (0.2 / 0.05 / 0.9).
   - Failing scenario: the final evaluation uses the official config (organiser guidance 14 Nov in our memory), so kd thigh = 1.0.
     The lateral net then feels thigh kd about 1.0 + 0.8 = 1.8 and calf 1.95. Its wheels feel 0.5 × 0.556 ≈ 0.28 instead of 0.5.
   - The fast net, tuned at kd 0.2 / 0.05, gets 5× and 20× its tuned damping.
   - Nothing in the file reads the real gains.
2. **Negative effective damping in the lunge.** T24 code (`lunge_kd_thigh_add −0.25`, `lunge_kd_calf_add −0.10`)
   on top of file kd 0.2 / 0.05 gives virtual thigh −0.05 and calf −0.05 N·m·s/rad.
   - The term uses dq from the observation, which is one step old and carries noise of ±0.5 in the scaled channel (`deploy.yaml:289-293`).
   - Failing scenario: on hardware with motor delay, negative damping at 6.4+ m/s can start a leg oscillation in an 0.36 s burst.
     The abort needs pitch > 0.32 rad or |w_xy| > 6 rad/s, which is late. GUESS.
3. **Compensation and virtual kp use stale state.** `lateral_switch.py:45-48`, `stair_switch.py:192-195`, `export_t22.py:462-474`.
   - The extra kp and kd terms are computed from q and dq at observation time. They are held for 4 physics substeps. The real PD acts on the current q and dq.
   - The stair net adds 0.095 × dq to the calf target. At 10 rad/s that is about 0.95 action units ≈ 0.24 rad. A delayed damping
     term this large can go unstable at higher joint speed. GUESS, needs a sim test at 1 kHz with delay.
4. **Stair trigger at speed.** `stair_switch.py:247-266`.
   - If |d_fr| > 7 cm holds for 0.6 s at 7 m/s (about 4.2 m), for example a ramp steeper than about 9 deg, or front legs raised after a hit,
     the command drops to 1.2 m/s within 0.1 s.
   - The fast branch gets 1.2 in all 6 history frames at once (`:265-266`), a step change while the robot runs at 7 m/s.
   - After any exit, only 5 steps (0.1 s) re-enter for 3 s. Not tested at speed on grass. GUESS.
5. **Exit needs tilt under 6 deg.** `stair_switch.py:249`. On a long slope above about 6 deg the robot stays in stair mode at
   1.2 m/s (CLAIM noted in `hybrid_gait/README.md:135`).
6. **Heading hold and gyro bias.** `export_t22.py:420-436`. With no steering, a constant gyro bias b makes the hold drive the
   true yaw rate to about −b. The robot curves, and the PI term (clamp ±0.6/0.25) keeps it there. The estimate also drops
   the wx·gx term and divides by the squared norm (`:427`). This is fine on flat ground, wrong when pitched. FACT for the formula, GUESS for the effect size.
7. **Command semantics.** FACT `export_t22.py:330`: stick 6.33-7.5 m/s all map to 6.8. The declared vx max 7.5 (`deploy.yaml:329`)
   was not used in the verify run (7.0). Peak 7.5 comes from the lunge and overshoot, not from tracking.
8. **Torque saturation.** FACT `verify_summary.json`: `tau_max_ratio 1.0`, more than 80 % torque for most of the dash.
   On hardware, heat and voltage sag cut the available torque. There is no margin.
9. **Lateral wheel clip mismatch.** FACT: the lateral net was trained with a ±36 rad/s wheel clip (`policies/lateral/deploy.yaml` vs submission ±45).
   The inner clamp to 36 is kept (`lo/hi` buffers), so it is consistent. This is a note, not a bug.
10. **Docstring mismatch.** `lateral_switch.py:5` says the lateral net gets a "zero pose command". The code passes the newest obs pose
    command (`:31-32`). Harmless while pose is 0 (`deploy.yaml:315-325`).
11. **Pi latency.** Three MLPs, one conv adaptation module and a 5-substep CPG loop run every call: about 1.0 M MACs plus
    many small ops. Not measured. GUESS: fine on a Pi 4 at 50 Hz, but the many small TorchScript ops may dominate. Needs a timing test.

## 10. Sim-to-real

- Present (FACT): observation noise (`deploy.yaml`), the organisers' DC motor droop, a launch from standing, heading hold, and
  verification without a reset.
- Missing:
  - delay or latency tests for the fast policy
  - gyro bias
  - tests at the official kd
  - pushes at speed
  - payload with CoM shift at speed
  - soft or uneven grass, sinkage, low friction for the fast policy
  - any torque margin (saturated by design)
  - real-time testing on a Pi
- For a 100 m dash from standing on grass, the biggest risks are items 1, 2 and 8 of section 9.

## 11. For S4

Reuse:
- The verification harness idea: contract check, dash, stops, 30 switches, the 39-run battery, 78 pushes, with
  Clopper-Pearson upper bounds (`verify_summary.json`).
- The no-reset testing and the per-dash torque >80 % timers.
- The blind terrain probe (`stair_switch.py:222-244`): FK in the gravity frame, minimum of each wheel pair. It is a cheap
  proprioceptive feature for S1/S2, which estimate the world. It is not a switch.
- The launch ramp and heading-hold ideas (`export_t22.py:420-436`, `:485-494`) as command shaping for S3.
  They need bias handling.
- The damping-compensation formula, to check how a net trained at one kd behaves at another. It is an analysis tool.

Avoid:
- Several nets behind a switch (rule risk).
- Changing kd or adding virtual kp or negative kd (rule risk and hardware risk).
- Running at saturated torque.
- A command remap that hides the declared vx_max.
- Exporters and training code kept outside the repo.

## 12. Coverage

- **Read fully line by line:**
  - `hybrid_gait/tactics/lateral_switch.py`
  - `hybrid_gait/tactics/stair_switch.py`
  - `hybrid_gait/scripts/export_t22.py`
  - `submission/deploy.yaml`, `submission/agent.yaml`, `submission/MODEL_CARD.md`
  - `README.md`, `hybrid_gait/README.md`, `policies/{fast,lateral,stair}/README.md`
  - `aux_ppo/README.md`, `distill/README.md`, `sprint_router/README.md`, `licenses/README.md`
  - `pulsar_loco/mjlab/assets/dhav1w/dhav1w_constants.py`, `pulsar_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py`
  - the TorchScript code of `submission/final.pt`: TerrainSwitch, Combo, LatWrap, lat `Deploy`, the T24 forward and reset, StairWrap
- **Read in part or diffed:**
  - `verify_summary.json` (all except the per-row lists)
  - `org_battery/summary.csv`, `standing_push_250N_0.1s_F3v7.txt`
  - the deploy and agent diffs of fast, lateral and stair
  - `hybrid_gait/sim/local.env.example`, `.gitignore`
- **Skimmed (grep only):** `pulsar_loco/mjlab/tasks/velocity/mdp/rewards.py`, `go2_parity_rewards.py`, `observations.py`, `terminations.py`
- **Not opened:**
  - `aux_ppo/*.py`, `distill/fast_aux/*.py`, `sprint_router/*.py` (dead for this submission)
  - `scripts/*.py` (starter kit), `hybrid_gait/sim/copykit/*.py`, `hybrid_gait/scripts/*` (other than `export_t22.py`)
  - `hybrid_gait/tactics/handwritten_layer.py`, `hybrid_gait/tests/*`
  - results tables other than those above, `RECORD_F3v7_F3v9.md`, `PLAN.md`, `organisers Robotics.pdf`
