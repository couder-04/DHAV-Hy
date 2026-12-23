# T19 · Hybrid: several networks in one file, hand-written switch

Written 16 Nov 2026. Status: plan only, nothing built or run.

## 0. Assumptions this plan stands on

| # | Assumption | Source | If wrong |
|---|---|---|---|
| A1 | Several networks in one `.pt` with hand-written selection is allowed | organisers' answer, as reported by the user 16 Nov | plan is void |
| A2 | Non-learned code inside the file (gait generator, heading hold) is allowed | **assumed by the user 16 Nov, not confirmed** | each slot needs a plain-network copy first; the heading hold must be learned |
| A3 | One deploy config for all slots | checked 16 Nov: safe policy, old hybrid and the T18 line share default pose, kp 40, leg kd 1.0, wheel kd 0.5 and the observation list; history 9 vs 10 differs | — |

A2 should be put to the organisers before anything is submitted. The build does not wait for it.

## 1. Parts

| Slot | Network | What it is trusted for (measured) | Not measured yet |
|---|---|---|---|
| SPRINT | BTs3 export (generator + residual) | 100 m launch 18.58 s, top 5.80 m/s, stop from 6 m/s 1.10 g, 0 falls, gate 0/23, hands-off drift 1.4 m | bumps, 10 kg payload, pushes, driver courses |
| SAFE | feed-forward safe policy (ffb_r0) | suite gate pass, 30/30 driver courses incl. bumps, torque rule kept; top 2.87 m/s | organisers' contact model, stops under payload |
| STRAFE | none good enough yet | — | phase 3 |
| CLIMB | none good enough yet (best: 1-3 steps of 8 cm) | — | phase 3 |
| heading hold | already in the export code (`--yaw-k`, `--yaw-i`; gravity-corrected yaw rate) | kept the old teachers in lane | gains for BTs3; behaviour under a steering driver |

## 2. Phases

### Phase 0 — skills matrix (no build; laptop CPU)
Run SPRINT and SAFE alone through the same tests, organisers' contact, policy reset on:
launch and 100 m, stop tests (3 and 6 m/s, with and without 10 kg mounted forward), speed sweep 0.25-6, strafe, turn,
bumps 5/10 cm, pushes, driver courses, hidden gate course.
**Output:** one table saying which network wins each region. The switch map in phase 2 is read from this table, not guessed.
**Decision:** if SPRINT is not worse than SAFE anywhere that matters, there is no two-network hybrid to build; go to
phase 1 only and spend the effort on phase 3.

### Phase 1 — H0: SPRINT + heading hold (one network, one controller)
1. Export BTs3 with the heading hold on; scan `yaw_k` x `yaw_i` (about 9 points).
2. Tests: hands-off 100 m drift; driver courses (the hold must give way when the driver steers); turn-rate probe
   (a commanded turn must not be fought); carry-over (run after run without reset: the heading reference must not
   make the robot swerve at the next start).
3. Repeat the best gains on two more BT seeds, to see whether the hold removes the per-seed drift lottery.

**Pass:** drift <= 2 m at 100 m hands-off on every tested seed; dash time and stop distance not worse than without
the hold; commanded yaw rate within 10 % of the no-hold value; 0 falls in the no-reset gate.
H0 is a submission candidate on its own and the fallback for everything after it.

### Phase 2 — H1: SPRINT + SAFE in one file
Built only for the regions where phase 0 says SAFE wins.

Design:
- One TorchScript module holding both slots and one active-slot state.
- **Switch signal:** the forward command, with hysteresis, plus rim speed from the wheel velocities already in the
  observation. No learned-estimator thresholds (they failed on 7 Nov).
  - to SPRINT: forward command >= v_on;
  - back to SAFE: forward command < v_off **and** rim speed < v_slow. SPRINT owns all braking, because its braking
    was trained and the SAFE net has never seen 6 m/s.
- **Standing start at full stick goes straight to SPRINT**, so the dash has no handover at speed.
- **Slot state.** Two options, to be decided by the probe below:
  (a) both slots run every step, each fed its own previous output in the last-action slots, so histories and gait
      phase stay warm;
  (b) the incoming slot is reset at the switch.
  The export removes its own feed-forward from the last-action observation, so a slot must never be fed the other
  slot's output as if it were its own.
- History length: SAFE takes the newest 9 of the 10 frames.
- No blending of two outputs unless the hard switch fails the probe.

New probe `switch_at_speed`: command steps across v_on / v_off in both directions at rim speeds 0, 1, 2, 3 m/s,
with a turn command, on bumps, and with 10 kg. Logs falls, peak pitch, peak torque ratio, body contacts.

**Pass:** in every region the hybrid is not worse than the parent that owns it; switch probe 0 falls and no body
contact; no-reset one-worker gate in the organisers' order 0 falls; hidden gate course 0/120; driver courses 30/30;
payload stop finishes.

### Phase 3 — specialists (training; separate cards)
| Slot | Start from | Change |
|---|---|---|
| SPRINT-2 | BTs3 | commands >= 3 m/s only, launch and braking episodes, 6+ seeds; target: launch stall gone |
| STRAFE | S2 line | sideways stepping; losing the gallop no longer matters |
| CLIMB | C2 tiles line or the old climbing teacher | entered by a trained stall classifier, not a threshold |

Each new slot enters the file only after passing phase 2's tests for its own region and the switch probe.

### Phase 4 — optional
Learned gate, or a plain-network copy of the whole file, only if A2 is refused or the hard switch stays rough.

## 3. Rules for every phase
- Organisers' contact model in every number. Diagnose with the policy reset, gate without it.
- One evaluation pool at a time on the laptop.
- Report 100 m time, sustained speed, instantaneous peak, falls as k/n with bounds, time above 0.8 torque.
- Hidden gate course is for the final verdict only, never for choosing gains or thresholds.
- The file's non-learned parts are listed in the scorecard column "hand-written parts at test".

## 4. What this plan will not deliver
- No speed gain before phase 3: the hybrid's dash is BTs3's dash.
- No stairs before phase 3.
- The 3-5.6 m/s speed hole is not filled by switching.

## 5. Correction to A3 (16 Nov 2026, evening; measured by diffing the two deploy files, nothing run yet)

A3 ("one deploy config for all slots") is **not confirmed as written**. Files compared: `work/runs/t18/ev/BTs3/export/deploy.yaml`
(its `final.pt` is byte-identical to `candidates/BTs3/final.pt`) vs `pipelines/fast_AUX/cand/ffb_r0/deploy.yaml`.

| Item | BTs3 (SPRINT) | ffb_r0 (SAFE) |
|---|---|---|
| history_size / history_length | 6 / 5 | 10 / 9 (so SAFE needs MORE history than SPRINT, not fewer: the "newest 9 of 10" line in phase 2 is backwards) |
| wheel velocity action clip | +-45 | +-40 |
| lin_vel_x command range | -0.5 .. 6.0 | -0.5 .. 3.5 (plus `commands: vx_max: 3.5`) |
| ang_vel_z command range | +-1.0 | +-0.5 |
| pose command ranges | 0 | height -0.3..0.05, pitch +-0.3, roll +-0.2 |
| gyro noise | GyroNoiseModelCfg | uniform +-0.2 |

Consequences: the file must carry the larger history (10) and each slot must cut its own frames per observation term
(layout is `term_major_oldest_first`, so not a flat tail slice); SAFE inside the hybrid must be tested under the
wider command ranges and +-45 clip it will actually see, with its inputs/outputs clamped to its trained limits.
Whether the organisers' runtime applies these deploy fields as written was not checked.

Added phase-0 / phase-2 requirements from this review:
- Phase 0: list each test next to an existing script; reuse `ev/BTs3` rows only where reset and contact are confirmed
  (no `NO_RESET_METHOD` found in the BTs3 logs); mark rows with no tool yet (bumps, forward-mounted payload not checked) instead of dropping them.
- Phase 1: re-export at yaw 0/0 and check step-for-step equality with the current `final.pt` before any gain scan.
- Phase 2: hybrid pinned to one slot must reproduce that parent's rollouts; log phase, speed reference, launch latch
  and yaw integrator at handover; no integrator wind-up while SAFE drives.
- Hidden gate course: parents' bar only, never used to pick thresholds or gains.
