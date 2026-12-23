# fast_AUX

End-to-end locomotion networks for a 16-joint wheeled-legged quadruped (4 legs, each with hip, thigh, calf and a
driven wheel): 600 observations in (10-frame history), 16 joint commands out, 50 times a second. Every policy here is
**one network**: no switching between policies, no scripted gait or oscillator, no hand-written logic.

**Status:** `policy_fast/` is the current fast policy. It sprints at about 6 m/s, finishes every driver-steered farm
course, and has 0 flat falls in the official script. It still fails several gates, it cannot turn at sprint speed,
and it stays slow after climbing onto anything. These are listed in full under [Remaining issues](#4-remaining-issues).

| Folder | Network | Use |
|---|---|---|
| **`policy_fast/`** | conv encoder + GRU + MLP (1.55 M parameters, state declared in `deploy.yaml`) | **fast candidate** |
| `policy_ff/` | conv estimator + MLP, no state (277 k parameters) | safe and fully passing, but slow (about 3 m/s) |
| `policy/` | v5, the previous release (same architecture as `policy_fast/`) | earlier baseline |

---

## Contents

1. [Results](#1-results)
2. [What was fixed since v5](#2-what-was-fixed-since-v5)
3. [The training pipeline](#3-the-training-pipeline)
4. [Remaining issues](#4-remaining-issues)
5. [Reproduce](#5-reproduce)
6. [Repository layout](#6-repository-layout)

---

## 1. Results

All numbers are from simulation. Nothing here has run on hardware.

### 1.1 Official evaluation script (`eval_hs_*.sh`, flat battery + terrain pass, never reset)

| Policy | Falls flat / terrain | Top speed flat / uneven | Stairs climbed (avg) | Peak torque leg / wheel |
|---|---|---|---|---|
| **policy_fast** | **0 / 6** | **5.91 / 5.13 m/s** | 0.36 m | 78.8 / 9.7 N m |
| policy_ff | 0 / 2 | 2.96 / 2.91 m/s | 0.14 m | 28.0 / 7.4 N m |
| v5 (`policy/`) | 0 / 4 | 5.87 / 5.22 m/s | 0.91 m | 76.5 / 9.9 N m |
| earlier hybrid (teacher, not allowed) | 0 / 0 | 5.91 / 5.23 m/s | 1.02 m | 76.7 / 10.9 N m |

All six `policy_fast` falls are on stairs: driving into them at 0.5, 3 and 5 m/s, reversing into them at 2 m/s,
and sidestepping on them at 1 m/s. Raw rows: `results/official_eval/fast_*_runs.csv`.

**100 m from standing at full stick, in the organisers' harness** (the official script has no 100 m test, so it was
driven directly with the same physics): `policy_fast` 17.86 s, v5 18.04 s, the hybrid teacher 17.52 s. None fell.

### 1.2 Farm score and test suite

`farm_speed@1` is the mean 100 m time over five driver-steered courses (flat, grass, marble, 5 cm bumps, 10 cm bumps),
3 seeds each; any fall or lane exit voids it. The same run reports the full suite (v1.2.2) and its strict gate.

| Policy | farm_speed@1 | Courses finished | Suite gate |
|---|---|---|---|
| **policy_fast** | **27.12 s** | **15 / 15** | FAIL, 8 reasons |
| policy_ff | 33.98 s | 15 / 15 | **pass, 0 reasons** |
| v5 | no score | falls on every course | FAIL, 22 reasons |
| leaderboard entry before this work | 33.455 s | 15 / 15 | (not reported) |

On a larger check (5 courses x 6 seeds) `policy_fast` finishes 28 of 30. Per course: flat 16.5 s (about 6 m/s),
marble 16.8 s, grass about 27 s, 5 cm bumps 35 s, 10 cm bumps 39 s.

### 1.3 Video

`results/videos/showcase_policy_fast.mp4`: made in the organisers' harness by `tools/showcase.py`, with a stats HUD.
It shows a 100 m sprint at full stick, braking, a driven climb over five 8 cm stairs and a 12 degree ramp, a sprint
attempt on the top landing (it stays at about 2 m/s, see 4.3) and an attempted turn at speed (it barely turns, see 4.2).

---

## 2. What was fixed since v5

| Problem in v5 | Cause found | Fix |
|---|---|---|
| Fell on every driver-steered course; followed yaw commands at only 0.04-0.4 of the command | No sprint-with-steering data at all; braking and lane-holding states never seen | Driver-steered courses in the DAgger data (with 10 kg, human-like drivers with delay and noise), turning at speed, braking while steering |
| Could not finish bump courses (neither could the teacher) | No teacher that crosses bumps | Second teacher for the bump courses: the earlier wrapped single-network policy, which finishes them (used only in simulation) |
| After adding bump data, slow (3.1 m/s) on the flat course | Shortcut: the student read the suite's nominal ground friction (1.0, 0.02, 0) as "bumps" | Random course friction, including the full (sliding, torsional, rolling) triple, so friction says nothing about terrain |
| Top speed fell from 7.2 to 6.4 m/s with a torque penalty | The penalty punished every tick above 0.7 of available torque, but a sprint needs short legal bursts | A penalty shaped like the rule: only runs above 0.8 longer than 4 ticks (0.08 s) are penalised |
| Strict team check rejected the GRU | The check allowed no recurrent state | The state is declared in `deploy.yaml` (`policy_state`); the check can allow declared state (`checks.allow_recurrent`) |
| A safe feed-forward policy was needed | The earlier passing policy relied on a mirror-averaging and wheel-limit wrapper | `policy_ff/`: the wrapper's behaviour distilled into one plain network with a differentiable torque barrier |

---

## 3. The training pipeline

```
 hybrid teacher (fast, training only) ─┐  labels everything except the bump courses
                                       ├─► DAgger (student and teachers take turns driving; teachers label every step)
 wrapped earlier policy (bumps) ───────┘  labels the bump courses (sees the command clipped to its own range)
                                            │
                                            ▼
        GRU student (conv encoder + GRU + MLP), stateful truncated BPTT, auxiliary head on the teacher's states
```

- **Data each round** (`fast_aux/collector.py`): suite scenarios, official-harness scenes and the official command
  battery as before, plus `--farm-data`: the five driver-steered courses (also with 10 kg and with human-like
  drivers), the suite's full command and speed sweeps, turning at speed, braking while steering. Environment switches:
  `RAND_FRICTION=1` (random course friction triples), `FARM_REPS`, `CORE_REPS` (more seeds), `STEPUP=1` (smooth
  step-ups onto flat platforms, see 4.3).
- **Training** (`fast_aux/train_dagger.py`, `fast_aux/stateful_tbptt.py`): sample weights by tag (`BUMP_W`,
  `SMOOTH_W`, `BRAKE_W`, `SWEEP_W`), torque penalty `--torque-w` with `TORQUE_MODE=run` (the rule-shaped penalty).
- **Collection and training can run as separate jobs** (`fast_aux/collect_only.py`), so a GPU is held only while
  training.
- **Feed-forward distillation** (`fast_aux/distill_ff.py`, `fast_aux/ff_policy.py`): DAgger into a plain network with
  a differentiable torque barrier.
- **Gates** (`tools/`): `course_gate.sh` (five driver-steered courses, K seeds, about 1 minute), `submission_gate.sh`
  (export check + official script + farm + suite), `summarize_farm.py` (per-course table: finishes, falls, lane
  exits while driving or braking, longest torque run, yaw gain), `speeds.py` (100 m times), `showcase.py` (video).

RL fine-tuning (`fast_aux/ppo_cpu.py`: course, steering and feed-forward modes) was tried several times and did not
help; DAgger with better data did.

---

## 4. Remaining issues

### 4.1 Failed gates

- **Suite gate, 8 reasons.** Six are torque: on uneven ground at 3.0-3.75 m/s a joint stays above 80 % of available
  torque for more than 0.1 s. Two are the suite's own dashes, which fail because the suite's maximum reliable speed
  comes out as 0: commanded 0.25 m/s it moves 0.38 m/s (52 % off) and 0.5 m/s is 14 % off, against a 10 % tolerance.
- **Torque rule on the courses:** the longest run above 80 % is 0.28 s on the flat course (limit 0.1 s).
- **Official terrain pass:** 6 falls, all on stairs (v5 had 4).

### 4.2 Cannot turn at sprint speed

In the organisers' harness, a sustained 0.2-0.4 rad/s turn at about 6 m/s changes the heading by only 2-3 degrees
over 3 s (30-70 degrees were asked). The hybrid teacher behaves the same (its sprint mode holds the heading), so the
student copied it. v5 slows to a crawl and falls. On the farm courses this rarely matters because the driver only
makes small corrections. Also copied from both teachers: no turning at 2 m/s (±0.5 rad/s gives 0.04 rad/s). Turning
on the spot and at 1 m/s works (up to the ±1 rad/s command limit, no falls).

### 4.3 Stays slow after climbing onto anything

After any step up (three 5 cm steps, a 12 degree ramp, stairs) the policy stays at about 2.9 m/s at full stick for as
long as it is up there; v5 and the teacher are back above 6 m/s within 6 s. The surface itself is not the cause (a
box floor gives 6.15 m/s) and bumps that go up and back down are not either (5.83 m/s after a bump strip). Cause:
on the bump courses the robot always steps up onto the bump field at the start and stays up, while the slow bump
teacher labels it, so the student learned "after a step up, keep the slow gait". Fix in progress: smooth step-ups
onto flat platforms labelled by the fast teacher (`STEPUP=1`).

### 4.4 Other

- Driven at 1.8 m/s it stalls at an 8 cm riser; it climbs at 3 m/s and above.
- Hands-off dashes (no driver) drift out of a 5 m lane; the real dash is driven, so this was not the target.
- Never tested on hardware.

---

## 5. Reproduce

Two external repositories are needed (not included): `SIM_REPO`, the organisers' repository (robot model, official
evaluation script and harness), and `SUITE_REPO`, the test-suite repository (`envsuite`). Set them as environment
variables or clone them next to this one as `../dark` and `../environments`.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export SIM_REPO=/path/to/organisers/repo SUITE_REPO=/path/to/test-suite/repo
```

| What | Command |
|---|---|
| Course gate (5 courses x 6 seeds) | `PY=python tools/course_gate.sh policy_fast out/gate 6 12` |
| Full gate | `PY=python tools/submission_gate.sh policy_fast out/full 12` |
| Showcase video | `python tools/showcase.py policy_fast/final.pt out/showcase.mp4` |
| One DAgger round from a checkpoint | `RAND_FRICTION=1 TORQUE_MODE=run BUMP_W=0.5 SMOOTH_W=1.5 BRAKE_W=2 SWEEP_W=4 CORE_REPS=3 python -m fast_aux.train_dagger --teacher <hybrid.pt> --bump-teacher <wrapped.pt> --work-dir work --start-round N --rounds N+1 --resume work/model_rN-1.pt --student <rN-1/final.pt> --integ-dim 0 --evalbox --farm-data --batch-size 560 --torque-w 1.0` |
| Feed-forward distillation | `python -m fast_aux.distill_ff --teacher <wrapped.pt> --deploy <its deploy.yaml> --out runs/ff --rounds 4 --torque-w 2.0 --torque-cap 0.6` |

The teachers are not included (the hybrid is not an allowed policy; the wrapped policy is the earlier submission).

---

## 6. Repository layout

| Path | What |
|---|---|
| `policy_fast/`, `policy_ff/`, `policy/` | the three networks with their `deploy.yaml` |
| `fast_aux/` | model, collector, DAgger, TBPTT, export, feed-forward distillation, PPO, collect-only |
| `tools/` | gates, summaries, showcase video, older probes and course tools |
| `results/fast/`, `results/ff/` | summaries of the two new policies |
| `results/official_eval/` | official-script rows for every policy (`summarize_official.py results/official_eval`) |
| `results/farm/`, `results/dashes/` | v5's farm and dash results |
| `results/videos/` | showcase and course videos |
| `docs/HISTORY_v5.md` | the v5 release notes: the nine earlier attempts and why they failed |
| `docs/drift_fix_proposed.md` | the drift post-mortem and proposals that started this round of work |
