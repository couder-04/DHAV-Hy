Findings ranked by severity. All fixes are minimal drop-in patches against `collect.py`.

---

### P0 — Critical (causes falls, breaks training with NaNs/1e7s, or leaks/corrupts targets)

#### 1. `delays.frame()` delays and drops `last_action` (`[41:57]`) and `velocity_commands` (`[0:3]`) — `CERTAIN`
* **Where:** `collect.py:578-584`
* **Failure scenario:** `f_clean[0:3]` (`c`) and `f_clean[41:57]` (`st["a_prev"]`) are written *before* `delays.frame(sensors(f_clean, tau))`. Whenever `obs_delay_ms >= 10 ms` (`obs_k >= 1`) or a frame drops:
  1. **Likely cause of falls flat across `k_hard` under `--delays-always`:** `f_drv[41:57]` feeds the driver `a_{t-1-obs_k}` (and freezes `last_action` on drops) instead of `a_{t-1}`, breaking policy damping even at `k_hard = 0`.
  2. **Trap 1b (exact obs-delay shortcut):** `rec["seen"][t, 41:57]` holds `a_{t-1-obs_k}` while `rec["sent"][t-1]` holds `a_{t-1}`; Stage 3/4 can read integer `obs_delay_ms` with zero error by comparing two controller-side arrays. `rec["seen"][t, 0:3]` is also delayed/dropped, violating the docstring spec.
* **Minimal fix:**
```python
cmd_raw = term("velocity_commands", c)
last_a = term("last_action", st["a_prev"])
f_clean[0:3], f_clean[41:57] = cmd_raw, last_a
tau = np.array([data.actuator_force[idx.act_idx[i]] for i in range(16)])
f_seen = delays.frame(sensors(f_clean, tau)).copy()
f_seen[0:3] = cmd_raw                     # local stick cmd, not obs-delayed/dropped
f_seen[41:57] = last_a                    # controller RAM, not obs-delayed/dropped
if rt.has_pose_cmd:
    f_seen[57:60] = f_clean[57:60]
f_drv = f_seen.copy()
f_drv[0:3] = term("velocity_commands", np.clip(u, lo_d, hi_d))
```

#### 2. `use_*`, `torque_headroom`, and `motor_bound` read mismatched `tau`/`dq`/`sag` AND blow up to `1e5–1e7` when `lim == 0` *(known open — deeper)* — `CERTAIN`
* **Where:** `collect.py:518-525, 560-564, 598-602`
* **Failure scenario:**
  1. Lines `600-601` overwrite `rt.actuator.sat` and `rt.actuator.v_nl` with *next* tick's `st["sag"]` **before** `truths()` evaluates `rt.actuator.limits(dq)` against *previous* substep's `tau` (computed at `dq(t - sim_dt)` under `sag_{k-1}`).
  2. Worse: whenever `dq` exceeds the no-load speed (`24.33 * s` hip/thigh, `12.165 * s` knee, or nominal `v_nl` when `voltage > 1`), `lim` or `nlim` is `0.0` while `|tau| > 0` from the prior substep. Dividing by `np.maximum(lim, 1e-6)` gives **`use_* ~ 1e5–1e7`**, **`torque_headroom ~ -1e7`**, and permanently poisons the episode-long running max **`motor_bound` to `1e7`**, exploding Gaussian NLL loss.
* **Minimal fix:** Capture `(last_lo, last_hi)` inside the actuator `limits()` wrapper (the exact substep that clipped `data.actuator_force`), move the `st["sag"]` / `rt.actuator.{sat,v_nl}` update **after** `truths()`, clamp `use`, and guard zero `nlim`:
```python
# In install_measured_legs (and a tiny wrapper for sim mode), stash state["last_lim"] = (lo.copy(), hi.copy())
# In truths():
lo, hi = act_state["last_lim"] if act_state["last_lim"] is not None else rt.actuator.limits(dq)
lim = np.where(tau >= 0, hi, -lo)
use = np.where(lim > 1e-3, np.clip(np.abs(tau) / np.maximum(lim, 1e-3), 0.0, 1.0),
               np.where(np.abs(tau) > 1e-3, 1.0, 0.0))
nlo, nhi = nominal_limits(dq)
nlim = np.where(tau >= 0, nhi, -nlo)
valid_m = nlim > 1.0
if valid_m.any():
    st["motor_bound"] = max(st["motor_bound"], float(np.max(np.abs(tau[valid_m]) / nlim[valid_m])))
# In call(): compute truths() BEFORE updating st["sag"], rt.actuator.sat, rt.actuator.v_nl
```

#### 3. `NaN` written into `truth["height"]`, unguarded sim blow-ups enter `.npz`, and `fall` hides NaN blow-ups while false-firing on bumps *(known open — deeper)* — `CERTAIN`
* **Where:** `collect.py:491-492, 548, 565, 613-620`
* **Failure scenario:**
  1. If `mj_ray` returns `-1` (base penetrates below plane or flies off), line 492 stores `np.nan` directly in `truth["height"]` (a default training target in `E13_GUESSES`), producing `NaN` loss in training.
  2. On a MuJoCo numerical blow-up (`qpos`/`xquat` = `NaN`), `tilt > FALL_TILT` and `height == height` are **both `False`**, so **`fall == 0.0`** and `NaN` frames are silently saved into `part_NNN.npz`.
  3. Stepping over a bump, curb, or stair makes the single downward ray `< 0.12 m` -> false-positive `fall = 1.0` during upright walking.
* **Minimal fix:**
```python
# At top of truths():
if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or float(np.max(np.abs(d.qvel))) > 100.0:
    raise RuntimeError("sim blow-up")   # worker() catches and drops entire corrupted episode cleanly
height = float(dist) if dist >= 0 else 0.0  # never NaN; ray miss below plane -> 0 clearance
# Split flags: keep "fall" unambiguous; track clearance separately in meta (or aux target):
low_clear = height < FALL_HEIGHT
fell = tilt > FALL_TILT or (low_clear and leg_hit > 0.5)
st["ever_fell"] |= fell
st["ever_low_clear"] |= low_clear
# row["fall"] = float(fell)
```
Also assert `np.isfinite(f_seen).all() and np.isfinite(row).all()` before appending to `rec`, and record `fell` / `low_clear` / `blowup` separately in `meta`.

#### 4. `stickiness` is never simulated in physics, yet saved as a ground-truth target — `CERTAIN`
* **Where:** `collect.py:466-479, 555`, `targets.py:23, 42`
* **Failure scenario:** `world_forces` docstring mentions stickiness and `truth["stickiness"]` records `surf["stick_n"]` on 50% of worlds (`--soil-share 0.5`), but `surf["stick_n"]` is never applied anywhere in MuJoCo. Estimators trained on `stickiness` (`DEFAULT_GUESSES`) train on phantom labels with zero physical signal.
* **Minimal fix:** Either apply vertical pull-off / viscous resistance on contacting wheel bodies when `surf["stick_n"] > 0` in `world_forces`:
```python
if surf["stick_n"] > 0:
    for j, b in enumerate(wbody):
        if st.get("touch", np.zeros(4))[j] > 0:
            mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
            vz_up = max(0.0, float(vel6[5]))
            data.xfrc_applied[b, 2] -= surf["stick_n"] * min(1.0, vz_up / 0.1)
```
or set `truth["stickiness"] = 0.0` and remove `"stickiness"` from `DEFAULT_GUESSES` if unsimulated.

#### 5. Missing `mujoco.mj_setConst(model, data)` after mutating mass/inertia/armature, plus stale `geom_rbound` — `CERTAIN`
* **Where:** `collect.py:159, 170-175, 187, 382-385`
* **Failure scenario:** Modifying `body_mass`, `body_inertia`, and `dof_armature` after `spec.compile()` leaves `model.body_invweight0`, `model.dof_invweight0`, and `model.body_subtreemass` stale. MuJoCo's constraint solver uses `invweight0` to compute contact impedance `R` and joint `frictionloss` regularization -> distorted contact softness, solver jitter/slowdowns, or instability on non-nominal mass/armature worlds. Similarly, scaling `model.geom_size[g, 0]` for `wheel_radius > 0` without updating `geom_rbound` shrinks the broadphase bounding sphere inside the actual wheel.
* **Minimal fix:**
```python
# In apply_model(), right after line 175:
model.geom_rbound[g] *= (1.0 + max(0.0, w["wheel_radius"]))
# In run_episode(), right after apply_joints(model, idx, w) (line 385):
mujoco.mj_setConst(model, data)
```

#### 6. Duplicate seeds across multi-job runs & colliding `epi` IDs *(known open — exact fix)* — `CERTAIN`
* **Where:** `collect.py:373, 719, 741, 753`
* **Failure scenario:** `--seed` defaults to `0`, and `epi` always starts at `0` (`range(i, a.episodes, a.workers)`). Running 4 PBS jobs of 4,000 eps each collides `epi` IDs `0..3999` across shards (breaking episode grouping / `epi[k] == epi[k+1]` masking on merge), duplicates 100% of worlds if `--seed` isn't varied, or overlaps linearly if `W.draw` uses `seed + e`. Inside `run_episode`, `terrain_xml` consumes a variable number of draws from the single `rng`, coupling terrain complexity to command/delay/sensor draws.
* **Minimal fix:**
```python
# CLI:
ap.add_argument("--episode-offset", type=int, default=0)
# In main(), derive disjoint globally unique eids and collision-free per-episode seeds:
for e, w in enumerate(worlds):
    gid = a.episode_offset + e
    w["seed"] = int(np.random.SeedSequence([a.seed, gid]).generate_state(1, dtype=np.uint64)[0] & 0x7fffffffffffffff)
jobs = [(i, [(a.episode_offset + e, worlds[e]) for e in range(i, a.episodes, a.workers)], args) for i in range(a.workers)]
# In run_episode(): split RNG streams so terrain draws never shift commands/sensors/delays:
ss = np.random.SeedSequence(int(w["seed"]))
rng_ter, rng_sens, rng_del, rng_cmd, rng_evt = [np.random.default_rng(s) for s in ss.spawn(5)]
```

---

### P1 — High (3x cluster cost, target/physics corruption, silent fall triggers)

#### 7. `install_measured_legs` allocates ~40 arrays/substep (3x slowdown) and NaNs if `v_nl` is `inf`/`0` *(known open — exact fix)* — `CERTAIN`
* **Where:** `collect.py:321-361, 415-420`
* **Failure scenario:** Called every physics substep (2.4k–6k calls/ep), `limits()` runs `original(dq)`, concatenates Python lists, converts lists to index arrays 15+ times, calls `leg_curve` 4x instead of 1x (`abs(w)`), and divides `act.v_nl / keep["vnl"]` every substep (also yields `NaN` if any driver's `deploy.yaml` uses infinite/zero `v_nl`).
* **Minimal fix:** Precompute module-level ndarrays and update scalar scales once per 20 ms tick (with explicit nominal helper for `nominal_limits`):
```python
_LEGS = np.array(HIP_THIGH + KNEE, dtype=np.intp)
_T_MUL = np.array([1.0] * 8 + [2.0] * 4, dtype=np.float64)
_INV_W_MUL = np.array([1.0] * 8 + [2.0] * 4, dtype=np.float64)

def _legs_fast(dq, kt, s):
    t_kt = _T_MUL * kt
    plateau = t_kt * LEG_PLATEAU
    w = dq[_LEGS] * (_INV_W_MUL / s)
    aw = np.abs(w)
    drive = t_kt * np.clip(np.minimum(LEG_PLATEAU, 53.34 - aw * (0.9759 + 0.04997 * aw)), 0.0, None)
    pos = w >= 0.0
    return np.where(pos, -plateau, -drive), np.where(pos, drive, plateau)

def install_measured_legs(act, scale_state):
    original = act.limits
    def limits(dq):
        lo, hi = original(dq)
        mlo, mhi = _legs_fast(dq, scale_state["kt"], scale_state["s"])
        lo[_LEGS], hi[_LEGS] = mlo, mhi
        scale_state["last_lim"] = (lo.copy(), hi.copy())
        return lo, hi
    act.limits = limits
# Update scale_state["s"] = w["voltage"] * st["sag"] / w["kt"] once per 20 ms tick.
# In nominal_limits(dq): temporarily set scale_state["kt"]=1.0, scale_state["s"]=1.0 (or call _legs_fast(dq, 1.0, 1.0)).
```

#### 8. Next-frame target validity & 1-tick acausal `push_recent` / stale air-drag `v_w` *(known open — deeper)* — `CERTAIN`
* **Where:** `collect.py:466-479, 559, 596-621`
* **Failure scenario:**
  1. `world_forces(t, st.get("v_w", ...))` runs *before* `truths()`: (a) air drag uses 1-tick-stale `v_w` (`0` at tick 0); (b) `truth[k]["push_recent"]` flips to `1.0` at `t == t0` **before** MuJoCo has integrated the push (strictly acausal from `seen[:k+1]`).
  2. For next-frame targets `(seen[k], sent[k]) -> clean[k+1]`: tick `k = 0` has pre-step `tau == 0`; tick `k = T - 1` has no post-action frame (and `k + 1` crosses into the next episode in flat arrays); `clean[k+1, 0:3]` is the *new* unpredictable stick command `c_{k+1}` (not robot dynamics); `seen[k+1]` may be a dropped repeat; and `T` varies with `loop_rate`.
* **Minimal fix:**
  1. Call `truths()` *before* `world_forces()`, passing `push_recent = any(t0 <= t - period < t0 + 0.6 for t0, _, _ in pushes)` (push already applied to physics before tick `t`), then call `world_forces(t, v_w)` with current `v_w`.
  2. Enforce in `dataset.py` (and document/store per-tick validity): next-frame pairs `(k, k+1)` are valid **iff** `epi[k] == epi[k+1]`, `t[k+1] > t[k]`, `step > 0` (for torque/contact targets), `not fallen_up_to[k]`, and target channels are physical sensors `clean[k+1, 3:41]` (never `[0:3]` cmd or `[41:57]` last_action).

#### 9. Rolling resistance `geom_friction[g, 2]` ignored by MuJoCo unless `condim == 6` (and check wheel `geom_priority`) — `CERTAIN` in `collect.py`, `GUESS` on `dhav1w.xml`
* **Where:** `collect.py:63, 172-179, 554, 556`
* **Failure scenario:** Terrain geoms default to `condim=3` (sliding only). MuJoCo ignores `geom_friction[g, 2]` unless `max(condim1, condim2) >= 6`. Unless `dhav1w.xml` explicitly sets `condim="6"` and `priority="1"` on wheel geoms, `rolling` (`surf["c_r"]`) is never simulated (phantom label in `rolling` & `resistance`), and if `priority == 0`, low-`mu` ice/wet friction is overridden by floor friction `1.0`.
* **Minimal fix:** In `apply_model()`:
```python
assert model.geom_priority[g] > 0, f"wheel geom {g} lacks contact priority"
if surf["c_r"] > 0:
    model.geom_condim[g] = 6
```
*(Verify in a 1-episode check that `geom_friction[g, 1]` torsional friction is small/expected when `condim=6`.)*

#### 10. Wheel `slip` projects velocity onto horizontal `[0, 0, 1]` instead of terrain normal `n_ter` — `CERTAIN`
* **Where:** `collect.py:511-517, 543`
* **Failure scenario:** `fwd = np.cross(d.xaxis[j], [0.0, 0.0, 1.0])` stays horizontal on sloped terrain, underestimating wheel-hub velocity along the slope by `cos(slope)`. Driving cleanly uphill at `slope = 25°`, `v = 3.5 m/s` gives phantom slip `3.5 * (1 - cos 25°) = 0.33 m/s > SLIP_FLAG (0.3)` -> false-positive `slip_flag_*` and `event_slip`. Also uses `wheel_geoms[0]` radius for all 4 wheels.
* **Minimal fix:**
```python
for w_idx, (i, j, b) in enumerate(zip(TG_WHEEL_COLS, wjid, wbody)):
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
    fwd = np.cross(d.xaxis[j], n_ter)
    fwd /= np.linalg.norm(fwd) + 1e-9
    slip.append(d.qvel[idx.dof_idx[i]] * model.geom_size[wheel_geoms[w_idx], 0] - float(vel6[3:] @ fwd))
```

#### 11. Silent `[-9, 9]` fallback for missing `twist_command`, plus hardcoded obs scales (`0.25`, `0.05`) and unscaled `[0:3]`/`[41:57]` — `CERTAIN` in code; `GUESS` across all 8 drivers
* **Where:** `collect.py:230, 243, 578-584, 671-673`
* **Failure scenario:**
  1. If any of the 8 drivers' `deploy.yaml` lacks `twist_command` (or uses different key names), `ranges` silently falls back to `[-9, 9]` on all 3 axes; under `--cmd-mode driver`, that driver gets impossible velocity commands and falls on ~100% of episodes (flat across `k_hard`).
  2. `call()` applies `rt.term_clips` to `[0:3]` and `[41:57]` with no `term_scales`, and `Sensors` hardcodes `0.25` (gyro) and `0.05` (joint vel). If any driver has non-unit `velocity_commands`/`last_action` scales, different gyro/vel scales, or different `default_dof_pos`, `f_drv` is mis-scaled (falls) and `seen`/`clean` mix incompatible scales across drivers.
* **Minimal fix:** Raise on missing `twist_command` keys at worker startup (`if "twist_command" not in cfg: raise KeyError(...)`), log all 8 `driver_ranges`, and assert all 8 `rts` share identical obs scales and `default_joint_pos` (applying `term_scales` if present).

---

### P2 — Medium (cluster hangs/OOM, edge-case label bugs)

#### 12. `Pool` forks after importing `numpy` + `matplotlib` (deadlock risk), empty-worker `.npz` shape crash, 512 MB arena RAM, multi-node `run_tag()` — `CERTAIN`
* **Where:** `collect.py:38, 648-653, 704-707, 748-756`
* **Failure scenario:**
  1. Linux `Pool` defaults to `fork` *after* `numpy` (BLAS threadpool) and `plots` (`matplotlib`) are imported — can deadlock on C mutexes that `SIGALRM` cannot interrupt.
  2. If every episode in a worker drops/times out, `np.array(rec["seen"], np.float32)` writes shape `(0,)` instead of `(0, 60)`, crashing `DS.load()`.
  3. `ARENA_BYTES = 512 << 20` × 28 workers = 14.3 GB arenas alone (~32–46 GB total node RAM with PyTorch + `rec` + GC overlap) — OOM risk on 32 GB nodes.
  4. If 4 PBS nodes run under one multi-node `PBS_JOBID` sharing `$HOME`, `run_tag()` (`pbs<JOB>`) + `wid` (`0..27`) still collide across nodes.
* **Minimal fix:**
  * Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MPLBACKEND=Agg` before importing numpy/plots; use `multiprocessing.get_context("spawn").Pool(a.workers)`.
  * In `run_tag()`: append `f"_{socket.gethostname()}"`.
  * In `worker()`: reshape empty arrays (`np.empty((0, 60), np.float32)`, etc.) and `del data, model` before next episode.

#### 13. `drop_recent` misses drops off the back (`x < -5`) or sides (`|y| > 3`) of `t_deck` — `CERTAIN`
* **Where:** `collect.py:68, 537-542`
* **Failure scenario:** `t_deck` spans `x in [-5, 3], y in [-3, 3]`, but `side_now = x_ter > DROP_EDGE_X` only detects exiting `+x`. Under `--cmd-mode driver`, driving backward or turning sideways off the deck leaves `drop_recent == 0.0`.
* **Minimal fix:**
```python
p_ter = R_ter.T @ d.xpos[idx.base_id]
on_deck = (-5.0 <= p_ter[0] <= DROP_EDGE_X) and (-3.0 <= p_ter[1] <= 3.0)
if st["edge_side"] is True and not on_deck:
    st["t_drop"] = t
st["edge_side"] = on_deck
```

#### 14. `delays.action()` returns `float64`, `worlds.npz` skips `timing_on()`, and `ev.rollout` post-clipping / `period` quantization — `CERTAIN` (dtype, `worlds.npz`), `GUESS` (`ev.rollout`)
* **Where:** `collect.py:268-280, 374, 573, 589-595, 621, 745`
* **Failure scenario:**
  1. `self.alpha * self.smooth` and `(1-f)*new + f*old` upcast `a` to `float64`; line 621 returns `torch.float64` instead of `x.dtype`.
  2. `worlds.npz` saves raw `W.draw()` *before* `timing_on(w, delays_always)`, so slicing on `worlds.npz` sees un-zeroed `gyro_bias`/`loop_rate` on `errors_on == 0` episodes.
  3. If `ev.rollout` clips policy output by `rt.raw_action_clip`, `wheel_gain > 1` (line 270) and probes (lines 591-595) are silently clipped in sim while `rec["sent"]` is not.
  4. If `ev.rollout` steps integer substeps `round(rt.policy_dt / sim_dt)`, `t = st["step"] * period` and `truth["tick_s"]` drift from actual `data.time` whenever `loop_rate != 0`.
* **Minimal fix:** Return `torch.tensor(delays.action(a), dtype=x.dtype).unsqueeze(0)`; apply `timing_on(w, a.delays_always)` before saving `worlds.npz`; measure actual tick `dt` from `data.time` on step 1 and verify `ev.rollout` clip behavior.

---

### GO / NO-GO Checklist for Launching the 16,000-Episode Run

**Current status: NO-GO** (multiple P0 bugs will silently corrupt the dataset and inflate falls).

**Must fix BEFORE launch (NO-GO blockers):**
1. **Fix `delays.frame()` delaying/dropping `last_action` `[41:57]` and `cmd` `[0:3]` (#1)** — then re-run the delay-arm & full-settings smoke to see how much of the 43% flat-across-`k_hard` fall rate vanishes.
2. **Fix `use_*` / `torque_headroom` / `motor_bound` mismatch + zero-limit `1e7` blow-up (#2)** — otherwise NLL training explodes on `use_*` / `motor_bound`.
3. **Eliminate `NaN` in `truth["height"]`, abort/drop sim blow-ups on non-finite `qpos`/`qvel`, and separate `fall` from `low_clearance` (#3)**.
4. **Decide & fix `stickiness` (#4)** — either simulate it or drop it from labels.
5. **Add `mujoco.mj_setConst(model, data)` and `geom_rbound` update (#5)**.
6. **Add `--episode-offset` + `SeedSequence([seed, gid])` + split RNG streams (#6)** so the 4 nodes produce disjoint `epi` IDs and zero duplicate seeds.
7. **Optimize `install_measured_legs` (#7)** — recovers ~3x wall-clock speed on the 16k run and eliminates `v_nl=inf/0` NaN risk.
8. **Verify wheel `condim=6` & `priority>0` (#9)** and **verify all 8 drivers' `deploy.yaml` `twist_command` + obs scales (#11)** in a 1-min startup check (zero `[-9, 9]` fallbacks).
9. **Fix `push_recent` 1-tick acausality + stale `v_w` (#8)** and **slope-normal `slip` (#10)** and **`spawn` Pool + empty-worker guard + hostname in `run_tag()` (#12)**.

**GO gate (run a ~200-ep smoke on 1 node after patching):**
* `0` `NaN`/`Inf` values across all `seen`, `clean`, `sent`, `truth` arrays; `max(use_*) <= 1.0`, `max(motor_bound) < 5.0`.
* `seen[t, 41:57] == sent[t-1]` for all `t >= 1` even when `obs_delay_ms > 0` and `drop_p > 0`.
* Fall rate increases monotonically with `k_hard` (not flat at 43%) and per-episode time with `--actuator measured` is within ~1.1x of `--actuator sim`.
* Peak node RAM with 28 workers confirmed safely below node limit (`ARENA_BYTES` × 28).
