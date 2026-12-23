**NO-GO for the full 16,000 episodes.** The 43% figure mixes outcomes, and the collector can save inconsistent observation and torque labels. Delays are the strongest unisolated explanation for failures in easy worlds. At `k_hard = 0`, the decided settings still give roughly 20 ms mean observation delay plus 40 ms mean leg action delay, with a combined configured maximum of 140 ms. The code establishes that exposure. It does not establish how much of the fall rate it caused.

Static review only. `ev` was treated as a black box. The snippets below are proposed edits.

### 1. High · Driver commands and startup differ from the collection contract

**CERTAIN.** `driver` mode intersects each deploy range with the global command box, then clamps forward speed to `v_max(w)`. The wrapper clips again to the deploy range. For example, a driver trained above the world cap gets the cap lifted back to its lower bound. The standing hold coalesces every scheduled transition before 1 s into a single timestamp, so a short first dwell can disappear. The final clip can also turn the hold’s zero into a nonzero command. Missing YAML ranges silently become `[-9, 9]`. [worlds.py:298](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/worlds.py:298) · [collect.py:440](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:440) · [collect.py:577](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:577) · [collect.py:671](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:671)

**Fix.** Read the three deploy keys explicitly and reject missing, nonfinite, or inverted ranges. In `command_schedule`, use the deploy box directly and apply the world cap only in the other modes. Schedule the standing hold before generating the command dwells. Keep the policy’s `velocity_commands` term clip.

```python
# worlds.command_schedule
if mode == "driver":
    if driver_range is None:
        raise ValueError("driver mode requires deploy command ranges")
    lo, hi = driver_range

# Inside the schedule loop
u = c.copy()
if mode != "driver":
    u[0] = np.clip(u[0], CMD_LO[0], vm)

# collect.worker, while reading deploy.yaml
bounds = np.asarray(
    [tw[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], dtype=float
)
if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(
    bounds[:, 0] > bounds[:, 1]
):
    raise ValueError(f"invalid twist_command bounds in {d}/deploy.yaml")
ranges.append((bounds[:, 0], bounds[:, 1]))

# collect.run_episode, before the raw branch
stand_s = 1.0 if w["start"] == 0 and not ctx.get("fixed_cmd") else 0.0
sched = W.command_schedule(
    w, duration - stand_s, rng, mode=cmd_mode, hold=hold,
    driver_range=(lo_d, hi_d),
)
if stand_s:
    zero = np.zeros(3)
    sched = [(0.0, zero, zero)] + [(t0 + stand_s, c, u) for t0, c, u in sched]
# Delete the later max(1.0, t0) block.
```

The zero hold deliberately sends zero through the term clip. Verify that zero lies inside that clip for every driver.

### 2. High · The recorded frame can pair an old command with a new action

**CERTAIN.** `Delays.frame` delays or drops the entire frame, including its raw command. Immediately afterward the wrapper overwrites the driver’s command with the current command. At a reversal, `seen[t]` can say forward while `sent[t]` was inferred with reverse. Also, the action queue seeds itself with the first policy output, so even a 100 ms delay applies that output immediately at startup. The jitter draw is intentionally one-sided, `U[0, jitter_ms]`, with the same increment on legs and wheels. The saved `cmd_delay_ms` is its configured leg mean. [collect.py:247](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:247) · [collect.py:557](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:557) · [collect.py:577](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:577)

**Fix.** Preserve the driver’s existing immediate-command behavior and make the recorded raw stick synchronous too. With neutral prehistory, command delay applies from the first output. Copy the dequeued observation before writing its command, since a dropped frame may reuse the same array.

```python
# Delays.__init__, after obs_k is set
self.frames = deque(maxlen=self.obs_k + 1)
self.acts = deque(
    (np.zeros(16, dtype=np.float32) for _ in range(64)), maxlen=64
)
self.given = self.smooth = None

# call(), after c, u = command(t)
f_clean[:3] = c
f_clean[41:57] = term("last_action", st["a_prev"])
f_seen = delays.frame(sensors(f_clean, tau)).copy()
f_seen[:3] = c
f_drv = f_seen.copy()
f_drv[:3] = term("velocity_commands", u)
```

**CERTAIN on sensor gating.** `errors_on=0` bypasses sensor noise, drop, smoothing and loop-rate variation, while `--delays-always` preserves the three delay draws. With errors enabled, the gyro walk has fixed variance per callback and the gravity filter uses `min(1, period / lag)`. If `grav_lag_s` denotes a time constant and the gyro walk is calibrated at 20 ms, use the following. The hard-coded gyro and joint-velocity scales still require confirmation against the eight runtimes. [collect.py:195](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:195) · [collect.py:225](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:225)

```python
self.walk += r.normal(0, 0.0005 * np.sqrt(self.p / 0.020), 3)
k = 1.0 if self.grav_lag <= 0 else -np.expm1(-self.p / self.grav_lag)
```

### 3. High · Torque utilization pairs force with a future voltage limit

**CERTAIN.** The callback reads the previous actuator force, computes sag, writes the new actuator scales, then divides that force by the new limit at the callback’s `qvel`. For example, a loaded knee can deliver torque under the previous voltage and then be labeled far above 100% utilization after the voltage drops. The mismatch propagates into `saturated`, `event_saturation`, and `torque_headroom`. `nominal_limits()` also mutates live actuator state and invokes the measured path again. [collect.py:415](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:415) · [collect.py:518](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:518) · [collect.py:597](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:597)

**Fix.** Capture limits at the control call and pair them with joint-side torque from the completed physics step. Use the same `tau` for flex and power. **GUESS pending an `ev` smoke:** the final `limits()` call is the one used for the last physics step. A timestamp check is necessary. Confirm the pairing with a deliberately clipped joint before enabling these targets.

```python
# Wrap the installed limits method once, after installing the measured curve.
control_limits = rt.actuator.limits
sample = {"t": -np.inf, "dq": np.empty(16), "lo": np.empty(16), "hi": np.empty(16)}

def capture_limits(dq):
    lo, hi = control_limits(dq)
    sample["t"] = float(data.time)
    np.copyto(sample["dq"], dq)
    np.copyto(sample["lo"], lo)
    np.copyto(sample["hi"], hi)
    return lo, hi

rt.actuator.limits = capture_limits

# At the policy callback, before writing the next sag.
tau = data.qfrc_actuator[idx.dof_idx].copy()
paired = np.isclose(
    sample["t"] + model.opt.timestep, data.time, rtol=0, atol=1e-8
)
use = np.full(16, np.nan)
if paired:
    limit = np.where(tau >= 0, sample["hi"], -sample["lo"])
    np.divide(np.abs(tau), limit, out=use, where=limit > 1e-6)
    use[(tau == 0) & (limit == 0)] = 0.0

saturated = float(np.any(use > 0.98)) if np.isfinite(use).all() else np.nan
```

Pass `use` and `saturated` into `truths`. Delete its live `limits()` calls and write `motor_bound = np.nan` until there is a calibrated definition. The declared `kt * voltage` world factor is not a scalar multiplier of the speed-dependent measured envelope. Compute the next sag after sampling, using `tau * sample["dq"]` when paired. If the smoke cannot establish the pairing, keep the torque-use targets masked.

### 4. High · The fall rate and next-frame targets need separate validity

**CERTAIN.** An upright frame with clearance below 0.12 m is labeled `fall`. The raw arm reports only final tilt, so a tip followed by recovery can count in the wrapped arm and disappear from the raw metric. A short rollout can return normally and be counted as a successful episode. Numerical warnings and simulation-clock resets have no dedicated outcome. [collect.py:432](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:432) · [collect.py:565](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:565) · [collect.py:630](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:630) · [targets.py:33](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/targets.py:33)

**Fix.** Keep tilt and clearance separate. Check numeric warnings during and after the rollout and use the actual simulation clock. Validate the full time span before counting a success. Save a per-target next-frame validity mask, including for the last row of each episode.

```python
# Truth row. Add low_clearance as an aux target.
"fall": float(tilt > FALL_TILT),
"low_clearance": float(height < FALL_HEIGHT) if np.isfinite(height) else np.nan,

# Define once per episode, call at each callback and once after rollout.
bad_warnings = tuple(
    int(getattr(mujoco.mjtWarning, name))
    for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL")
)

def check_sim():
    now = float(data.time)
    if (not np.isfinite(now) or now < st.get("last_sim_t", now)
            or any(data.warning[i].number for i in bad_warnings)
            or not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()):
        raise FloatingPointError("invalid MuJoCo state or simulation clock")
    st["last_sim_t"] = now
    return now - st.setdefault("first_sim_t", now)

# At callback entry. After ev.rollout, call check_sim() again and check coverage.
t = check_sim()

# When constructing next-frame targets. truth, t and epi are stacked worker arrays.
next_valid = np.zeros_like(truth, dtype=bool)
adjacent = (epi[:-1] == epi[1:]) & np.isclose(
    np.diff(t), truth[:-1, TG.INDEX["tick_s"]], rtol=0, atol=2e-6
)
next_valid[:-1] = adjacent[:, None] & np.isfinite(truth[1:])
```

Verify that `ev` actually uses `period` as callback spacing. If its cadence is quantized to physics steps, save the effective `tick_s` and use it for delay conversion. Count tilt falls, low clearance, numerical failures, and short rollouts separately. Use `end_tilt_exceeded` for the raw endpoint metric.

### 5. High · A native stall can still hold a shard

**CERTAIN.** The worker returns one result and writes one part after its entire batch. The existing alarm can raise when Python regains control. **GUESS about the observed hang.** Model compilation, contact solving in dense terrain, or model inference could stall inside native code. The bounded delay queues and fixed-duration schedule provide no obvious Python infinite loop. A native worker exit can also strand a `Pool.imap_unordered` result. [collect.py:74](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:74) · [collect.py:380](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:380) · [collect.py:684](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:684) · [collect.py:754](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:754)

**Fix.** Keep the soft timeout. Add a native watchdog and use an executor that surfaces a dead worker. This makes the shard fail visibly. A worker killed before writing its part still needs to be rerun.

```python
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import faulthandler

# Around each existing episode try block
faulthandler.dump_traceback_later(args["episode_timeout"] + 30, exit=True)
try:
    # Existing alarm, rollout and exception handling.
    ...
finally:
    signal.alarm(0)
    faulthandler.cancel_dump_traceback_later()

# Replace the Pool block in main().
with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
    for future in as_completed(pool.submit(worker, job) for job in jobs):
        print("worker done", future.result(), flush=True)
```

### 6. Medium · The measured hot path creates redundant arrays and evaluates both motoring directions

**CERTAIN.** Each call computes all original limits, allocates two scale vectors, and evaluates the polynomial twice for each leg group. The torque-label path calls it twice more per policy tick. The polynomial also remains slightly positive at the specified cutoff. The code’s sign logic is internally consistent with motoring torque sharing the sign of joint speed. Full-plateau braking and the voltage scaling remain modeling assumptions. The 3× episode slowdown has not been attributed to this function alone. [collect.py:315](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:315) · [collect.py:346](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:346)

**Fix.** Evaluate the absolute-speed envelope once for all legs. Use the known episode `kt` and speed scale from the sag update, with no division by nominal per-joint limits. Keep delegating wheel limits to the original method.

```python
LEG_COLS = np.array(HIP_THIGH + KNEE)
LEG_RATIO = np.array([1.0] * len(HIP_THIGH) + [2.0] * len(KNEE))

def leg_curve(w):
    fit = 53.34 - w * (0.9759 + 0.04997 * w)
    return np.where(w <= 24.33, np.clip(fit, 0.0, LEG_PLATEAU), 0.0)

def install_measured_legs(act, kt, speed_scale):
    original = act.limits
    torque_scale = kt * LEG_RATIO
    plateau = LEG_PLATEAU * torque_scale

    def limits(dq):
        lo, hi = original(dq)
        speed = np.asarray(dq)[LEG_COLS]
        drive = torque_scale * leg_curve(np.abs(speed) * LEG_RATIO / speed_scale())
        lo[LEG_COLS] = -np.where(speed <= 0, drive, plateau)
        hi[LEG_COLS] = np.where(speed >= 0, drive, plateau)
        return lo, hi

    act.limits = limits

# After st is initialized
install_measured_legs(
    rt.actuator, w["kt"],
    lambda: w["voltage"] * st.get("sag", 1.0) / w["kt"],
)
```

This keeps N·m and joint rad/s throughout, with twice the torque and half the speed for the knee. Verify that `ev` passes joint-side speeds and consumes the returned limits as joint-side torques. Profile wrapped seconds per episode after removing the label-time evaluations.

### 7. Medium · Slip and stickiness can describe physics the wheel never experienced

**CERTAIN.** Slip uses the first wheel’s radius for all wheels, a world-up tangent, and body velocity plus hinge speed. That omits carrier motion at the contact point and records a continuous slip target even in flight. `world_forces()` applies pushes and drag but never applies the saved stickiness bound. `vx_com` itself uses the base subtree’s CoM velocity and a level-heading projection, as specified. The heading becomes undefined near vertical. **GUESS.** Whether derived MuJoCo positions and velocities are current at callback entry depends on `ev`. [collect.py:466](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:466) · [collect.py:495](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:495) · [collect.py:528](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:528) · [collect.py:555](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:555)

**Fix.** Compute longitudinal slip at loaded wheel contacts. Replace the old wheel loop with the following calculation inside the wheel contact branch, after `mj_contactForce`. Use `NaN` for the unapplied stickiness target. The derived world table already retains the soil bound.

```python
slip = np.full(4, np.nan)  # Before the contact loop.

# In the wheel-contact branch.
if c.efc_address >= 0 and f6[0] > 5.0:
    touch[j] = 1.0  # Move the unconditional touch assignment here.
    normal = np.asarray(c.frame[:3])
    if normal @ n_ter < 0:
        normal = -normal
    forward = np.cross(d.xaxis[wjid[j]], normal)
    norm = np.linalg.norm(forward)
    if norm > 1e-8:
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_GEOM, other, vel6, 0)
        point_v = vel6[3:] + np.cross(vel6[:3], c.pos - d.geom_xpos[other])
        value = -float(point_v @ (forward / norm))
        if not np.isfinite(slip[j]) or abs(value) > abs(slip[j]):
            slip[j] = value

# In the truth row
"stickiness": np.nan,
```

For `vx_com` and `vy_com`, write `NaN` when `np.linalg.norm(rot[:2, 0]) < 1e-6`. Check pose, CoM velocity, and slip against a flat straight rollout before using them as targets.

### 8. Medium · The accepted budget and episode identities can drift from the launch plan

**CERTAIN.** The sampler redraws `k` after rejection, so accepted `k` need not be uniform. `k_hard` counts selected knobs, including sensor knobs that may be gated off. Four launches with the same seed and arguments replay the same world prefix. Even with distinct run seeds, the episode RNG seeds are drawn from a 31-bit space and can collide. [worlds.py:217](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/worlds.py:217) · [worlds.py:231](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/worlds.py:231) · [worlds.py:250](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/worlds.py:250) · [collect.py:741](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:741)

**Fix.** Draw `pending_k` once per accepted slot and clear it only on acceptance. Generate the global 16k world plan from one master seed and partition global episode IDs into disjoint ranges. Give each shard its own output directory.

```python
# worlds.draw, before the rejection loop.
pending_k = None

# In the budget branch.
if pending_k is None:
    pending_k = int(rng.integers(0, budget + 1))
k = pending_k

# In the acceptance branch, before worlds.append(w).
w["seed"] = (int(seed) << 64) | len(worlds)
pending_k = None

# In collect.main, after drawing the global plan. shard_index is 0 through 3.
start = a.episodes * shard_index // 4
stop = a.episodes * (shard_index + 1) // 4
jobs = [
    (i, [(e, worlds[e]) for e in range(start + i, stop, a.workers)], args)
    for i in range(a.workers)
]
```

### Launch decision

- **GO for a bounded PBS smoke** with the decided settings. Run the pending seed-paired delay arms and include a measured-by-delay comparison on easy worlds across all eight drivers. Report tilt, low clearance, numerical failures, short rollouts, and wall time separately.
- **NO-GO for 16k** until the smoke verifies the driver command path, force-to-limit pairing, actual callback cadence, next-frame masks, and unique global episode IDs. Confirm shard wall time from the measured runtime distribution and count 16,000 successful, full-duration episodes across the four output directories.