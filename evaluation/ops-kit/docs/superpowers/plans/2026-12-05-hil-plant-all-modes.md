# HIL plant on every scoring mode

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Every mode that scores a policy simulates the same measured robot: P50 legs and a 33–35 rad/s wheel, so the result does not depend on which benchmark was picked. A separate audit then walks the whole HIL pipeline, one link at a time, and records whether that link matches the measured robot.

**Architecture:** The official bench already applies this plant in `HardwareActuator`. The other scoring paths (`drive`, `envsuite`, `s2r_bench`) still take the wheel ceiling, and in envsuite the leg law, from `deploy.yaml`'s old linear actuator. Each path grows a clip wrapper with the same six constants and the same wheel DC formula as `HardwareActuator`. `deploy.yaml` is not edited. The organizer parity table keeps their published 45 rad/s numbers for a parity check. A scored run does not use that table as the motor. `drive_model=official` and a `legacy` flag stay as an explicit opt-in and the report names them.

**Tech Stack:** Python, numpy, pytest. Three trees: `ops_kit` (drive world), `sim2real-bench/envsuite`, `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench`. Interpreter: `/Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/python`.

## Status (6 Dec 2026)

Tasks 1-13 are done and pushed. `ops_kit` `1b0aba6` and the follow-up on `main` (catalog keeps the surviving
copy of a duplicate, farm default is the two boards on Internet Sharing, in-process slope/IMU checked).
`sim2real-bench` `0b50094` (envsuite 1.2.3) with `uv.lock` bumped to 1.2.3. `light-matter` `6502a2f` on `main`
and `p50-plant-imu`. `sim2real_env` README pointer pushed. `sim2real_bench` clips a sim2real profile with the
measured motors and reads a geometric slope from the body quaternion.

Still open, and only on the robot: macOS Local Network for the Python that runs `hil.py`, a real farm run,
a full ladder on the boards, and calibrating the MODEL delays, the braking side and soft ground. The record
is `ops_kit/hil/docs/DONE.md` and `ops_kit/hil/docs/HIL_FULL_PIPELINE_AUDIT.md`.

Checked on 5 Dec: `ops_kit/hil/tests` 309 passed; `sim2real-bench/tests` 291 passed, 2 skipped;
`s2r_bench/test_plant.py` 6 passed; one closed-loop run per world and a three-lane farm rehearsal, all with the
brain on the Mac (no run on a Pi in this pass).

**Rule added on 5 Dec: an audit finding is implemented right after the audit, in the same session.** The audit
is not a list for later. For each finding: write the failing test, fix the code, run the test, run the mode
closed-loop against a brain, then record the row in the audit as `matches`. A row stays `gap` only when the fix
is outside this rig's files or needs the robot (it then says which).

## Global Constraints

- Leg limit, joint side, symmetric in all four quadrants: `tau = gear * clip(53.34 - 0.9759*|w_m| - 0.04997*w_m^2, 0, 38.71)` with `w_m = |dq| * gear`, `gear = 2` on the calf and `1` on hip and thigh. Calf plateau is 77.42 N·m, hip/thigh zero-torque speed is 24.33 rad/s, calf zero-torque speed is 12.17 rad/s.
- Legs scale by `leg_kt * voltage * sag`. Wheels scale stall and effort by `wheel_kt * voltage * sag`. Wheel no-load speed is absolute and is not scaled by voltage or kt.
- Wheel law: stall 14 N·m, no-load default 34.0 rad/s, scenarios may set 33.0–35.0. Same clip as `HardwareActuator.clip` (`v_corner = v_nl * (1 + eff/sat)`, then the linear DC bounds).
- Do not edit `policy/deploy.yaml` or `policy/SHA256SUMS`. Do not retrain or rewrite a policy.
- A run report prints one plant line: `P50` or `legacy`, and the wheel no-load in rad/s.
- `legacy` / `drive_model=official` keeps the linear DC law from the actuator (40/80/14 N·m, wheel no-load 45 rad/s) and is never the default.
- Pytest with `PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

---

### Task 1: Drive world uses the 34 rad/s wheel

**Files:**
- Modify: `ops_kit/hil/envelope.py` (`WHEEL_MODELS`, `apply_wheel` around line 339)
- Modify: `ops_kit/hil/hil_factors.py` (`_V_NL_DAMP` at line 41, the balance at line 973)
- Test: `ops_kit/hil/tests/test_envelope.py`

**Interfaces:**
- Consumes: the wheel DC formula in `ops_kit/official_bench_package/official_contract.py` `HardwareActuator.clip` (lines 304–312).
- Produces: `apply_wheel(rt, "official")` sets wheel no-load to 34.0 rad/s absolute. `apply_wheel(rt, "derated")` scales stall by 0.60 and no-load by 0.85 from that 34.0 (28.9 rad/s), not from 45. `apply_wheel(rt, "legacy")` leaves the actuator's own 45 rad/s.

- [x] **Step 1: Write the failing test**

Add to `ops_kit/hil/tests/test_envelope.py`. Build a stand-in actuator with `v_nl` 45 on four wheel joints and `sat` 14, then call `apply_wheel`.

```python
def test_official_wheel_is_absolute_34_not_the_45_placeholder():
    rt = _rt_with_wheel_vnl(45.0)
    out = envelope.apply_wheel(rt, "official")
    assert out["wheel_model"] == "official"
    assert out["wheel_vnl"] == 34.0
    vnl = _wheel_vnl(rt.actuator)
    assert vnl == pytest.approx(34.0)

def test_derated_wheel_scales_the_real_no_load():
    rt = _rt_with_wheel_vnl(45.0)
    out = envelope.apply_wheel(rt, "derated")
    assert _wheel_vnl(rt.actuator) == pytest.approx(34.0 * 0.85)

def test_legacy_wheel_keeps_the_actuator_placeholder():
    rt = _rt_with_wheel_vnl(45.0)
    out = envelope.apply_wheel(rt, "legacy")
    assert out["wheel_model"] == "legacy"
    assert _wheel_vnl(rt.actuator) == pytest.approx(45.0)
```

`_rt_with_wheel_vnl` and `_wheel_vnl` go in the same test file. `_wheel_vnl` reads `v_nl` off the wheel joints of whatever wrapper `apply_wheel` returned.

- [x] **Step 2: Run the test to verify it fails**

Run from `ops_kit/hil`:

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  tests/test_envelope.py::test_official_wheel_is_absolute_34_not_the_45_placeholder -q
```

Expected: FAIL. `apply_wheel(..., "official")` currently returns without changing `v_nl`, and `"legacy"` is not a choice.

- [x] **Step 3: Implement**

In `envelope.py`:

```python
WHEEL_MODELS = ("official", "derated", "legacy")
WHEEL_NO_LOAD = 34.0          # absolute rad/s. The actuator's 45 is the deploy.yaml placeholder.
WHEEL_STALL = 14.0

def apply_wheel(rt, model: str = "official") -> dict:
    if model not in WHEEL_MODELS:
        raise ValueError(f"wheel model must be one of {WHEEL_MODELS}; got {model!r}")
    act = getattr(rt, "actuator", None)
    if act is None or model == "legacy":
        return {"wheel_model": "legacy" if model == "legacy" else "official",
                "wheel_vnl": 45.0, "note": "actuator placeholder, not the measured plant"}
    while isinstance(act, (WheelScale, WheelNoLoad)):
        act = act._inner
    if model == "derated":
        rt.actuator = WheelNoLoad(WheelScale(act, *DERATE_WHEEL), WHEEL_NO_LOAD * DERATE_WHEEL[1])
        return {"wheel_model": "derated", "wheel_vnl": WHEEL_NO_LOAD * DERATE_WHEEL[1]}
    rt.actuator = WheelNoLoad(act, WHEEL_NO_LOAD)
    return {"wheel_model": "official", "wheel_vnl": WHEEL_NO_LOAD}
```

`WheelNoLoad` sits outside `WheelScale`. It overwrites wheel `v_nl` with the absolute value, so the derated path does not scale 45 and then scale again:

```python
class WheelNoLoad:
    """Absolute wheel no-load, rad/s. Ignores the actuator's own v_nl on wheel joints."""

    def __init__(self, inner, v_nl: float):
        self._inner = inner
        self.v_nl = float(v_nl)

    def limits(self, dq):
        lo, hi = self._inner.limits(dq)
        # Recompute the four wheel columns from the inner stall and this v_nl.
        # v_corner = v_nl * (1 + eff/sat); hi = min(sat * (1 - v/v_nl), eff).
        return _wheel_dc_limits(self._inner, lo, hi, dq, self.v_nl)

    def clip(self, tau, dq):
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau, dtype=np.float64), lo, hi), lo, hi

    def __getattr__(self, name):
        return getattr(self._inner, name)
```

`_wheel_dc_limits` uses the inner actuator's wheel stall (14 N·m, or 14 × 0.60 after `WheelScale`) and `self.v_nl`. Stall is not read from `deploy.yaml`. Update the docstring that still says "45 rad/s no-load is a PLACEHOLDER".

In `hil_factors.py` the free-spin balance used `_V_NL_DAMP = 45` and a reference speed of 40 rad/s (`14 * (1 - 40/45) - 0.2) / 40 = 0.03388889`). Set `_V_NL_DAMP = 34.0`. Recompute `_B_W_VNL` at 30 rad/s, which is inside the real curve:

```python
_V_NL_DAMP = 34.0
_B_W_REF_W = 30.0
_B_W_VNL = (_TAU_STALL * (1.0 - _B_W_REF_W / _V_NL_DAMP) - _COULOMB0) / _B_W_REF_W
```

The default factor `wheel_w_max` becomes 34.0. A stored scenario that passes `wheel_v_nl` explicitly is left alone.

- [x] **Step 4: Run the envelope tests**

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  tests/test_envelope.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit in `ops_kit`** (not run: see Status)

```bash
git add hil/envelope.py hil/hil_factors.py hil/tests/test_envelope.py
git commit -m "$(cat <<'EOF'
hil: drive-world wheels use the measured 34 rad/s no-load

The default wheel mode was the deploy.yaml 45 rad/s placeholder. official
now sets an absolute 34 rad/s, derated scales that, and legacy keeps the
placeholder for an old run.
EOF
)"
```

---

### Task 2: envsuite clips with the P50 plant

**Files:**
- Create: `sim2real-bench/envsuite/plant.py`
- Modify: `sim2real-bench/envsuite/sim.py` (the `motor.clip` call near line 538, and `build` of `DCMotor` near line 346)
- Test: `sim2real-bench/tests/test_plant.py`

**Interfaces:**
- Consumes: `Contract` and `DCMotor.clip` in `sim2real-bench/envsuite/contract.py`.
- Produces: `MeasuredPlant.clip(tau, dq) -> np.ndarray`, same shape as `DCMotor.clip`. `motor_for(contract, mode)` returns `MeasuredPlant` when `mode` is `"p50"` (the default) and `DCMotor` when `mode` is `"legacy"`.

- [x] **Step 1: Write the failing test**

`sim2real-bench/tests/test_plant.py`:

```python
import numpy as np
from envsuite.plant import MeasuredPlant

# Joint order is the robot's: hip, thigh, calf, wheel, repeated four times.
CALF = [2, 6, 10, 14]
WHEEL = [3, 7, 11, 15]

def test_p50_hip_plateau_and_calf_double():
    plant = MeasuredPlant.zeros()
    dq = np.zeros(16)
    lim = plant.leg_limit(dq)
    assert lim[0] == pytest.approx(38.71)
    assert lim[CALF[0]] == pytest.approx(77.42)

def test_p50_is_symmetric():
    plant = MeasuredPlant.zeros()
    dq = np.zeros(16)
    dq[0] = 10.0
    tau = np.full(16, 1.0e6)
    hi = plant.clip(tau, dq)[0]
    lo = plant.clip(-tau, -dq)[0]
    assert hi == pytest.approx(-lo)

def test_wheel_no_load_is_34_and_stall_is_14():
    plant = MeasuredPlant.zeros()
    dq = np.zeros(16)
    stalled = plant.clip(np.full(16, 1.0e6), dq)
    assert stalled[WHEEL[0]] == pytest.approx(14.0)
    dq[WHEEL[0]] = 34.0
    assert abs(plant.clip(np.full(16, 1.0e6), dq)[WHEEL[0]]) < 1e-6

def test_legacy_keeps_the_linear_dc_motor():
    from envsuite.plant import motor_for
    from envsuite.contract import DCMotor
    motor = motor_for(_contract_with_wheel_vnl(45.0), "legacy")
    assert isinstance(motor, DCMotor)
```

`_contract_with_wheel_vnl` builds a `Contract` whose wheel `velocity_limit` is 45.

- [x] **Step 2: Run the test to verify it fails**

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/sim2real-bench
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  tests/test_plant.py -q
```

Expected: FAIL with `ModuleNotFoundError: envsuite.plant`.

- [x] **Step 3: Implement `plant.py` and use it at the clip site**

`MeasuredPlant` holds `leg_scale`, `wheel_scale`, `sag`, and `wheel_vnl` (default 34.0). `leg_limit` is the formula in Global Constraints. `clip` writes leg bounds from that limit and wheel bounds with the `HardwareActuator.clip` wheel block. `sim.py` builds the motor with `motor_for(c, mode)` instead of `DCMotor(...)`. The default `mode` is `"p50"`. `"legacy"` is selected only when the caller passes it. `apply_hw_limits` no longer lets `wheel_no_load_from_deploy` put 45 rad/s back under the default plant: under `"p50"` the wheel no-load stays 34 even when `deploy.yaml` says 45.

- [x] **Step 4: Run the plant tests and the existing envsuite realism tests**

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  tests/test_plant.py tests/test_realism.py -q
```

Expected: PASS. A realism test that asserted a wheel no-load of 45 under the default profile is updated to 34; a test that asks for `legacy` still expects 45.

- [x] **Step 5: Commit in the sim2real-bench repo** (`790c567`)

```bash
git add envsuite/plant.py envsuite/sim.py tests/test_plant.py tests/test_realism.py
git commit -m "$(cat <<'EOF'
envsuite: score policies on the P50 plant

The default motor followed deploy.yaml, so legs stayed on the linear DC law
and wheels kept the 45 rad/s placeholder. The default clip is now the P50
curve and a 34 rad/s wheel; legacy keeps the old DC motor.
EOF
)"
```

---

### Task 3: s2r_bench wheels use 34 rad/s by default

**Files:**
- Modify: `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench/s2r.py` (`torque`, line 376)
- Test: `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench/test_plant.py` (create it)

**Interfaces:**
- Consumes: `torque()` already replaces the 12 leg bounds with the P50 curve. Wheel joints are indices 3, 7, 11, 15. `rt.actuator.clip` still returns the deploy.yaml DC bounds.
- Produces: `torque()` takes `wheel_wmax: float = 34.0`. The four wheel bounds are recomputed with the DC formula at that no-load and stall 14 N·m, then scaled by `wheel_kt * voltage * sag`. Passing `wheel_wmax=45.0` reproduces the old wheel law.

- [x] **Step 1: Write the failing test**

```python
def test_s2r_wheel_no_load_defaults_to_34():
    dq = np.zeros(16)
    dq[3] = 34.0
    tau = plant.torque(rt, targets=np.full(16, 100.0), q=np.zeros(16), dq=dq,
                       pos_mask=LEG_MASK, t=0.0)
    assert abs(tau[3]) < 1e-6

def test_s2r_wheel_stall_is_14():
    tau = plant.torque(rt, targets=np.full(16, 100.0), q=np.zeros(16), dq=np.zeros(16),
                       pos_mask=LEG_MASK, t=0.0)
    assert tau[3] == pytest.approx(14.0)
```

`rt.actuator.clip` in the stand-in returns ±100 on the wheels, which is what a 45 rad/s law allows at zero speed if someone confuses stall with the placeholder. The assertion is that `torque` does not pass that through.

- [x] **Step 2: Run the test to verify it fails**

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/light-matter
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench/test_plant.py -q
```

Expected: FAIL, because the wheel bound still comes from `rt.actuator.clip`.

- [x] **Step 3: Implement**

After the leg overwrite in `torque`, overwrite the four wheel entries. Use stall 14 N·m and `wheel_wmax` (default 34.0). Scale stall by `self.P["motor_strength"]` on the wheel joints only when that array is present; do not scale `wheel_wmax`. A caller that already passed `--wheel-vel-max` keeps passing it by setting `wheel_wmax` on the profile. The profile default becomes 34.0, so a run with no flag matches the official bench.

- [x] **Step 4: Run the test**

Same command as step 2. Expected: PASS.

- [x] **Step 5: Commit in `light-matter`** (`ee1c698`, together with Task 5)

```bash
git add FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench/s2r.py \
        FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench/test_plant.py
git commit -m "$(cat <<'EOF'
s2r: default the wheel no-load to the measured 34 rad/s

Leg torque already used the P50 curve. The wheels still followed the
actuator, which takes 45 rad/s from deploy.yaml. The default is now the
same absolute 34 rad/s as the official bench.
EOF
)"
```

---

### Task 4: The report names the plant, and the parity table stays a table

**Files:**
- Modify: `ops_kit/hil/s2r_hil.py` (the hardware dict written around the drive/wheel summary, and the startup line near line 1354)
- Modify: `ops_kit/hil/body.py` (the envsuite hardware dict near line 486, which currently says `"n/a (envsuite torque law)"`)
- Test: `ops_kit/hil/tests/test_s2r_hil.py` (the test that already asserts `drive_model == "p50"`)

**Interfaces:**
- Consumes: `apply_wheel`'s return dict from Task 1 (`wheel_model`, `wheel_vnl`).
- Produces: every run summary contains `plant: "p50"` or `plant: "legacy"` and `wheel_vnl` as a float. `organizer_parity.WHEEL_NO_LOAD` stays 45.0, because that table records the organizer's published constant. The test in `test_organizer_parity.py` that asserts `velocity_limit == 45.0` stays. No scored path reads `WHEEL_NO_LOAD` as the motor.

- [x] **Step 1: Write the failing test**

Extend the existing s2r_hil summary test:

```python
def test_summary_names_the_measured_plant():
    summary = _summary_for_defaults()
    assert summary["plant"] == "p50"
    assert summary["wheel_vnl"] == 34.0

def test_legacy_drive_is_named():
    summary = _summary_for(drive_model="official", wheel_model="legacy")
    assert summary["plant"] == "legacy"
    assert summary["wheel_vnl"] == 45.0
```

- [x] **Step 2: Run it and confirm it fails**

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/ops_kit/hil
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  tests/test_s2r_hil.py::test_summary_names_the_measured_plant -q
```

Expected: FAIL with `KeyError: 'plant'`.

- [x] **Step 3: Implement**

`body.py` for the envsuite world writes `"plant": "p50", "wheel_vnl": 34.0` instead of `"n/a (envsuite torque law)"`. The startup print in `s2r_hil.py` includes `plant p50, wheel no-load 34 rad/s`. When `drive_model == "official"` or `wheel_model == "legacy"`, both fields say `legacy` and 45.0.

- [x] **Step 4: Run the hil tests that cover the summary**

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/par_04/code_playground/interiit_26/xTerra/.mujoco-venv/bin/pytest \
  tests/test_s2r_hil.py tests/test_organizer_parity.py tests/test_envelope.py -q
```

Expected: PASS. The parity test still sees 45.0 in the organizer table.

- [ ] **Step 5: Commit in `ops_kit`** (not run: see Status)

```bash
git add hil/s2r_hil.py hil/body.py hil/tests/test_s2r_hil.py
git commit -m "$(cat <<'EOF'
hil: name the plant on every run summary

A scored run records plant p50 and wheel no-load 34 rad/s. legacy is
recorded when the caller asked for the old law. The organizer parity
table still holds their published 45 rad/s constant and is not the motor.
EOF
)"
```

---

### Task 5: Record it in the audit

**Files:**
- Modify: `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/HIL_PIPELINE_AUDIT.md` (the status section after the fixes table)

**Interfaces:**
- Consumes: the four commits above.
- Produces: one status row per mode, so the audit stops saying only the official bench was updated.

- [x] **Step 1: Add the rows**

Under "Status after the fixes", add:

| Mode | Plant |
|---|---|
| `official` bench | P50 legs, wheel 33–35 (already, `b55fbe3`) |
| `drive` default | P50 legs, wheel 34 absolute (Task 1) |
| `envsuite` | P50 legs, wheel 34 absolute (Task 2) |
| `s2r_bench` | P50 legs, wheel 34 absolute unless the profile overrides it (Task 3) |
| `legacy` / `drive_model=official` | old linear DC law, opt-in only, named in the report |
| organizer parity table | still their published 45 rad/s; not used as the motor |
| `deploy.yaml` | unchanged, checksummed, not read as the plant |

- [x] **Step 2: Commit in `light-matter`** (`ee1c698`)

```bash
git add FINAL_V3_ORIG_STAIR_V2_BUNDLE/HIL_PIPELINE_AUDIT.md
git commit -m "$(cat <<'EOF'
hil audit: every scoring mode now uses the measured plant

drive, envsuite, and s2r were still taking the wheel ceiling from the
45 rad/s placeholder. They now use the same P50 legs and 34 rad/s wheel
as the official bench. legacy stays an explicit opt-in.
EOF
)"
```

No push.

---

### Task 6: Audit the whole HIL pipeline

This task writes the audit. It does not change a plant, a policy, or `deploy.yaml`. Tasks 1–4 are the plant fixes. This task checks those fixes and every other link a policy passes through, and leaves a gap as a gap.

**Files:**
- Create: `ops_kit/hil/docs/HIL_FULL_PIPELINE_AUDIT.md`
- Modify: `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/HIL_PIPELINE_AUDIT.md` (one pointer at the top of the status section, after Task 5 has added the plant rows)

**Interfaces:**
- Consumes: the plant line from Task 4 (`plant`, `wheel_vnl`) and the suite names in `ops_kit/hil/hil.py` (`stage1_smoke` through `stage7_organiser`, `ladder`, `everything`).
- Produces: one row per pipeline link. Verdict is one of `matches`, `gap`, `assumption`, `opt-in`. A `gap` row names the file and the line that is wrong. An `assumption` row names the number and says it has not been measured on the robot.

The pipeline under test is the one in `ops_kit/hil/README.md`: the Mac runs the body, the Pi runs the policy, UDP carries sensors and targets, and `hil.py bench` scores the run.

```
Mac body.py / s2r_hil.py          Pi onboard.py
world, sensors, command  --47010-->  obs, policy, 16 targets
newest targets       <--47011--
hil.py bench scores the report
```

- [x] **Step 1: Write the checklist, with the current verdict filled in from the code**

Create `ops_kit/hil/docs/HIL_FULL_PIPELINE_AUDIT.md` with this table. Confirm each cited line before writing the verdict. Where Tasks 1–4 have landed, the plant rows say `matches`. Where they have not landed yet, those rows say `gap` and name the task that closes them.

| Link | Where | What "correct" means | Verdict |
|---|---|---|---|
| Official bench plant | `ops_kit/official_bench_package/official_contract.py` `HardwareActuator` | P50 legs, wheel no-load from `wheel_wmax` default 34 | matches (`b55fbe3`) |
| Drive-world legs | `ops_kit/hil/envelope.py` `apply_drive` default `p50` | Measured P50 wrapper, not the linear 40/80 law | matches |
| Drive-world wheels | `ops_kit/hil/envelope.py` `apply_wheel` | Absolute 34 rad/s, not the 45 placeholder | gap until Task 1, then matches |
| Drive-world brake | `envelope.py` default `mirror` | Braking follows the drive curve. `plateau` and `brk60` stay opt-in | opt-in. The braking side was never measured |
| envsuite motor | `sim2real-bench/envsuite/sim.py` `apply_hw_limits` | P50 legs, wheel 34, deploy.yaml actuator block ignored | gap until Task 2, then matches |
| s2r wheels | `s2r_bench/s2r.py` `torque` | Wheel no-load defaults to 34. Legs already use P50 | gap until Task 3, then matches |
| legacy opt-in | `drive_model=official`, `wheel_model=legacy` | Old linear law, named `legacy` in the report, never the default | opt-in |
| Organizer parity table | `organizer_parity.py` `WHEEL_NO_LOAD = 45` | Records their published constant. No scored path uses it as the motor | matches once Task 4 lands. The constant itself stays 45 |
| deploy.yaml | `policy/deploy.yaml` | Checksummed policy file. Not the plant | matches. Left unchanged on purpose |
| Observation | `ops_kit/hil/controller.py` | `num_one_step_obs * history_size` from the policy's own `deploy.yaml`, history order `term_major_oldest_first` | read `controller.py` and record matches or gap |
| Onboard safety | `onboard.py` | No sensors for 0.1 s stops sending. No command for 0.5 s sends the damp pose. `run_id=0` does not prime policy state | read `onboard.py` and record matches or gap |
| Torch threads | `controller.py` `check_torch_threads`, `runtime.py` | Default 1. aarch64 `+cu*` at threads ≥ 2 is refused before `set_num_threads` | matches (`b422e2f`) |
| Pi timing path | `rpi4/latency_check.py` imported by `runtime.py` | `hil.py runtime pi` finishes and writes `<stem>_threads.json` | matches on the Pi deploy refreshed with `b422e2f` |
| Tick budget | report `over_20ms`, `scoring.py` | 20 ms tick. A policy slower than that is a fail of the policy, not a broken rig | assumption on the MODEL part: CAN 2.0 ms and motor-frame wait 2.5 ms are rig defaults, not measured on the robot |
| Latency split | `runtime.py` predicted block, `body.py` report | Every reported latency is REAL + MODEL + RIG, and the report says whether any RIG part reached the robot | read one saved report and record matches or gap |
| Delay stack | `body.py` `--obs-delay-ms`, `--bus-delay-ms`, `--act-lag-ms` | Each delay is labeled MODEL until a robot measurement replaces it | assumption |
| Command source | `body.py` `--cmd-source` | A radio/stick mismatch marks the run invalid and the score excludes it | read `body.py` invalid reasons and record matches or gap |
| Scoring | `ops_kit/hil/scoring.py` | Creep excludes the braking allowance. Self-collision and a 70° fall fail the case. A rig fault is excluded rather than charged to the policy | read `scoring.py` and record matches or gap |
| Suites | `hil.py bench --suite` | `stage1_smoke`, `stage2_core`, `stage3_command`, `stage4_plant`, `stage5_tracks`, `stage6_gate6`, `stage7_organiser`, `ladder`. Each case names its backend (`drive`, `envsuite`, or `official`) | run `hil.py list` and record the count per backend |
| Sensor profiles | `sensors.py`, `--sensor-profile` | `standard` is the default. `clean`, `train`, `nominal`, `realistic`, `hard` only change noise, not the plant | read the profile switch and record matches or gap |
| Surfaces, payload, push | `surfaces.py`, catalog push cases | Grass and marble exist. Payload up to 10 kg and a 250 N, 0.1 s push exist as cases | `hil.py list` includes them, or the row is a gap |
| Closed-loop Mac to Pi | `body.py` UDP to `10.42.0.2:47011` | The interpreter that runs `body.py` can send. Today `/opt/homebrew/opt/python@3.12` is denied by macOS Local Network privacy | gap. Rig fault, not a plant fault. A run started this way is invalid |
| Factor sweep wheel | `hil_factors.py` `_V_NL_DAMP` | Default wheel no-load used by the factor balance is 34 after Task 1 | gap until Task 1 |

Add a short section under the table, "Out of this audit", with two lines: training ranges and the shipped `policy/final.pt` are not part of the test rig, and the Pi compute time of the current policy (33.4 ms) is a policy result, not a rig defect.

- [x] **Step 2: Verify the rows that say "read"**

Run, and paste the output under the table:

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .mujoco-venv/bin/python ops_kit/hil/hil.py list
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .mujoco-venv/bin/pytest ops_kit/hil/tests/test_scoring.py \
  ops_kit/hil/tests/test_envelope.py ops_kit/hil/tests/test_runtime.py -q
```

For each "read X and record" row, open the cited file, quote the function that decides it, and set the verdict. Do not leave a row as "read".

- [x] **Step 3: Point the bundle audit at it**

At the top of the status section in `FINAL_V3_ORIG_STAIR_V2_BUNDLE/HIL_PIPELINE_AUDIT.md`, add:

```markdown
The plant rows below are one part of the rig. The full pipeline (body, onboard, the three worlds, the suites, scoring, and the Mac-to-Pi link) is audited in `ops_kit/hil/docs/HIL_FULL_PIPELINE_AUDIT.md`.
```

- [ ] **Step 4: Commit the audit in both repos** (`light-matter` done in `ee1c698`; `ops_kit` not run: see Status)

`ops_kit`:

```bash
git add hil/docs/HIL_FULL_PIPELINE_AUDIT.md
git commit -m "$(cat <<'EOF'
hil: audit the whole pipeline, one link at a time

Records whether each link from the Mac body to the Pi and the score
matches the measured robot. Gaps stay gaps. The 45 rad/s organizer
constant and deploy.yaml are recorded as not the motor.
EOF
)"
```

`light-matter`:

```bash
git add FINAL_V3_ORIG_STAIR_V2_BUNDLE/HIL_PIPELINE_AUDIT.md
git commit -m "$(cat <<'EOF'
hil audit: point at the full pipeline audit

The plant table is not the whole rig. The body, the Pi, the three
worlds, the suites, and the link are audited next to the HIL code.
EOF
)"
```

No push.

---

## Tasks added by the audit (5 Dec 2026)

Each of these was found while auditing and implemented on the spot, under the rule in the Status section.
Verification for all of them: `pytest ops_kit/hil/tests -q`, then one closed-loop run per world against a brain.

### Task 7: Factor wiring: what a job says is what the physics does

**Files:** `ops_kit/hil/hil.py`, `hil_factors.py`, `factors.yaml`, `factor_registry.py`, `factor_sets.py`,
`job_build.py`, `s2r_hil.py`, `body.py`, `envworld.py`.

- [x] `--batch` and `--set` put a factor set in every job; `--batch stage` gives each ladder case the ten sets of its own stage (214 x 10 = 2140 jobs).
- [x] The job's `plan` (`flag`, `s2r`, `rz`, `es`, `event`, `pi`, `world`) reaches the physics in all three worlds.
- [x] `wheel_max_speed` is the absolute wheel no-load speed; `supply_voltage` and `motor_strength_global` scale torque only.
- [x] A g6 case's action delay becomes the MODEL fixed delay of the run.
- [x] A factor the world does not model is listed under `not_applied`, not dropped.
- [x] Tests: `test_hil_cli.py`, `test_hil_factors.py`, `test_hil_factors_part_b.py`.

### Task 8: Realism envelope: no unrealistic or purely mathematical case is scored

**Files:** `ops_kit/hil/physical_limits.py` (new), `catalog.py`, `factor_sets.py`, `randomize.py`, `hil.py`.

- [x] One table of limits with the source of each (`hil.py list --limits`).
- [x] 22 cases removed (ideal worlds, second copies): `hil.py list --removed`.
- [x] 64 cases kept apart as stress (suites `stress`, `ob-stress`); they load only with `--allow-stress` and never give a readiness verdict.
- [x] 31 stairs / drop cases run unscored.
- [x] A job is refused when its case, profile or resolved factors are outside the limits; the MODEL delay checked is the sum the run applies.
- [x] All 50 factor sets and the Sobol ranges are inside the limits.
- [x] Tests: `test_physical_limits.py`, `test_catalog.py`, `test_catalog_stages.py`, `test_randomize.py`.

### Task 9: Scoring that means what it says

**Files:** `ops_kit/hil/scoring.py`, `world_events.py`, `s2r_hil.py`, `envworld.py`, `official_hil.py`, `hil.py`.

- [x] envsuite runs are scored by the suite's own pass rule (they all failed before).
- [x] A run the harness could not finish is ERROR: void like a rig fault, verdict RERUN NEEDED, never a FAIL.
- [x] The exit code is the verdict (0 PASS / NOT SCORED, 1 FAIL, 3 RERUN NEEDED, 2 usage); the smoke gate runs.
- [x] `self_collision` is reported only for a self-collision.
- [x] Cost of transport uses the mass the robot had, not the build-time mass with the switched-off payload box.
- [x] The torque-dwell rule runs every control step in all three worlds, over the larger limit at that speed. Applied in the drive world and the envsuite; shown, not applied, in the official world.
- [x] A commanded standstill is judged by distance crept (0.25 m), not by the sign of a speed.
- [x] Tests: `test_scoring.py`, `test_world_events.py`.

### Task 10: Official world reproduces the organisers' package

**Files:** `ops_kit/hil/official_hil.py`, `scripts/official_parity.py` (new), `tests/test_official_hil.py`.

- [x] Runs from `hil.py bench` (it never did: an import error was scored as a FAIL).
- [x] Always the package's `HardwareActuator`, the package's summary and the package's grading.
- [x] With zero MODEL delay and zero noise the rig and the package give the same summary (`official_parity.py`, seven scenarios).
- [x] Sim clock only; `MUJOCO_GL` restored after the package import.

### Task 11: A slope is a slope

**Files:** `ops_kit/hil/sensors.py`, `s2r_hil.py`, `body.py`, `official_hil.py`, `surfaces.py`.

- [x] Gravity tilts over the floor; the body is not pitched or lifted.
- [x] The IMU quaternion the Pi receives carries the slope (`imu_quat`); the accelerometer reads the tilted gravity.
- [x] A fall on a slope is measured from gravity.
- [x] No ground or wheel patch below 1.3 x tan(slope) on a sloped world (`slope_grip_floor`); a stress job keeps its own floor.
- [x] Tests: `test_sensors.py`, `test_official_hil.py`, `test_world_events.py`; closed loop in all three worlds.

### Task 12: Three Pi 4s, one verdict

**Files:** `ops_kit/hil/hil_farm.sh`, `hil.py` (`--shard`, `merge`).

- [x] One port pair per lane; local lanes (127.0.0.1) rehearse the farm without boards.
- [x] `bringup` copies one `threads.json` per board; `run` gates on lane 0, runs one shard per lane, merges, exits with the merged verdict.
- [x] `merge` refuses lanes that are not one bench, overlapping shards and a missing lane; `--partial` merges as RERUN NEEDED.
- [x] `brains` waits until each brain says it is listening (a Pi 4 needs several seconds to load torch) and starts every lane; `run` stops with exit 2 when a lane has no brain.
- [x] Verified with three local brains on `stage1_smoke` (split 3 / 2 / 2).

### Task 13: Docs say what the code does

- [x] `hil/docs/HIL_FULL_PIPELINE_AUDIT.md` (new), `HIL_CMDS.md`, `README.md`, `docs/HIL_SETUP.md`, dated notes on Part A, Part B and the pipeline doc, the plant table in the bundle audit.

### Still open (needs the robot or a file outside this rig)

- macOS Local Network access for `python@3.12`: grant it in System Settings before a real Mac-to-Pi run.
- MODEL delays (CAN write 2 ms, motor frame, controller lag, sensor age), the braking side of the leg curve and the soft-ground parameters are assumptions until measured on the robot.
- A full ladder on the boards has not been run yet; only rehearsals with the brain on the Mac. The in-process benches were checked: geometric ramps, IMU from the body quaternion (`sim2real_bench/test_s2r_slope_imu.py`).
