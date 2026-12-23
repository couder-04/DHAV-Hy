Do not use any tools or run any commands. Everything you need is in this message. Answer directly.

# Read-only code audit of the S2 round 2 job (28 Nov 2026)

You are auditing Python code that is running RIGHT NOW on a GPU cluster (job 812964, 2 x A100, 99 training runs
plus data collection on 32 CPU cores). The files below are an exact copy of that code (`COMMIT`:
`4b2aa6e+round2-batched-uncommitted diff:ea4295132ac7 + mps/probe 0600`). Only the pasted files are available; say
when a finding depends on code you cannot see.

## What the code is meant to do (brief text follows below)
- Stage 2 ("S2") is a guesser: from the robot's 60-number frames at 50 Hz it predicts 53 hidden world quantities
  (42 continuous as Gaussian mu, sigma; 11 yes/no as Bernoulli), trained with Gaussian NLL / cross-entropy.
- Round 2: bases tcn_store, tcn, lru; switches W1-W9, one per run, 3 seeds; controls K1 (oracle input), K2
  (shuffled labels), K5 (attn_full ceiling). 12 s episodes STITCHED into sequences of random length 24-60 s with the
  network state carried across seams; truncated backprop in 12 s chunks (D29). Robot values (payload, payload_z,
  motor, battery_r, bus_sag, cmd_delay_ms, obs_delay_ms, tick_s) scored only within one episode, never across a seam
  (D30). An update = 8 stitched sequences, batched on the GPU. Up to 3 runs per GPU with NVIDIA MPS. Collection of
  new data on spare CPUs.
- Known and already handled (do not report again): W2 surprise-reset threshold 3/sqrt(P) is mis-scaled and W2 is
  removed from round 2; one-at-a-time sequences were replaced by batching; collection `--episodes` divisibility and
  missing PyYAML were fixed.

## What to look for (in order of importance)
1. Bugs that silently change the numbers: wrong maths vs the brief, sign or unit errors, off-by-one in time or ticks,
   state not carried / wrongly carried across seams or chunks, padding or masks that let padded ticks into the loss or
   the score, label leaks (future or truth information reaching the inputs), train/val/test leaks between splits,
   batching that mixes sequences, RNG/seed reuse that makes "3 seeds" not independent, scaler fitted on the wrong set.
2. Silent failures: exceptions swallowed, exit code 0 on failure, endless retries, NaN/inf not caught, a run reported
   DONE when it is not, files overwritten by parallel processes, non-atomic writes.
3. Resource waste on the cluster: idle GPU, CPU oversubscription (BLAS threads x processes), memory growth.
Do NOT report style, naming, docstrings or formatting.

## Output format (Markdown, nothing else)
For each finding:
### F<n> [HIGH|MEDIUM|LOW] <one-line claim>
- Where: `path:line` (exact)
- What happens: the concrete failure, with a worked example (inputs -> wrong output)
- Evidence: the code lines quoted (short)
- How to confirm: one command or test that would show it
- Confidence: high / medium / low
End with "Checked and fine": the main things you verified as correct, one line each.
If nothing is real in your files, say so. Precision matters more than count: a false alarm costs a GPU day.

## Brief text
# Brief: S2 round 2 — switches on three bases, in parallel, plus new data on spare CPUs (design, 26 Nov 2026)

Decisions behind it: D24-D32 in design/LEDGER.md; design record design/stages/02-s2-final-design.md (steps 1-6).
For the implementer in `deep`: pipeline code, tests, then one job. Follow deep/STYLE.md; golden tests stay equal
for the old paths; every new thing behind a flag. Ask the user before submitting.

## A. Code (each with a test)
1. Stitched training and validation (brief_s2_stitching.md, D29, D30).
2. Switches (each a config flag, off by default):
   - W1 store leak `P <- lam P + w`, `b <- lam b + w z`, `lam = e^(-dt / 12 s)` on stores feeding ground heads (grip,
     rolling, resistance, sinkage, slope, side_slope, stickiness); for lru: gate floor `a_t <= e^(-dt / 12 s)` on units
     feeding those heads (design note: proposed mapping).
   - W2 surprise reset: per store, if `abs(z - b/P) > 3 / sqrt(P)` then `P <- P / 4`, `b <- b / 4`. **Changed by D34 (27 Nov): not run in round 2; in round 3 the test is `abs(z - b/P) > 3 sqrt(1/w + 1/P)`; see question_w2_2026-11-27.md.**
   - W3 fast + slow store per constant (fast lam = e^(-dt / 2 s)); the head reads both.
   - W4 one store per named constant (store k feeds head k only).
   - W5 `age_mode`: `capped_12s` (log(1 + min(t, 12))) and `none`; the screen's mode stays the default.
   - W6 physics inputs: leg-FK speed (fix the step 2 formula: joint angles relative to the default pose, signs),
     slip `r w - v` per wheel, step probe d_fr / d_lr; all from the 60 numbers only.
   - W7 driver adversary: a 2-layer judge on the trunk features predicts the driver id; gradient reversal with
     lambda 0.1; training drivers only.
   - W8 tick_s floor 0.0001 s.
   - W9 dropout 0.1 on trunk features, one mask per sequence.
3. Collector changes for round 3 data (flags): matched worlds (each world seed driven by K drivers, K = 3), exciting
   segments (hard brake, wheel spin, action steps, 1.5 s standstills) mixed into commands, OU noise on actions
   (sigma 0.1 of the action scale, tau 0.2 s), more mid-run patch changes, and robot values carried across stitched
   seams where a world is reused. Defaults unchanged.

## B. The job (one node, rpgpu009 or as the user says; 48 CPUs, 2 x A100 80 GB; see B3)
- Matrix: tcn_store {base, W1..W9}, tcn {base, W5..W9}, lru {base, W1(gate floor), W5..W9}; 3 seeds = 69 runs;
  69,660 updates each (3x, D31); same sampler order per seed for every config.
- Pack as many runs per GPU as fit without slowing each below ~70 % of its alone speed (measure in a smoke stage);
  slowest first.
- Reserve cores for the data loaders; run the round 3 collection on the remaining cores (~32) in the same job, into a
  new folder; it must not slow the training below the same 70 % line.
- After each run: the standard tables (D26: prior, baselines, K2, per-head gains, c_k) and the step 4 scorer with the
  seam and long-run slices; the 2-SE rule per switch vs its base on 3 seeds.

## B2. Controls in the same job (user, 26 Nov 22:45)
K1 (true values as extra inputs) and K2 (labels from another episode) once per base x 3 seeds, K5 (attn_full,
3x updates) x 3 seeds: 21 runs, scored like the others (brief_s2_ceilings.md task 3; formulas in
design/stages/02-s2-final-design.md, step 2 appendix).

## B3. Both GPUs full, CPUs collecting, spare room filled (user, 26 Nov 23:00; one node, corrected 23:10)
The user: max both GPUs of the one node, collect data on its CPUs at the same time, and add more useful
experiments **only if** VRAM / RAM / cores are left over. We have one node with two GPUs, not two nodes.
- **Split of the 90 runs** (69 + 21 controls) over the two GPUs by GPU time, not by count: one shared queue,
  slowest runs first, both GPUs busy from the start; rebalance after the smoke stage if one GPU would finish much
  later.
- **Packing** as in B (each run >= ~70 % of its alone speed); measure GPU memory, GPU use and step speed per GPU in
  the smoke stage and write them to the log.
- **CPUs:** loaders first, then round 3 collection on the rest (~32 cores), same 70 % line; RAM kept under ~85 %.
- **Fill queue** — starts only after every main run is placed and room is measured; any item that would push a main
  run below the 70 % line, or RAM above 85 %, waits; stop starting new fill items when the main runs are within
  ~1 h of the job's end. In this order (the user may strike or reorder any item before the job):
  1. Seeds 3 and 4 for every config whose 3-seed result is within 2 SE of its base (turns "unclear" into a verdict).
  2. The other arms the user named, base only on the stitched data, 3 seeds: tok, lru_wide, mtgru.
  3. lru base at 6x updates (it was still improving at the end of the screen).
  4. Long-run stress check: every finished checkpoint streamed over 60 s stitched val_score sequences; log the
     state norm per 1 s and the gain per 12 s block (D29 risk check).
  5. CPU only: the report module and the step 4 scorer on each finished run, as soon as it finishes.
  Fill results go into the same report, marked "fill", and never replace a main run.

## C. Report (REPORTS.md)
Per base and switch: gains on val_score and on the held-out driver, the seam / grip-change / long-run slices, wins by
the 2-SE rule; runs done / failed; GPU memory, GPU use and packing per GPU; fill items run or skipped (and why); collection: episodes per hour, total, checks. No verdicts.

# Brief: S2 training on stitched 24-60 s sequences (design session, 26 Nov 2026, decision D29)

For the implementer in `deep` (pipeline code); follow deep/STYLE.md; golden tests stay equal for the unstitched
path; ask the user before any job. Design choices below are decided (D29) unless marked open.

1. **Sampler**: build training sequences by concatenating whole train episodes (same split, same cleaning) to a
   random total length U[24, 60] s; never mix train with validation episodes; record per tick the sequence id, the
   episode id and `seam_age_s` (time since the last seam). Keep the 12 s path as the default (flag `--stitch`).
2. **State**: carry the recurrent / store / fade state across seams (no reset at a seam; reset only at a sequence
   start). Truncated backprop in chunks of 12 s with the state carried (detached) between chunks.
3. **Age input**: keep the current behaviour as a flag; add `age_mode` with `capped_12s` and `none` (open: which
   one the screen uses; the design session decides after seeing both cost nothing).
4. **Validation**: stitch val_score and val_heldout the same way with a fixed seed, so scores are comparable across
   arms; keep the unstitched sets too.
5. **Scoring**: extend the step 4 scorer (design session scripts `experiments/s2_reference_2026-11-26/`) or the
   standard report module with slices by `seam_age_s` (0-1, 1-3, 3-6, > 6 s) and by sequence time (0-12, 12-24,
   24-48, 48-60 s), and a state-norm-over-time table per arm.
6. **Tests**: a synthetic test that a stitched sequence equals its episodes concatenated; that state is carried at a
   seam and reset at a sequence start; that chunked backprop gives the same loss as one chunk for short sequences.
7. **Robot values scored inside one episode (D30)**: payload, payload_z, motor, battery_r, bus_sag, cmd_delay_ms,
   obs_delay_ms, tick_s are scored only from a seam to the next seam; ground values everywhere.
Report in REPORTS.md (tests, golden, a dry run); no training job until the user and the design session agree the
shortlist and the budget.

## YOUR AREA 1: files below

===== FILE deep/data/collection/sensor_wrapper.py =====
"""Apply observation errors and delays and translate policy history layouts."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from deep.s0.parameters import DELAY_PARAMETER_NAMES, WORLD_PARAMETERS_BY_NAME
from deep.s1.frame_layout import WHEEL_JOINTS

WHEEL_INDICES = list(WHEEL_JOINTS)


def timing_on(
    world_parameters: Mapping[str, float], *, is_delay_always_enabled: bool = False
) -> dict[str, float]:
    """Use nominal timing and sensing values when the corresponding errors are off."""
    names = [
        "cmd_delay_ms",
        "obs_delay_ms",
        "jitter_ms",
        "drop_p",
        "loop_rate",
        "smoothing",
        "gyro_bias",
        "grav_bias",
        "joint_zero",
        "play",
        "flex",
    ]
    if is_delay_always_enabled:
        names = [name for name in names if name not in DELAY_PARAMETER_NAMES]
    effective_parameters = dict(world_parameters)
    if world_parameters["errors_on"] < 0.5:
        for name in names:
            effective_parameters[name] = WORLD_PARAMETERS_BY_NAME[name].nominal_value
        effective_parameters["grav_lag_s"], effective_parameters["rounding"] = 0.0, 0.0
    return effective_parameters


class Sensors:
    """Model bias, drift, lag, joint play and noise in consecutive policy frames."""

    def __init__(
        self, world_parameters: Mapping[str, float], rng: np.random.Generator, period_s: float
    ) -> None:
        self.is_enabled = world_parameters["errors_on"] > 0.5
        self.rng, self.period_s = rng, period_s
        self.gyro_bias_rad_s = rng.uniform(-1, 1, 3) * world_parameters["gyro_bias"]
        self.gyro_walk_rad_s = np.zeros(3)
        self.gravity_bias = rng.uniform(-1, 1, 3) * world_parameters["grav_bias"]
        self.gravity_lag_s = world_parameters["grav_lag_s"]
        self.joint_zero_rad = rng.uniform(-1, 1, 16) * world_parameters["joint_zero"]
        self.joint_zero_rad[WHEEL_INDICES] = 0.0
        self.rounding_rad = world_parameters["rounding"]
        self.joint_play_rad = world_parameters["play"]
        self.flex_rad_per_nm = world_parameters["flex"]
        self.filtered_gravity: NDArray[np.floating] | None = None
        self.last_joint_position_rad: NDArray[np.floating] | None = None

    def __call__(
        self, frame: NDArray[np.floating], joint_torque_nm: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Return a noisy (60,) observation with the input frame dtype.

        The channels have the policy's encoded units. Joint torque is
        a floating-point (16,) vector in N m in policy order.
        """
        if not self.is_enabled:
            return frame.copy()
        noisy_frame = frame.copy()
        self.gyro_walk_rad_s += self.rng.normal(0, 0.0005, 3)
        noisy_frame[3:6] += 0.25 * (
            self.gyro_bias_rad_s + self.gyro_walk_rad_s + self.rng.uniform(-0.2, 0.2, 3)
        )
        gravity = frame[6:9] + self.gravity_bias + self.rng.uniform(-0.05, 0.05, 3)
        weight = 1.0 if self.gravity_lag_s <= 0 else min(1.0, self.period_s / self.gravity_lag_s)
        self.filtered_gravity = (
            gravity
            if self.filtered_gravity is None
            else self.filtered_gravity + weight * (gravity - self.filtered_gravity)
        )
        noisy_frame[6:9] = self.filtered_gravity / (np.linalg.norm(self.filtered_gravity) + 1e-9)
        noisy_frame[9:25] = self._joint_reading(frame[9:25], joint_torque_nm)
        wheel_position_columns = 9 + np.array(WHEEL_INDICES)
        noisy_frame[wheel_position_columns] = frame[wheel_position_columns]
        noisy_frame[25:41] += 0.05 * self.rng.uniform(-0.5, 0.5, 16)
        return noisy_frame

    def _joint_reading(
        self, joint_position_rad: NDArray[np.floating], joint_torque_nm: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        position_rad = (
            joint_position_rad
            + self.joint_zero_rad
            + self.flex_rad_per_nm * joint_torque_nm
            + self.rng.uniform(-0.01, 0.01, 16)
        )
        if self.last_joint_position_rad is None:
            self.last_joint_position_rad = position_rad.copy()
        has_moved = np.abs(position_rad - self.last_joint_position_rad) > self.joint_play_rad
        self.last_joint_position_rad = np.where(
            has_moved, position_rad, self.last_joint_position_rad
        )
        if self.rounding_rad <= 0:
            return self.last_joint_position_rad
        return np.round(self.last_joint_position_rad / self.rounding_rad) * self.rounding_rad


class Delays:
    """Hold delayed observations and interpolate commands with per-tick jitter."""

    def __init__(
        self, world_parameters: Mapping[str, float], rng: np.random.Generator, period_s: float
    ) -> None:
        self.rng, self.period_s = rng, period_s
        self.obs_delay_ticks = int(round(world_parameters["obs_delay_ms"] / 1000 / period_s))
        self.drop_probability = world_parameters["drop_p"]
        self.leg_delay_ms = world_parameters["cmd_delay_ms"]
        self.wheel_delay_ms = world_parameters["cmd_delay_ms"] / 2
        self.jitter_ms = world_parameters["jitter_ms"]
        self.smoothing, self.wheel_gain = (
            world_parameters["smoothing"],
            world_parameters["wheel_gain"],
        )
        self.frames: list[NDArray[np.floating]] = []
        self.actions: deque[NDArray[np.floating]] = deque(maxlen=64)
        self.last_given_frame: NDArray[np.floating] | None = None
        self.smoothed_action: NDArray[np.floating] | None = None

    def frame(self, frame: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return the delayed (60,) observation, reusing the last frame on drops."""
        self.frames.append(frame)
        delayed_frame = self.frames[max(0, len(self.frames) - 1 - self.obs_delay_ticks)]
        if self.last_given_frame is not None and self.rng.random() < self.drop_probability:
            delayed_frame = self.last_given_frame
        self.last_given_frame = delayed_frame
        return delayed_frame

    def action(self, sent_action: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return the smoothed, delayed (16,) action in the input floating dtype."""
        action = sent_action.copy()
        self.smoothed_action = (
            action
            if self.smoothed_action is None
            else self.smoothing * self.smoothed_action + (1 - self.smoothing) * action
        )
        action = self.smoothed_action.copy()
        action[WHEEL_INDICES] *= self.wheel_gain
        self.actions.append(action)
        delayed_action = action.copy()
        jitter_ms = self.rng.uniform(0, self.jitter_ms)
        for indices, delay_ms in (
            (slice(None), self.leg_delay_ms),
            (WHEEL_INDICES, self.wheel_delay_ms),
        ):
            delay_ticks = (delay_ms + jitter_ms) / 1000 / self.period_s
            whole_ticks = int(np.floor(delay_ticks))
            fraction = delay_ticks - np.floor(delay_ticks)
            newer = self.actions[max(0, len(self.actions) - 1 - whole_ticks)]
            older = self.actions[max(0, len(self.actions) - 2 - whole_ticks)]
            delayed_action[indices] = ((1 - fraction) * newer + fraction * older)[indices]
        return delayed_action

    @property
    def mean_command_delay_ms(self) -> float:
        """Return the nominal leg command delay plus mean jitter in milliseconds."""
        return self.leg_delay_ms + self.jitter_ms / 2


@dataclass(frozen=True, kw_only=True)
class PolicyHistoryLayout:
    """Translate the evaluator's flat input into and out of observation frames."""

    history_ticks: int
    frame_width: int
    has_pose_command: bool
    is_term_major: bool

    def blocks(self) -> list[tuple[int, int]]:
        """Return each term's offset and width in the flat term-major input."""
        widths = [3, 3, 3, 16, 16, 16] + ([3] if self.has_pose_command else [])
        offset, blocks = 0, []
        for width in widths:
            blocks.append((offset, width))
            offset += self.history_ticks * width
        return blocks

    def newest(self, policy_input: NDArray[np.floating]) -> NDArray[np.floating]:
        """Extract the latest (frame_width,) observation in the input dtype."""
        if self.is_term_major:
            return np.concatenate(
                [
                    policy_input[offset : offset + self.history_ticks * width].reshape(
                        self.history_ticks, width
                    )[-1]
                    for offset, width in self.blocks()
                ]
            )
        return policy_input[: self.frame_width].copy()

    def rebuild(self, history: NDArray[np.floating]) -> NDArray[np.floating]:
        """Flatten (history_ticks, frame_width) oldest-first frames in policy order."""
        if not self.is_term_major:
            return history[::-1].reshape(-1)
        terms, start_column = [], 0
        for _, width in self.blocks():
            terms.append(history[:, start_column : start_column + width].reshape(-1))
            start_column += width
        return np.concatenate(terms)

===== FILE deep/data/collection/terrain.py =====
"""Build MuJoCo terrain geometry in the tilted terrain frame."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module

import numpy as np
from numpy.typing import NDArray

from deep.s0 import physics

TERRAIN_GEOM_GROUP = 4  # Robot collision geoms use group 3.
MAX_SPHERE_COUNT = 4000
FIELD_X_RANGE_M, FIELD_Y_RANGE_M = (-10.0, 100.0), (-6.0, 6.0)
DROP_EDGE_X_M = 3.0
CONTACT_ATTRIBUTES = f'contype="1" conaffinity="1" group="{TERRAIN_GEOM_GROUP}"'


@dataclass(frozen=True)
class _SphereField:
    name: str
    height_m: float
    spacing_m: float
    radius_m: float


def terrain_rotation(world_parameters: Mapping[str, float]) -> NDArray[np.float64]:
    """Return the float64 (3, 3) terrain-to-world rotation matrix.

    Positive pitch raises the uphill side (+x). Positive roll raises the
    left side.
    """
    pitch_rad = np.radians(world_parameters["slope_deg"])
    roll_rad = np.radians(world_parameters["side_deg"])
    pitch_rotation = np.array(
        [
            [np.cos(-pitch_rad), 0, np.sin(-pitch_rad)],
            [0, 1, 0],
            [-np.sin(-pitch_rad), 0, np.cos(-pitch_rad)],
        ]
    )
    roll_rotation = np.array(
        [
            [1, 0, 0],
            [0, np.cos(roll_rad), -np.sin(roll_rad)],
            [0, np.sin(roll_rad), np.cos(roll_rad)],
        ]
    )
    return pitch_rotation @ roll_rotation


def rotation_quaternion(rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a float64 (3, 3) rotation to a float64 (4,) quaternion (w, x, y, z)."""
    mujoco = import_module("mujoco")
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
    return quaternion


def _sphere_field(
    field: _SphereField,
    deck_height_m: float,
    free_start_x_m: float,
    first_index: int,
    rng: np.random.Generator,
) -> tuple[list[str], float]:
    field_area_m2 = (FIELD_X_RANGE_M[1] - FIELD_X_RANGE_M[0]) * (
        FIELD_Y_RANGE_M[1] - FIELD_Y_RANGE_M[0]
    )
    # Record the spacing after capping the number of collision geoms.
    spacing_m = max(field.spacing_m, np.sqrt(field_area_m2 / MAX_SPHERE_COUNT))
    geoms = []
    for grid_x_m in np.arange(*FIELD_X_RANGE_M, spacing_m):
        for grid_y_m in np.arange(*FIELD_Y_RANGE_M, spacing_m):
            position_x_m = grid_x_m + rng.uniform(-0.35, 0.35) * spacing_m
            position_y_m = grid_y_m + rng.uniform(-0.35, 0.35) * spacing_m
            if position_x_m * position_x_m + position_y_m * position_y_m < 0.8**2 or (
                deck_height_m > 0 and position_x_m < free_start_x_m
            ):
                continue
            height_m = rng.uniform(0.35, 1.0) * field.height_m
            radius_m = field.radius_m * rng.uniform(0.8, 1.4)
            geoms.append(
                f'<geom name="t_{field.name}{first_index + len(geoms)}" type="sphere" '
                f'size="{radius_m:.3f}" '
                f'pos="{position_x_m:.3f} {position_y_m:.3f} {height_m - radius_m:.4f}" '
                f'material="stair" {CONTACT_ATTRIBUTES}/>'
            )
    return geoms, spacing_m


def _obstacles(
    world_parameters: Mapping[str, float], free_start_x_m: float, rng: np.random.Generator
) -> list[str]:
    geoms = []
    for obstacle_index in range(int(world_parameters["obstacle_count"])):
        if world_parameters["obstacle_m"] <= 1e-4:
            break
        is_curb = rng.random() < 0.3
        half_length_m = rng.uniform(0.25, 0.5)
        half_width_m = FIELD_Y_RANGE_M[1] if is_curb else rng.uniform(0.25, 0.5)
        center_x_m = rng.uniform(free_start_x_m + 3, 80)
        center_y_m = 0.0 if is_curb else rng.uniform(-3, 3)
        half_height_m = world_parameters["obstacle_m"] / 2
        geoms.append(
            f'<geom name="t_obst{obstacle_index}" type="box" '
            f'size="{half_length_m:.3f} {half_width_m:.3f} {half_height_m:.4f}" '
            f'pos="{center_x_m:.3f} {center_y_m:.3f} {half_height_m:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
    return geoms


def _smooth_ground(
    world_parameters: Mapping[str, float],
    deck_height_m: float,
    free_start_x_m: float,
    rng: np.random.Generator,
) -> list[str]:
    # Shallow sphere caps give the wheels a curved contact surface.
    spacing_m = world_parameters["smooth_len_m"]
    geoms = []
    for grid_x_m in np.arange(*FIELD_X_RANGE_M, spacing_m):
        for grid_y_m in np.arange(*FIELD_Y_RANGE_M, spacing_m):
            position_x_m = grid_x_m + rng.uniform(-0.3, 0.3) * spacing_m
            position_y_m = grid_y_m + rng.uniform(-0.3, 0.3) * spacing_m
            if (
                position_x_m * position_x_m + position_y_m * position_y_m < 1.0
                or (deck_height_m > 0 and position_x_m < free_start_x_m)
                or len(geoms) >= MAX_SPHERE_COUNT // 4
            ):
                continue
            height_m = rng.uniform(0.3, 1.0) * world_parameters["smooth_noise_m"]
            radius_m = physics.cap_radius_m(spacing_m, height_m)
            geoms.append(
                f'<geom name="t_smooth{len(geoms)}" type="sphere" size="{radius_m:.3f}" '
                f'pos="{position_x_m:.3f} {position_y_m:.3f} {height_m - radius_m:.4f}" '
                f'material="stair" {CONTACT_ATTRIBUTES}/>'
            )
    return geoms


def _waves(world_parameters: Mapping[str, float], free_start_x_m: float) -> list[str]:
    if not (world_parameters["wave_m"] > 1e-4 and world_parameters["wave_count"] > 0):
        return []
    length_m = world_parameters["wave_len_m"]
    radius_m = physics.cap_radius_m(length_m, world_parameters["wave_m"])
    center_height_m = world_parameters["wave_m"] - radius_m
    geoms = []
    for wave_index in range(int(world_parameters["wave_count"])):
        position_x_m = free_start_x_m + 4.0 + wave_index * 2.0 * length_m
        geoms.append(
            f'<geom name="t_wave{wave_index}" type="capsule" size="{radius_m:.3f}" '
            f'fromto="{position_x_m:.3f} {FIELD_Y_RANGE_M[0]:.2f} {center_height_m:.4f} '
            f'{position_x_m:.3f} {FIELD_Y_RANGE_M[1]:.2f} {center_height_m:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
    return geoms


def _stairs(
    world_parameters: Mapping[str, float], free_start_x_m: float, rng: np.random.Generator
) -> list[str]:
    start_x_m, top_m = free_start_x_m + 2.0, 0.0
    step_count = int(world_parameters["step_count"]) if world_parameters["step_m"] > 1e-3 else 0
    geoms = []
    for step_index in range(step_count):
        top_m += world_parameters["step_m"] * (
            1 + rng.uniform(-1, 1) * world_parameters["step_random"]
        )
        length_m = world_parameters["step_tread_m"] if step_index < step_count - 1 else 6.0
        geoms.append(
            f'<geom name="t_step{step_index}" type="box" '
            f'size="{length_m / 2:.3f} {FIELD_Y_RANGE_M[1]:.2f} {top_m / 2:.4f}" '
            f'pos="{start_x_m + length_m / 2:.3f} 0 {top_m / 2:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
        start_x_m += world_parameters["step_tread_m"]
    return geoms


def terrain_xml(
    world_parameters: Mapping[str, float], surface: Mapping[str, float], rng: np.random.Generator
) -> tuple[str, float, dict[str, float]]:
    """Return the terrain body XML, deck height and named field spacings in metres."""
    geoms = [
        f'<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" '
        f"{CONTACT_ATTRIBUTES}/>"
    ]
    deck_height_m = 0.0
    if world_parameters["drop_on"] > 0.5:
        deck_height_m = world_parameters["drop_m"]
        geoms.append(
            f'<geom name="t_deck" type="box" size="4 3 {deck_height_m / 2:.4f}" '
            f'pos="{DROP_EDGE_X_M - 4:.3f} 0 {deck_height_m / 2:.4f}" '
            f'material="stair" {CONTACT_ATTRIBUTES}/>'
        )
    free_start_x_m = DROP_EDGE_X_M if deck_height_m > 0 else 0.0
    spacing_by_field_m = {}
    sphere_count = 0
    fields = (
        _SphereField("bump", world_parameters["bump_m"], world_parameters["bump_spacing_m"], 0.28),
        _SphereField("turf", surface["turf_m"], 0.25, 0.10),
    )
    for field in fields:
        if field.height_m <= 1e-4:
            continue
        field_geoms, spacing_by_field_m[field.name] = _sphere_field(
            field, deck_height_m, free_start_x_m, sphere_count, rng
        )
        geoms.extend(field_geoms)
        sphere_count += len(field_geoms)
    geoms.extend(_obstacles(world_parameters, free_start_x_m, rng))
    if world_parameters["smooth_noise_m"] > 1e-4:
        geoms.extend(_smooth_ground(world_parameters, deck_height_m, free_start_x_m, rng))
        spacing_by_field_m["smooth"] = world_parameters["smooth_len_m"]
    geoms.extend(_waves(world_parameters, free_start_x_m))
    geoms.extend(_stairs(world_parameters, free_start_x_m, rng))
    scalar, axis_x, axis_y, axis_z = rotation_quaternion(terrain_rotation(world_parameters))
    body = (
        f'    <body name="terrain" quat="'
        f'{scalar:.6f} {axis_x:.6f} {axis_y:.6f} {axis_z:.6f}">\n      '
        + "\n      ".join(geoms)
        + "\n    </body>\n"
    )
    return body, deck_height_m, spacing_by_field_m

===== FILE deep/data/collect.py =====
"""Run collection with the cluster CLI."""

from deep.data.collection import cli

if __name__ == "__main__":
    cli.main()

===== FILE deep/s0/__init__.py =====
"""Draw feasible worlds and episode command schedules.

WorldSampler takes a seed and optional WorldSamplerConfig. It returns
World records with sampled parameters and an episode seed. CommandSchedule
uses a world, episode duration, and random generator to build commands.

>>> from deep.s0.sampler import WorldSampler
>>> world = WorldSampler().draw(seed=7)
>>> matrix, column_names = world.to_matrix()
"""

===== FILE deep/s0/commands.py =====
"""Draw piecewise-constant episode commands and clamp driver speed."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from deep.s0.physics import TOP_SPEED_M_S, max_speed_m_s

COMMAND_LOWER_BOUNDS = np.array([-2.0, -1.5, -2.0])
COMMAND_UPPER_BOUNDS = np.array([TOP_SPEED_M_S, 1.5, 2.0])
TOP_SPEED_SHARE = 0.5
TOP_SPEED_FRACTION = 0.8
MEAN_HOLD_S = 4.0
UNIFORM_HOLD_RANGE_S = (2.0, 6.0)

type CommandVector = NDArray[np.float64]
type CommandSegment = tuple[float, CommandVector, CommandVector]


@dataclass(frozen=True)
class CommandSchedule:
    """Configure the raw command distribution and hold durations.

    Independent commands use a high-speed mixture up to the reference
    speed. Conditional commands use the same mixture up to the world's
    speed limit. Uniform and driver modes sample their command boxes
    uniformly. Driver mode intersects the trained range with the shared
    command bounds.
    """

    mode: str = "independent"
    hold: str = "exponential"
    driver_range: tuple[ArrayLike, ArrayLike] | None = None

    def build(
        self, world_parameters: Mapping[str, float], duration_s: float, rng: Generator
    ) -> list[CommandSegment]:
        """Draw command segments using the caller's random stream.

        Parameters
        ----------
        world_parameters : Mapping[str, float]
            World parameters used to calculate the driver's speed limit.
        duration_s : float
            Episode duration in seconds.
        rng : numpy.random.Generator
            Random stream to advance in segment order.

        Returns
        -------
        list of tuple
            Each segment contains its start time in seconds, raw command,
            and driver command. Both are float64 vectors of shape (3,),
            ordered as forward speed (m/s), lateral speed (m/s), and yaw
            rate (rad/s). The driver receives a copy with forward speed
            clamped.

        Raises
        ------
        ValueError
            Driver mode was selected without a trained command range.
        """
        speed_limit_m_s = max_speed_m_s(world_parameters)
        lower_bounds, upper_bounds = self._resolve_bounds()
        segments = []
        start_s = 0.0
        while start_s < duration_s:
            if self.mode in ("uniform", "driver"):
                raw_command = rng.uniform(lower_bounds, upper_bounds)
            else:
                top_speed_m_s = speed_limit_m_s if self.mode == "conditional" else TOP_SPEED_M_S
                raw_command = _draw_speed_mixture(rng, top_speed_m_s)
            driver_command = raw_command.copy()
            driver_command[0] = np.clip(driver_command[0], COMMAND_LOWER_BOUNDS[0], speed_limit_m_s)
            segments.append((start_s, raw_command, driver_command))
            if self.hold == "uniform":
                start_s += rng.uniform(*UNIFORM_HOLD_RANGE_S)
            else:
                start_s += rng.exponential(MEAN_HOLD_S)
        return segments

    def _resolve_bounds(self) -> tuple[CommandVector, CommandVector]:
        if self.mode != "driver":
            return COMMAND_LOWER_BOUNDS, COMMAND_UPPER_BOUNDS
        if self.driver_range is None:
            raise ValueError("mode 'driver' needs the driver's range")
        lower_bounds, upper_bounds = self.driver_range
        return (
            np.maximum(COMMAND_LOWER_BOUNDS, lower_bounds),
            np.minimum(COMMAND_UPPER_BOUNDS, upper_bounds),
        )


def _draw_speed_mixture(rng: Generator, top_speed_m_s: float) -> CommandVector:
    if rng.random() < TOP_SPEED_SHARE:
        forward_speed_m_s = rng.uniform(TOP_SPEED_FRACTION * top_speed_m_s, top_speed_m_s)
    else:
        forward_speed_m_s = rng.uniform(COMMAND_LOWER_BOUNDS[0], top_speed_m_s)
    lateral_speed_m_s = rng.uniform(COMMAND_LOWER_BOUNDS[1], COMMAND_UPPER_BOUNDS[1])
    yaw_rate_rad_s = rng.uniform(COMMAND_LOWER_BOUNDS[2], COMMAND_UPPER_BOUNDS[2])
    return np.array([forward_speed_m_s, lateral_speed_m_s, yaw_rate_rad_s])

===== FILE deep/s0/parameters.py =====
"""Define the world parameter ranges and the persisted column order."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class WorldParameter:
    """Describe a saved parameter and how it is sampled and simulated.

    Simulation status is `sim` for applied, `approx` for a simplified
    implementation, and `off` for values that are only drawn and saved.
    """

    name: str
    lower_bound: float
    upper_bound: float
    distribution: Literal["uniform", "loguniform", "int", "poisson", "bernoulli"]
    nominal_value: float
    simulation_status: Literal["sim", "approx", "off"]
    simulation_note: str = ""


# Table order defines the Sobol coordinates and the saved world columns.
WORLD_PARAMETERS = (
    # Ground and surface properties.
    WorldParameter(
        "mu",
        0.04,
        1.6,
        "loguniform",
        0.8,
        "sim",
        "wheel geom friction (wheel has contact priority)",
    ),
    WorldParameter(
        "patch_count",
        0,
        3,
        "int",
        0,
        "approx",
        "grip changes along the path, by distance travelled",
    ),
    WorldParameter(
        "patch_depth", 0.0, 0.5, "uniform", 0.0, "approx", "mu -> mu*(1 +- depth) per patch"
    ),
    WorldParameter(
        "patch_len_m", 2.0, 26.0, "uniform", 10.0, "approx", "patch length along the path"
    ),
    WorldParameter(
        "c_r",
        0.0,
        0.34,
        "uniform",
        0.116,
        "sim",
        "rolling: MuJoCo length d = c_r * r; official d 0.01 = c_r 0.116",
    ),
    WorldParameter(
        "softness_s",
        0.002,
        0.05,
        "loguniform",
        0.02,
        "sim",
        "wheel solref time constant (hard ground)",
    ),
    WorldParameter(
        "air_cda",
        0.0,
        0.25,
        "uniform",
        0.0,
        "sim",
        "C_d*A (m^2); F = 0.5*1.225*C_dA*v^2 on the base",
    ),
    # Soil coefficients for the Bekker wheel response.
    WorldParameter(
        "soil_on",
        0,
        1,
        "bernoulli",
        0,
        "approx",
        "p = 0.5 (max entropy for a yes/no); sinkage via solref",
    ),
    WorldParameter("soil_n", 0.5, 1.1, "uniform", 0.8, "approx"),
    WorldParameter("soil_kc", 0.99, 13.19, "loguniform", 5.27, "approx", "kN/m^(n+1)"),
    WorldParameter("soil_kphi", 692.0, 1528.0, "loguniform", 1515.0, "approx", "kN/m^(n+2)"),
    WorldParameter("soil_c_kpa", 1.04, 4.14, "uniform", 1.72, "approx", "cohesion"),
    WorldParameter("soil_phi_deg", 13.0, 29.0, "uniform", 29.0, "approx", "friction angle"),
    WorldParameter(
        "grass",
        0.0,
        1.0,
        "uniform",
        0.0,
        "approx",
        "ASSUMED blend toward grass mu 0.48-0.80, c_r 0.04-0.16",
    ),
    WorldParameter("grass_mu", 0.48, 0.80, "uniform", 0.68, "approx"),
    WorldParameter("grass_cr", 0.04, 0.16, "uniform", 0.08, "approx"),
    WorldParameter(
        "turf_bump_m",
        0.0,
        0.02,
        "uniform",
        0.0,
        "sim",
        "half-buried spheres on a 0.25 m grid, scaled by grass",
    ),
    # Terrain geometry.
    WorldParameter("slope_deg", -25.0, 25.0, "uniform", 0.0, "sim", "terrain body pitched about y"),
    WorldParameter("side_deg", -8.0, 8.0, "uniform", 0.0, "sim", "terrain body rolled about x"),
    WorldParameter(
        "bump_m",
        0.0,
        0.10,
        "uniform",
        0.0,
        "sim",
        "half-buried spheres (organisers' choice over heightfields)",
    ),
    WorldParameter("bump_spacing_m", 0.3, 6.0, "loguniform", 1.0, "sim"),
    WorldParameter("step_m", 0.0, 0.16, "uniform", 0.0, "sim", "a staircase ahead of the spawn"),
    WorldParameter("step_tread_m", 0.2, 1.0, "uniform", 0.3, "sim"),
    WorldParameter("step_count", 0, 8, "int", 0, "sim"),
    WorldParameter(
        "step_random", 0.0, 0.5, "uniform", 0.0, "sim", "each riser x (1 +- this): random stairs"
    ),
    WorldParameter(
        "obstacle_m",
        0.0,
        0.15,
        "uniform",
        0.0,
        "sim",
        "boxes 0.5-1 m wide; curbs are the same with full width",
    ),
    WorldParameter("obstacle_count", 0, 6, "int", 0, "sim"),
    WorldParameter(
        "drop_m", 0.01, 2.0, "loguniform", 0.01, "sim", "spawn on a deck, edge 3 m ahead"
    ),
    WorldParameter("drop_on", 0, 1, "bernoulli", 0, "sim"),
    WorldParameter(
        "smooth_noise_m",
        0.0,
        0.06,
        "uniform",
        0.0,
        "approx",
        "smooth rolling ground: large shallow sphere caps",
    ),
    WorldParameter(
        "smooth_len_m",
        1.0,
        4.0,
        "uniform",
        2.0,
        "approx",
        "ASSUMED: width of one smooth undulation",
    ),
    WorldParameter(
        "wave_m",
        0.0,
        0.08,
        "uniform",
        0.0,
        "sim",
        "waves: long shallow capsule crests across the path",
    ),
    WorldParameter("wave_count", 0, 4, "int", 0, "sim"),
    WorldParameter("wave_len_m", 1.0, 6.0, "uniform", 2.0, "sim", "ASSUMED: chord of one crest"),
    # Robot, motors, and pushes.
    WorldParameter(
        "payload_kg", -1.0, 20.0, "uniform", 0.0, "sim", "-1 kg = base made lighter; 20 % at 0"
    ),
    WorldParameter("payload_x", -0.10, 0.10, "uniform", 0.0, "sim"),
    WorldParameter("payload_y", -0.10, 0.10, "uniform", 0.0, "sim"),
    WorldParameter("payload_z", -0.03, 0.21, "uniform", 0.10, "sim"),
    WorldParameter("link_mass", 0.9, 1.1, "loguniform", 1.0, "sim", "one factor per body"),
    WorldParameter("joint_friction", 0.05, 0.4, "uniform", 0.05, "sim", "N m; calf x2"),
    WorldParameter("damping", 0.5, 2.0, "loguniform", 1.0, "sim"),
    WorldParameter("armature", 0.8, 1.2, "loguniform", 1.0, "sim"),
    WorldParameter("kp", 0.6, 1.2, "loguniform", 1.0, "sim"),
    WorldParameter("kd", 0.75, 1.25, "loguniform", 1.0, "sim"),
    WorldParameter(
        "kt",
        0.7,
        1.1,
        "loguniform",
        1.0,
        "sim",
        "torque per amp: effort and stall x kt, no-load x 1/kt",
    ),
    WorldParameter("voltage", 0.7, 1.05, "loguniform", 1.0, "sim", "stall x V, no-load speed x V"),
    WorldParameter(
        "battery_r",
        0.02,
        0.05,
        "loguniform",
        0.02,
        "sim",
        "sag: V = V_bus (1 - I R / V_bus), I = motoring power / V_bus",
    ),
    WorldParameter("wheel_gain", 0.7, 1.3, "loguniform", 1.0, "sim", "wheel actions x gain"),
    WorldParameter("wheel_radius", -0.02, 0.02, "uniform", 0.0, "sim", "relative"),
    WorldParameter("push_count", 0, 6, "poisson", 0, "sim", "Poisson mean 2, capped at 6"),
    WorldParameter("push_dv", 0.0, 2.2, "uniform", 0.0, "sim", "m/s, over 0.1 s"),
    # Timing and sensing.
    WorldParameter(
        "cmd_delay_ms",
        0.0,
        60.0,
        "uniform",
        0.0,
        "approx",
        "legs; wheels half; sub-tick part as a blend",
    ),
    WorldParameter(
        "obs_delay_ms", 0.0, 40.0, "uniform", 0.0, "approx", "whole frames (0, 20, 40 ms)"
    ),
    WorldParameter(
        "jitter_ms", 0.0, 40.0, "uniform", 0.0, "approx", "extra delay per tick, as a blend"
    ),
    WorldParameter("drop_p", 0.0, 0.10, "uniform", 0.0, "sim", "frame drop: the old frame again"),
    WorldParameter(
        "loop_rate", -0.30, 0.30, "uniform", 0.0, "sim", "policy period x (1 + this), whole episode"
    ),
    WorldParameter("smoothing", 0.0, 0.8, "uniform", 0.0, "sim", "driver low-pass on the action"),
    WorldParameter(
        "errors_on", 0, 1, "bernoulli", 0, "sim", "sensor errors below on/off (half the episodes)"
    ),
    WorldParameter(
        "gyro_bias", 0.0, 0.04, "uniform", 0.0, "sim", "per axis U[-b, b], plus a random walk"
    ),
    WorldParameter("grav_bias", 0.0, 0.04, "uniform", 0.0, "sim"),
    WorldParameter("grav_lag_s", 0.02, 0.10, "uniform", 0.02, "sim"),
    WorldParameter(
        "joint_zero", 0.0, 0.04, "uniform", 0.0, "sim", "per joint U[-z, z], not wheels"
    ),
    WorldParameter("rounding", 0.0005, 0.006, "loguniform", 0.0005, "sim"),
    WorldParameter("play", 0.0, 0.02, "uniform", 0.0, "approx", "dead band on the angle reading"),
    WorldParameter("flex", 0.0, 0.002, "uniform", 0.0, "approx", "reading = q + flex * tau"),
    # Start modes are 0 standing, 1 moving, 2 tilted, and 3 kicked.
    WorldParameter(
        "start",
        0,
        3,
        "int",
        0,
        "approx",
        "moving = command from t 0; tilted/kicked = an impulse in the first 0.1 s",
    ),
    # Driver selection and M4 probes.
    WorldParameter("driver", 0, 0, "int", 0, "sim", "index into the configured driver list"),
    WorldParameter("probe_on", 0, 1, "bernoulli", 0, "sim", "M4 probes, disabled by default"),
)
WORLD_PARAMETER_NAMES = tuple(parameter.name for parameter in WORLD_PARAMETERS)
WORLD_PARAMETERS_BY_NAME = {parameter.name: parameter for parameter in WORLD_PARAMETERS}
DERIVED_COLUMN_NAMES = (
    "surf_mu",
    "surf_c_r",
    "surf_sink_m",
    "surf_stick_n",
    "surf_turf_m",
    "v_max",
    "k_hard",
)
SOBOL_PARAMETERS = tuple(
    parameter
    for parameter in WORLD_PARAMETERS
    if parameter.distribution != "bernoulli" and parameter.name != "driver"
)

DELAY_PARAMETER_NAMES = ("cmd_delay_ms", "obs_delay_ms", "jitter_ms")
DIFFICULTY_SWITCH_NAMES = ("soil_on", "errors_on", "drop_on")
SWITCH_THRESHOLD = 0.5

===== FILE deep/s0/physics.py =====
"""Compute wheel-ground response, battery sag, world feasibility and hard-setting counts."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.s0.parameters import (
    DELAY_PARAMETER_NAMES,
    DIFFICULTY_SWITCH_NAMES,
    SOBOL_PARAMETERS,
    SWITCH_THRESHOLD,
)

GRAVITY_M_S2 = 9.81
ROBOT_MASS_KG = 22.9  # Unloaded robot, from dhav1w.xml.
WHEEL_RADIUS_M = 0.086
WHEEL_WIDTH_M = 0.054
WHEEL_COUNT = 4
WHEEL_STALL_TORQUE_NM = 14.0
KNEE_EFFORT_NM = 80.0
KNEE_LEVER_ARM_M = 0.1  # Assumed for the static payload check.
TOP_SPEED_M_S = 8.0  # Reference speed pending the Stage 3 speed model.
BUS_VOLTAGE_V = 48.0  # Nominal 12S LiPo voltage.
DRIVE_EFFICIENCY = 0.9  # Assumed combined motor and driver efficiency.
MINIMUM_BUS_SAG_FACTOR = 0.5

_HARD_SETTING_PARAMETERS = tuple(
    parameter for parameter in SOBOL_PARAMETERS if parameter.name not in DELAY_PARAMETER_NAMES
)

type Float64Values = np.float64 | NDArray[np.float64]


@dataclass(frozen=True)
class BekkerSoil:
    """Store the Bekker exponent and the soil's pressure and shear inputs.

    The pressure moduli are in kN/m^(exponent + 1) for cohesion and
    kN/m^(exponent + 2) for friction.
    """

    exponent: float
    cohesion_modulus: float
    friction_modulus: float
    cohesion_kpa: float
    friction_angle_deg: float


def bekker_wheel_response(
    soil: BekkerSoil,
    load_n: ArrayLike,
    *,
    wheel_width_m: float = WHEEL_WIDTH_M,
    wheel_diameter_m: float = 2 * WHEEL_RADIUS_M,
) -> tuple[Float64Values, Float64Values, Float64Values, Float64Values]:
    """Compute Bekker sinkage and Mohr-Coulomb traction for one wheel.

    Parameters
    ----------
    soil : BekkerSoil
        Soil coefficients and shear strength.
    load_n : array_like
        Positive vertical load in newtons, scalar or one value per case.
    wheel_width_m, wheel_diameter_m : float
        Contact width and wheel diameter in metres.

    Returns
    -------
    sinkage_m, rolling_resistance, grip, adhesion_n : numpy.float64 or ndarray
        Sinkage in metres, dimensionless compaction resistance and grip,
        and the cohesion bound on adhesion in newtons. Each follows the
        shape of the load input and uses float64.
    """
    load_kn = np.asarray(load_n, dtype=np.float64) / 1000.0
    exponent = soil.exponent
    pressure_modulus = soil.cohesion_modulus + wheel_width_m * soil.friction_modulus
    sinkage_m = (3 * load_kn / ((3 - exponent) * pressure_modulus * np.sqrt(wheel_diameter_m))) ** (
        2 / (2 * exponent + 1)
    )
    rolling_resistance = pressure_modulus * sinkage_m ** (exponent + 1) / (exponent + 1) / load_kn
    contact_area_m2 = wheel_width_m * np.sqrt(wheel_diameter_m * sinkage_m)
    grip = (
        np.tan(np.radians(soil.friction_angle_deg)) + soil.cohesion_kpa * contact_area_m2 / load_kn
    )
    adhesion_n = 1000.0 * soil.cohesion_kpa * contact_area_m2
    return sinkage_m, rolling_resistance, grip, adhesion_n


def cap_radius_m(chord_m: float, height_m: float) -> float:
    """Return the radius of a sphere or cylinder from its exposed cap.

    Parameters
    ----------
    chord_m, height_m : float
        Cap chord and nonzero height in metres.

    Returns
    -------
    float
        Radius in metres.
    """
    return (chord_m**2 / 4 + height_m**2) / (2 * height_m)


def bus_sag_factor(power_w: float, internal_resistance_ohm: float, voltage_factor: float) -> float:
    """Return the motor voltage multiplier for one tick of battery sag.

    Parameters
    ----------
    power_w : float
        Mechanical power in watts. Only motoring power draws current.
    internal_resistance_ohm : float
        Battery internal resistance in ohms.
    voltage_factor : float
        Ratio of the unloaded voltage to the nominal bus voltage.

    Returns
    -------
    float
        Fraction of unloaded bus voltage available at the motors.
    """
    voltage_v = BUS_VOLTAGE_V * voltage_factor
    current_a = max(power_w, 0.0) / (voltage_v * DRIVE_EFFICIENCY)
    return max(MINIMUM_BUS_SAG_FACTOR, 1.0 - current_a * internal_resistance_ohm / voltage_v)


def surface_properties(world_parameters: Mapping[str, float]) -> dict[str, float]:
    """Compute the ground properties at the wheel contact.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        Drawn world or parameters loaded from a saved world row.

    Returns
    -------
    dict[str, float]
        Grip `mu`, rolling resistance `c_r`, sinkage `sink_m`
        in metres, adhesion `stick_n` in newtons, and turf bump height
        `turf_m` in metres.
    """
    mass_kg = ROBOT_MASS_KG + max(world_parameters["payload_kg"], 0.0)
    wheel_load_n = mass_kg * GRAVITY_M_S2 / WHEEL_COUNT
    grip, rolling_resistance = world_parameters["mu"], world_parameters["c_r"]
    sinkage_m, adhesion_n, turf_height_m = 0.0, 0.0, 0.0
    if world_parameters["soil_on"] > SWITCH_THRESHOLD:
        soil = BekkerSoil(
            world_parameters["soil_n"],
            world_parameters["soil_kc"],
            world_parameters["soil_kphi"],
            world_parameters["soil_c_kpa"],
            world_parameters["soil_phi_deg"],
        )
        soil_sinkage_m, soil_resistance, soil_grip, adhesion_n = bekker_wheel_response(
            soil, wheel_load_n
        )
        grass_share = world_parameters["grass"]
        grip = (1 - grass_share) * soil_grip + grass_share * world_parameters["grass_mu"]
        rolling_resistance = (1 - grass_share) * soil_resistance + grass_share * world_parameters[
            "grass_cr"
        ]
        sinkage_m = (1 - grass_share) * soil_sinkage_m
        turf_height_m = grass_share * world_parameters["turf_bump_m"]
    return {
        "mu": float(grip),
        "c_r": float(rolling_resistance),
        "sink_m": float(sinkage_m),
        "stick_n": float(adhesion_n),
        "turf_m": float(turf_height_m),
    }


def max_speed_m_s(world_parameters: Mapping[str, float]) -> float:
    """Estimate the speed limit in metres per second.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        Parameters containing the voltage and torque constant factors.

    Returns
    -------
    float
        Reference top speed scaled by relative no-load wheel speed.
    """
    return TOP_SPEED_M_S * min(1.0, world_parameters["voltage"] / world_parameters["kt"])


def feasibility_checks(world_parameters: Mapping[str, float]) -> dict[str, bool | np.bool_]:
    """Check for sufficient grip, uphill wheel torque, and knee support.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        World values for terrain, payload and drivetrain parameters.

    Returns
    -------
    dict[str, bool or numpy.bool_]
        `grip_holds_slope` for traction, `wheels_can_climb` for
        uphill wheel torque, and `knees_hold_load` for knee support.
    """
    surface = surface_properties(world_parameters)
    slope_rad = np.radians(abs(world_parameters["slope_deg"]))
    side_slope_rad = np.radians(abs(world_parameters["side_deg"]))
    slope_tangent = np.hypot(np.tan(slope_rad), np.tan(side_slope_rad))
    has_patches = world_parameters["patch_count"] > 0
    minimum_grip = surface["mu"] * (1 - world_parameters["patch_depth"] * has_patches)
    mass_kg = ROBOT_MASS_KG + max(world_parameters["payload_kg"], 0.0)
    wheel_force_n = (
        mass_kg
        * GRAVITY_M_S2
        * (np.sin(slope_rad) + surface["c_r"] * np.cos(slope_rad))
        / WHEEL_COUNT
    )
    wheel_torque_nm = WHEEL_STALL_TORQUE_NM * world_parameters["kt"] * world_parameters["voltage"]
    knee_torque_nm = mass_kg * GRAVITY_M_S2 / WHEEL_COUNT * KNEE_LEVER_ARM_M
    knee_effort_nm = KNEE_EFFORT_NM * world_parameters["kt"] * world_parameters["voltage"]
    return {
        "grip_holds_slope": minimum_grip >= slope_tangent,
        "wheels_can_climb": wheel_force_n * WHEEL_RADIUS_M <= wheel_torque_nm,
        "knees_hold_load": knee_torque_nm <= knee_effort_nm,
    }


def world_feasibility_checks(world_parameters: Mapping[str, float]) -> dict[str, bool | np.bool_]:
    """Return the feasibility checks of one world by name.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        One world's values by parameter name (a `World` or a plain dict).

    Returns
    -------
    dict[str, bool or numpy.bool_]
        The three checks of `feasibility_checks`: `grip_holds_slope`, `wheels_can_climb`,
        `knees_hold_load`.
    """
    return feasibility_checks(world_parameters)


def count_hard_settings(world_parameters: Mapping[str, float]) -> int | np.integer:
    """Count how many settings make a world harder than nominal.

    Delays are always drawn and probes are measurement settings, so neither counts against the
    difficulty budget.

    Parameters
    ----------
    world_parameters : Mapping[str, float]
        One world's values by parameter name (a `World` or a plain dict).

    Returns
    -------
    int or numpy.integer
        Number of budgeted parameters away from their nominal value plus the number of difficulty
        switches that are on. NumPy comparisons can make the sum a NumPy integer.
    """
    changed_parameters = sum(
        world_parameters[parameter.name] != parameter.nominal_value
        for parameter in _HARD_SETTING_PARAMETERS
    )
    active_switches = sum(
        world_parameters[name] > SWITCH_THRESHOLD for name in DIFFICULTY_SWITCH_NAMES
    )
    return changed_parameters + active_switches

===== FILE deep/s0/sampler.py =====
"""Sample feasible worlds and serialize them in the collection format."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Self, TypedDict

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.stats import poisson, qmc

from deep.s0.parameters import (
    DELAY_PARAMETER_NAMES,
    DERIVED_COLUMN_NAMES,
    DIFFICULTY_SWITCH_NAMES,
    SOBOL_PARAMETERS,
    WORLD_PARAMETER_NAMES,
    WORLD_PARAMETERS_BY_NAME,
    WorldParameter,
)
from deep.s0.physics import (
    count_hard_settings,
    max_speed_m_s,
    surface_properties,
    world_feasibility_checks,
)


@dataclass(frozen=True)
class WorldSamplerConfig:
    """Configure nominal shares, difficulty, and the seeded draw streams.

    A positive difficulty budget draws a uniform count of non-nominal
    settings up to that budget. Always-drawn delays stay outside the pool.
    With a zero budget, parameters and switches use independent shares.
    """

    nominal_share: float = 0.2
    driver_count: int = 1
    probe_share: float = 0.0
    soil_share: float = 0.5
    errors_share: float = 0.5
    drop_share: float = 0.5
    max_tries_per_world: int = 50
    difficulty_budget: int = 0
    always_draw_delays: bool = False
    zero_payload_share: float = 0.2
    push_count_mean: float = 2.0
    sobol_block_size: int = 1024  # A power of two keeps the Sobol sequence balanced.
    episode_seed_upper_bound: int = 2**31 - 1  # Exclusive.
    patch_changes: int | None = None

    def to_dict(self) -> dict[str, int | float | bool]:
        """Return a JSON-compatible copy of the sampler settings."""
        settings = asdict(self)
        if self.patch_changes is None:
            del settings["patch_changes"]
        return settings

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> Self:
        """Construct a configuration from JSON-compatible settings."""
        return cls(**settings)


@dataclass(frozen=True, eq=False)
class World(Mapping[str, float]):
    """Store one feasible world's parameters and generated episode seed.

    The values are kept as a tuple of (name, value) pairs so that a World pickles, copies and
    passes through `dataclasses.asdict` like any plain frozen dataclass.
    """

    parameter_items: tuple[tuple[str, float], ...]
    _values_by_name: dict[str, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Build the name lookup once from the stored pairs."""
        object.__setattr__(self, "_values_by_name", dict(self.parameter_items))

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, float]) -> Self:
        """Take a snapshot of `parameters`, keeping their draw order."""
        return cls(tuple(parameters.items()))

    @property
    def parameters(self) -> Mapping[str, float]:
        """Read-only view of the values by name, in draw order."""
        return MappingProxyType(self._values_by_name)

    def __eq__(self, other: object) -> bool:
        """Two worlds are equal when they hold the same values, whatever their order."""
        if not isinstance(other, World):
            return NotImplemented
        return self._values_by_name == other._values_by_name

    def __hash__(self) -> int:
        """Hash parameter values independently of their insertion order."""
        return hash(frozenset(self.parameter_items))

    def __getitem__(self, name: str) -> float:
        """Look up a value by its persisted name."""
        return self._values_by_name[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over parameter names in draw order."""
        return iter(self._values_by_name)

    def __len__(self) -> int:
        """Return the number of recorded fields."""
        return len(self._values_by_name)

    def to_dict(self) -> dict[str, float]:
        """Return a writable copy using the persisted parameter names."""
        return dict(self._values_by_name)

    def to_matrix(self) -> tuple[NDArray[np.float64], list[str]]:
        """Return a float64 matrix of shape (1, column_count) and its names."""
        return worlds_to_matrix((self,))


class WorldSamplingReport(TypedDict):
    """Summarize candidates accepted and rejected in one batch."""

    kept: int
    drawn: int
    rejection_rate: float
    failed_by_check: dict[str, int]
    nominal_share: float


def _matrix_row(world: Mapping[str, float]) -> list[float]:
    surface = surface_properties(world)
    return [world[name] for name in WORLD_PARAMETER_NAMES] + [
        surface["mu"],
        surface["c_r"],
        surface["sink_m"],
        surface["stick_n"],
        surface["turf_m"],
        max_speed_m_s(world),
        world.get("k_hard", float(count_hard_settings(world))),
    ]


def worlds_to_matrix(
    worlds: Iterable[Mapping[str, float]],
) -> tuple[NDArray[np.float64], list[str]]:
    """Build the collection matrix and ordered column names.

    Returns
    -------
    matrix : ndarray
        Sampled and derived world columns as float64, of shape
        (world_count, column_count), or (0,) for empty input.
    column_names : list[str]
        Names in matrix order.
    """
    rows = [_matrix_row(world) for world in worlds]
    return np.asarray(rows, dtype=np.float64), [*WORLD_PARAMETER_NAMES, *DERIVED_COLUMN_NAMES]


class WorldSampler:
    """Draw feasible worlds from seeded Sobol and pseudorandom streams."""

    def __init__(self, config: WorldSamplerConfig | None = None) -> None:
        self.config = WorldSamplerConfig() if config is None else config

    def draw(self, seed: int = 0) -> World:
        """Draw one world, starting fresh streams for the given seed."""
        worlds, _ = self.draw_many(1, seed=seed)
        return worlds[0]

    def draw_many(
        self, world_count: int, *, seed: int = 0
    ) -> tuple[list[World], WorldSamplingReport]:
        """Draw a batch of feasible worlds and report rejection counts.

        Parameters
        ----------
        world_count : int
            Positive number of feasible worlds to draw.
        seed : int
            Seed for both draw streams.

        Returns
        -------
        tuple[list[World], WorldSamplingReport]
            Accepted worlds in draw order and their batch rejection report.

        Raises
        ------
        RuntimeError
            Too many candidates were rejected to fill the batch.
        """
        rng = np.random.default_rng(seed)
        candidates = self._candidates(seed, rng)
        worlds: list[World] = []
        failed_by_check: dict[str, int] = {}
        tried = 0
        while len(worlds) < world_count:
            if tried > self.config.max_tries_per_world * world_count:
                raise RuntimeError(
                    f"rejection too high: {len(worlds)} of {world_count} after {tried} draws"
                )
            parameters = next(candidates)
            tried += 1
            checks = world_feasibility_checks(parameters)
            if all(checks.values()):
                # Cycle through drivers only when a candidate is accepted.
                parameters["driver"] = float(len(worlds) % self.config.driver_count)
                parameters["seed"] = int(rng.integers(0, self.config.episode_seed_upper_bound))
                worlds.append(World.from_parameters(parameters))
            for name, passed in checks.items():
                failed_by_check[name] = failed_by_check.get(name, 0) + int(not passed)
        return worlds, {
            "kept": world_count,
            "drawn": tried,
            "rejection_rate": 1 - world_count / tried,
            "failed_by_check": failed_by_check,
            "nominal_share": self.config.nominal_share,
        }

    def _candidates(self, seed: int, rng: Generator) -> Iterator[dict[str, float]]:
        sobol = qmc.Sobol(
            d=len(SOBOL_PARAMETERS),
            scramble=True,
            # Keep the original Sobol stream with the pinned SciPy.
            seed=seed,  # pyright: ignore[reportCallIssue]
        )
        delay_names = DELAY_PARAMETER_NAMES if self.config.always_draw_delays else ()
        difficulty_pool = [
            parameter.name for parameter in SOBOL_PARAMETERS if parameter.name not in delay_names
        ] + list(DIFFICULTY_SWITCH_NAMES)
        switch_shares = {
            "soil_on": self.config.soil_share,
            "errors_on": self.config.errors_share,
            "drop_on": self.config.drop_share,
            "probe_on": self.config.probe_share,
        }
        while True:
            for unit_values in sobol.random(self.config.sobol_block_size):
                if self.config.difficulty_budget > 0:
                    parameters = self._draw_budgeted(unit_values, rng, difficulty_pool, delay_names)
                else:
                    parameters = self._draw_independent(
                        unit_values, rng, switch_shares, delay_names
                    )
                if self.config.patch_changes is not None:
                    self._override_patch_count(parameters, rng, self.config.patch_changes)
                if (
                    parameters["payload_kg"] != 0.0
                    and rng.random() < self.config.zero_payload_share
                ):
                    parameters["payload_kg"] = 0.0
                yield parameters

    @staticmethod
    def _override_patch_count(
        parameters: dict[str, float], rng: Generator, patch_changes: int
    ) -> None:
        parameters["patch_count"] = float(patch_changes)
        if patch_changes > 0 and parameters["patch_depth"] == 0:
            # A nominal zero depth would hide the requested changes.
            depth = WORLD_PARAMETERS_BY_NAME["patch_depth"]
            parameters["patch_depth"] = depth.upper_bound - rng.random() * (
                depth.upper_bound - depth.lower_bound
            )

    def _draw_budgeted(
        self,
        unit_values: NDArray[np.float64],
        rng: Generator,
        difficulty_pool: list[str],
        delay_names: tuple[str, ...],
    ) -> dict[str, float]:
        hard_count = int(rng.integers(0, self.config.difficulty_budget + 1))
        hard_names: set[str] = set()
        if hard_count:
            selection = rng.choice(
                difficulty_pool, size=min(hard_count, len(difficulty_pool)), replace=False
            )
            hard_names.update(selection.tolist())

        parameters = {}
        for parameter, unit_value in zip(SOBOL_PARAMETERS, unit_values, strict=True):
            is_drawn = parameter.name in hard_names or parameter.name in delay_names
            parameters[parameter.name] = (
                self._from_unit(parameter, unit_value) if is_drawn else parameter.nominal_value
            )
        for name in DIFFICULTY_SWITCH_NAMES:
            parameters[name] = float(name in hard_names)
        parameters["probe_on"] = float(rng.random() < self.config.probe_share)
        parameters["k_hard"] = float(hard_count)
        return parameters

    def _draw_independent(
        self,
        unit_values: NDArray[np.float64],
        rng: Generator,
        switch_shares: dict[str, float],
        delay_names: tuple[str, ...],
    ) -> dict[str, float]:
        parameters = {}
        for parameter, unit_value in zip(SOBOL_PARAMETERS, unit_values, strict=True):
            # Always consume the RNG draw, including for always-drawn delays.
            nominal_draw = rng.random()
            is_drawn = parameter.name in delay_names or nominal_draw >= self.config.nominal_share
            parameters[parameter.name] = (
                self._from_unit(parameter, unit_value) if is_drawn else parameter.nominal_value
            )
        for name, share in switch_shares.items():
            parameters[name] = float(rng.random() < share)
        return parameters

    def _from_unit(self, parameter: WorldParameter, unit_value: np.float64) -> float:
        lower_bound = parameter.lower_bound
        upper_bound = parameter.upper_bound
        distribution = parameter.distribution
        if distribution == "uniform":
            return float(lower_bound + unit_value * (upper_bound - lower_bound))
        if distribution == "loguniform":
            log_lower, log_upper = np.log(lower_bound), np.log(upper_bound)
            return float(np.exp(log_lower + unit_value * (log_upper - log_lower)))
        if distribution == "int":
            return float(
                min(
                    upper_bound,
                    np.floor(lower_bound + unit_value * (upper_bound - lower_bound + 1)),
                )
            )
        if distribution == "poisson":
            push_count = poisson.ppf(unit_value, self.config.push_count_mean)
            return float(min(upper_bound, max(0.0, push_count)))
        raise ValueError(f"Unsupported distribution {distribution!r} for {parameter.name}")

===== FILE deep/s0/worlds.py =====
"""The Worlds standard (Worlds tab; stages/worlds-and-ranges.md): draw worlds w and commands c.

Rules in code:
- every range is the widest any source tested or built (decided 22 Nov)
- one law per parameter from its constraint: bounds -> uniform, ratio -> log-uniform, count -> Poisson
- an optional nominal share (20 %, proposal) per parameter
- Sobol for even coverage, then rejection: keep only worlds physics says can be held and driven
- soft ground from soil physics (Bekker), not from surface names
- commands: independent of the world (max entropy, proposal 23 Nov) or speed-biased p(c | w) (proposal 22 Nov)

Status of each parameter in the simulator (collect.py): "sim" = applied, "approx" = applied in a simpler
form (see the note), "off" = drawn and saved but not yet applied.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import qmc, poisson

G = 9.81
MASS = 22.9                     # robot without payload (kg), dhav1w.xml
R_WHEEL, B_WHEEL = 0.086, 0.054  # wheel radius and width (m), dhav1w.xml line 129
WHEEL_STALL, KNEE_EFFORT = 14.0, 80.0
V_TOP = 8.0                     # PLACEHOLDER for Stage 3's v_max(w): top speed on the best world (m/s)
V_BUS = 48.0                    # nominal bus voltage, 12S LiPo (team: Aux-PPO train/constants.py:164)
DRIVE_EFF = 0.9                 # ASSUMED motor + driver efficiency for the bus current


@dataclass(frozen=True)
class P:
    name: str
    lo: float
    hi: float
    law: str            # uniform | loguniform | int | poisson | bernoulli
    nominal: float
    status: str         # sim | approx | off
    note: str = ""


PARAMS = [
    # ---- ground (list 1/4)
    P("mu", 0.04, 1.6, "loguniform", 0.8, "sim", "wheel geom friction (wheel has contact priority)"),
    P("patch_count", 0, 3, "int", 0, "approx", "grip changes along the path, by distance travelled"),
    P("patch_depth", 0.0, 0.5, "uniform", 0.0, "approx", "mu -> mu*(1 +- depth) per patch"),
    P("patch_len_m", 2.0, 26.0, "uniform", 10.0, "approx", "patch length along the path"),
    P("c_r", 0.0, 0.34, "uniform", 0.116, "sim", "rolling: MuJoCo length d = c_r * r; official d 0.01 = c_r 0.116"),
    P("softness_s", 0.002, 0.05, "loguniform", 0.02, "sim", "wheel solref time constant (hard ground)"),
    P("air_cda", 0.0, 0.25, "uniform", 0.0, "sim", "C_d*A (m^2); F = 0.5*1.225*C_dA*v^2 on the base"),
    # soft ground: soil numbers, Bekker gives sinkage, drag, grip, stickiness (w-fielddist)
    P("soil_on", 0, 1, "bernoulli", 0, "approx", "p = 0.5 (max entropy for a yes/no); sinkage via solref"),
    P("soil_n", 0.5, 1.1, "uniform", 0.8, "approx"),
    P("soil_kc", 0.99, 13.19, "loguniform", 5.27, "approx", "kN/m^(n+1)"),
    P("soil_kphi", 692.0, 1528.0, "loguniform", 1515.0, "approx", "kN/m^(n+2)"),
    P("soil_c_kpa", 1.04, 4.14, "uniform", 1.72, "approx", "cohesion"),
    P("soil_phi_deg", 13.0, 29.0, "uniform", 29.0, "approx", "friction angle"),
    P("grass", 0.0, 1.0, "uniform", 0.0, "approx", "ASSUMED blend toward grass mu 0.48-0.80, c_r 0.04-0.16"),
    P("grass_mu", 0.48, 0.80, "uniform", 0.68, "approx"),
    P("grass_cr", 0.04, 0.16, "uniform", 0.08, "approx"),
    P("turf_bump_m", 0.0, 0.02, "uniform", 0.0, "sim", "half-buried spheres on a 0.25 m grid, scaled by grass"),
    # ---- terrain shapes (list 2/4)
    P("slope_deg", -25.0, 25.0, "uniform", 0.0, "sim", "terrain body pitched about y"),
    P("side_deg", -8.0, 8.0, "uniform", 0.0, "sim", "terrain body rolled about x"),
    P("bump_m", 0.0, 0.10, "uniform", 0.0, "sim", "half-buried spheres (organisers' choice over heightfields)"),
    P("bump_spacing_m", 0.3, 6.0, "loguniform", 1.0, "sim"),
    P("step_m", 0.0, 0.16, "uniform", 0.0, "sim", "a staircase ahead of the spawn"),
    P("step_tread_m", 0.2, 1.0, "uniform", 0.3, "sim"),
    P("step_count", 0, 8, "int", 0, "sim"),
    P("step_random", 0.0, 0.5, "uniform", 0.0, "sim", "each riser x (1 +- this): random stairs"),
    P("obstacle_m", 0.0, 0.15, "uniform", 0.0, "sim", "boxes 0.5-1 m wide; curbs are the same with full width"),
    P("obstacle_count", 0, 6, "int", 0, "sim"),
    P("drop_m", 0.01, 2.0, "loguniform", 0.01, "sim", "spawn on a deck, edge 3 m ahead"),
    P("drop_on", 0, 1, "bernoulli", 0, "sim"),
    P("smooth_noise_m", 0.0, 0.06, "uniform", 0.0, "approx", "smooth rolling ground: large shallow sphere caps"),
    P("smooth_len_m", 1.0, 4.0, "uniform", 2.0, "approx", "ASSUMED: width of one smooth undulation"),
    P("wave_m", 0.0, 0.08, "uniform", 0.0, "sim", "waves: long shallow capsule crests across the path"),
    P("wave_count", 0, 4, "int", 0, "sim"),
    P("wave_len_m", 1.0, 6.0, "uniform", 2.0, "sim", "ASSUMED: chord of one crest"),
    # ---- robot, motors, pushes (list 3/4)
    P("payload_kg", -1.0, 20.0, "uniform", 0.0, "sim", "-1 kg = base made lighter; 20 % at 0"),
    P("payload_x", -0.10, 0.10, "uniform", 0.0, "sim"),
    P("payload_y", -0.10, 0.10, "uniform", 0.0, "sim"),
    P("payload_z", -0.03, 0.21, "uniform", 0.10, "sim"),
    P("link_mass", 0.9, 1.1, "loguniform", 1.0, "sim", "one factor per body"),
    P("joint_friction", 0.05, 0.4, "uniform", 0.05, "sim", "N m; calf x2"),
    P("damping", 0.5, 2.0, "loguniform", 1.0, "sim"),
    P("armature", 0.8, 1.2, "loguniform", 1.0, "sim"),
    P("kp", 0.6, 1.2, "loguniform", 1.0, "sim"),
    P("kd", 0.75, 1.25, "loguniform", 1.0, "sim"),
    P("kt", 0.7, 1.1, "loguniform", 1.0, "sim", "torque per amp: effort and stall x kt, no-load x 1/kt"),
    P("voltage", 0.7, 1.05, "loguniform", 1.0, "sim", "stall x V, no-load speed x V"),
    P("battery_r", 0.02, 0.05, "loguniform", 0.02, "sim", "sag: V = V_bus (1 - I R / V_bus), I = motoring power / V_bus"),
    P("wheel_gain", 0.7, 1.3, "loguniform", 1.0, "sim", "wheel actions x gain"),
    P("wheel_radius", -0.02, 0.02, "uniform", 0.0, "sim", "relative"),
    P("push_count", 0, 6, "poisson", 0, "sim", "Poisson mean 2, capped at 6"),
    P("push_dv", 0.0, 2.2, "uniform", 0.0, "sim", "m/s, over 0.1 s"),
    # ---- timing, sensing (list 4/4)
    P("cmd_delay_ms", 0.0, 60.0, "uniform", 0.0, "approx", "legs; wheels half; sub-tick part as a blend"),
    P("obs_delay_ms", 0.0, 40.0, "uniform", 0.0, "approx", "whole frames (0, 20, 40 ms)"),
    P("jitter_ms", 0.0, 40.0, "uniform", 0.0, "approx", "extra delay per tick, as a blend"),
    P("drop_p", 0.0, 0.10, "uniform", 0.0, "sim", "frame drop: the old frame again"),
    P("loop_rate", -0.30, 0.30, "uniform", 0.0, "sim", "policy period x (1 + this), whole episode"),
    P("smoothing", 0.0, 0.8, "uniform", 0.0, "sim", "driver low-pass on the action"),
    P("errors_on", 0, 1, "bernoulli", 0, "sim", "sensor errors below on/off (half the episodes)"),
    P("gyro_bias", 0.0, 0.04, "uniform", 0.0, "sim", "per axis U[-b, b], plus a random walk"),
    P("grav_bias", 0.0, 0.04, "uniform", 0.0, "sim"),
    P("grav_lag_s", 0.02, 0.10, "uniform", 0.02, "sim"),
    P("joint_zero", 0.0, 0.04, "uniform", 0.0, "sim", "per joint U[-z, z], not wheels"),
    P("rounding", 0.0005, 0.006, "loguniform", 0.0005, "sim"),
    P("play", 0.0, 0.02, "uniform", 0.0, "approx", "dead band on the angle reading"),
    P("flex", 0.0, 0.002, "uniform", 0.0, "approx", "reading = q + flex * tau"),
    # ---- start (list 4/4): 0 standing, 1 moving, 2 tilted, 3 kicked
    P("start", 0, 3, "int", 0, "approx", "moving = command from t 0; tilted/kicked = an impulse in the first 0.1 s"),
    # ---- which driver, which probes (M4)
    P("driver", 0, 0, "int", 0, "sim", "index into the driver list; hi set by draw()"),
    P("probe_on", 0, 1, "bernoulli", 0, "sim", "M4 probes; p set by draw() (default 0)"),
]
NAMES = [p.name for p in PARAMS]
INDEX = {n: i for i, n in enumerate(NAMES)}


# ----------------------------------------------------------------------------- soil (Bekker / Wong)
def bekker(n, kc, kphi, c_kpa, phi_deg, load_n, b=B_WHEEL, d=2 * R_WHEEL):
    """Sinkage z (m), compaction drag c_r, grip mu and stickiness bound F_adh (N) for one wheel.

    z    = [3W / ((3 - n)(kc + b kphi) sqrt(D))]^(2 / (2n + 1))      Bekker wheel sinkage
    c_r  = R_c / W,  R_c = (kc + b kphi) z^(n+1) / (n + 1)            compaction resistance
    mu   = tan(phi) + c A / W,  A = b sqrt(D z)                       Mohr-Coulomb on the contact patch
    F_adh <= c A                                                      cohesion bound on stickiness
    Units: W in kN, kc in kN/m^(n+1), kphi in kN/m^(n+2), c in kPa.
    """
    w = np.asarray(load_n, dtype=np.float64) / 1000.0
    k = kc + b * kphi
    z = (3 * w / ((3 - n) * k * np.sqrt(d))) ** (2 / (2 * n + 1))
    c_r = k * z ** (n + 1) / (n + 1) / w
    area = b * np.sqrt(d * z)
    mu = np.tan(np.radians(phi_deg)) + c_kpa * area / w
    return z, c_r, mu, 1000.0 * c_kpa * area


def cap_radius(chord, height):
    """Radius of a sphere (or cylinder) whose cap above the ground has this chord and height: R = (c^2/4 + h^2) / 2h."""
    return (chord ** 2 / 4 + height ** 2) / (2 * height)


def bus_sag(power_w, r_int, voltage_factor):
    """Battery sag factor on the motors this tick: 1 - I R / V, with I = motoring power / (V * efficiency)."""
    v = V_BUS * voltage_factor
    i = max(power_w, 0.0) / (v * DRIVE_EFF)
    return max(0.5, 1.0 - i * r_int / v)


def surface(w):
    """The ground the wheels feel: mu, c_r, sinkage z, stickiness, turf bumps (derived from w)."""
    load = (MASS + max(w["payload_kg"], 0.0)) * G / 4
    mu, c_r, z, f_adh, turf = w["mu"], w["c_r"], 0.0, 0.0, 0.0
    if w["soil_on"] > 0.5:
        z, cr_s, mu_s, f_adh = bekker(w["soil_n"], w["soil_kc"], w["soil_kphi"], w["soil_c_kpa"],
                                      w["soil_phi_deg"], load)
        g = w["grass"]                                    # ASSUMED linear blend toward grass
        mu = (1 - g) * mu_s + g * w["grass_mu"]
        c_r = (1 - g) * cr_s + g * w["grass_cr"]
        z = (1 - g) * z
        turf = g * w["turf_bump_m"]
    return dict(mu=float(mu), c_r=float(c_r), sink_m=float(z), stick_n=float(f_adh), turf_m=float(turf))


# ----------------------------------------------------------------------------- feasibility
def v_max(w):
    """PLACEHOLDER until Stage 3: top speed scales with the no-load wheel speed (x voltage / kt)."""
    return V_TOP * min(1.0, w["voltage"] / w["kt"])


def checks(w):
    """Physics checks; a world is kept only if all pass. Returns {name: bool}."""
    s = surface(w)
    th, ph = np.radians(abs(w["slope_deg"])), np.radians(abs(w["side_deg"]))
    tan_total = np.hypot(np.tan(th), np.tan(ph))
    mu_low = s["mu"] * (1 - w["patch_depth"] * (w["patch_count"] > 0))
    m = MASS + max(w["payload_kg"], 0.0)
    f_wheel = m * G * (np.sin(th) + s["c_r"] * np.cos(th)) / 4            # to hold speed uphill, per wheel
    tau_wheel = WHEEL_STALL * w["kt"] * w["voltage"]
    tau_knee = m * G / 4 * 0.1                                             # 0.1 m lever, ASSUMED (s2-payload)
    return {
        "grip_holds_slope": mu_low >= tan_total,                           # else it slides with locked wheels
        "wheels_can_climb": f_wheel * R_WHEEL <= tau_wheel,
        "knees_hold_load": tau_knee <= KNEE_EFFORT * w["kt"] * w["voltage"],
    }


# ----------------------------------------------------------------------------- drawing
def _from_unit(p, u):
    """Inverse CDF: one unit number u in [0, 1) -> the parameter's value."""
    if p.law == "uniform":
        return p.lo + u * (p.hi - p.lo)
    if p.law == "loguniform":
        return float(np.exp(np.log(p.lo) + u * (np.log(p.hi) - np.log(p.lo))))
    if p.law == "int":
        return float(min(p.hi, np.floor(p.lo + u * (p.hi - p.lo + 1))))
    if p.law == "poisson":
        return float(min(p.hi, max(0.0, poisson.ppf(u, 2.0))))
    raise ValueError(p.law)


DELAYS = ("cmd_delay_ms", "obs_delay_ms", "jitter_ms")      # always drawn when delays_always (23 Nov), never budgeted
SWITCHES = ("soil_on", "errors_on", "drop_on")                # on/off switches; each one on uses 1 of the budget


def draw(n, seed=0, nominal_share=0.2, n_drivers=1, probe_share=0.0, soil_share=0.5,
         errors_share=0.5, drop_share=0.5, max_tries=50, budget=0, delays_always=False):
    """Draw n feasible worlds. Returns (list of dicts, report).

    budget = 0: the original rule (each parameter nominal with p = nominal_share, switches by their shares).
    budget = K > 0 (difficulty budget, DECIDED 23 Nov, K = 16): k ~ U{0..K}; k parameters picked at random from the
        budgeted pool (all drawn parameters except the delays, plus the 3 switches) take their full-range value, every
        other one stays nominal; a picked switch is on. So a world stacks k hard settings, not ~50; k is saved.
    delays_always: the delays are always drawn from their full range (no nominal share, outside the budget), and
        collect.py no longer switches them off with errors_on (sensor errors only).
    """
    rng = np.random.default_rng(seed)
    cont = [p for p in PARAMS if p.law != "bernoulli" and p.name != "driver"]
    sob = qmc.Sobol(d=len(cont), scramble=True, seed=seed)
    share = {"soil_on": soil_share, "errors_on": errors_share, "drop_on": drop_share, "probe_on": probe_share}
    pool = [p.name for p in cont if not (delays_always and p.name in DELAYS)] + list(SWITCHES)
    worlds, tried, failed, block = [], 0, {}, np.empty((0, len(cont)))
    while len(worlds) < n:
        if tried > max_tries * n:
            raise RuntimeError(f"rejection too high: {len(worlds)} of {n} after {tried} draws")
        if not len(block):
            block = sob.random(1024)                                       # powers of 2 keep Sobol balanced
        U, block = block[0], block[1:]
        tried += 1
        w = {}
        if budget > 0:
            k = int(rng.integers(0, budget + 1))
            hard = set(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist()) if k else set()
            for p, u in zip(cont, U):
                drawn = p.name in hard or (delays_always and p.name in DELAYS)
                w[p.name] = _from_unit(p, u) if drawn else p.nominal
            for name in SWITCHES:
                w[name] = float(name in hard)
            w["probe_on"] = float(rng.random() < probe_share)
            w["k_hard"] = float(k)
        else:
            for p, u in zip(cont, U):
                r = rng.random()                   # always drawn: delays_always must not shift later draws (24 Nov)
                drawn = (delays_always and p.name in DELAYS) or r >= nominal_share
                w[p.name] = _from_unit(p, u) if drawn else p.nominal
            for name, pr in share.items():
                w[name] = float(rng.random() < pr)
        if w["payload_kg"] != 0.0 and rng.random() < 0.2:
            w["payload_kg"] = 0.0                                          # 20 % at exactly 0 (team text)
        ok = checks(w)
        if all(ok.values()):
            w["driver"] = float(len(worlds) % n_drivers)                    # round robin: equal episodes per driver
            w["seed"] = int(rng.integers(0, 2 ** 31 - 1))
            worlds.append(w)
        for k, v in ok.items():
            failed[k] = failed.get(k, 0) + int(not v)
    report = {"kept": n, "drawn": tried, "rejection_rate": 1 - n / tried,
              "failed_by_check": failed, "nominal_share": nominal_share}
    return worlds, report


def n_hard(w):
    """Settings off their nominal value (switches on count 1; delays not counted): the difficulty count of a world
    drawn without a budget, comparable with k_hard."""
    cont = [p for p in PARAMS if p.law != "bernoulli" and p.name not in ("driver",) + DELAYS]
    return sum(w[p.name] != p.nominal for p in cont) + sum(w[s] > 0.5 for s in SWITCHES)


def to_matrix(worlds):
    """Worlds -> (E, P) array in NAMES order, plus the derived surface columns."""
    derived = ["surf_mu", "surf_c_r", "surf_sink_m", "surf_stick_n", "surf_turf_m", "v_max", "k_hard"]
    rows = []
    for w in worlds:
        s = surface(w)
        rows.append([w[n] for n in NAMES] + [s["mu"], s["c_r"], s["sink_m"], s["stick_n"], s["turf_m"], v_max(w),
                                             w.get("k_hard", float(n_hard(w)))])
    return np.asarray(rows, dtype=np.float64), NAMES + derived


# ----------------------------------------------------------------------------- commands
CMD_LO = np.array([-2.0, -1.5, -2.0])
CMD_HI = np.array([V_TOP, 1.5, 2.0])
TOP_SHARE, TOP_FROM = 0.5, 0.8


def command_schedule(w, duration, rng, mode="independent", hold="exponential", driver_range=None):
    """Piecewise-constant commands for one episode: list of (t_start, c_raw, u_driver).

    c_raw goes into the frame (what the stick asks). u = what the driver is told: c with vx clamped to v_max(w).
    mode "independent" (proposal 23 Nov): c ~ p(c), no world in it, so I(c; w) = 0;
        vx ~ 1/2 U[0.8*V_TOP, V_TOP] + 1/2 U[-2, V_TOP]  (max entropy for bounds + one declared top share)
    mode "conditional" (proposal 22 Nov): the same mix, but inside [-2, v_max(w)]
    mode "uniform" (option A, 23 Nov): every component plain uniform on the command box
    mode "driver" (option B, 23 Nov): every component uniform on the driver's trained range (deploy.yaml) inside
        the command box, so the driver is only asked what it was trained for; needs driver_range = (lo, hi)
    hold "exponential": mean 4 s (DECIDED 23 Nov, with mode "independent"); "uniform": 2-6 s.
    """
    vm = v_max(w)
    lo, hi = CMD_LO, CMD_HI
    if mode == "driver":
        if driver_range is None:
            raise ValueError("mode 'driver' needs the driver's range")
        lo, hi = np.maximum(CMD_LO, driver_range[0]), np.minimum(CMD_HI, driver_range[1])
    out, t = [], 0.0
    while t < duration:
        if mode in ("uniform", "driver"):
            c = rng.uniform(lo, hi)
        else:
            top = vm if mode == "conditional" else V_TOP
            if rng.random() < TOP_SHARE:
                vx = rng.uniform(TOP_FROM * top, top)
            else:
                vx = rng.uniform(CMD_LO[0], top)
            c = np.array([vx, rng.uniform(CMD_LO[1], CMD_HI[1]), rng.uniform(CMD_LO[2], CMD_HI[2])])
        u = c.copy()
        u[0] = np.clip(u[0], CMD_LO[0], vm)
        out.append((t, c, u))
        t += rng.uniform(2.0, 6.0) if hold == "uniform" else rng.exponential(4.0)
    return out

===== FILE deep/data/validate.py =====
"""Validate collect folders before training.

Usage: python -m deep.data.validate DIR [DIR ...] [--count N]
"""

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from deep.s2 import targets


def _validate_part(part_path: Path, saved_ids: set[int], problems: list[str]) -> None:
    metadata_path = part_path.with_suffix(".json")
    if not metadata_path.exists():
        problems.append(f"{part_path}: no json")
        return
    with metadata_path.open(encoding="utf-8") as metadata_file:
        entries = json.load(metadata_file)["episodes"]
    expected_ids = {entry["episode"] for entry in entries if "error" not in entry}
    with np.load(part_path) as arrays:
        row_count = len(arrays["t"])
        expected_shapes = {
            "seen": (row_count, 60),
            "clean": (row_count, 60),
            "sent": (row_count, 16),
            "truth": (row_count, len(targets.RECORDED_HEAD_NAMES)),
            "epi": (row_count,),
        }
        for name, shape in expected_shapes.items():
            if arrays[name].shape != shape:
                problems.append(f"{part_path}: {name} shape {arrays[name].shape}, want {shape}")
        episode_ids = arrays["epi"]
        unique_ids = np.unique(episode_ids)
        part_ids = set(unique_ids.tolist())
        if part_ids - expected_ids:
            problems.append(
                f"{part_path}: frames for episodes not in its json: "
                f"{sorted(part_ids - expected_ids)[:5]}"
            )
        for episode_id in unique_ids:
            time_s = arrays["t"][episode_ids == episode_id]
            if (np.diff(time_s) <= 0).any():
                problems.append(f"{part_path}: episode {episode_id} frames out of order")
    if saved_ids & part_ids:
        problems.append(f"{part_path}: episodes saved twice: {sorted(saved_ids & part_ids)[:5]}")
    saved_ids.update(part_ids)


def _collect_outcomes(
    directory: str, seeds: dict[int, str], problems: list[str]
) -> tuple[int, int]:
    dropped_count = timeout_count = 0
    for metadata_path in map(Path, sorted(glob.glob(f"{directory}/part_*.json"))):
        with metadata_path.open(encoding="utf-8") as metadata_file:
            entries = json.load(metadata_file)["episodes"]
        for entry in entries:
            if "error" in entry:
                dropped_count += 1
                timeout_count += "EpisodeTimeout" in entry["error"]
            elif "seed" in entry:
                seed = entry["seed"]
                if seed in seeds:
                    problems.append(
                        f"{directory}: world seed {seed} also in {seeds[seed]} (duplicate world)"
                    )
                seeds[seed] = f"{directory}#{entry['episode']}"
    return dropped_count, timeout_count


def _settings_signature(metadata: dict[str, Any]) -> tuple[Any, ...]:
    settings = metadata["args"]
    return (
        tuple(Path(driver).name for driver in metadata["drivers"]),
        tuple(metadata["truth_names"]),
        *(
            settings[name]
            for name in ("duration", "cmd_mode", "budget", "delays_always", "actuator")
        ),
    )


def validate(directories: list[str], expected_count: int = 0) -> int:
    """Print collect-folder validation results and return the process status."""
    problems: list[str] = []
    seeds: dict[int, str] = {}
    total_count = 0
    expected_settings = None
    for directory in directories:
        with (Path(directory) / "collect.json").open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        settings = _settings_signature(metadata)
        expected_settings = expected_settings or settings
        if settings != expected_settings:
            problems.append(
                f"{directory}: settings differ from {directories[0]}: "
                f"{settings} vs {expected_settings}"
            )
        if metadata["truth_names"] != targets.RECORDED_HEAD_NAMES:
            problems.append(f"{directory}: truth columns differ from the Stage 2 target table")
        saved_ids: set[int] = set()
        for part_path in map(Path, sorted(glob.glob(f"{directory}/part_*.npz"))):
            _validate_part(part_path, saved_ids, problems)
        dropped_count, timeout_count = _collect_outcomes(directory, seeds, problems)
        total_count += len(saved_ids)
        print(
            f"{directory}: {len(saved_ids)} episodes saved, {dropped_count} dropped "
            f"({timeout_count} timeouts), asked {metadata['args']['episodes']}"
        )
    if expected_count and total_count < expected_count:
        problems.append(f"only {total_count} episodes, expected {expected_count}")
    print(
        f"total {total_count} episodes in {len(directories)} folders, "
        f"{len(seeds)} distinct world seeds"
    )
    for problem in problems[:40]:
        print("FAIL", problem)
    print(f"INVALID ({len(problems)} problems)" if problems else "VALID")
    return int(bool(problems))


def main(argv: list[str] | None = None) -> int:
    """Parse the collect validation command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+")
    parser.add_argument(
        "--count", type=int, default=0, help="episodes expected in total (0 = no check)"
    )
    options = parser.parse_args(argv)
    return validate(options.dirs, options.count)


if __name__ == "__main__":
    raise SystemExit(main())

===== FILE deep/jobs/round2/collection.py =====
"""Round 3 collection on the node's spare cores, in parallel with training (B3).

The collector runs in batches of `episodes_per_batch` episodes (one folder each, its own seed), so a
stop at the end of training loses at most one batch. The whole process group is paused (SIGSTOP)
while node RAM is above the ceiling (default 85 %) and resumed 5 points below. Each batch's line in
collection.jsonl holds its
episodes, wall time and episodes per hour.
"""

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.settings import CollectionSettings

RAM_RESUME_GAP = 0.05  # resume 5 points below the ceiling, so it does not flap
GUARD_PERIOD_S = 10.0


def batch_command(settings: CollectionSettings, batch_index: int, worker_count: int) -> list[str]:
    """Return the collector command of one batch (the prefix holds python, scripts and drivers)."""
    assert settings.out_dir is not None
    return [
        *settings.command_prefix,
        "--out",
        str(settings.out_dir / f"s2_round3_batch_{batch_index:04d}"),
        "--episodes",
        str(settings.episodes_per_batch),
        "--workers",
        str(worker_count),
        "--seed",
        str(settings.first_seed + 10_000 * batch_index),
    ]


def folder_episodes(folder: Path) -> int:
    """Count the episodes listed in a collect folder's part_*.json files."""
    count = 0
    for path in folder.glob("part_*.json"):
        try:
            with open(path) as file:
                count += len(json.load(file)["episodes"])
        except (OSError, ValueError, KeyError):
            continue  # a part being written right now
    return count


def collected_episodes(out_dir: Path) -> int:
    """Count episodes written so far over every batch folder."""
    return sum(folder_episodes(folder) for folder in out_dir.glob("s2_round3_batch_*"))


class CollectionRunner:
    """Background thread: batch after batch until stopped or the target count is reached."""

    def __init__(
        self, settings: CollectionSettings, monitor: NodeMonitor, worker_count: Callable[[], int]
    ) -> None:
        self.settings, self.monitor, self.worker_count = settings, monitor, worker_count
        self.is_enabled = bool(settings.command_prefix) and settings.out_dir is not None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._process: subprocess.Popen | None = None
        self._is_paused = False
        self._is_started = False

    def start(self) -> None:
        """Start collecting in the background (no-op when the collection is off)."""
        if self.is_enabled and not self._is_started:
            self._is_started = True
            assert self.settings.out_dir is not None
            self.settings.out_dir.mkdir(parents=True, exist_ok=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop after ending the running batch (SIGTERM to its process group)."""
        self._stop.set()
        if self._process is not None and self._process.poll() is None:
            self._signal(signal.SIGCONT)
            self._signal(signal.SIGTERM)
        if self._thread.is_alive():
            self._thread.join(timeout=120)

    def _loop(self) -> None:
        assert self.settings.out_dir is not None
        batch_index = len(list(self.settings.out_dir.glob("s2_round3_batch_*")))
        failed_in_a_row = 0
        while not self._stop.is_set() and not self._is_target_reached():
            if failed_in_a_row >= self.settings.max_failed_batches:
                self._write_stop(f"{failed_in_a_row} batches failed in a row: see batch logs")
                return
            workers = max(1, self.worker_count())
            command = batch_command(self.settings, batch_index, workers)
            start_s = time.time()
            log = open(self.settings.out_dir / f"batch_{batch_index:04d}.log", "a")  # noqa: SIM115
            niced = ["nice", "-n", str(self.settings.niceness), *command]
            self._process = subprocess.Popen(
                niced, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            while self._process.poll() is None and not self._stop.is_set():
                self._guard_ram()
                time.sleep(GUARD_PERIOD_S)
            code = self._process.wait()
            log.close()
            self._write_batch(batch_index, workers, code, time.time() - start_s)
            failed_in_a_row = failed_in_a_row + 1 if code != 0 and not self._stop.is_set() else 0
            batch_index += 1

    def _guard_ram(self) -> None:
        share = self.monitor.latest.ram_share
        ceiling = self.settings.ram_ceiling_share
        if not self._is_paused and share > ceiling:
            self._signal(signal.SIGSTOP)
            self._is_paused = True
        elif self._is_paused and share < ceiling - RAM_RESUME_GAP:
            self._signal(signal.SIGCONT)
            self._is_paused = False

    def _signal(self, signal_number: int) -> None:
        if self._process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal_number)

    def _is_target_reached(self) -> bool:
        target = self.settings.target_episodes
        assert self.settings.out_dir is not None
        return bool(target) and collected_episodes(self.settings.out_dir) >= target

    def _write_stop(self, reason: str) -> None:
        assert self.settings.out_dir is not None
        with open(self.settings.out_dir / "collection.jsonl", "a") as file:
            file.write(json.dumps({"stopped": reason}) + "\n")

    def _write_batch(self, batch_index: int, workers: int, code: int, wall_s: float) -> None:
        assert self.settings.out_dir is not None
        folder = self.settings.out_dir / f"s2_round3_batch_{batch_index:04d}"
        episodes = folder_episodes(folder)
        record = dict(
            batch=batch_index,
            workers=workers,
            exit_code=code,
            wall_s=round(wall_s, 1),
            episodes=episodes,
            episodes_per_hour=round(3600 * episodes / max(wall_s, 1), 1),
            total_episodes=collected_episodes(self.settings.out_dir),
        )
        with open(self.settings.out_dir / "collection.jsonl", "a") as file:
            file.write(json.dumps(record) + "\n")

===== FILE param/fetch_drivers.sh =====
#!/usr/bin/env bash
# Only the 8 pinned drivers from GitHub (for a cluster where the code came by copy and pypi is blocked).
#   read -s GH_TOKEN; export GH_TOKEN
#   SRC=<code folder holding deep/data/drivers.json> bash fetch_drivers.sh
# The token goes in a header for each git command only, never into .git/config (same as fetch.sh).
set -euo pipefail
: "${GH_TOKEN:?export GH_TOKEN first (read -s)}" "${SRC:?}"
ROOT="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
DRV="$ROOT/drivers"
AUTH="Authorization: Basic $(printf 'x-access-token:%s' "$GH_TOKEN" | base64 | tr -d '\n')"
g() { GIT_TERMINAL_PROMPT=0 git -c http.extraHeader="$AUTH" "$@"; }   # fail, never ask for a password

mkdir -p "$DRV"
python3 - "$SRC/deep/data/drivers.json" <<'PY' > "$DRV/.list"
import json, sys
for d in json.load(open(sys.argv[1]))["drivers"]:
    print(d["name"], d["repo"], d["commit"], d["path"])
PY
while read -r name repo commit path; do
    dest="$DRV/$name"
    tmp="$DRV/.git_$name"
    [[ -d "$tmp/.git" ]] || g clone -q --filter=blob:none --no-checkout "https://github.com/$repo.git" "$tmp"
    if [[ "$commit" == "branch" ]]; then               # our own repo: the design branch tip
        g -C "$tmp" fetch -q origin design/redesign
        ref=FETCH_HEAD
    else
        g -C "$tmp" fetch -q origin "$commit" 2>/dev/null || g -C "$tmp" fetch -q origin
        ref="$commit"
    fi
    g -C "$tmp" checkout -q "$ref" -- "$path"          # lazy blob download: needs the token header too
    rm -rf "$dest" && cp -r "$tmp/$path" "$dest"
    ls "$dest"/deploy.yaml "$dest"/*.pt >/dev/null && echo "driver ok: $name ($repo@$(git -C "$tmp" rev-parse --short "$ref"):$path)"
done < "$DRV/.list"

===== FILE param/stage_data.sh =====
#!/usr/bin/env bash
# Stage the S2 raw folders garuda -> param_iuac (test plan 22, task STG). Run through the user's tmux; deletes nothing.
#   stage_data.sh manifest <dir> <manifest.sha256>    SHA-256 of every file under <dir> (sha256sum format, sorted).
#                                                     Hashing ~10 GB is work: on garuda run it inside a PBS job, not on
#                                                     the login node.
#   stage_data.sh route <dest_host>                   on the source machine: can it reach <dest_host> by ssh (key,
#                                                     no prompt)? "direct" or "via laptop".
#   stage_data.sh copy <src> <dest>                   rsync, resumable (--partial, --append-verify), never --delete;
#                                                     src / dest as rsync takes them (host:path or a local path).
#   stage_data.sh verify <dir> <manifest.sha256>      check every file against the manifest (sha256sum -c). In the job,
#                                                     task STG does the same on the compute node.
# Via the laptop: copy garuda:<dir> <laptop dir>, then copy <laptop dir> param_iuac:<dir>, then verify there.
set -euo pipefail
cmd="${1:-}"; shift || true
case "$cmd" in
manifest)
    dir="${1:?dir}"; out="${2:?manifest file}"
    [[ -e "$out" ]] && { echo "refusing: $out exists (nothing is overwritten)"; exit 1; }
    (cd "$dir" && find . -type f ! -name '*.partial' -print0 | sort -z | xargs -0 sha256sum) > "$out.tmp"
    mv "$out.tmp" "$out"
    echo "$(wc -l < "$out") files hashed -> $out"
    ;;
route)
    dest="${1:?dest host}"
    if ssh -4 -o BatchMode=yes -o ConnectTimeout=15 "$dest" true 2>/dev/null; then
        echo "direct: $(hostname) reaches $dest"
    else
        echo "via laptop: $(hostname) cannot reach $dest by key (copy to the laptop first, then on)"
        exit 3
    fi
    ;;
copy)
    src="${1:?src}"; dest="${2:?dest}"
    for a in "$@"; do [[ "$a" == *delete* || "$a" == *remove-source* ]] && { echo "refusing $a"; exit 1; }; done
    # -a keeps times; --partial + --append-verify resume a broken file and check it; no --delete: nothing removed
    rsync -a --partial --append-verify --info=progress2 -e "ssh -4" "$src" "$dest"
    echo "copied $src -> $dest (run: stage_data.sh verify on the destination, or let task STG check it)"
    ;;
verify)
    dir="${1:?dir}"; man="$(readlink -f "${2:?manifest file}")"
    (cd "$dir" && sha256sum --quiet -c "$man") && echo "all $(wc -l < "$man") files match $man"
    ;;
*)
    sed -n '2,16p' "$0"; exit 1
    ;;
esac
