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

===== FILE deep/data/collection/__init__.py =====
r"""Record MuJoCo episodes from sampled worlds and organiser driver policies.

EpisodeParts writes ordered frame, action and truth arrays with episode
metadata. CollectionConfig carries worker settings, EpisodeRunner wraps
the organiser rollout, and Sensors, Delays and PolicyHistoryLayout
implement the driver's observation and action path.

Example
-------
python -m deep.data.collect --scripts scripts --drivers driver \
    --out collect --episodes 8 \
    --workers 1
"""

from deep.data.collection.actuators import (
    ActuatorBaseline,
    install_measured_legs,
    leg_curve,
    measured_limits,
)
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_parts import EpisodeParts
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner, EpisodeTimeout
from deep.data.collection.episode_world import SimulationStack
from deep.data.collection.scene import apply_joints, apply_model, compile_model, scene_xml
from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout, Sensors, timing_on
from deep.data.collection.terrain import rotation_quaternion, terrain_rotation, terrain_xml

__all__ = [
    "ActuatorBaseline",
    "CollectionConfig",
    "Delays",
    "DriverRuntime",
    "EpisodeParts",
    "EpisodeRunner",
    "EpisodeTimeout",
    "PolicyHistoryLayout",
    "Sensors",
    "SimulationStack",
    "apply_joints",
    "apply_model",
    "compile_model",
    "install_measured_legs",
    "leg_curve",
    "measured_limits",
    "rotation_quaternion",
    "scene_xml",
    "terrain_rotation",
    "terrain_xml",
    "timing_on",
]

===== FILE deep/data/collection/action_noise.py =====
"""Generate seeded Ornstein–Uhlenbeck offsets in normalized policy action units."""

import math

import numpy as np
from numpy.typing import NDArray

ACTION_COUNT = 16


class OrnsteinUhlenbeckActionNoise:
    """Maintain independent stationary OU processes for the action channels."""

    def __init__(
        self, rng: np.random.Generator, period_s: float, *, sigma: float, tau_s: float
    ) -> None:
        self._rng = rng
        self._decay = math.exp(-period_s / tau_s)
        self._innovation_scale = sigma * math.sqrt(-math.expm1(-2 * period_s / tau_s))
        self._state = rng.normal(0.0, sigma, ACTION_COUNT)

    def step(self) -> NDArray[np.float32]:
        """Return the next normalized action offset, float32 with shape (16,)."""
        self._state *= self._decay
        self._state += self._innovation_scale * self._rng.standard_normal(ACTION_COUNT)
        return self._state.astype(np.float32)

===== FILE deep/data/collection/actuators.py =====
"""Apply the organisers' measured torque-speed limits to the leg joints."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.s0.physics import bus_sag_factor
from deep.s1.frame_layout import KNEE_JOINTS

LEG_PLATEAU_NM = 38.71
HIP_THIGH_INDICES = [0, 1, 4, 5, 8, 9, 12, 13]
KNEE_INDICES = list(KNEE_JOINTS)
LEG_INDICES = HIP_THIGH_INDICES + KNEE_INDICES


class Actuator(Protocol):
    """Expose the evaluator's live torque and no-load speed scales."""

    effort: NDArray[np.floating]
    v_nl: NDArray[np.floating]
    limits: Callable[[ArrayLike], tuple[NDArray[np.floating], NDArray[np.floating]]]


class RuntimeActuator(Actuator, Protocol):
    """Expose the saturation scale that is adjusted alongside live effort."""

    sat: NDArray[np.floating]


class ActuatorRuntime(Protocol):
    """Expose the organiser runtime fields used for episode actuator tuning."""

    kp: NDArray[np.floating]
    kd: NDArray[np.floating]
    actuator: RuntimeActuator
    policy: object
    policy_dt: float


@dataclass(frozen=True)
class ActuatorBaseline:
    """Unscaled effort (N m) and no-load speed (rad/s), shaped (16,) in policy order."""

    effort_nm: NDArray[np.floating]
    no_load_speed_rad_s: NDArray[np.floating]


def leg_curve(speed_rad_s: ArrayLike) -> NDArray[np.float64]:
    """Return float64 hip/thigh motoring torque in N m with the input shape.

    Speeds are nonnegative in rad/s. The limit falls to zero at about
    24.33 rad/s.
    """
    speed_rad_s = np.asarray(speed_rad_s, dtype=np.float64)
    return np.clip(
        np.minimum(
            LEG_PLATEAU_NM, 53.34 - 0.9759 * speed_rad_s - 0.04997 * speed_rad_s * speed_rad_s
        ),
        0.0,
        None,
    )


def measured_limits(
    joint_speed_rad_s: ArrayLike,
    torque_scale: NDArray[np.floating],
    speed_scale: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return lower and upper float64 torque limits (N m) in policy order.

    All inputs and outputs have shape (16,). Only the 12 leg entries in
    each output are defined. Braking uses the plateau because the
    measured curve covers motoring. Scales are dimensionless.
    """
    joint_speed_rad_s = np.asarray(joint_speed_rad_s, dtype=np.float64)
    lower_nm, upper_nm = np.empty(16), np.empty(16)
    for indices, torque_multiplier, speed_multiplier in (
        (HIP_THIGH_INDICES, 1.0, 1.0),
        (KNEE_INDICES, 2.0, 0.5),
    ):
        curve_speed_rad_s = joint_speed_rad_s[indices] / (speed_multiplier * speed_scale[indices])
        plateau_nm = torque_multiplier * torque_scale[indices] * LEG_PLATEAU_NM
        forward_nm = (
            torque_multiplier
            * torque_scale[indices]
            * leg_curve(np.maximum(curve_speed_rad_s, 0.0))
        )
        reverse_nm = (
            torque_multiplier
            * torque_scale[indices]
            * leg_curve(np.maximum(-curve_speed_rad_s, 0.0))
        )
        upper_nm[indices] = np.where(curve_speed_rad_s >= 0, forward_nm, plateau_nm)
        lower_nm[indices] = np.where(curve_speed_rad_s <= 0, -reverse_nm, -plateau_nm)
    return lower_nm, upper_nm


def install_measured_legs(actuator: Actuator, baseline: ActuatorBaseline) -> None:
    """Wrap one actuator instance, preserving the original wheel limits.

    Read the live effort and no-load speed on each call so battery sag
    continues to affect the measured limits.
    """
    original_limits = actuator.limits

    # The parameter keeps the evaluator's keyword name `dq`: callers may pass `limits(dq=...)`.
    def limits(dq: ArrayLike) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        joint_speed_rad_s = dq
        lower_nm, upper_nm = original_limits(joint_speed_rad_s)
        torque_scale = np.ones(16)
        torque_scale[LEG_INDICES] = actuator.effort[LEG_INDICES] / baseline.effort_nm[LEG_INDICES]
        speed_scale = np.ones(16)
        speed_scale[LEG_INDICES] = (
            actuator.v_nl[LEG_INDICES] / baseline.no_load_speed_rad_s[LEG_INDICES]
        )
        leg_lower_nm, leg_upper_nm = measured_limits(joint_speed_rad_s, torque_scale, speed_scale)
        lower_nm[LEG_INDICES], upper_nm[LEG_INDICES] = (
            leg_lower_nm[LEG_INDICES],
            leg_upper_nm[LEG_INDICES],
        )
        return lower_nm, upper_nm

    actuator.limits = limits


class EpisodeActuator:
    """Apply episode gains and voltage changes and restore the reused driver runtime."""

    def __init__(
        self, runtime: ActuatorRuntime, policy: object, world_parameters: Mapping[str, float]
    ) -> None:
        self.runtime = runtime
        self.policy = policy
        self.world_parameters = world_parameters
        self.proportional_gain = runtime.kp.copy()
        self.derivative_gain = runtime.kd.copy()
        self.baseline = ActuatorBaseline(
            runtime.actuator.effort.copy(), runtime.actuator.v_nl.copy()
        )
        self.saturation_nm = runtime.actuator.sat.copy()
        self.policy_period_s = runtime.policy_dt
        self.sag = 1.0

    def configure(self, driver_period_s: float, actuator_model: str) -> None:
        """Scale the current driver for the episode and optionally install the measured curve."""
        runtime, world = self.runtime, self.world_parameters
        runtime.kp = self.proportional_gain * world["kp"]
        runtime.kd = self.derivative_gain * world["kd"]
        runtime.actuator.effort = self.baseline.effort_nm * world["kt"]
        runtime.actuator.sat = self.saturation_nm * world["kt"] * world["voltage"]
        runtime.actuator.v_nl = self.baseline.no_load_speed_rad_s * world["voltage"] / world["kt"]
        runtime.policy_dt = driver_period_s * (1 + world["loop_rate"])
        if actuator_model == "measured":
            install_measured_legs(runtime.actuator, self.baseline)

    def restore(self) -> None:
        """Restore parameters and the policy for the next episode on this driver."""
        runtime = self.runtime
        runtime.policy = self.policy
        runtime.kp, runtime.kd, runtime.policy_dt = (
            self.proportional_gain,
            self.derivative_gain,
            self.policy_period_s,
        )
        actuator = runtime.actuator
        actuator.effort, actuator.sat, actuator.v_nl = (
            self.baseline.effort_nm,
            self.saturation_nm,
            self.baseline.no_load_speed_rad_s,
        )
        actuator.__dict__.pop("limits", None)

    def nominal_limits(
        self, speed_rad_s: NDArray[np.float64]
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Read the nominal floating-point (16,) lower and upper torque limits in N m."""
        actuator = self.runtime.actuator
        current = actuator.effort, actuator.sat, actuator.v_nl
        actuator.effort, actuator.sat, actuator.v_nl = (
            self.baseline.effort_nm,
            self.saturation_nm,
            self.baseline.no_load_speed_rad_s,
        )
        lower_nm, upper_nm = actuator.limits(speed_rad_s)
        actuator.effort, actuator.sat, actuator.v_nl = current
        return lower_nm, upper_nm

    def update_sag(self, torque_nm: NDArray[np.float64], speed_rad_s: NDArray[np.float64]) -> None:
        """Apply bus sag for the next tick using float64 (16,) torques and speeds."""
        world = self.world_parameters
        motoring_power_w = float(np.sum(np.maximum(torque_nm * speed_rad_s, 0.0)))
        self.set_sag_factor(bus_sag_factor(motoring_power_w, world["battery_r"], world["voltage"]))

    def set_sag_factor(self, sag_factor: float) -> None:
        """Set the fraction of unloaded bus voltage available to the motors."""
        world = self.world_parameters
        self.sag = sag_factor
        self.runtime.actuator.sat = self.saturation_nm * world["kt"] * world["voltage"] * self.sag
        self.runtime.actuator.v_nl = (
            self.baseline.no_load_speed_rad_s * world["voltage"] * self.sag / world["kt"]
        )

===== FILE deep/data/collection/cli.py =====
"""Drive collection workers and publish the run manifest."""

import argparse
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, cast

import numpy as np

from deep.data.collection.config import CollectionConfig, add_round3_arguments
from deep.data.collection.episode_parts import DriverRange, EpisodeParts
from deep.data.collection.episode_plan import (
    expand_matched_worlds,
    matched_episode_metadata,
    worker_episode_indices,
    world_count,
)
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner, raise_episode_timeout
from deep.data.collection.episode_world import SimulationStack
from deep.data.collection.scene import SceneBuilder
from deep.s0 import physics
from deep.s0.sampler import World, WorldSampler, WorldSamplerConfig, worlds_to_matrix
from deep.s2 import targets

EPISODES_PER_PART = 8
COMMAND_NAMES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")


@dataclass(frozen=True)
class WorkerJob:
    """Carry one worker's index, ordered worlds and collection settings."""

    worker_index: int
    episodes: Sequence[tuple[int, dict[str, float]]]
    config: CollectionConfig


def atomic_write(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write to a temporary file and replace the destination once it is complete."""
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as stream:
        write(stream)
    os.replace(temporary_path, path)


def run_tag() -> str:
    """Identify the scheduler job or local parent process in scene filenames."""
    if "SLURM_JOB_ID" in os.environ:
        job_id = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ["SLURM_JOB_ID"])
        task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
        return f"{job_id}_{task_id}"
    job_id = os.environ.get("JOB") or os.environ.get("PBS_JOBID", "").split(".")[0]
    return f"pbs{job_id}" if job_id else f"local{os.getppid()}"


def _driver_range(command_settings: Mapping[str, Sequence[float]]) -> DriverRange:
    return (
        np.array([command_settings.get(name, [-9, 9])[0] for name in COMMAND_NAMES]),
        np.array([command_settings.get(name, [-9, 9])[1] for name in COMMAND_NAMES]),
    )


def _driver_physics(
    proportional_gain: Sequence[float],
    derivative_gain: Sequence[float],
    action_scale: Sequence[float],
) -> dict[str, float]:
    return {
        "kp_calf": float(proportional_gain[2]),
        "kd_calf": float(derivative_gain[2]),
        "scale_calf": float(action_scale[2]),
        "kd_wheel": float(derivative_gain[3]),
        "scale_wheel": float(action_scale[3]),
        "r_wheel": physics.WHEEL_RADIUS_M,
        "wheel_stall": physics.WHEEL_STALL_TORQUE_NM,
        "wheel_noload": 45.0,
    }


def _load_drivers(
    config: CollectionConfig,
) -> tuple[SimulationStack, list[DriverRuntime], list[dict[str, float]]]:
    sys.path.insert(0, config.scripts_dir)
    # The organiser modules live at the path supplied by the worker's job.
    torch = import_module("torch")
    evaluator = import_module("eval_policy_dhav1w")
    driver_api = import_module("sim2sim_mujoco_dhav1w")
    scene_builder = cast(SceneBuilder, import_module("_scene_builder"))
    torch.set_num_threads(1)
    yaml = import_module("yaml")

    stack = SimulationStack(evaluator, driver_api, scene_builder)
    drivers, driver_physics = [], []
    for driver_dir in config.driver_dirs:
        policy_path = next(
            f"{driver_dir}/{name}"
            for name in ("final.pt", "policy.pt")
            if os.path.exists(f"{driver_dir}/{name}")
        )
        deploy_path = f"{driver_dir}/deploy.yaml"
        runtime = stack.evaluator.build_runtime(
            "s2",
            policy_path,
            deploy_path,
            False,
            actuator_args=SimpleNamespace(actuator_model="auto"),
        )
        runtime.spawn_yaw = 0.0
        with open(deploy_path, encoding="utf-8") as deploy_file:
            command_settings = (yaml.safe_load(deploy_file) or {}).get("twist_command", {})
        drivers.append(DriverRuntime(runtime, runtime.policy, _driver_range(command_settings)))
        driver_physics.append(_driver_physics(runtime.kp, runtime.kd, runtime.per_joint_scale))
    return stack, drivers, driver_physics


def _record_episode(
    runner: EpisodeRunner, episode_index: int, world_parameters: Mapping[str, float]
) -> None:
    recording = runner.recording
    first_tick = recording.tick_count
    start_time_s = time.monotonic()
    try:
        signal.alarm(int(runner.config.episode_timeout_s))
        recording.episodes.append(runner.run(episode_index, world_parameters, run_tag))
    except Exception as error:
        # Only discard rows from the failed episode. The next one reuses the drivers.
        recording.truncate(first_tick)
        runner.restore()
        for driver in runner.drivers:
            driver.runtime.actuator.__dict__.pop("limits", None)
        error_type = type(error).__name__
        recording.episodes.append(
            {"episode": episode_index, "error": f"{error_type}: {str(error)[:200]}"}
            | matched_episode_metadata(
                world_parameters,
                is_carry_robot_values_enabled=runner.config.is_carry_robot_values_enabled,
            )
        )
        print(
            f"episode {episode_index} dropped after {time.monotonic() - start_time_s:.0f} s: "
            f"{error_type}: {str(error)[:120]}",
            flush=True,
        )
    finally:
        signal.alarm(0)


def worker(job: WorkerJob) -> int:
    """Collect one worker's worlds and return its index after saving the last part."""
    stack, drivers, driver_physics = _load_drivers(job.config)
    recording = EpisodeParts(
        job.config.output_dir,
        job.worker_index,
        driver_physics,
        [driver.command_range for driver in drivers],
    )
    signal.signal(signal.SIGALRM, raise_episode_timeout)
    robot_group = None
    bus_sag_factor = None
    for episode_index, planned_parameters in job.episodes:
        world_parameters = planned_parameters
        if job.config.is_carry_robot_values_enabled:
            next_robot_group = world_parameters["world_group"]
            if next_robot_group != robot_group:
                bus_sag_factor = None
            robot_group = next_robot_group
            if bus_sag_factor is not None:
                world_parameters = world_parameters | {"initial_bus_sag_factor": bus_sag_factor}
        runner = EpisodeRunner(stack, drivers, job.config, recording)
        _record_episode(runner, episode_index, world_parameters)
        if job.config.is_carry_robot_values_enabled:
            outcome = recording.episodes[-1]
            if outcome.get("ticks"):
                bus_sag_factor = outcome["bus_sag_end_factor"]
        if len(recording.episodes) >= EPISODES_PER_PART:
            recording.save(atomic_write)
    recording.save(atomic_write)
    return job.worker_index


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        epilog="For round 3 options, run with help-round3 preceded by two hyphens."
    )
    parser.add_argument("--scripts", required=True)
    parser.add_argument("--drivers", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=12.0)
    parser.add_argument(
        "--cmd-mode",
        default="independent",
        choices=["independent", "conditional", "uniform", "driver"],
    )
    parser.add_argument("--hold", default="exponential", choices=["uniform", "exponential"])
    parser.add_argument("--probe-share", type=float, default=0.0)
    parser.add_argument("--nominal-share", type=float, default=0.2)
    parser.add_argument("--soil-share", type=float, default=0.5)
    parser.add_argument("--errors-share", type=float, default=0.5)
    parser.add_argument("--drop-share", type=float, default=0.5)
    parser.add_argument(
        "--fixed-cmd", action="store_true", help="fall test: one command for the whole episode"
    )
    parser.add_argument(
        "--episode-timeout",
        type=float,
        default=900.0,
        help="seconds of wall clock per episode before it is dropped "
        "(24 Nov: one hung worker held a job 1 h)",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="fall test: driver straight on the rollout, no wrapper, no recording",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=0,
        help="difficulty budget K (0 = old draw; DECIDED 23 Nov: 16)",
    )
    parser.add_argument(
        "--delays-always",
        action="store_true",
        help="delays always drawn, not gated by errors_on (23 Nov)",
    )
    parser.add_argument(
        "--actuator",
        default="sim",
        choices=["sim", "measured"],
        help="leg torque limits: the simulator's linear model, "
        "or the organisers' measured curve (23 Nov)",
    )
    add_round3_arguments(parser, is_help_requested="--help-round3" in sys.argv[1:])
    arguments = parser.parse_args()
    if getattr(arguments, "matched_worlds", None) == 0:
        vars(arguments).pop("matched_worlds")
    return arguments


def _draw_worlds(arguments: argparse.Namespace, config: CollectionConfig) -> list[World]:
    sampler_config = WorldSamplerConfig(
        nominal_share=arguments.nominal_share,
        driver_count=len(config.driver_dirs),
        probe_share=arguments.probe_share,
        soil_share=arguments.soil_share,
        errors_share=arguments.errors_share,
        drop_share=arguments.drop_share,
        difficulty_budget=arguments.budget,
        always_draw_delays=arguments.delays_always,
        patch_changes=config.patch_changes,
    )
    sampled_count = world_count(arguments.episodes, config.matched_worlds)
    worlds, report = WorldSampler(sampler_config).draw_many(sampled_count, seed=arguments.seed)
    if config.matched_worlds:
        worlds = expand_matched_worlds(worlds, config.matched_worlds, len(config.driver_dirs))
    world_matrix, names = worlds_to_matrix(worlds)
    output_dir = config.output_dir
    np.savez_compressed(output_dir / "worlds.npz", worlds=world_matrix, names=np.array(names))
    metadata = {
        "report": report,
        "args": vars(arguments),
        "truth_names": targets.RECORDED_HEAD_NAMES,
        "drivers": list(config.driver_dirs),
    }
    round3_metadata = config.round3_metadata()
    if round3_metadata:
        metadata["round3"] = round3_metadata
    with (output_dir / "collect.json").open("w", encoding="utf-8") as manifest:
        json.dump(metadata, manifest, indent=1)
    plots = import_module("deep.s2.plots")
    plots.plot_worlds(world_matrix, names, report, output_dir / "figures")
    print(json.dumps(report), flush=True)
    return worlds


def _run_workers(jobs: Sequence[WorkerJob], worker_count: int) -> int:
    failed_count = 0
    # The executor surfaces externally killed workers instead of waiting indefinitely.
    with ProcessPoolExecutor(worker_count, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            try:
                print("worker done", future.result(), flush=True)
            except Exception as error:
                failed_count += 1
                print(
                    f"worker FAILED: {type(error).__name__}: {str(error)[:200]} "
                    "(its saved parts are kept)",
                    flush=True,
                )
    return failed_count


def main() -> None:
    """Parse the collection CLI and run the requested workers."""
    arguments = _arguments()
    settings = vars(arguments) | {"drivers": arguments.drivers.split(",")}
    config = CollectionConfig.from_dict(settings)
    world_count(arguments.episodes, config.matched_worlds)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    worlds = _draw_worlds(arguments, config)
    jobs = [
        WorkerJob(
            worker_index,
            [
                (episode_index, worlds[episode_index].to_dict())
                for episode_index in worker_episode_indices(
                    arguments.episodes, worker_index, arguments.workers, config.matched_worlds
                )
            ],
            config,
        )
        for worker_index in range(arguments.workers)
    ]
    failed_count = _run_workers(jobs, arguments.workers)
    if failed_count:
        print(
            f"{failed_count} worker(s) FAILED: the saved parts are valid but the run is incomplete",
            flush=True,
        )
    if not config.is_raw:
        episodes = import_module("deep.data.episodes")
        plots = import_module("deep.s2.plots")
        plots.plot_data(episodes.load([str(config.output_dir)]), config.output_dir / "figures")
    if failed_count:
        sys.exit(3)

===== FILE deep/data/collection/config.py =====
"""Define the worker settings carried from the collection CLI."""

import argparse
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

from deep.data.collection.excitation import ExcitingSegment, ExcitingSegmentOptions

DEFAULT_ACTION_NOISE_OU_SIGMA = 0.1
DEFAULT_ACTION_NOISE_OU_TAU_S = 0.2


@dataclass(frozen=True, kw_only=True)
class CollectionConfig:
    """Configure driver loading, episode modes and the worker output directory."""

    scripts_dir: str
    driver_dirs: tuple[str, ...]
    output_dir: Path
    duration_s: float
    command_mode: str
    hold: str
    episode_timeout_s: float
    is_raw: bool = False
    is_fixed_command: bool = False
    is_delay_always_enabled: bool = False
    actuator_model: str = "sim"
    matched_worlds: int = 0
    is_exciting_segments_enabled: bool = False
    exciting_segment_options: ExcitingSegmentOptions = ExcitingSegmentOptions()
    is_action_noise_ou_enabled: bool = False
    action_noise_ou_sigma: float = DEFAULT_ACTION_NOISE_OU_SIGMA
    action_noise_ou_tau_s: float = DEFAULT_ACTION_NOISE_OU_TAU_S
    patch_changes: int | None = None
    is_carry_robot_values_enabled: bool = False

    def __post_init__(self) -> None:
        """Check the round 3 settings before workers or output files are created."""
        if not 0 <= self.matched_worlds <= len(self.driver_dirs):
            raise ValueError("matched_worlds must be between zero and the number of drivers")
        if self.matched_worlds and len(set(self.driver_dirs)) != len(self.driver_dirs):
            raise ValueError("matched_worlds requires distinct driver directories")
        if self.is_carry_robot_values_enabled and self.matched_worlds == 0:
            raise ValueError("carry_robot_values requires matched_worlds")
        if self.patch_changes is not None and self.patch_changes < 0:
            raise ValueError("patch_changes must be nonnegative")
        if (
            not math.isfinite(self.action_noise_ou_sigma)
            or self.action_noise_ou_sigma < 0
            or not math.isfinite(self.action_noise_ou_tau_s)
            or self.action_noise_ou_tau_s <= 0
        ):
            raise ValueError("action noise requires finite sigma >= 0 and tau_s > 0")
        if self.is_raw and self.round3_metadata():
            raise ValueError("round 3 flags require the wrapped collector, without raw mode")

    @classmethod
    def from_dict(cls, settings: Mapping[str, Any]) -> Self:
        """Read the collector's worker setting keys."""
        return cls(
            scripts_dir=settings["scripts"],
            driver_dirs=tuple(settings["drivers"]),
            output_dir=Path(settings["out"]),
            duration_s=settings["duration"],
            command_mode=settings["cmd_mode"],
            hold=settings["hold"],
            episode_timeout_s=settings["episode_timeout"],
            is_raw=settings.get("raw", False),
            is_fixed_command=settings.get("fixed_cmd", False),
            is_delay_always_enabled=settings.get("delays_always", False),
            actuator_model=settings.get("actuator", "sim"),
            matched_worlds=settings.get("matched_worlds", 0),
            is_exciting_segments_enabled=settings.get("exciting_segments", False),
            exciting_segment_options=ExcitingSegmentOptions(
                **settings.get("exciting_segment_options", {})
            ),
            is_action_noise_ou_enabled=settings.get("action_noise_ou", False),
            action_noise_ou_sigma=settings.get(
                "action_noise_ou_sigma", DEFAULT_ACTION_NOISE_OU_SIGMA
            ),
            action_noise_ou_tau_s=settings.get(
                "action_noise_ou_tau_s", DEFAULT_ACTION_NOISE_OU_TAU_S
            ),
            patch_changes=settings.get("patch_changes"),
            is_carry_robot_values_enabled=settings.get("carry_robot_values", False),
        )

    def to_dict(self) -> dict[str, Any]:
        """Write JSON-compatible worker settings, omitting unused round 3 keys."""
        return {
            "scripts": self.scripts_dir,
            "drivers": list(self.driver_dirs),
            "out": str(self.output_dir),
            "duration": self.duration_s,
            "cmd_mode": self.command_mode,
            "hold": self.hold,
            "raw": self.is_raw,
            "fixed_cmd": self.is_fixed_command,
            "episode_timeout": self.episode_timeout_s,
            "delays_always": self.is_delay_always_enabled,
            "actuator": self.actuator_model,
        } | self._round3_settings()

    def _round3_settings(self) -> dict[str, Any]:
        settings = {
            "matched_worlds": self.matched_worlds,
            "exciting_segments": self.is_exciting_segments_enabled,
            "action_noise_ou": self.is_action_noise_ou_enabled,
            "patch_changes": self.patch_changes,
            "carry_robot_values": self.is_carry_robot_values_enabled,
        }
        defaults = {
            "exciting_segment_options": asdict(ExcitingSegmentOptions()),
            "action_noise_ou_sigma": DEFAULT_ACTION_NOISE_OU_SIGMA,
            "action_noise_ou_tau_s": DEFAULT_ACTION_NOISE_OU_TAU_S,
        }
        tunables = {
            "exciting_segment_options": asdict(self.exciting_segment_options),
            "action_noise_ou_sigma": self.action_noise_ou_sigma,
            "action_noise_ou_tau_s": self.action_noise_ou_tau_s,
        }
        if any(
            (
                self.matched_worlds,
                self.is_exciting_segments_enabled,
                self.is_action_noise_ou_enabled,
                self.patch_changes is not None,
                self.is_carry_robot_values_enabled,
            )
        ):
            return settings | tunables
        return {name: value for name, value in tunables.items() if value != defaults[name]}

    def round3_metadata(self) -> dict[str, Any]:
        """Describe the configured round 3 features and any stored segment codes."""
        metadata = self._round3_settings()
        if self.is_exciting_segments_enabled:
            metadata["segment_codes"] = {
                segment.name.lower(): int(segment) for segment in ExcitingSegment
            }
        return metadata


def add_round3_arguments(parser: argparse.ArgumentParser, *, is_help_requested: bool) -> None:
    """Register round 3 options while keeping the legacy help flag list stable."""
    group = parser.add_argument_group("round 3 options")
    group.add_argument(
        "--help-round3",
        action="help",
        help="show round 3 options" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--matched-worlds",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "distinct drivers per world (0 uses the legacy draw)"
            if is_help_requested
            else argparse.SUPPRESS
        ),
    )
    group.add_argument(
        "--exciting-segments",
        action="store_true",
        default=argparse.SUPPRESS,
        help="overlay command and action excitation" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--action-noise-ou",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "add seeded Ornstein–Uhlenbeck action offsets"
            if is_help_requested
            else argparse.SUPPRESS
        ),
    )
    group.add_argument(
        "--patch-changes",
        type=int,
        default=argparse.SUPPRESS,
        help="set the number of timed grip changes" if is_help_requested else argparse.SUPPRESS,
    )
    group.add_argument(
        "--carry-robot-values",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "mark shared robot values and carry the bus sag at matched episode seams"
            if is_help_requested
            else argparse.SUPPRESS
        ),
    )

===== FILE deep/data/collection/episode_parts.py =====
"""Buffer collection rows and write the paired part files consumed by the dataset loader."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

AtomicWriter = Callable[[Path, Callable[[BinaryIO], object]], None]
DriverRange = tuple[NDArray[np.floating], NDArray[np.floating]]
EpisodeMetadata = dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class RecordedTick:
    """One policy tick in encoded frame units, plus truth and episode time.

    Frames have shape (60,) and the input floating dtype. The sent action
    (16,) and the ordered truth vector are float32. When enabled, the OU
    offset is float32 with shape (16,) in normalized action units.
    """

    seen_frame: NDArray[np.floating]
    clean_frame: NDArray[np.floating]
    sent_action: NDArray[np.float32]
    truth: NDArray[np.float32]
    elapsed_s: float
    episode_index: int
    exciting_segment: int | None = None
    action_noise_ou: NDArray[np.float32] | None = None


class EpisodeParts:
    """Buffer complete episodes for one worker and persist them in numbered parts."""

    def __init__(
        self,
        output_dir: Path,
        worker_index: int,
        driver_physics: Sequence[dict[str, float]],
        driver_ranges: Sequence[DriverRange],
    ) -> None:
        self.output_dir, self.worker_index = output_dir, worker_index
        self.driver_physics, self.driver_ranges = driver_physics, driver_ranges
        self.part_index = 0
        self.episodes: list[EpisodeMetadata] = []
        self._seen: list[NDArray[np.float32]] = []
        self._clean: list[NDArray[np.float32]] = []
        self._sent: list[NDArray[np.float32]] = []
        self._truth: list[NDArray[np.float32]] = []
        self._elapsed_s: list[float] = []
        self._episode_indices: list[int] = []
        self._exciting_segments: list[int] = []
        self._action_noise_ou: list[NDArray[np.float32]] = []

    @property
    def tick_count(self) -> int:
        """Return the number of rows waiting to be written."""
        return len(self._elapsed_s)

    def append(self, tick: RecordedTick) -> None:
        """Record a tick independently of the mutable policy and sensor buffers."""
        self._seen.append(tick.seen_frame.astype(np.float32))
        self._clean.append(tick.clean_frame.astype(np.float32))
        self._sent.append(tick.sent_action.copy())
        self._truth.append(tick.truth)
        self._elapsed_s.append(tick.elapsed_s)
        self._episode_indices.append(tick.episode_index)
        if tick.exciting_segment is not None:
            self._exciting_segments.append(tick.exciting_segment)
        if tick.action_noise_ou is not None:
            self._action_noise_ou.append(tick.action_noise_ou.copy())

    def truncate(self, tick_count: int) -> None:
        """Discard partial rows from a failed episode."""
        del self._seen[tick_count:]
        del self._clean[tick_count:]
        del self._sent[tick_count:]
        del self._truth[tick_count:]
        del self._elapsed_s[tick_count:]
        del self._episode_indices[tick_count:]
        del self._exciting_segments[tick_count:]
        del self._action_noise_ou[tick_count:]

    def save(self, atomic_write: AtomicWriter) -> None:
        """Flush a part, publishing metadata before its array archive."""
        if not self.episodes:
            return
        stem = self.output_dir / f"part_{self.worker_index:03d}_{self.part_index:03d}"
        metadata = {
            "episodes": self.episodes,
            "phys": self.driver_physics,
            "driver_ranges": [
                [lower.tolist(), upper.tolist()] for lower, upper in self.driver_ranges
            ],
        }
        # A reader that sees the NPZ can always find its JSON.
        atomic_write(
            stem.with_suffix(".json"),
            lambda stream: stream.write(json.dumps(metadata, indent=1).encode()),
        )
        if self.tick_count:
            arrays = {
                "seen": np.array(self._seen, np.float32),
                "clean": np.array(self._clean, np.float32),
                "sent": np.array(self._sent, np.float32),
                "truth": np.array(self._truth, np.float32),
                "t": np.array(self._elapsed_s, np.float32),
                "epi": np.array(self._episode_indices, np.int64),
            }
            if self._exciting_segments:
                arrays["exciting_segment"] = np.array(self._exciting_segments, np.uint8)
            if self._action_noise_ou:
                arrays["action_noise_ou"] = np.array(self._action_noise_ou, np.float32)
            atomic_write(
                stem.with_suffix(".npz"), lambda stream: np.savez_compressed(stream, **arrays)
            )
        self.truncate(0)
        self.episodes = []
        self.part_index += 1

===== FILE deep/data/collection/episode_plan.py =====
"""Expand accepted worlds into driver-matched collection episodes."""

from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from deep.s0.sampler import World

_COMMAND_STREAM = 0
_ACTION_NOISE_STREAM = 1
_MAX_PACKED_EPISODE_SEED = np.iinfo(np.int64).max


def world_count(episode_count: int, matched_worlds: int) -> int:
    """Return the number of sampled worlds needed for the episode budget."""
    if matched_worlds and episode_count % matched_worlds:
        raise ValueError("--episodes must be divisible by --matched-worlds")
    return episode_count // max(matched_worlds, 1)


def expand_matched_worlds(
    worlds: Sequence[World], matched_worlds: int, driver_count: int
) -> list[World]:
    """Repeat each sampled world with different drivers and episode seeds."""
    plan = []
    for world_group, world in enumerate(worlds):
        parameters = world.to_dict()
        world_seed = int(parameters["seed"])
        first_driver = int(parameters["driver"])
        for match_index in range(matched_worlds):
            episode_seed = np.random.SeedSequence([world_seed, len(plan)]).generate_state(
                1, dtype=np.uint64
            )[0]
            plan.append(
                World.from_parameters(
                    parameters
                    | {
                        "driver": (first_driver + match_index) % driver_count,
                        "world_group": world_group,
                        "episode_seed": int(episode_seed) & _MAX_PACKED_EPISODE_SEED,
                    }
                )
            )
    return plan


def worker_episode_indices(
    episode_count: int, worker_index: int, worker_count: int, matched_worlds: int
) -> Iterator[int]:
    """Assign whole matched groups to each worker in episode-index order."""
    group_size = max(matched_worlds, 1)
    for first_episode in range(worker_index * group_size, episode_count, worker_count * group_size):
        yield from range(first_episode, first_episode + group_size)


def command_rng(world_parameters: Mapping[str, float]) -> np.random.Generator:
    """Draw matched commands independently of the shared terrain stream."""
    return np.random.default_rng([int(world_parameters["episode_seed"]), _COMMAND_STREAM])


def action_noise_rng(world_parameters: Mapping[str, float]) -> np.random.Generator:
    """Draw noise from a separate stream for each episode, including unmatched ones."""
    episode_seed = int(world_parameters.get("episode_seed", world_parameters["seed"]))
    return np.random.default_rng([episode_seed, _ACTION_NOISE_STREAM])


def matched_episode_metadata(
    world_parameters: Mapping[str, float], *, is_carry_robot_values_enabled: bool
) -> dict[str, int]:
    """Identify matched episodes in the part sidecar, including failed episodes."""
    if "world_group" not in world_parameters:
        return {}
    metadata = {
        "world_group": int(world_parameters["world_group"]),
        "world_seed": int(world_parameters["seed"]),
        "seed": int(world_parameters["episode_seed"]),
    }
    if is_carry_robot_values_enabled:
        metadata["robot_group"] = metadata["world_group"]
    return metadata

===== FILE deep/data/collection/episode_runner.py =====
"""Run one organiser rollout and record the policy's observations, actions and truth."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from types import FrameType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.action_noise import OrnsteinUhlenbeckActionNoise
from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_parts import (
    DriverRange,
    EpisodeMetadata,
    EpisodeParts,
    RecordedTick,
)
from deep.data.collection.episode_plan import (
    action_noise_rng,
    command_rng,
    matched_episode_metadata,
)
from deep.data.collection.episode_truth import FALL_TILT_RAD, EpisodeTruth
from deep.data.collection.episode_world import EpisodeWorld, SimulationStack, prepare_scene
from deep.data.collection.excitation import ExcitingSegment, ExcitingSegments
from deep.data.collection.scene import scene_xml
from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout, Sensors, timing_on
from deep.s0 import physics
from deep.s0.commands import CommandSchedule

if TYPE_CHECKING:
    import torch

WARNING_NAMES = ("mjWARN_BADQACC", "mjWARN_BADQVEL", "mjWARN_BADQPOS", "mjWARN_CNSTRFULL")


# The class name is stored in part metadata on timeouts.
class EpisodeTimeout(Exception):  # noqa: N818
    """Stop a single episode when its wall-clock allowance expires."""


def raise_episode_timeout(signal_number: int, frame: FrameType | None) -> None:
    """Turn the worker's alarm signal into a recoverable episode failure."""
    raise EpisodeTimeout("episode ran past --episode-timeout")


@dataclass(frozen=True)
class DriverRuntime:
    """Hold one reusable organiser runtime and its original policy and command limits."""

    runtime: Any
    policy: Any
    command_range: DriverRange


class EpisodeRunner:
    """Manage one episode and act as the evaluator's wrapped driver policy."""

    def __init__(
        self,
        stack: SimulationStack,
        drivers: Sequence[DriverRuntime],
        config: CollectionConfig,
        recording: EpisodeParts,
    ) -> None:
        self.stack, self.drivers, self.config, self.recording = stack, drivers, config, recording
        self._actuator: EpisodeActuator | None = None
        self._history: NDArray[np.floating] | None = None
        self._previous_action = np.zeros(16, np.float32)
        self._tick_index = 0

    def run(
        self,
        episode_index: int,
        world_parameters: Mapping[str, float],
        scene_tag: Callable[[], str],
    ) -> EpisodeMetadata:
        """Set up and run a world, returning the metadata saved with its recorded rows."""
        import_module("mujoco")
        self._torch = import_module("torch")
        self._episode_index = episode_index
        self._setup(world_parameters, scene_tag)
        if self.config.is_raw:
            return self._run_raw()
        if self._parameters["start"] == 0 and not self.config.is_fixed_command:
            self._schedule = [(0.0, np.zeros(3), np.zeros(3))] + [
                (max(1.0, start_s), command, drive_command)
                for start_s, command, drive_command in self._schedule
            ]
        self._world = EpisodeWorld(
            self._scene, self._parameters, self._surface, self.config.duration_s, self._rng
        )
        self._configure_round3()
        assert self._actuator is not None
        self._truth = EpisodeTruth(
            self._world, self.stack.driver_api, self._actuator, self._delays, self._period_s
        )
        self._driver.runtime.policy = self
        try:
            self._rollout(self._schedule[0][2].astype(np.float32))
        finally:
            self.restore()
        return self._summary()

    def _setup(self, world_parameters: Mapping[str, float], scene_tag: Callable[[], str]) -> None:
        self._driver = self.drivers[int(world_parameters["driver"])]
        if hasattr(self._driver.policy, "reset"):
            self._driver.policy.reset()
        self._rng = np.random.default_rng(int(world_parameters["seed"]))
        self._parameters = timing_on(
            world_parameters, is_delay_always_enabled=self.config.is_delay_always_enabled
        )
        self._surface = physics.surface_properties(self._parameters)
        tag = scene_tag()
        worker_index = self.recording.worker_index
        scene_builder = self.stack.scene_builder
        xml, deck_height_m, self._spacing_by_field_m = scene_xml(
            scene_builder, self._parameters, self._surface, self._rng, f"s2_{worker_index:03d}"
        )
        # Cluster jobs can share the scene builder's output folder.
        scene_path = scene_builder.write_scene(xml, f"scene_s2_{tag}_w{worker_index:03d}.xml")
        self._scene = prepare_scene(
            self.stack, scene_path, self._parameters, self._surface, deck_height_m
        )
        runtime = self._driver.runtime
        self._actuator = EpisodeActuator(runtime, self._driver.policy, self._parameters)
        self._actuator.configure(self.stack.driver_api.POLICY_DT, self.config.actuator_model)
        self._period_s = runtime.policy_dt
        self._setup_policy_inputs()

    def _setup_policy_inputs(self) -> None:
        runtime = self._driver.runtime
        frame_width = runtime.num_one_step_obs
        is_term_major = runtime.history_layout == self.stack.driver_api.LAYOUT_TERM_MAJOR
        self._layout = PolicyHistoryLayout(
            history_ticks=runtime.num_obs_history // frame_width,
            frame_width=frame_width,
            is_term_major=is_term_major,
            has_pose_command=is_term_major and not self.config.is_raw and runtime.has_pose_cmd,
        )
        self._sensors = Sensors(self._parameters, self._rng, self._period_s)
        self._delays = Delays(self._parameters, self._rng, self._period_s)
        schedule = CommandSchedule(
            mode=self.config.command_mode,
            hold=self.config.hold,
            driver_range=self._driver.command_range,
        )
        rng = command_rng(self._parameters) if "episode_seed" in self._parameters else self._rng
        self._schedule = schedule.build(self._parameters, self.config.duration_s, rng)
        if self.config.is_fixed_command:
            self._schedule = self._schedule[:1]

    def _configure_round3(self) -> None:
        self._exciting_segments = (
            ExcitingSegments(self.config.exciting_segment_options, self.config.duration_s)
            if self.config.is_exciting_segments_enabled
            else None
        )
        self._action_noise = (
            OrnsteinUhlenbeckActionNoise(
                action_noise_rng(self._parameters),
                self._period_s,
                sigma=self.config.action_noise_ou_sigma,
                tau_s=self.config.action_noise_ou_tau_s,
            )
            if self.config.is_action_noise_ou_enabled
            else None
        )
        if self.config.patch_changes is not None:
            self._world.use_timed_patches(int(round(self.config.duration_s / self._period_s)))
        if self.config.is_carry_robot_values_enabled:
            assert self._actuator is not None
            self._bus_sag_start_factor = self._parameters.get(
                "initial_bus_sag_factor", self._actuator.sag
            )
            self._actuator.set_sag_factor(self._bus_sag_start_factor)
            self._bus_sag_end_factor = self._bus_sag_start_factor

    def restore(self) -> None:
        """Restore the runtime even when setup or the evaluator fails."""
        if self._actuator is not None:
            self._actuator.restore()

    def _rollout(self, initial_command: NDArray[np.float32]) -> None:
        scene = self._scene
        self.stack.evaluator.rollout(
            scene.model,
            scene.data,
            self._driver.runtime,
            scene.index,
            initial_command,
            self.config.duration_s,
            spawn_dz=scene.deck_height_m,
        )

    def _run_raw(self) -> EpisodeMetadata:
        self._driver.runtime.policy = self._driver.policy
        lower, upper = self._driver.command_range
        initial_command = np.clip(self._schedule[0][2], lower, upper).astype(np.float32)
        try:
            self._rollout(initial_command)
        finally:
            self.restore()
        scene = self._scene
        rotation = self.stack.driver_api._rot_from_quat(scene.data.xquat[scene.index.base_id])
        tilt_rad = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        return {
            "episode": self._episode_index,
            "raw": True,
            "end_tilt_rad": tilt_rad,
            "fell": tilt_rad > FALL_TILT_RAD,
            "end_x_m": float(scene.data.xpos[scene.index.base_id][0]),
            "cmd": initial_command.tolist(),
            "period_s": self._period_s,
        }

    def __call__(self, policy_input: torch.Tensor) -> torch.Tensor:
        """Run a batch-of-one floating policy input through the evaluator's call path."""
        return self._step(policy_input, self._driver.policy)

    def act_inference(self, policy_input: torch.Tensor) -> torch.Tensor:
        """Run a batch-of-one floating policy input through the inference method."""
        return self._step(policy_input, self._driver.policy.act_inference)

    def _step(
        self,
        policy_input: torch.Tensor,
        policy: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        elapsed_s = self._tick_index * self._period_s
        clean_frame = self._layout.newest(policy_input.numpy().reshape(-1))
        if clean_frame.shape[0] == 57:
            clean_frame = np.concatenate([clean_frame, np.zeros(3, np.float32)])
        exciting_segment = (
            self._exciting_segments.active(elapsed_s)
            if self._exciting_segments is not None
            else None
        )
        if exciting_segment is not None and self._world.is_probe_active(elapsed_s):
            exciting_segment = ExcitingSegment.NONE
        command, drive_command = self._commands(elapsed_s, exciting_segment=exciting_segment)
        clean_frame[0:3] = self._clip_term("velocity_commands", command)
        clean_frame[41:57] = self._clip_term("last_action", self._previous_action)
        joint_torque_nm = self._scene.joint_torque_nm()
        seen_frame = self._delays.frame(self._sensors(clean_frame, joint_torque_nm)).copy()
        # Commands and sent actions are available directly to the controller.
        seen_frame[0:3], seen_frame[41:57] = clean_frame[0:3], clean_frame[41:57]
        sent_action = self._driver_action(policy_input, policy, seen_frame, drive_command)
        self._apply_probe(elapsed_s, sent_action)
        action_noise = self._apply_round3_actions(sent_action, exciting_segment)
        has_recent_push = self._world.apply_forces(elapsed_s)
        # Truth uses the torque limits before the voltage and terrain update for the next tick.
        truth, velocity_world_m_s = self._truth.measure(
            elapsed_s, sent_action, self._previous_action, has_recent_push=has_recent_push
        )
        assert self._actuator is not None
        if self.config.is_carry_robot_values_enabled:
            self._bus_sag_end_factor = self._actuator.sag
        self._actuator.update_sag(joint_torque_nm, self._scene.joint_speed_rad_s())
        self._world.update_grip(
            velocity_world_m_s, self._period_s, next_tick_index=self._tick_index + 1
        )
        self.recording.append(
            RecordedTick(
                seen_frame=seen_frame,
                clean_frame=clean_frame,
                sent_action=sent_action,
                truth=truth,
                elapsed_s=elapsed_s,
                episode_index=self._episode_index,
                exciting_segment=exciting_segment,
                action_noise_ou=action_noise,
            )
        )
        self._previous_action = sent_action.copy()
        self._tick_index += 1
        return self._torch.tensor(self._delays.action(sent_action)).unsqueeze(0)

    def _apply_round3_actions(
        self, sent_action: NDArray[np.float32], exciting_segment: ExcitingSegment | None
    ) -> NDArray[np.float32] | None:
        if exciting_segment is not None:
            assert self._exciting_segments is not None
            self._exciting_segments.apply_action(exciting_segment, sent_action)
        if self._action_noise is None:
            return None
        action_noise = self._action_noise.step()
        sent_action += action_noise
        return action_noise

    def _driver_action(
        self,
        policy_input: torch.Tensor,
        policy: Callable[[torch.Tensor], torch.Tensor],
        seen_frame: NDArray[np.floating],
        drive_command: NDArray[np.floating],
    ) -> NDArray[np.float32]:
        driver_frame = seen_frame.copy()
        driver_frame[0:3] = self._clip_term(
            "velocity_commands", np.clip(drive_command, *self._driver.command_range)
        )
        driver_frame = driver_frame[: self._layout.frame_width]
        self._history = (
            np.tile(driver_frame, (self._layout.history_ticks, 1))
            if self._history is None
            else np.vstack([self._history[1:], driver_frame])
        )
        driver_input = self._torch.tensor(
            self._layout.rebuild(self._history), dtype=policy_input.dtype
        ).reshape(policy_input.shape)
        with self._torch.no_grad():
            action = policy(driver_input).squeeze(0).cpu().numpy().astype(np.float32)
        clip = self._driver.runtime.raw_action_clip
        if clip is not None:
            action = np.clip(action, -clip, clip)
        return action

    def _apply_probe(self, elapsed_s: float, action: NDArray[np.float32]) -> None:
        probe_start_s = self._world.probe_start_s
        if probe_start_s is not None and probe_start_s + 1.0 <= elapsed_s < probe_start_s + 2.5:
            ramp = 6.0 * (elapsed_s - probe_start_s - 1.0) / 1.5
            action[[3, 7]], action[[11, 15]] = ramp, -ramp
        if probe_start_s is not None and probe_start_s + 2.6 <= elapsed_s < probe_start_s + 2.8:
            action[2] += 0.3

    def _clip_term(self, name: str, values: NDArray[np.floating]) -> NDArray[np.floating]:
        clip = self._driver.runtime.term_clips.get(name)
        return np.clip(values, clip[0], clip[1]) if clip is not None else values

    def _commands(
        self, elapsed_s: float, *, exciting_segment: ExcitingSegment | None = None
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        command, drive_command = self._schedule[0][1], self._schedule[0][2]
        for start_s, scheduled_command, scheduled_drive_command in self._schedule:
            if start_s <= elapsed_s:
                command, drive_command = scheduled_command, scheduled_drive_command
        if self._world.is_probe_active(elapsed_s) or exciting_segment in (
            ExcitingSegment.HARD_BRAKE,
            ExcitingSegment.WHEEL_SPIN,
            ExcitingSegment.STANDSTILL,
        ):
            return np.zeros(3), np.zeros(3)
        return command, drive_command

    def _summary(self) -> EpisodeMetadata:
        scene = self._scene
        warnings = {
            name: int(scene.data.warning[getattr(scene.mujoco_api.mjtWarning, name)].number)
            for name in WARNING_NAMES
        }
        metadata = {
            "episode": self._episode_index,
            "seed": int(self._parameters["seed"]),
            "bump_spacing_used": self._spacing_by_field_m.get("bump", 0.0),
            "turf_spacing_used": self._spacing_by_field_m.get("turf", 0.0),
            "deck_m": scene.deck_height_m,
            "mass_kg": scene.mass_kg,
            "ticks": self._tick_index,
            "ticks_expected": int(round(self.config.duration_s / self._period_s)),
            "period_s": self._period_s,
            "t_tilt": self._truth.first_tilt_s,
            "t_low_clearance": self._truth.first_low_clearance_s,
            "mj_warnings": warnings,
        }
        metadata.update(
            matched_episode_metadata(
                self._parameters,
                is_carry_robot_values_enabled=self.config.is_carry_robot_values_enabled,
            )
        )
        if self.config.is_carry_robot_values_enabled:
            metadata["bus_sag_start_factor"] = self._bus_sag_start_factor
            metadata["bus_sag_end_factor"] = self._bus_sag_end_factor
        return metadata

===== FILE deep/data/collection/episode_truth.py =====
"""Measure per-tick physical targets for the recorded truth columns."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.episode_world import EpisodeWorld
from deep.data.collection.sensor_wrapper import Delays
from deep.data.collection.terrain import DROP_EDGE_X_M, TERRAIN_GEOM_GROUP
from deep.s0.physics import GRAVITY_M_S2
from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s2 import targets

FALL_TILT_RAD, FALL_HEIGHT_M = 1.0, 0.12
SLIP_THRESHOLD_M_S, ACTION_STEP_THRESHOLD = 0.3, 0.5


@dataclass(frozen=True)
class _GroundContact:
    wheel_contact: NDArray[np.float64]
    used_grip: NDArray[np.float64]
    sinkage_m: float
    leg_hit: float


@dataclass(frozen=True)
class _TorqueUsage:
    ratio: NDArray[np.floating]
    is_saturated: float
    headroom: float


@dataclass(frozen=True)
class _BodyMotion:
    rotation: NDArray[np.float64]
    velocity_body_m_s: NDArray[np.float64]
    velocity_world_m_s: NDArray[np.float64]
    height_m: float


@dataclass(frozen=True)
class _GroundMotion:
    vx_com_m_s: float
    vy_com_m_s: float
    slope_deg: float
    side_slope_deg: float
    has_fallen: bool


class EpisodeTruth:
    """Keep truth-related state across an episode's policy ticks."""

    def __init__(
        self,
        world: EpisodeWorld,
        driver_api: ModuleType,
        actuator: EpisodeActuator,
        delays: Delays,
        period_s: float,
    ) -> None:
        self.world, self.scene, self.driver_api = world, world.scene, driver_api
        self.actuator, self.delays, self.period_s = actuator, delays, period_s
        self.filtered_grip = self.grip_bound = self.motor_bound = 0.0
        self.first_slip_s: float | None = None
        self.first_tilt_s: float | None = None
        self.first_low_clearance_s: float | None = None
        self.last_drop_s = -9.0
        self.is_past_drop: bool | None = None

    def measure(
        self,
        elapsed_s: float,
        sent_action: NDArray[np.float32],
        previous_action: NDArray[np.float32],
        *,
        has_recent_push: bool,
    ) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
        """Return the float32 truth row and the float64 world velocity (3,) in m/s."""
        motion = self._body_motion()
        contact = self._ground_contact()
        slip_m_s = self._wheel_slip_m_s()
        torque = self._torque_usage()
        self.filtered_grip = 0.9 * self.filtered_grip + 0.1 * float(contact.used_grip.max())
        self.grip_bound = max(self.grip_bound, self.filtered_grip)
        ground_motion = self._ground_motion(elapsed_s, motion)
        has_wheel_slip = (np.abs(slip_m_s) > SLIP_THRESHOLD_M_S) & (contact.wheel_contact > 0)
        if has_wheel_slip.any() and self.first_slip_s is None:
            self.first_slip_s = elapsed_s
        speed_m_s = float(np.linalg.norm(motion.velocity_world_m_s))
        row = {
            **self._motion_columns(motion, ground_motion, speed_m_s),
            **self._contact_columns(contact, slip_m_s, has_wheel_slip),
            **self._motor_columns(torque),
            "push_recent": float(has_recent_push),
            "drop_recent": float(elapsed_s - self.last_drop_s < 1.0),
            "probe_active": float(self.world.is_probe_active(elapsed_s)),
            "event_slip": float(has_wheel_slip.any()),
            "event_saturation": torque.is_saturated,
            "event_action_step": float(
                np.max(np.abs(sent_action - previous_action)) > ACTION_STEP_THRESHOLD
            ),
        }
        return (
            np.array([row[name] for name in targets.RECORDED_HEAD_NAMES], np.float32),
            motion.velocity_world_m_s,
        )

    def _body_motion(self) -> _BodyMotion:
        scene = self.scene
        base_id, data = scene.index.base_id, scene.data
        rotation = self.driver_api._rot_from_quat(data.xquat[base_id])
        velocity_body_m_s = self.driver_api.root_link_lin_vel_b(data, base_id, rotation)
        velocity = np.zeros(6)
        scene.mujoco_api.mj_objectVelocity(
            scene.model, data, scene.mujoco_api.mjtObj.mjOBJ_BODY, base_id, velocity, 0
        )
        velocity_world_m_s = velocity[3:].copy()
        ray_geom_id = np.zeros(1, np.int32)
        terrain_mask = np.zeros(6, np.uint8)
        terrain_mask[TERRAIN_GEOM_GROUP] = 1
        distance_m = scene.mujoco_api.mj_ray(
            scene.model,
            data,
            data.xpos[base_id].astype(np.float64),
            np.array([0.0, 0.0, -1.0]),
            terrain_mask,
            1,
            -1,
            ray_geom_id,
        )
        height_m = float(distance_m) if distance_m >= 0 else np.nan
        return _BodyMotion(rotation, velocity_body_m_s, velocity_world_m_s, height_m)

    def _ground_contact(self) -> _GroundContact:
        scene = self.scene
        wheel_contact, used_grip, penetration_m, leg_hit = np.zeros(4), np.zeros(4), [], 0.0
        contact_force = np.zeros(6)
        for contact_index in range(scene.data.ncon):
            contact = scene.data.contact[contact_index]
            first_geom_id, second_geom_id = int(contact.geom1), int(contact.geom2)
            if first_geom_id in scene.terrain_geom_ids:
                other_geom_id = second_geom_id
            elif second_geom_id in scene.terrain_geom_ids:
                other_geom_id = first_geom_id
            else:
                continue
            if other_geom_id in scene.wheel_geom_ids:
                wheel_index = scene.wheel_geom_ids.index(other_geom_id)
                wheel_contact[wheel_index] = 1.0
                scene.mujoco_api.mj_contactForce(
                    scene.model, scene.data, contact_index, contact_force
                )
                if abs(contact_force[0]) > 5.0:
                    used_grip[wheel_index] = max(
                        used_grip[wheel_index],
                        float(np.hypot(contact_force[1], contact_force[2]) / abs(contact_force[0])),
                    )
                penetration_m.append(max(0.0, -float(contact.dist)))
            elif other_geom_id in scene.leg_geom_ids:
                leg_hit = 1.0
        sinkage_m = float(np.mean(penetration_m)) if penetration_m else 0.0
        return _GroundContact(wheel_contact, used_grip, sinkage_m, leg_hit)

    def _wheel_slip_m_s(self) -> NDArray[np.float64]:
        scene = self.scene
        slip_m_s = []
        velocity = np.zeros(6)
        for joint_position, wheel_joint_id, wheel_body_id in zip(
            WHEEL_JOINTS, scene.wheel_joint_ids, scene.wheel_body_ids, strict=False
        ):
            scene.mujoco_api.mj_objectVelocity(
                scene.model,
                scene.data,
                scene.mujoco_api.mjtObj.mjOBJ_BODY,
                wheel_body_id,
                velocity,
                0,
            )
            forward = np.cross(scene.data.xaxis[wheel_joint_id], scene.terrain_normal)
            forward /= np.linalg.norm(forward) + 1e-9
            dof_index = scene.index.dof_idx[joint_position]
            slip_m_s.append(
                scene.data.qvel[dof_index] * scene.model.geom_size[scene.wheel_geom_ids[0], 0]
                - float(velocity[3:] @ forward)
            )
        return np.array(slip_m_s)

    def _torque_usage(self) -> _TorqueUsage:
        speed_rad_s, torque_nm = self.scene.joint_speed_rad_s(), self.scene.joint_torque_nm()
        lower_nm, upper_nm = self.actuator.runtime.actuator.limits(speed_rad_s)
        limit_nm = np.where(torque_nm >= 0, upper_nm, -lower_nm)
        # Near-zero limits give no usable ratio when the joint still applies torque.
        ratio = np.where(
            limit_nm > 1e-3,
            np.abs(torque_nm) / np.maximum(limit_nm, 1e-3),
            np.where(np.abs(torque_nm) > 1e-3, np.nan, 0.0),
        )
        is_over_limit = (limit_nm <= 1e-3) & (np.abs(torque_nm) > 1e-3)
        is_saturated = float(np.any(ratio > 0.98) or is_over_limit.any())
        nominal_lower_nm, nominal_upper_nm = self.actuator.nominal_limits(speed_rad_s)
        nominal_limit_nm = np.where(torque_nm >= 0, nominal_upper_nm, -nominal_lower_nm)
        has_usable_limit = nominal_limit_nm > 1.0
        if has_usable_limit.any():
            self.motor_bound = max(
                self.motor_bound,
                float(
                    np.max(np.abs(torque_nm[has_usable_limit]) / nominal_limit_nm[has_usable_limit])
                ),
            )
        headroom = (
            0.0
            if is_over_limit.any()
            else (float(np.nanmin(1 - ratio)) if np.isfinite(ratio).any() else np.nan)
        )
        return _TorqueUsage(ratio, is_saturated, headroom)

    def _ground_motion(self, elapsed_s: float, motion: _BodyMotion) -> _GroundMotion:
        scene = self.scene
        heading = motion.rotation[:, 0].copy()
        heading[2] = 0.0
        heading /= np.linalg.norm(heading) + 1e-9
        left = np.cross([0.0, 0.0, 1.0], heading)
        # The evaluator does not fill whole-robot CoM velocity by default.
        scene.mujoco_api.mj_subtreeVel(scene.model, scene.data)
        center_velocity_m_s = scene.data.subtree_linvel[scene.index.base_id].copy()
        normal = scene.terrain_normal
        slope_deg = np.degrees(np.arctan(-(normal @ heading) / normal[2]))
        side_slope_deg = np.degrees(np.arctan(-(normal @ left) / normal[2]))
        tilt_rad = float(np.arccos(np.clip(motion.rotation[2, 2], -1, 1)))
        is_tilted = tilt_rad > FALL_TILT_RAD
        is_low = motion.height_m == motion.height_m and motion.height_m < FALL_HEIGHT_M
        if self.first_tilt_s is None and is_tilted:
            self.first_tilt_s = elapsed_s
        if self.first_low_clearance_s is None and is_low:
            self.first_low_clearance_s = elapsed_s
        terrain_x_m = float(
            scene.terrain_rotation.T
            @ scene.data.xpos[scene.index.base_id]
            @ np.array([1.0, 0.0, 0.0])
        )
        if scene.deck_height_m > 0:
            is_past_drop = terrain_x_m > DROP_EDGE_X_M
            if self.is_past_drop is False and is_past_drop:
                self.last_drop_s = elapsed_s
            self.is_past_drop = is_past_drop
        return _GroundMotion(
            float(center_velocity_m_s @ heading),
            float(center_velocity_m_s @ left),
            slope_deg,
            side_slope_deg,
            is_tilted or is_low,
        )

    def _motion_columns(
        self, motion: _BodyMotion, ground: _GroundMotion, speed_m_s: float
    ) -> Mapping[str, float]:
        world, surface = self.world.world_parameters, self.world.surface
        return {
            "vx": motion.velocity_body_m_s[0],
            "vy": motion.velocity_body_m_s[1],
            "vz": motion.velocity_body_m_s[2],
            "height": motion.height_m,
            "vx_com": ground.vx_com_m_s,
            "vy_com": ground.vy_com_m_s,
            "payload": world["payload_kg"],
            "payload_z": world["payload_z"] if world["payload_kg"] > 0 else 0.0,
            "slope": ground.slope_deg,
            "side_slope": ground.side_slope_deg,
            "rolling": surface["c_r"],
            "stickiness": surface["stick_n"],
            "air_drag": world["air_cda"],
            "resistance": surface["c_r"]
            + 0.5 * 1.225 * world["air_cda"] * speed_m_s**2 / (self.scene.mass_kg * GRAVITY_M_S2),
            "fall": float(ground.has_fallen),
        }

    def _contact_columns(
        self, contact: _GroundContact, slip_m_s: NDArray[np.float64], has_slip: NDArray[np.bool_]
    ) -> Mapping[str, float]:
        return {
            **{
                f"contact_{wheel}": contact.wheel_contact[index]
                for index, wheel in enumerate(targets.WHEEL_NAMES)
            },
            **{f"slip_{wheel}": slip_m_s[index] for index, wheel in enumerate(targets.WHEEL_NAMES)},
            **{
                f"slip_flag_{wheel}": float(has_slip[index])
                for index, wheel in enumerate(targets.WHEEL_NAMES)
            },
            **{
                f"mu_used_{wheel}": contact.used_grip[index]
                for index, wheel in enumerate(targets.WHEEL_NAMES)
            },
            "grip": self.world.grip,
            "sinkage": contact.sinkage_m,
            "leg_hit": contact.leg_hit,
            "grip_bound": self.grip_bound,
            "grip_margin": self.world.grip - float(contact.used_grip.max()),
        }

    def _motor_columns(self, torque: _TorqueUsage) -> Mapping[str, float]:
        world = self.world.world_parameters
        return {
            "motor": world["kt"] * world["voltage"],
            "cmd_delay_ms": self.delays.mean_command_delay_ms,
            "obs_delay_ms": 1000 * self.delays.obs_delay_ticks * self.period_s,
            "tick_s": self.period_s,
            "bus_sag": self.actuator.sag,
            "battery_r": world["battery_r"],
            "saturated": torque.is_saturated,
            **{
                f"use_{joint}": torque.ratio[index]
                for index, joint in enumerate(targets.JOINT_NAMES)
            },
            "motor_bound": self.motor_bound,
            "torque_headroom": torque.headroom,
        }

===== FILE deep/data/collection/episode_world.py =====
"""Set up the per-episode model and apply forces and grip patches during a rollout."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.scene import SceneBuilder, apply_joints, apply_model, compile_model
from deep.data.collection.terrain import TERRAIN_GEOM_GROUP, terrain_rotation
from deep.s1.frame_layout import WHEEL_JOINTS

if TYPE_CHECKING:
    # MuJoCo re-exports its native attributes without type stubs.
    from mujoco import MjData, MjModel  # pyright: ignore[reportAttributeAccessIssue]

STICK_GAP_M = 0.02


@dataclass(frozen=True)
class SimulationStack:
    """Hold the organiser evaluator, driver helpers and scene builder modules."""

    evaluator: ModuleType
    driver_api: ModuleType
    scene_builder: SceneBuilder


@dataclass(frozen=True, kw_only=True)
class EpisodeScene:
    """Hold MuJoCo objects and terrain/contact indices for a compiled episode."""

    mujoco_api: ModuleType
    model: MjModel
    data: MjData
    index: Any  # Evaluator-provided indices for its robot.
    wheel_geom_ids: list[int]
    terrain_geom_ids: set[int]
    leg_geom_ids: set[int]
    wheel_joint_ids: list[int]
    wheel_body_ids: list[int]
    terrain_rotation: NDArray[np.float64]
    mass_kg: float
    deck_height_m: float

    @property
    def terrain_normal(self) -> NDArray[np.float64]:
        """Return the float64 (3,) terrain normal in world coordinates."""
        return self.terrain_rotation[:, 2]

    def joint_speed_rad_s(self) -> NDArray[np.float64]:
        """Read the float64 (16,) joint speeds in radians per second and policy order."""
        return np.array([self.data.qvel[self.index.dof_idx[index]] for index in range(16)])

    def joint_torque_nm(self) -> NDArray[np.float64]:
        """Read the float64 (16,) joint torques in N m and policy order."""
        return np.array(
            [self.data.actuator_force[self.index.act_idx[index]] for index in range(16)]
        )


def prepare_scene(
    stack: SimulationStack,
    scene_path: str | Path,
    world_parameters: Mapping[str, float],
    surface: Mapping[str, float],
    deck_height_m: float,
) -> EpisodeScene:
    """Compile the scene, apply fixed world settings and cache robot/terrain IDs."""
    mujoco = import_module("mujoco")
    driver_api = stack.driver_api
    model = compile_model(mujoco, scene_path, world_parameters)
    wheel_geom_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        for name in driver_api.FOOT_GEOM_NAMES
    ]
    apply_model(mujoco, model, world_parameters, surface, wheel_geom_ids)
    data = mujoco.MjData(model)
    index = stack.evaluator.index_model(model)
    apply_joints(model, index, world_parameters)
    # MuJoCo caches quantities derived from the masses and inertias.
    mujoco.mj_setConst(model, data)
    terrain_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    terrain_geom_ids = set(
        int(geom_id) for geom_id in np.flatnonzero(model.geom_bodyid == terrain_body_id)
    )
    robot_geom_ids = {
        geom_id
        for geom_id in range(model.ngeom)
        if geom_id not in terrain_geom_ids and model.geom_contype[geom_id]
    }
    wheel_joint_ids = [
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, driver_api.POLICY_JOINT_NAMES[joint_position]
        )
        for joint_position in WHEEL_JOINTS
    ]
    return EpisodeScene(
        mujoco_api=mujoco,
        model=model,
        data=data,
        index=index,
        wheel_geom_ids=wheel_geom_ids,
        terrain_geom_ids=terrain_geom_ids,
        leg_geom_ids=robot_geom_ids - set(wheel_geom_ids),
        wheel_joint_ids=wheel_joint_ids,
        wheel_body_ids=[int(model.jnt_bodyid[joint_id]) for joint_id in wheel_joint_ids],
        terrain_rotation=terrain_rotation(world_parameters),
        mass_kg=float(mujoco.mj_getTotalmass(model)),
        deck_height_m=deck_height_m,
    )


class EpisodeWorld:
    """Track disturbances, terrain grip and distance travelled in one episode."""

    def __init__(
        self,
        scene: EpisodeScene,
        world_parameters: Mapping[str, float],
        surface: Mapping[str, float],
        duration_s: float,
        rng: np.random.Generator,
    ) -> None:
        self.scene = scene
        self.world_parameters = world_parameters
        self.surface = surface
        self.pushes = [
            (
                rng.uniform(1.0, duration_s - 1.0),
                world_parameters["push_dv"],
                rng.uniform(0, 2 * np.pi),
            )
            for _ in range(int(world_parameters["push_count"]))
        ]
        if world_parameters["start"] == 3:
            self.pushes.append((0.1, rng.uniform(0, 2.2), rng.uniform(0, 2 * np.pi)))
        self.patch_signs = rng.choice([-1.0, 1.0], max(1, int(world_parameters["patch_count"])))
        self._patch_ticks: tuple[int, ...] | None = None
        self.probe_start_s = (
            rng.uniform(2.0, max(2.5, duration_s - 4.0))
            if world_parameters["probe_on"] > 0.5
            else None
        )
        self.distance_m = 0.0
        self.grip = surface["mu"]
        self.velocity_world_m_s = np.zeros(3)
        self._down = np.array([0.0, 0.0, -1.0])
        self._ray_geom_id = np.zeros(1, np.int32)
        self._terrain_mask = np.zeros(6, np.uint8)
        self._terrain_mask[TERRAIN_GEOM_GROUP] = 1

    def is_probe_active(self, elapsed_s: float) -> bool:
        """Return whether the probe takes control of the commands at this time."""
        return (
            self.probe_start_s is not None
            and self.probe_start_s <= elapsed_s < self.probe_start_s + 3.0
        )

    def apply_forces(self, elapsed_s: float) -> bool:
        """Set forces for the next tick and return whether a push was recent."""
        scene = self.scene
        forces = scene.data.xfrc_applied
        base_id = scene.index.base_id
        forces[:] = 0.0
        for start_s, delta_speed_m_s, angle_rad in self.pushes:
            if start_s <= elapsed_s < start_s + 0.1:
                force_n = scene.mass_kg * delta_speed_m_s / 0.1
                forces[base_id, :3] += force_n * np.array(
                    [np.cos(angle_rad), np.sin(angle_rad), 0.0]
                )
        if self.world_parameters["start"] == 2 and elapsed_s < 0.1:
            forces[base_id, 3] += 40.0
        speed_m_s = np.linalg.norm(self.velocity_world_m_s)
        forces[base_id, :3] += (
            -0.5 * 1.225 * self.world_parameters["air_cda"] * speed_m_s * self.velocity_world_m_s
        )
        if self.surface["stick_n"] > 0:
            self._apply_adhesion()
        return any(start_s <= elapsed_s < start_s + 0.6 for start_s, _, _ in self.pushes)

    def _apply_adhesion(self) -> None:
        scene = self.scene
        for body_id, geom_id in zip(scene.wheel_body_ids, scene.wheel_geom_ids, strict=False):
            distance_m = scene.mujoco_api.mj_ray(
                scene.model,
                scene.data,
                scene.data.xpos[body_id].astype(np.float64),
                self._down,
                self._terrain_mask,
                1,
                body_id,
                self._ray_geom_id,
            )
            gap_m = distance_m - scene.model.geom_size[geom_id, 0] if distance_m >= 0 else np.inf
            if gap_m < STICK_GAP_M:
                # Approximate the loss of adhesion as linear above ground contact.
                scene.data.xfrc_applied[body_id, 2] -= self.surface["stick_n"] * (
                    1.0 - max(gap_m, 0.0) / STICK_GAP_M
                )

    def use_timed_patches(self, tick_count: int) -> None:
        """Place the requested changes at distinct interior policy ticks."""
        patch_count = int(self.world_parameters["patch_count"])
        if patch_count > 0 and patch_count >= tick_count:
            raise ValueError("patch_changes must be less than the episode's tick count")
        self._patch_ticks = tuple(
            change_number * tick_count // (patch_count + 1)
            for change_number in range(1, patch_count + 1)
        )

    def update_grip(
        self,
        velocity_world_m_s: NDArray[np.float64],
        period_s: float,
        *,
        next_tick_index: int = 0,
    ) -> None:
        """Advance distance using float64 world velocity (3,) and apply the next patch."""
        self.velocity_world_m_s = velocity_world_m_s
        self.distance_m += float(np.linalg.norm(velocity_world_m_s[:2])) * period_s
        if self._patch_ticks is not None:
            self._apply_timed_patch(next_tick_index)
        elif self.world_parameters["patch_count"] > 0:
            self._apply_distance_patch()

    def _apply_timed_patch(self, next_tick_index: int) -> None:
        change_count = bisect_right(self._patch_ticks or (), next_tick_index)
        if change_count:
            # Alternating signs gives a visible change at each scheduled tick.
            patch_sign = self.patch_signs[0] if change_count % 2 else -self.patch_signs[0]
            self._set_grip(
                self.surface["mu"] * (1 + patch_sign * self.world_parameters["patch_depth"])
            )

    def _apply_distance_patch(self) -> None:
        patch_index = int(self.distance_m // self.world_parameters["patch_len_m"])
        base_grip = self.surface["mu"]
        grip = (
            base_grip
            * (
                1
                + self.patch_signs[(patch_index - 1) % len(self.patch_signs)]
                * self.world_parameters["patch_depth"]
            )
            if 1 <= patch_index <= self.world_parameters["patch_count"]
            else base_grip
        )
        self._set_grip(grip)

    def _set_grip(self, grip: float) -> None:
        if grip != self.grip:
            for geom_id in self.scene.wheel_geom_ids:
                self.scene.model.geom_friction[geom_id, 0] = grip
            self.grip = grip

===== FILE deep/data/collection/excitation.py =====
"""Schedule and apply round 3 command and action excitation."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from deep.s0.commands import UNIFORM_HOLD_RANGE_S
from deep.s1.frame_layout import WHEEL_JOINTS

WHEEL_INDICES = list(WHEEL_JOINTS)
FRONT_LEFT_KNEE_INDEX = 2


class ExcitingSegment(IntEnum):
    """Identify the active excitation in the recorded per-tick stream."""

    NONE = 0
    HARD_BRAKE = 1
    WHEEL_SPIN = 2
    ACTION_STEP = 3
    STANDSTILL = 4


@dataclass(frozen=True, kw_only=True)
class ExcitingSegmentOptions:
    """Set provisional spacing and magnitudes using the existing probe scales."""

    placeholder_interval_s: float = UNIFORM_HOLD_RANGE_S[0]
    placeholder_brake_duration_s: float = 0.2
    placeholder_wheel_spin_duration_s: float = 1.5
    placeholder_wheel_spin_action: float = 6.0
    placeholder_action_step_duration_s: float = 0.2
    placeholder_action_step: float = 0.3
    standstill_duration_s: float = 1.5

    def __post_init__(self) -> None:
        """Require positive durations that fit in one interval."""
        durations_s = tuple(self.durations_s().values())
        if not all(0 < duration_s <= self.placeholder_interval_s for duration_s in durations_s):
            raise ValueError("exciting segment durations must be positive and fit the interval")

    def durations_s(self) -> dict[ExcitingSegment, float]:
        """Return the segment order and its hold durations in seconds."""
        return {
            ExcitingSegment.HARD_BRAKE: self.placeholder_brake_duration_s,
            ExcitingSegment.WHEEL_SPIN: self.placeholder_wheel_spin_duration_s,
            ExcitingSegment.ACTION_STEP: self.placeholder_action_step_duration_s,
            ExcitingSegment.STANDSTILL: self.standstill_duration_s,
        }


class ExcitingSegments:
    """Overlay short excitation segments on the regular command schedule."""

    def __init__(self, options: ExcitingSegmentOptions, duration_s: float) -> None:
        self.options = options
        self.duration_s = duration_s
        self._durations_s = options.durations_s()
        self._segment_order = tuple(self._durations_s)

    def active(self, elapsed_s: float) -> ExcitingSegment:
        """Return the segment that fits before episode end, or NONE."""
        interval_s = self.options.placeholder_interval_s
        slot_index = int(elapsed_s // interval_s)
        if slot_index == 0:
            return ExcitingSegment.NONE
        segment = self._segment_order[(slot_index - 1) % len(self._segment_order)]
        end_s = slot_index * interval_s + self._durations_s[segment]
        if elapsed_s < end_s <= self.duration_s:
            return segment
        return ExcitingSegment.NONE

    def apply_action(self, segment: ExcitingSegment, action: NDArray[np.float32]) -> None:
        """Modify the normalized float32 action vector (16,) in place."""
        if segment == ExcitingSegment.HARD_BRAKE:
            action[WHEEL_INDICES] = 0.0
        elif segment == ExcitingSegment.WHEEL_SPIN:
            spin_action = self.options.placeholder_wheel_spin_action
            # Opposing front and rear wheel targets limit bulk translation.
            action[WHEEL_INDICES] = (spin_action, spin_action, -spin_action, -spin_action)
        elif segment == ExcitingSegment.ACTION_STEP:
            action[FRONT_LEFT_KNEE_INDEX] += self.options.placeholder_action_step

===== FILE deep/data/collection/scene.py =====
"""Assemble and configure a MuJoCo scene for one sampled world."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.terrain import terrain_xml
from deep.s0 import physics
from deep.s1.frame_layout import KNEE_JOINTS, WHEEL_JOINTS

if TYPE_CHECKING:
    # MuJoCo re-exports its native attributes without type stubs.
    from mujoco import MjModel  # pyright: ignore[reportAttributeAccessIssue]

ARENA_BYTES = 512 << 20


class SceneBuilder(Protocol):
    """Expose the organisers' XML assembly and scene file helpers."""

    _SCENE_LIGHT: str

    def _scene_header(self, name: str, robot_name: str, /) -> str: ...

    def write_scene(self, xml: str, filename: str, /) -> str | Path:
        """Save scene XML and return its path."""
        ...


class JointIndex(Protocol):
    """Map policy joint positions to simulator degrees of freedom."""

    dof_idx: Sequence[int] | NDArray[np.integer]


def scene_xml(
    scene_builder: SceneBuilder,
    world_parameters: Mapping[str, float],
    surface: Mapping[str, float],
    rng: np.random.Generator,
    scene_name: str,
) -> tuple[str, float, dict[str, float]]:
    """Return the full scene XML, deck height and named field spacings in metres."""
    terrain_body, deck_height_m, spacing_by_field_m = terrain_xml(world_parameters, surface, rng)
    xml = (
        scene_builder._scene_header(scene_name, "dhav1w")
        + "  <worldbody>\n"
        + scene_builder._SCENE_LIGHT
        + terrain_body
        + "  </worldbody>\n</mujoco>\n"
    )
    return xml, deck_height_m, spacing_by_field_m


def compile_model(
    mujoco_api: ModuleType, scene_path: Path | str, world_parameters: Mapping[str, float]
) -> MjModel:
    """Compile a scene and apply payload mass in kilograms at the recorded base offset."""
    payload_kg = world_parameters["payload_kg"]
    spec = mujoco_api.MjSpec.from_file(str(scene_path))
    # Dense terrain can overflow the default contact arena.
    with suppress(AttributeError):
        spec.memory = ARENA_BYTES
    if payload_kg > 0:
        payload_body = spec.body("base").add_body(
            name="s2_payload",
            pos=[world_parameters[name] for name in ("payload_x", "payload_y", "payload_z")],
        )
        payload_geom = payload_body.add_geom(
            name="s2_payload_geom",
            type=mujoco_api.mjtGeom.mjGEOM_BOX,
            size=[0.05, 0.05, 0.03],
            contype=0,
            conaffinity=0,
        )
        payload_geom.mass = float(payload_kg)
    model = spec.compile()
    if payload_kg < 0:
        base_body_id = mujoco_api.mj_name2id(model, mujoco_api.mjtObj.mjOBJ_BODY, "base")
        model.body_mass[base_body_id] = max(1.0, model.body_mass[base_body_id] + payload_kg)
    return model


def apply_model(
    mujoco_api: ModuleType,
    model: MjModel,
    world_parameters: Mapping[str, float],
    surface: Mapping[str, float],
    wheel_geom_ids: Sequence[int],
) -> list[int]:
    """Apply episode-wide mass and contact settings and return robot body IDs."""
    terrain_body_id = mujoco_api.mj_name2id(model, mujoco_api.mjtObj.mjOBJ_BODY, "terrain")
    payload_body_id = mujoco_api.mj_name2id(model, mujoco_api.mjtObj.mjOBJ_BODY, "s2_payload")
    robot_body_ids = [
        body_id
        for body_id in range(1, model.nbody)
        if body_id not in (terrain_body_id, payload_body_id)
        and model.body_rootid[body_id] != terrain_body_id
    ]
    for body_id in robot_body_ids:
        model.body_mass[body_id] *= world_parameters["link_mass"]
        model.body_inertia[body_id] *= world_parameters["link_mass"]
    for geom_id in wheel_geom_ids:
        # Wheel geoms take priority over terrain when MuJoCo combines contact settings.
        model.geom_friction[geom_id, 0] = surface["mu"]
        model.geom_friction[geom_id, 2] = surface["c_r"] * physics.WHEEL_RADIUS_M
        model.geom_size[geom_id, 0] *= 1 + world_parameters["wheel_radius"]
        if surface["sink_m"] > 0:
            # Approximate static penetration from the contact time constant.
            model.geom_solref[geom_id, 0] = np.clip(
                np.sqrt(surface["sink_m"] / physics.GRAVITY_M_S2) / 0.95, 0.002, 0.2
            )
        else:
            model.geom_solref[geom_id, 0] = world_parameters["softness_s"]
    return robot_body_ids


def apply_joints(
    model: MjModel, joint_index: JointIndex, world_parameters: Mapping[str, float]
) -> None:
    """Apply joint damping, armature and friction in policy order."""
    for joint_position in range(16):
        dof_index = joint_index.dof_idx[joint_position]
        model.dof_damping[dof_index] *= world_parameters["damping"]
        model.dof_armature[dof_index] *= world_parameters["armature"]
        if joint_position not in WHEEL_JOINTS:
            model.dof_frictionloss[dof_index] = world_parameters["joint_friction"] * (
                2.0 if joint_position in KNEE_JOINTS else 1.0
            )
