"""Golden fingerprints for collection without stepping a simulator."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from deep.data.collection import (
    ActuatorBaseline,
    CollectionConfig,
    Delays,
    PolicyHistoryLayout,
    Sensors,
    compile_model,
    install_measured_legs,
    leg_curve,
    measured_limits,
    rotation_quaternion,
    scene_xml,
    terrain_rotation,
    terrain_xml,
    timing_on,
)
from deep.data.collection.cli import atomic_write, run_tag
from deep.s0.physics import surface_properties
from tests.golden.data_a_writer import manifest_signatures, part_signatures

GOLDEN_PATH = Path(__file__).with_name("data_a.json")
SEED = 271
PERIOD_S = 0.021
LEG_JOINT_INDICES = [0, 1, 4, 5, 8, 9, 12, 13, 2, 6, 10, 14]


def _hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _hash_json(value):
    return _hash_bytes(json.dumps(value, sort_keys=True).encode())


def _array_signature(array):
    return [str(array.dtype), list(array.shape), _hash_bytes(array.tobytes())]


def _worlds():
    nominal = {
        "slope_deg": 0.0,
        "side_deg": 0.0,
        "drop_on": 0.0,
        "drop_m": 0.0,
        "bump_m": 0.0,
        "bump_spacing_m": 2.0,
        "obstacle_count": 0.0,
        "obstacle_m": 0.0,
        "smooth_noise_m": 0.0,
        "wave_m": 0.0,
        "step_m": 0.0,
        "payload_kg": 0.0,
        "mu": 0.8,
        "c_r": 0.003,
        "soil_on": 0.0,
    }
    hard = nominal | {
        "slope_deg": 13.5,
        "side_deg": -7.0,
        "drop_on": 1.0,
        "drop_m": 0.17,
        "bump_m": 0.045,
        "obstacle_count": 6.0,
        "obstacle_m": 0.09,
        "smooth_noise_m": 0.13,
        "smooth_len_m": 1.6,
        "wave_m": 0.12,
        "wave_len_m": 3.0,
        "wave_count": 3.0,
        "step_m": 0.08,
        "step_count": 4.0,
        "step_random": 0.3,
        "step_tread_m": 0.75,
    }
    soil = nominal | {
        "slope_deg": -4.0,
        "side_deg": 8.25,
        "soil_on": 1.0,
        "soil_n": 1.1,
        "soil_kc": 1300.0,
        "soil_kphi": 85000.0,
        "soil_c_kpa": 2.0,
        "soil_phi_deg": 27.0,
        "grass": 0.35,
        "grass_mu": 0.64,
        "grass_cr": 0.021,
        "turf_bump_m": 0.05,
    }
    return {"nominal": nominal, "hard": hard, "soil": soil}


def _scene_header(name, robot_name):
    return (
        f'<mujoco model="{name}"><asset><material name="groundplane"/>'
        f'<material name="stair"/></asset><!-- {robot_name} -->\n'
    )


def _terrain_signatures(output_dir):
    scene_builder = SimpleNamespace(
        _scene_header=_scene_header,
        _SCENE_LIGHT='    <light pos="0 0 1"/><body name="base"><freejoint/>'
        '<geom size=".1" mass="2"/></body>\n',
    )
    results = {}
    for name, world in _worlds().items():
        surface = surface_properties(world)
        rotation = terrain_rotation(world)
        terrain, deck_m, spacing_m = terrain_xml(world, surface, np.random.default_rng(SEED))
        scene_rng = np.random.default_rng(SEED)
        scene, scene_deck_m, scene_spacing_m = scene_xml(
            scene_builder, world, surface, scene_rng, name
        )
        results[name] = {
            "rotation": _array_signature(rotation),
            "quaternion": _array_signature(rotation_quaternion(rotation)),
            "terrain": _hash_bytes(terrain.encode()),
            "scene": _hash_bytes(scene.encode()),
            "geometry_metadata": _hash_json([deck_m, spacing_m, scene_deck_m, scene_spacing_m]),
            "next_random_draw": _array_signature(scene_rng.random(4)),
        }
        if name == "nominal":
            scene_path = output_dir / "tiny_scene.xml"
            scene_path.write_text(scene, encoding="utf-8")
            payload_world = world | {
                "payload_kg": 3.0,
                "payload_x": 0.1,
                "payload_y": -0.04,
                "payload_z": 0.02,
            }
            model = compile_model(mujoco, scene_path, payload_world)
            results["compiled_scene"] = {
                "body_mass": _array_signature(model.body_mass),
                "body_position": _array_signature(model.body_pos),
                "geom_group": _array_signature(model.geom_group),
                "counts": _hash_json([model.nbody, model.ngeom, model.nq]),
            }
    return results


def _timing_signatures():
    world = {
        "cmd_delay_ms": 45.0,
        "obs_delay_ms": 57.0,
        "jitter_ms": 13.0,
        "drop_p": 0.32,
        "loop_rate": 0.07,
        "smoothing": 0.31,
        "gyro_bias": 0.13,
        "grav_bias": 0.08,
        "grav_lag_s": 0.063,
        "joint_zero": 0.05,
        "rounding": 0.007,
        "play": 0.03,
        "flex": 0.002,
        "wheel_gain": 1.11,
    }
    results = {}
    for errors_on in (0, 1):
        for is_delay_always_enabled in (False, True):
            timing = timing_on(
                world | {"errors_on": errors_on}, is_delay_always_enabled=is_delay_always_enabled
            )
            results[f"timing_{errors_on}_{is_delay_always_enabled}"] = _hash_json(timing)
        results[f"stream_{errors_on}"] = _stream_signatures(timing)
    return results


def _stream_signatures(timing):
    rng = np.random.default_rng(SEED)
    input_rng = np.random.default_rng(SEED + 1)
    sensors, delays = Sensors(timing, rng, PERIOD_S), Delays(timing, rng, PERIOD_S)
    frames = input_rng.normal(size=(40, 60)).astype(np.float32)
    frames[:, 6:9] = [0.07, 0.1, -0.99]
    torque_nm = input_rng.normal(size=(40, 16))
    actions = input_rng.normal(size=(40, 16)).astype(np.float32)
    noisy_frames, delayed_frames, delayed_actions = [], [], []
    for frame, torque_row_nm, action in zip(frames, torque_nm, actions, strict=True):
        noisy = sensors(frame, torque_row_nm)
        noisy_frames.append(noisy)
        delayed_frames.append(delays.frame(noisy))
        delayed_actions.append(delays.action(action))
    return {
        "noisy": _array_signature(np.stack(noisy_frames)),
        "seen": _array_signature(np.stack(delayed_frames)),
        "action": _array_signature(np.stack(delayed_actions)),
        "delay": _hash_json([delays.mean_command_delay_ms, delays.obs_delay_ticks]),
        "next_random_draw": _array_signature(rng.random(4)),
    }


def _history_signatures():
    results = {}
    for has_pose_command in (False, True):
        history_ticks = 4
        frame_width = 60 if has_pose_command else 57
        history = np.arange(history_ticks * frame_width, dtype=np.float32).reshape(
            history_ticks, frame_width
        )
        for is_term_major in (False, True):
            layout = PolicyHistoryLayout(
                history_ticks=history_ticks,
                frame_width=frame_width,
                is_term_major=is_term_major,
                has_pose_command=has_pose_command,
            )
            results[f"blocks_{frame_width}"] = _hash_json(layout.blocks())
            rebuilt = layout.rebuild(history)
            newest = layout.newest(rebuilt)
            results[f"layout_{frame_width}_{is_term_major}"] = [
                _array_signature(rebuilt),
                _array_signature(newest),
            ]
    return results


def _actuator_signatures():
    speeds_rad_s = np.linspace(-32, 32, 16, dtype=np.float32)
    effort_nm = np.linspace(23.0, 48.0, 16)
    no_load_speed_rad_s = np.linspace(15.0, 30.0, 16)
    torque_scale, speed_scale = np.linspace(0.8, 1.4, 16), np.linspace(1.3, 0.5, 16)

    def original_limits(joint_speed_rad_s):
        return -effort_nm - joint_speed_rad_s, effort_nm - joint_speed_rad_s

    actuator = SimpleNamespace(
        effort=effort_nm * torque_scale,
        v_nl=no_load_speed_rad_s * speed_scale,
        limits=original_limits,
    )
    results = {
        "curve": _array_signature(leg_curve(np.linspace(0, 32, 21, dtype=np.float32))),
        "legs": [
            _array_signature(limit[LEG_JOINT_INDICES])
            for limit in measured_limits(speeds_rad_s, torque_scale, speed_scale)
        ],
    }
    install_measured_legs(actuator, ActuatorBaseline(effort_nm, no_load_speed_rad_s))
    results["wrapped"] = [_array_signature(limit) for limit in actuator.limits(speeds_rad_s)]
    actuator.v_nl *= 0.86
    results["sag"] = [_array_signature(limit) for limit in actuator.limits(speeds_rad_s)]
    return results


def _tag_and_atomic_signatures(output_dir):
    tags = {}
    for name, environment in {
        "slurm_array": {
            "SLURM_JOB_ID": "201",
            "SLURM_ARRAY_JOB_ID": "191",
            "SLURM_ARRAY_TASK_ID": "4",
            "JOB": "55",
        },
        "slurm": {"SLURM_JOB_ID": "201"},
        "job": {"JOB": "558", "PBS_JOBID": "551.server"},
        "pbs": {"PBS_JOBID": "551.server"},
        "local": {},
    }.items():
        with patch.dict(os.environ, environment, clear=True):
            tags[name] = re.sub(r"^local\d+$", "local<PID>", run_tag())
    target = output_dir / "atomic.bin"
    atomic_write(target, lambda stream: stream.write(b"first"))
    before = _hash_bytes(target.read_bytes())
    atomic_write(target, lambda stream: stream.write(b"replacement\x00"))
    return {
        "run_tags": _hash_json(tags),
        "atomic": _hash_json(
            [before, _hash_bytes(target.read_bytes()), target.with_suffix(".bin.tmp").exists()]
        ),
    }


def _help_flags():
    help_text = subprocess.run(
        [sys.executable, "-m", "deep.data.collect", "--help"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return list(dict.fromkeys(re.findall(r"--[a-z][a-z0-9-]*", help_text)))


def capture(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "terrain_and_scene": _terrain_signatures(output_dir),
        "timing_and_stream": _timing_signatures(),
        "history": _history_signatures(),
        "actuators": _actuator_signatures(),
        "atomic_and_run_tags": _tag_and_atomic_signatures(output_dir),
        "episode_parts": part_signatures(output_dir, _hash_json, _array_signature),
        "run_manifests": manifest_signatures(output_dir, _hash_json, _array_signature),
        "cli_flags": _help_flags(),
    }


def _is_keyword_dq_accepted():
    """Return whether the wrapped limits still accept the evaluator keyword ``dq``."""
    effort_nm = np.full(16, 30.0)
    no_load_speed_rad_s = np.full(16, 20.0)
    actuator = SimpleNamespace(
        effort=effort_nm,
        v_nl=no_load_speed_rad_s,
        limits=lambda dq: (-effort_nm - dq, effort_nm - dq),
    )
    install_measured_legs(actuator, ActuatorBaseline(effort_nm, no_load_speed_rad_s))
    speeds_rad_s = np.linspace(-10, 10, 16)
    by_keyword = actuator.limits(dq=speeds_rad_s)
    by_position = actuator.limits(speeds_rad_s)
    return all(
        np.array_equal(left, right) for left, right in zip(by_keyword, by_position, strict=True)
    )


def _config_checks():
    legacy_settings = {
        "scripts": "organisers",
        "drivers": ["first", "second"],
        "out": "collect",
        "duration": 3.5,
        "cmd_mode": "driver",
        "hold": "uniform",
        "episode_timeout": 20.0,
    }
    options = {"raw": True, "fixed_cmd": True, "delays_always": True, "actuator": "measured"}
    defaults = {"raw": False, "fixed_cmd": False, "delays_always": False, "actuator": "sim"}
    config = CollectionConfig.from_dict(legacy_settings | options)
    default_config = CollectionConfig.from_dict(legacy_settings)
    return {
        "measured_limits_keyword_dq": _is_keyword_dq_accepted(),
        "config_legacy_keys": config.to_dict() == legacy_settings | options,
        "config_legacy_defaults": default_config.to_dict() == legacy_settings | defaults,
        "config_round_trip": CollectionConfig.from_dict(config.to_dict()) == config,
    }


def run(output_dir):
    expected = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    actual = capture(output_dir)
    return [
        (
            (name, "pass", "")
            if actual.get(name) == expected.get(name)
            else (name, "FAIL", f"expected {expected.get(name)!r}\nactual {actual.get(name)!r}")
        )
        for name in sorted(expected.keys() | actual.keys())
    ] + [
        (name, "pass", "") if is_valid else (name, "FAIL", "collection settings changed")
        for name, is_valid in _config_checks().items()
    ]
