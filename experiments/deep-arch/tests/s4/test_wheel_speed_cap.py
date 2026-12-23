"""Wheel speed cap checks for training, the limiter, and evaluator deployment."""

import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest

import numpy as np
import torch
import yaml

from deep.s0.physics import WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s3.harness.run_options import apply_official_gains
from deep.s3.limiter.belief_layout import gauss_column
from deep.s3.limiter.build import limiter_config
from deep.s3.limiter.export import load_limiter, save_limiter
from deep.s3.limiter.limiter import S3Limiter
from deep.s4.battery.run_metrics import RunRules, run_record
from deep.s4.battery.scenarios import d77_scenarios
from deep.s4.battery.score import gate_failures
from deep.s4.env.actuator_curves import wheel_torque_limits_nm
from deep.s4.env.config import WHEEL_ACTION_BOUND, WheelSpeedCapConfig, WheelSpeedCapModel
from deep.s4.env.mjlab_backend import MjlabBackend
from deep.s4.env.wheel_speed import WheelSpeedCaps
from deep.s4.export.export import export_policy
from deep.s4.robot_config import load_robot_config
from tests.s3 import run_checks
from tests.s3.limiter_fixtures import level_frame, nominal_belief
from tests.s3.limiter_fixtures import make_config as limiter_fixture
from tests.s3.test_limiter_build import VALUES
from tests.s4.battery_fixtures import SyntheticPolicy, make_config
from tests.s4.test_export import _config as export_config
from tests.s4.test_export import _parts, _template
from tests.s4.test_robot_train import _test_config
from tests.s4.test_tick_graph_parity import ROBOT_COUNT, SEED, _config, _options, _reset_backend

WHEEL_JOINTS = [3, 7, 11, 15]


def test_signed_wheel_torque_limits(_output: Path) -> None:
    speeds_rad_s = torch.tensor([0.0, 20.0, 33.0, 34.0, 40.0])
    cap_rad_s = torch.tensor(34.0)
    expected_upper_nm: dict[WheelSpeedCapModel, torch.Tensor] = {
        "clip": torch.tensor([14.0, 7.7777778, 3.7333333, 0.0, 0.0]),
        "torque_line": torch.tensor([14.0, 5.7647059, 0.4117647, 0.0, -2.4705882]),
    }
    for model, expected_nm in expected_upper_nm.items():
        lower_nm, upper_nm = wheel_torque_limits_nm(speeds_rad_s, cap_rad_s=cap_rad_s, model=model)
        torch.testing.assert_close(upper_nm, expected_nm)
        torch.testing.assert_close(lower_nm, torch.full_like(speeds_rad_s, -14.0))
        reverse_lower_nm, reverse_upper_nm = wheel_torque_limits_nm(
            -speeds_rad_s, cap_rad_s=cap_rad_s, model=model
        )
        torch.testing.assert_close(reverse_lower_nm, -expected_nm)
        torch.testing.assert_close(reverse_upper_nm, -lower_nm)
    _, scaled_nm = wheel_torque_limits_nm(
        torch.tensor([17.0]), 0.5, 2.0, cap_rad_s=cap_rad_s, model="torque_line"
    )
    torch.testing.assert_close(scaled_nm, torch.tensor([5.25]))


def test_mjlab_actuator_clips_live_targets(_output: Path) -> None:
    if find_spec("mjlab") is None:
        raise SkipTest("requires mjlab")
    from mjlab.actuator.actuator import ActuatorCmd  # noqa: PLC0415

    from deep.s4.env.mjlab_actuator import CappedWheelActuator  # noqa: PLC0415

    cap_rad_s = torch.tensor([[33.0], [35.0]])
    speeds_rad_s = torch.tensor([[32.0, 34.0, -32.0, -34.0]]).expand(2, -1)
    targets_rad_s = torch.tensor([[45.0, 45.0, -45.0, -45.0]]).expand_as(speeds_rad_s)
    zeros = torch.zeros_like(speeds_rad_s)
    command = ActuatorCmd(
        position_target=zeros,
        velocity_target=targets_rad_s,
        effort_target=zeros,
        pos=zeros,
        vel=speeds_rad_s,
    )
    params = {
        "target_cap_rad_s": cap_rad_s,
        "driving_cap_rad_s": cap_rad_s,
        "damping": torch.full_like(speeds_rad_s, 0.5),
        "force_limit": torch.full_like(speeds_rad_s, 14.0),
        "saturation_effort": torch.full_like(speeds_rad_s, 14.0),
        "velocity_limit_motor": torch.full_like(speeds_rad_s, 45.0),
    }
    torch.testing.assert_close(
        CappedWheelActuator.control_law(params, command),
        torch.tensor([[0.5, -0.5, -0.5, 0.5], [1.5, 0.5, -1.5, -0.5]]),
    )
    cap_rad_s.fill_(34.0)
    torch.testing.assert_close(
        CappedWheelActuator.control_law(params, command),
        torch.tensor([[1.0, 0.0, -1.0, 0.0]]).expand_as(speeds_rad_s),
    )


def test_robot_config_and_evaluator_clip(output: Path) -> None:
    config_path = _test_config(output)
    values = json.loads(config_path.read_text())
    values["robot"]["wheel_speed_cap"] = {
        "model": "torque_line",
        "range_rad_s": [33.0, 35.0],
        "anneal_start_update": 5000,
    }
    config_path.write_text(json.dumps(values))
    cap = load_robot_config(config_path).robot.wheel_speed_cap
    assert cap == WheelSpeedCapConfig(model="torque_line", anneal_start_update=5000)

    runtime = SimpleNamespace(
        kp=np.ones(16), kd=np.ones(16), target_lo=np.full(16, -45.0), target_hi=np.full(16, 45.0)
    )
    applied = apply_official_gains(runtime, 33.0)
    assert applied["wheel_target_lo"] == [-33.0] * 4
    assert applied["wheel_target_hi"] == [33.0] * 4
    assert runtime.target_lo[0] == -45.0 and runtime.target_hi[0] == 45.0


def test_per_robot_draws_and_annealing(_output: Path) -> None:
    applied_rad_s = torch.empty((12, 4))
    address = applied_rad_s.data_ptr()
    caps = WheelSpeedCaps(WheelSpeedCapConfig(model="clip"), applied_rad_s, seed=123)
    reset = torch.ones(12, dtype=torch.bool)
    caps.reset(reset)
    draws_rad_s = caps.draw_rad_s.clone()
    assert ((draws_rad_s >= 33) & (draws_rad_s <= 35)).all()
    assert draws_rad_s.unique().numel() == 12
    for training_fraction, progress in ((0.0, 0.0), (0.15, 0.5), (0.3, 1.0), (1.0, 1.0)):
        caps.schedule(training_fraction)
        expected_rad_s = 45.0 + (draws_rad_s - 45.0) * progress
        torch.testing.assert_close(applied_rad_s, expected_rad_s.expand_as(applied_rad_s))
        assert applied_rad_s.data_ptr() == address
        torch.testing.assert_close(caps.draw_rad_s, draws_rad_s, rtol=0, atol=0)
    reset[1:] = False
    caps.reset(reset)
    assert caps.draw_rad_s[0] != draws_rad_s[0]
    assert 33 <= caps.draw_rad_s[0] <= 35
    torch.testing.assert_close(caps.draw_rad_s[1:], draws_rad_s[1:], rtol=0, atol=0)


def test_default_environment_keeps_45_rad_s(output: Path) -> None:
    config = _config(output)
    assert config.wheel_speed_cap is None and config.wheel_target_clip_rad_s == 45.0
    speed_rad_s = torch.tensor([0.0, 20.0, 33.0, 34.0, 40.0, 45.0])
    lower_nm, upper_nm = wheel_torque_limits_nm(speed_rad_s)
    torch.testing.assert_close(upper_nm, 14.0 * (1 - speed_rad_s / 45), rtol=0, atol=0)
    torch.testing.assert_close(lower_nm, torch.full_like(speed_rad_s, -14.0), rtol=0, atol=0)


def test_limiter_values_and_saved_cap(output: Path) -> None:
    values = json.loads(VALUES.read_text())
    mean, sigma, probability = nominal_belief(1)
    mean[:, gauss_column("torque_headroom")] = 0.25
    sigma.zero_()
    frame = level_frame(1)
    frame[:, FRAME_SLICES["joint_speeds"]][:, WHEEL_JOINTS] = 10.0 * JOINT_SPEED_SCALE
    conformal_k = (2.0,) * mean.shape[1]
    for no_load_rad_s, settings in ((45.0, {}), (33.0, {"wheel_max_speed_rad_s": 33.0})):
        config = limiter_config(values | settings, conformal_k, margin=0.0)
        path = output / "limiter.pt"
        save_limiter(S3Limiter(config, 1), path)
        limiter = load_limiter(path)
        assert limiter.wheel_max_speed_rad_s == no_load_rad_s
        expected_m_s = (no_load_rad_s * 0.25 + 10.0 * 0.75) * WHEEL_RADIUS_M
        torch.testing.assert_close(
            limiter.torque_margin_speed.speed_cap_m_s(mean, sigma, frame),
            torch.tensor([expected_m_s]),
        )


def test_wheel_cap_preserves_skating_and_turning_commands(output: Path) -> None:
    config = replace(limiter_fixture(stop_distance_budget_m=None), wheel_max_speed_rad_s=33.0)
    path = output / "skating-limiter.pt"
    save_limiter(S3Limiter(config, 1), path)
    limiter = load_limiter(path)
    reference = S3Limiter(replace(config, wheel_max_speed_rad_s=None), 1)
    mean, sigma, probability = nominal_belief(1)
    spread = torch.zeros_like(sigma)
    frame = level_frame(1)
    command = torch.tensor([[8.0, 0.0, 1.0]])
    for _ in range(199):
        limiter(command, (mean, sigma, probability), spread, frame)
        reference(command, (mean, sigma, probability), spread, frame)
    governed = limiter(command, (mean, sigma, probability), spread, frame)
    uncapped = reference(command, (mean, sigma, probability), spread, frame)
    torch.testing.assert_close(governed[:, 0], torch.tensor([8.0]))
    torch.testing.assert_close(governed[:, :3], uncapped[:, :3])


def test_export_target_clip(output: Path) -> None:
    legs = ("FL", "FR", "RL", "RR")
    config = export_config(output, wheel_target_clip_rad_s=33.0)
    template = _template()
    for leg in legs:
        template["actions"][f"Vel_{leg}"] = {
            "kind": "velocity",
            "joint_names": [f"{leg}_wheel_joint"],
        }
    config.template_deploy_path.write_text(yaml.safe_dump(template))
    export_policy(_parts(), config, output / "export")
    deploy = yaml.safe_load((output / "export" / "deploy.yaml").read_text())
    for leg in legs:
        assert deploy["actions"][f"Vel_{leg}"]["clip"][f"{leg}_wheel_joint"] == [-33.0, 33.0]


def test_battery_peak_and_gate(_output: Path) -> None:
    config = make_config()
    scenario = d77_scenarios(config, 9.0)[0]
    episode = SyntheticPolicy(1.0, 3.0)(scenario, 1, config)
    trace = dict(episode.trace)
    trace["joint_speed_rad_s"] = np.zeros((len(trace["time_s"]), 16))
    trace["joint_speed_rad_s"][0, 4] = 100.0
    trace["joint_speed_rad_s"][0, 15] = -34.0
    rules = RunRules(tilt_limit_rad=1.0, speed_window_skip_s=0.5, near_miss_clearance_m=0.01)
    record = run_record(episode.row, trace, scenario, rules)
    assert record["peak_wheel_speed_rad_s"] == 34.0
    assert not gate_failures([record], [], config.score)
    assert not gate_failures([record], [], replace(config.score, wheel_speed_gate_rad_s=34.0))
    gated = replace(config.score, wheel_speed_gate_rad_s=33.0)
    assert gate_failures([record], [], gated) == [f"{scenario.name} seed 1: wheel_speed"]
    physics_row = episode.row | {"peak_wheel_speed_rad_s": 35.0}
    assert run_record(physics_row, trace, scenario, rules)["peak_wheel_speed_rad_s"] == 35.0


@torch.no_grad()
def test_cuda_graph_full_throttle_respects_each_cap(output: Path) -> None:
    if not torch.cuda.is_available() or find_spec("mjlab") is None:
        raise SkipTest("requires CUDA and mjlab")
    device = "cuda:0"
    config = _config(output)
    stream = torch.cuda.Stream(device=device)
    # Match training's non-default Torch stream and leave Warp stream scopes
    # to mjlab and the backend.
    with torch.cuda.stream(stream):
        models: tuple[WheelSpeedCapModel, ...] = ("clip", "torque_line")
        for model in models:
            cap_config = WheelSpeedCapConfig(model=model)
            backend = MjlabBackend(
                replace(config, wheel_speed_cap=cap_config), _options(), ROBOT_COUNT, device, SEED
            )
            _reset_backend(backend)
            caps = backend.wheel_speed_caps
            assert caps is not None
            actions = torch.zeros((ROBOT_COUNT, 16), device=device)
            actions[:, WHEEL_JOINTS] = WHEEL_ACTION_BOUND
            for _ in range(3):
                backend.step(actions)
            assert backend._tick_graph_instantiated
            caps.schedule(1.0)
            for _ in range(1750):
                backend.step(actions)
            speed_rad_s = backend.reading.joint_velocities_rad_s[:, WHEEL_JOINTS].abs()
            assert (speed_rad_s <= caps.applied_rad_s + 1e-3).all()


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run CPU checks and skip the graph check without CUDA."""
    return run_checks(output_dir, globals())
