"""Script, grid, world and edge checks using deterministic synthetic data."""

from collections import Counter
from pathlib import Path
from time import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deep.data.collection import episode_runner
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_runner import DriverRuntime
from deep.data.collection.episode_world import EpisodeWorld, SimulationStack
from deep.data.collection.evaluator_noise import EvaluatorNoise
from deep.data.collection.sensor_wrapper import timing_on
from deep.jobs.s3_tests.episodes import EPISODES, Episodes, RunLimits
from deep.jobs.s3_tests.planner import PolicyRange, priority_queue
from deep.jobs.s3_tests.storage import EpisodeStore, read_json
from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s3.edges import EdgeSearch, EpisodeOutcome, zero_event_upper_bound
from deep.s3.harness.command_wrapper import clip_stick, ramp
from deep.s3.harness.episode import EpisodeEnvironment, ScriptedEpisode, run_episode
from deep.s3.harness.grid import FLAGSHIP, Cell, lines_for_policy, paired_seed
from deep.s3.harness.timeline import Phase, Timeline, Timing
from deep.s3.harness.world_setup import ScriptedWorld, WorldOptions, parameters
from tests.s3 import run_checks

COUNTS = {"T1": 184, "T2": 150, "T3": 120, "T8a": 15, "T8b": 70, "T8c": 20, "T8d": 16}
MANIFEST = Path(__file__).resolve().parents[2] / "deep/s3/policies.json"


def test_wrapper_ramps(_output: Path) -> None:
    """Verify endpoints, interpolation, clamp and exact zero."""
    assert [ramp(0, 4, 2, time_s) for time_s in (-1, 0, 0.5, 1, 2, 4)] == [0, 0, 1, 2, 4, 4]
    assert [ramp(4, 0, 3, time_s) for time_s in (0, 0.5, 1, 2)] == [4, 2.5, 1, 0]
    assert ramp(0, -1, 2, 0.25) == -0.5
    bounds = (-0.5, -0.25, -1), (3.5, 0.25, 1)
    np.testing.assert_array_equal(clip_stick((-2, 0.5, 2), *bounds), [-0.5, 0.25, 1])
    np.testing.assert_array_equal(clip_stick((0, 0, 0), *bounds), [0, 0, 0])


def test_grid_counts_and_ranges(_output: Path) -> None:
    """Count every factorial cell even when the deploy contract excludes it."""
    names = [entry["name"] for entry in read_json(MANIFEST)["drivers"]]
    assert len(names) == len(set(names)) == 9 and FLAGSHIP in names
    narrow = PolicyRange((-0.5, -0.5, -0.5), (3.5, 0.5, 0.5))
    allowed = {"T1": 46, "T3": 12, "T8a": 6, "T8b": 28, "T8c": 20}
    for name in names:
        lines = lines_for_policy(name)
        cells = {cell for line in lines for cell in line}
        counts = COUNTS | ({"T4": 36, "T5": 24} if name == FLAGSHIP else {})
        assert Counter(cell.test for cell in cells) == counts
        assert len({cell.identifier for cell in cells}) == sum(counts.values())
        assert Counter(cell.test for cell in cells if narrow.allows(cell)) == allowed
        slopes = [
            line
            for line in lines
            if line[0].axis == "slope_deg"
            and line[0].speed_m_s == 2
            and line[0].delay_level == "nominal"
        ]
        assert [tuple(cell.slope_deg for cell in line) for line in slopes] == [
            (0, 8, 15),
            (0, -8, -15),
        ]
        assert slopes[0][0] == slopes[1][0]
    queue = priority_queue(names)
    flagged = {cell.identifier for line in queue if line.priority == 1 for cell in line.cells}
    assert len(flagged) == 514


def test_paired_seeds_and_world(_output: Path) -> None:
    """Keep paired seeds independent of policy and other cell factors."""
    seeds = {paired_seed("T1", index) for index in range(30)}
    assert len(seeds) == 30 and not seeds & {paired_seed("T2", index) for index in range(30)}
    first = Cell(test="T1", axis="grip", speed_m_s=2, grip=0.1)
    second = Cell(test="T1", axis="grip", speed_m_s=4, grip=0.8, payload_kg=5)
    seed = paired_seed(first.test, 2)
    first_world, second_world = [parameters(cell, seed, WorldOptions()) for cell in (first, second)]
    assert first_world["seed"] == second_world["seed"] == seed
    assert first_world["mu"] == 0.1 and second_world["payload_kg"] == 5
    assert first_world["wheel_delay_ms"] == 10 and first_world["plane_half_size_m"] >= 100


def test_hold_and_standstill_timeline(_output: Path) -> None:
    """Check phase lengths and every commanded tick in a T1 hold."""
    timeline = Timeline(Cell(test="T1", axis="grip", speed_m_s=4), 8)
    samples = [timeline.tick(tick / 50, 0) for tick in range(1151)]
    assert samples[-1] is None
    assert Counter(sample.phase for sample in samples[:-1] if sample is not None) == {
        Phase.STAND: 50,
        Phase.RUN_UP: 100,
        Phase.HOLD: 150,
        Phase.TEST: 250,
        Phase.STOP_RAMP: 100,
        Phase.STANDSTILL: 500,
    }
    np.testing.assert_allclose(
        [sample.speed_m_s for sample in samples if sample and sample.phase == Phase.RUN_UP],
        np.arange(100) * 0.04,
    )
    assert all(sample.speed_m_s == 0 for sample in samples[-501:-1] if sample)


def test_action_timelines(_output: Path) -> None:
    """Exercise braking, turning, seam crossing, push, reverse and acceleration."""
    cases = (
        ("T2", {"brake_m_s2": 4}, 61, 0, 0),
        ("T3", {"yaw_rad_s": 0.5}, 210, 4, 0),
        ("T4", {"grip_drop_fraction": 0.5}, 225, 4, 0),
        ("T5", {"leg_kp": 1.2}, 250, 4, 0),
        ("T8a", {"reverse_target_m_s": -1}, 275, -1, 0),
        ("T8b", {"push_delta_m_s": 1, "push_direction": "forward"}, 260, 4, 0),
        ("T8c", {"acceleration_m_s2": 4}, 36, 6, 0),
        ("T8d", {"yaw_rad_s": 2}, 210, 4, 0),
    )
    for name, fields, ticks, last_speed_m_s, yaw_rad_s in cases:
        initial_speed_m_s = 0 if name == "T8a" else 4
        timeline = Timeline(
            Cell(test=name, axis="script", speed_m_s=initial_speed_m_s, **fields), 8
        )
        samples = []
        for tick in range(int(timeline.maximum_duration_s * 50)):
            elapsed_s = tick / 50 - timeline.test_start_s
            speed_m_s = 4 if elapsed_s < 1 else 0
            sample = timeline.tick(tick / 50, speed_m_s, patch_crossed=elapsed_s >= 0.5)
            if sample is not None:
                samples.append(sample)
        tested = [sample for sample in samples if sample.phase == Phase.TEST]
        assert len(tested) == ticks, (name, len(tested))
        assert tested[-1].speed_m_s == last_speed_m_s and tested[-1].yaw_rad_s == yaw_rad_s
        assert sum(sample.phase == Phase.STANDSTILL for sample in samples) == 500
        assert not timeline.patch_timeout and not timeline.stop_timeout


def _edge_line(test: str, count: int) -> tuple[Cell, ...]:
    return tuple(Cell(test=test, axis="speed", speed_m_s=index) for index in range(count))


def test_early_stop_pruning_and_seeded_audit(_output: Path) -> None:
    """Audit the seeded tenth of a pruned tail and screen all of it on a surprise."""
    attempts = []
    surprise_at = set()

    def check(cell: Cell, seed_index: int, audit: bool) -> EpisodeOutcome:
        index = int(cell.speed_m_s)
        attempts.append((index, seed_index, audit))
        return "pass" if index < 2 or index in surprise_at else "fail"

    line = _edge_line("T1", 24)
    first = EdgeSearch(line, check, lambda cell: True)
    first.screen()
    assert len(first.pruned) == 20 and len(first.audited) == 2
    assert [seed for index, seed, _ in attempts if index == 2] == [0]
    assert len(first.coarse) == 6
    surprise_at.add(first.audited[0])
    second = EdgeSearch(line, check, lambda cell: True)
    second.screen()
    assert second.audited == first.audited and second.surprises == sorted(surprise_at)
    assert len(second.coarse) == len(line)
    assert second.report(second.confirm())["pruned"] == []


def test_confirmation_after_late_failure(_output: Path) -> None:
    """Confirm the neighbour after a failure first seen beyond screening."""
    for test in ("T1", "T2", "T8c"):
        attempts = []

        def check(
            cell: Cell, seed_index: int, _audit: bool, calls: list = attempts
        ) -> EpisodeOutcome:
            index = int(cell.speed_m_s)
            calls.append((index, seed_index))
            return "fail" if index >= 9 or (index >= 3 and seed_index == 3) else "pass"

        line = _edge_line(test, 11)
        search = EdgeSearch(line, check, lambda cell: True)
        search.screen()
        assert search.confirm() == 2
        assert search.confirmation[1] == search.confirmation[2] == "pass"
        assert (2, 29) in attempts and (8, 4) not in attempts
        assert search.report(2)["edge_cell_id"] == line[2].identifier
    assert round(zero_event_upper_bound(30), 4) == 0.0950


def test_ramp_confirmation_does_not_skip_reversal(_output: Path) -> None:
    accelerations = (2, 4, 6, 8, 10)
    line = tuple(
        Cell(test="T8c", axis="acceleration_m_s2", speed_m_s=0, acceleration_m_s2=value)
        for value in accelerations
    )

    def check(cell: Cell, seed_index: int, _audit: bool) -> EpisodeOutcome:
        return "fail" if cell.acceleration_m_s2 in {4, 10} and seed_index == 3 else "pass"

    search = EdgeSearch(line, check, lambda cell: True)
    search.screen()
    report = search.report(search.confirm())
    assert report["edge_cell_id"] == line[3].identifier
    assert report["confirmation"][3] == "pass" and report["confirmation"][4] == "fail"


def _scripted_trace(cell: Cell, *, tick_limit: int = 2000) -> ScriptedEpisode:
    timeline = Timeline(cell, 8)
    driver = SimpleNamespace(runtime=SimpleNamespace(default_joint_pos=np.zeros(16)))
    hooks = ScriptedEpisode(timeline, driver, WorldOptions())
    hooks.script = SimpleNamespace(seam_x_m=None)
    for tick_index in range(tick_limit):
        time_s = tick_index * timeline.timing.period_s
        stick = timeline.tick(time_s, 0)
        if stick is None:
            break
        hooks.samples.append(
            {
                "time_s": time_s,
                "phase": int(stick.phase),
                "stick": np.array([stick.speed_m_s, 0.0, stick.yaw_rad_s]),
                "position_m": np.zeros(3),
                "sent_action": np.zeros(16),
                "motion": np.zeros(3),
                "base_clearance_m": 0.35,
                "rpy_rad": np.zeros(3),
                "body_rate_rad_s": np.zeros(3),
                "front_clearance_m": 0.2,
                "joint_position_rad": np.zeros(16),
                "front_wheel_minus_com_m": 0.25,
                "pair_distance_m": 0.215,
                "joint_speed_rad_s": np.zeros(16),
                "joint_torque_nm": np.zeros(16),
                "nominal_torque_ratio": np.zeros(16),
                "lower_torque_ratio": np.zeros(16),
                "slip_m_s": np.zeros(4, np.float32),
                "fall": False,
                "fall_tilt": False,
                "fall_low_height": False,
                "leg_hit": False,
                "off_terrain": False,
                "contact_force_n": 0.0,
            }
        )
        hooks.pairs.append([])
    return hooks


def test_event_onsets_stay_in_the_initial_phase(_output: Path) -> None:
    cell = Cell(test="T3", axis="yaw", speed_m_s=2, yaw_rad_s=0.5)
    hooks = _scripted_trace(cell)
    first_test = next(
        index for index, tick in enumerate(hooks.samples) if tick["phase"] == Phase.TEST
    )
    for tick in hooks.samples[first_test - 1 :]:
        tick["fall"] = True
        tick["fall_tilt"] = True
    for tick in hooks.samples[first_test:]:
        tick["leg_hit"] = True
    hooks.pairs[first_test] = ["leg/wheel"]
    result = hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35).row
    assert not result["fall"] and result["leg_hit"]
    assert [(event["kind"], event["phase"], event["tick_index"]) for event in result["events"]] == [
        ("fall", "hold", first_test - 1),
        ("leg_hit", "test", first_test),
    ]
    assert result["events"][0]["time_s"] == (first_test - 1) * 0.02
    assert result["events"][1]["pairs"] == ["leg/wheel"]
    assert result["phases"]["test"]["events"]["fall_tilt"] is None
    assert result["phases"]["stop_ramp"]["events"]["leg_hit"] is None
    assert not result["standstill"][-1]["fall"] and not result["standstill"][-1]["leg_hit"]


def test_boundary_derivatives_follow_the_later_tick(_output: Path) -> None:
    hooks = _scripted_trace(Cell(test="T3", axis="yaw", speed_m_s=2, yaw_rad_s=0.5))
    first_test = next(
        index for index, tick in enumerate(hooks.samples) if tick["phase"] == Phase.TEST
    )
    for tick in hooks.samples[first_test:]:
        tick["position_m"] = np.array([1.0, 0.0, 0.0])
        tick["sent_action"] = np.ones(16)
        tick["joint_speed_rad_s"] = np.ones(16)
    row = hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35).row
    metrics = row["phases"]["test"]["gate"]
    tick_count = row["phases"]["test"]["tick_count"]
    for key, expected in {
        "jerk_rms_m_s3": np.sqrt(6 / tick_count) / 0.02**3,
        "action_rate_rms_per_s": 1 / np.sqrt(tick_count) / 0.02,
        "action_second_difference_rms": np.sqrt(2 / tick_count),
        "joint_acceleration_rms_rad_s2": 1 / np.sqrt(tick_count) / 0.02,
    }.items():
        assert np.isclose(metrics[key], expected)
        assert row["phases"]["hold"]["gate"][key] == 0


def test_speed_up_tail_scores_delayed_response(_output: Path) -> None:
    cell = Cell(test="T8c", axis="ramp", speed_m_s=0, acceleration_m_s2=10)
    hooks = _scripted_trace(cell)
    end_command = next(
        index for index, tick in enumerate(hooks.samples) if tick["stick"][0] >= 6 - 1e-9
    )
    tail = hooks.samples[end_command + 1 : end_command + 11]
    assert all(tick["phase"] == Phase.TEST and tick["stick"][0] == 6 for tick in tail)
    assert hooks.samples[end_command + 11]["phase"] == Phase.STOP_RAMP
    tail[-1]["fall"] = tail[-1]["fall_tilt"] = True
    row = hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35).row
    assert row["test_tail_s"] == 0.2 and row["fall"]


def test_patch_reached_on_first_wheel_crossing(_output: Path) -> None:
    cell = Cell(test="T4", axis="patch", speed_m_s=4, grip_drop_fraction=0.5)
    timeline = Timeline(cell, 8)
    wheel_positions = np.zeros((4, 3))
    scene = SimpleNamespace(
        data=SimpleNamespace(geom_xpos=wheel_positions), wheel_geom_ids=list(range(4))
    )
    world = SimpleNamespace(scene=scene, set_wheel_grip=lambda friction: None)
    scripted = ScriptedWorld(world, timeline, WorldOptions())
    assert not scripted.patch_crossed(timeline.test_start_s)
    wheel_positions[0, 0] = 0.1
    reached_s = timeline.test_start_s + 0.02
    timeline.tick(reached_s, 0, scripted.patch_crossed(reached_s))
    assert timeline.crossed_s == reached_s


def test_push_uses_heading_at_first_force_tick(_output: Path) -> None:
    world_values = {"push_count": 0, "start": 0, "patch_count": 0, "probe_on": 0, "air_cda": 0}
    heading_left = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for direction, expected in (("forward", [0, 25, 0]), ("sideways", [-25, 0, 0])):
        data = SimpleNamespace(xfrc_applied=np.zeros((1, 6)), xmat=np.eye(3).reshape(1, 9))
        scene = SimpleNamespace(data=data, index=SimpleNamespace(base_id=0), mass_kg=20)
        cell = Cell(
            test="T8b", axis="push", speed_m_s=0, push_delta_m_s=0.25, push_direction=direction
        )
        timeline = Timeline(cell, 8)
        world = EpisodeWorld(
            scene, world_values, {"mu": 0.8, "stick_n": 0}, 20, np.random.default_rng(0)
        )
        ScriptedWorld(world, timeline, WorldOptions())
        start_s = timeline.test_start_s + timeline.timing.push_offset_s
        world.apply_forces(start_s - 0.02)
        np.testing.assert_array_equal(data.xfrc_applied, 0)
        data.xmat[0] = heading_left.ravel()
        world.apply_forces(start_s)
        np.testing.assert_allclose(data.xfrc_applied[0, :3], expected, atol=1e-12)
        data.xmat[0] = np.eye(3).ravel()
        world.apply_forces(start_s + 0.02)
        np.testing.assert_allclose(data.xfrc_applied[0, :3], expected, atol=1e-12)


def test_float32_slip_row_round_trip(output: Path) -> None:
    cell = Cell(test="T1", axis="grip", speed_m_s=2)
    hooks = _scripted_trace(cell)
    for tick in hooks.samples:
        tick["slip_m_s"][:] = 0.125
    result = hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35)
    result.row["slip_serialization_probe"] = {
        "scalar": result.trace["slip_m_s"][0, 0],
        "array": result.trace["slip_m_s"][0],
        "count": np.int64(4),
        "measured": np.bool_(True),
    }
    store = EpisodeStore(output, "synthetic")
    store.publish(EPISODES, "000", result.row, result.trace)
    row = store.read(EPISODES, "000")
    assert row["slip_serialization_probe"] == {
        "scalar": 0.125,
        "array": [0.125] * 4,
        "count": 4,
        "measured": True,
    }


def test_envsuite_encoded_noise_standard_deviation(_output: Path) -> None:
    noise = EvaluatorNoise(313)
    frame = np.zeros(60, dtype=np.float32)
    wheel_columns = 9 + np.array(WHEEL_JOINTS)
    frame[wheel_columns] = [0.125, -0.25, -0.0, 0.5]
    frames = np.stack([noise(frame) for _ in range(20_000)])
    expected_std = np.r_[
        np.full(3, 0.005), np.full(3, 0.01), np.full(16, 0.003), np.full(16, 0.0025)
    ]
    expected_std[np.array(WHEEL_JOINTS) + 6] = 0
    np.testing.assert_allclose(frames[:, 3:41].std(axis=0), expected_std, rtol=0.05)
    untouched = np.r_[0:3, wheel_columns, 41:60]
    assert frames.dtype == frame.dtype
    assert frames[:, untouched].tobytes() == np.tile(frame[untouched], (20_000, 1)).tobytes()


def test_envsuite_rng_repeats_only_for_the_same_seed(_output: Path) -> None:
    seed = paired_seed("T1", 0)
    first, second, other = (EvaluatorNoise(value) for value in (seed, seed, paired_seed("T1", 1)))
    assert first.randomised() == second.randomised() != other.randomised()
    frame = np.zeros(60, dtype=np.float32)
    for _ in range(20):
        expected = first(frame).tobytes()
        assert second(frame).tobytes() == expected
        assert other(frame).tobytes() != expected


def _noise_scene():
    joint_addresses = np.arange(7, 23)[::-1]
    warning_names = SimpleNamespace(**{name: 0 for name in episode_runner.WARNING_NAMES})
    api = SimpleNamespace(
        mjtWarning=warning_names,
        mj_resetData=lambda _model, data: data.qpos.fill(0),
    )
    return SimpleNamespace(
        model=object(),
        data=SimpleNamespace(
            qpos=np.zeros(23), xfrc_applied=np.zeros((1, 6)), warning=[SimpleNamespace(number=0)]
        ),
        index=SimpleNamespace(qpos_idx=joint_addresses, base_id=0),
        mujoco_api=api,
        deck_height_m=0.0,
        mass_kg=20.0,
        joint_torque_nm=lambda: np.zeros(16),
        joint_speed_rad_s=lambda: np.zeros(16),
    )


def _noise_environment(output: Path, evaluator, options: WorldOptions) -> EpisodeEnvironment:
    runtime = SimpleNamespace(
        default_joint_pos=np.full(16, 0.25),
        policy_dt=0.02,
        num_one_step_obs=60,
        num_obs_history=60,
        history_layout="tick",
        term_clips={},
        ang_vel_scale=0.5,
        joint_vel_scale=0.1,
    )
    runtime.default_joint_pos[list(WHEEL_JOINTS)] = 0
    driver = DriverRuntime(runtime, None, (np.full(3, -8), np.full(3, 8)))
    config = CollectionConfig(
        scripts_dir="",
        driver_dirs=(),
        output_dir=output,
        duration_s=0,
        command_mode="driver",
        hold="uniform",
        episode_timeout_s=1,
        is_delay_always_enabled=True,
    )
    stack = SimulationStack(evaluator, SimpleNamespace(LAYOUT_TERM_MAJOR="term"), None)
    return EpisodeEnvironment(stack, driver, config, "fixture", Timing(), options)


def _synthetic_noise_episode(output: Path, cell: Cell, seed: int, options: WorldOptions):
    scene = _noise_scene()
    evaluator = SimpleNamespace(mujoco=scene.mujoco_api)
    environment = _noise_environment(output, evaluator, options)
    driver = environment.driver
    synthetic_trace = _scripted_trace(cell)
    actuator = Mock()
    truth = Mock(first_tilt_s=None, first_low_clearance_s=None)
    truth.measure.return_value = np.zeros(1), np.zeros(3)
    frame_input = SimpleNamespace(numpy=lambda: np.zeros((1, 60), np.float32))
    seen_frames, forwarded_poses, main_draws = [], [], []

    def forward(_model, data):
        forwarded_poses.append(data.qpos[scene.index.qpos_idx].copy())

    def rollout(model, data, runtime, index, *_args, **_kwargs):
        evaluator.mujoco.mj_resetData(model, data)
        data.qpos[index.qpos_idx] = runtime.default_joint_pos
        evaluator.mujoco.mj_forward(model, data)
        runner = runtime.policy
        for _ in range(2):
            runner(frame_input)
        main_draws.append(runner._rng.random())
        evaluator.mujoco.mj_forward(model, data)
        runner.hooks.timeline = synthetic_trace.timeline
        runner.hooks.samples, runner.hooks.pairs = synthetic_trace.samples, synthetic_trace.pairs

    def setup(runner, world_parameters, _scene_tag):
        runner._driver, runner._scene, runner._actuator = driver, scene, actuator
        runner._parameters = timing_on(world_parameters, is_delay_always_enabled=True)
        runner._rng = np.random.default_rng(int(world_parameters["seed"]))
        runner._surface, runner._spacing_by_field_m = {"mu": cell.grip, "stick_n": 0}, {}
        runner._period_s = driver.runtime.policy_dt
        runner._setup_policy_inputs()

    evaluator.rollout = rollout
    scene.mujoco_api.mj_forward = forward

    def bind(hooks, _world, _actuator):
        hooks.script = SimpleNamespace(seam_x_m=None)

    runner_class = episode_runner.EpisodeRunner
    with (
        patch.object(episode_runner, "import_module", return_value=Mock()),
        patch.object(episode_runner, "EpisodeTruth", return_value=truth),
        patch.object(runner_class, "_setup", setup),
        patch.object(runner_class, "_driver_action", return_value=np.zeros(16, np.float32)),
        patch.object(ScriptedEpisode, "bind", bind),
        patch.object(ScriptedEpisode, "command", return_value=np.zeros(3)),
        patch.object(
            ScriptedEpisode,
            "record",
            side_effect=lambda tick, _: seen_frames.append(tick.seen_frame),
        ),
    ):
        result = run_episode(environment, cell, seed, 0, 0.35)
    assert evaluator.mujoco is scene.mujoco_api
    return (
        result,
        driver.runtime.default_joint_pos,
        np.stack(forwarded_poses),
        seen_frames,
        main_draws,
    )


def test_envsuite_reset_and_observation_delay_through_s3_row(output: Path) -> None:
    cell = Cell(test="T1", axis="grip", speed_m_s=2, observation_delay_ms=20)
    seed = paired_seed(cell.test, 0)
    off, nominal_rad, off_poses_rad, off_frames, off_draws = _synthetic_noise_episode(
        output, cell, seed, WorldOptions()
    )
    noisy, _, poses_rad, frames, draws = _synthetic_noise_episode(
        output, cell, seed, WorldOptions(sensor_noise="envsuite")
    )
    assert draws == off_draws
    assert "randomised" not in off.row and off.row["sensor_noise"] == "off"
    assert parameters(cell, seed, WorldOptions(sensor_noise="collection"))["errors_on"] == 1
    assert noisy.row["world"]["errors_on"] == 0 and noisy.row["sensor_noise"] == "envsuite"
    np.testing.assert_array_equal(off_poses_rad, np.tile(nominal_rad, (2, 1)))
    assert np.stack(off_frames).tobytes() == np.zeros((2, 60), np.float32).tobytes()
    expected = EvaluatorNoise(seed, angular_velocity_scale=0.5, joint_velocity_scale=0.1)
    first_noisy_frame = expected(np.zeros(60, np.float32))
    assert frames[0].tobytes() == frames[1].tobytes() == first_noisy_frame.tobytes()
    store = EpisodeStore(output, "synthetic-envsuite")
    store.publish(EPISODES, "000", noisy.row, noisy.trace)
    row = store.read(EPISODES, "000")
    randomised = row["randomised"]
    assert randomised == expected.randomised()
    assert randomised["sensor_noise_std"] == {
        "ang_vel": 0.02,
        "proj_grav": 0.01,
        "joint_pos": 0.003,
        "joint_vel": 0.05,
    }
    offsets_rad = np.array(randomised["init_joint_offset_rad"])
    assert offsets_rad.shape == (16,) and 0 < np.max(np.abs(offsets_rad)) <= 0.02
    np.testing.assert_array_equal(offsets_rad[list(WHEEL_JOINTS)], np.zeros(4))
    np.testing.assert_array_equal(poses_rad, np.tile(nominal_rad + offsets_rad, (2, 1)))


def test_truncated_rollout_counts_as_error(output: Path) -> None:
    cell = Cell(test="T1", axis="grip", speed_m_s=2)
    store = EpisodeStore(output, "synthetic")
    hooks = _scripted_trace(cell)

    def simulate(_policy: str, _cell: Cell, _seed: int):
        return hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35)

    episodes = Episodes(store, {"p": {}}, simulate, RunLimits(time() + 60), output / "STOP.json")
    path = EPISODES / "p" / cell.identifier
    original = hooks.samples[:]
    del hooks.samples[-1:]
    assert episodes.check("p", cell, 0, False) == "pass"
    del hooks.samples[-1:]
    assert episodes.check("p", cell, 1, False) == "unavailable"
    assert episodes.rules.failures == 1 and store.read(path, "001") is None
    assert "rollout phase standstill" in episodes.first_errors[-1]["error"]
    hooks.samples = [tick for tick in original if tick["phase"] != Phase.HOLD]
    for index, tick in enumerate(hooks.samples):
        tick["time_s"] = index * 0.02
    assert episodes.check("p", cell, 2, False) == "unavailable"
    assert episodes.rules.failures == 2 and store.read(path, "002") is None
    assert "rollout phase hold" in episodes.first_errors[-1]["error"]


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run harness checks in the repository suite."""
    return run_checks(output_dir, globals())
