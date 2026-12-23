"""Check round 3 collection output without running a physics rollout."""

import json
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deep.data.collection import cli, episode_runner
from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_plan import action_noise_rng, command_rng
from deep.data.collection.excitation import (
    ExcitingSegment,
    ExcitingSegmentOptions,
    ExcitingSegments,
)
from deep.data.collection.sensor_wrapper import timing_on
from deep.s0.commands import CommandSchedule
from deep.s0.sampler import WorldSampler, WorldSamplerConfig
from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s2 import plots


def _run_cli(output_dir, *flags):
    arguments = [
        "collect",
        "--scripts",
        "organisers",
        "--drivers",
        "first,second,third",
        "--out",
        str(output_dir),
        "--episodes",
        "6",
        "--workers",
        "2",
        "--nominal-share",
        "1",
        *flags,
    ]
    with (
        patch.object(sys, "argv", arguments),
        patch.object(cli, "_run_workers", return_value=0) as run_workers,
        patch.object(plots, "plot_worlds"),
        patch.object(plots, "plot_data"),
        patch("deep.data.episodes.load"),
    ):
        cli.main()
    jobs, _ = run_workers.call_args.args
    manifest = json.loads((output_dir / "collect.json").read_text(encoding="utf-8"))
    return jobs, manifest


def test_default_flags_preserve_legacy_draw(output_dir):
    jobs, manifest = _run_cli(output_dir / "default")
    config = jobs[0].config
    assert config.matched_worlds == 0
    assert not config.is_exciting_segments_enabled
    assert not config.is_action_noise_ou_enabled
    assert config.patch_changes is None
    assert not config.is_carry_robot_values_enabled
    assert "round3" not in manifest
    assert CollectionConfig.from_dict(config.to_dict()) == config
    expected_worlds, _ = WorldSampler(
        WorldSamplerConfig(driver_count=3, nominal_share=1)
    ).draw_many(6)
    assert [world for _, world in sorted(sum((job.episodes for job in jobs), []))] == [
        world.to_dict() for world in expected_worlds
    ]
    explicit_jobs, explicit_manifest = _run_cli(
        output_dir / "explicit-off", "--matched-worlds", "0"
    )
    explicit_manifest["args"]["out"] = manifest["args"]["out"]
    assert manifest == explicit_manifest
    assert (output_dir / "explicit-off/worlds.npz").read_bytes() == (
        output_dir / "default/worlds.npz"
    ).read_bytes()
    _run_worker(jobs[0])
    _run_worker(explicit_jobs[0])
    for part_path in jobs[0].config.output_dir.glob("part_*"):
        explicit_part = explicit_jobs[0].config.output_dir / part_path.name
        assert part_path.read_bytes() == explicit_part.read_bytes()
        if part_path.suffix == ".npz":
            with np.load(part_path) as archive:
                assert "exciting_segment" not in archive and "action_noise_ou" not in archive


def test_matched_worlds_persist_separate_commands(output_dir):
    jobs, manifest = _run_cli(output_dir / "matched", "--matched-worlds", "3")
    assert manifest["round3"]["matched_worlds"] == 3
    assert not manifest["round3"]["carry_robot_values"]
    assert [len(job.episodes) for job in jobs] == [3, 3]
    episode_seeds = set()
    for world_group, job in enumerate(jobs):
        worlds = [parameters for _, parameters in job.episodes]
        assert {world["world_group"] for world in worlds} == {world_group}
        assert {world["driver"] for world in worlds} == {0, 1, 2}
        shared_parameters = {name for name in worlds[0] if name not in ("driver", "episode_seed")}
        assert all(
            all(world[name] == worlds[0][name] for name in shared_parameters) for world in worlds
        )
        episode_seeds.update(world["episode_seed"] for world in worlds)
        commands = [
            CommandSchedule(mode="uniform").build(world, 12.0, command_rng(world))[0][1]
            for world in worlds
        ]
        assert len({tuple(command) for command in commands}) == 3
    assert len(episode_seeds) == 6
    assert all(0 <= seed <= np.iinfo(np.int64).max for seed in episode_seeds)
    with np.load(output_dir / "matched/worlds.npz") as archive:
        names = archive["names"].tolist()
        rows = np.delete(archive["worlds"], names.index("driver"), axis=1)
    for group_rows in np.split(rows, 2):
        np.testing.assert_array_equal(group_rows, np.repeat(group_rows[:1], 3, axis=0))


def test_exciting_segments_follow_configured_schedule(output_dir):
    jobs, manifest = _run_cli(output_dir / "segments", "--exciting-segments")
    segment_codes = manifest["round3"]["segment_codes"]
    assert manifest["round3"]["exciting_segments"]
    assert segment_codes == {segment.name.lower(): segment.value for segment in ExcitingSegment}
    options = jobs[0].config.exciting_segment_options
    segments = ExcitingSegments(options, 12.0)
    assert [segments.active(elapsed_s) for elapsed_s in (0.0, 2.0, 4.0, 6.0, 8.0, 9.5)] == [
        ExcitingSegment.NONE,
        ExcitingSegment.HARD_BRAKE,
        ExcitingSegment.WHEEL_SPIN,
        ExcitingSegment.ACTION_STEP,
        ExcitingSegment.STANDSTILL,
        ExcitingSegment.NONE,
    ]
    assert ExcitingSegments(options, 9.0).active(8.0) == ExcitingSegment.NONE
    action = np.ones(16, np.float32)
    segments.apply_action(ExcitingSegment.HARD_BRAKE, action)
    np.testing.assert_array_equal(action[list(WHEEL_JOINTS)], 0.0)
    segments.apply_action(ExcitingSegment.WHEEL_SPIN, action)
    spin_action = options.placeholder_wheel_spin_action
    np.testing.assert_array_equal(
        action[list(WHEEL_JOINTS)], [spin_action] * 2 + [-spin_action] * 2
    )
    segments.apply_action(ExcitingSegment.ACTION_STEP, action)
    np.testing.assert_allclose(action[2], 1 + options.placeholder_action_step)
    custom_options = ExcitingSegmentOptions(placeholder_interval_s=3)
    assert ExcitingSegments(custom_options, 12.0).active(3.0) == ExcitingSegment.HARD_BRAKE


def test_ou_noise_is_stationary_and_episode_seeded(output_dir):
    jobs, manifest = _run_cli(output_dir / "noise", "--action-noise-ou")
    assert manifest["round3"]["action_noise_ou"]
    assert manifest["round3"]["action_noise_ou_sigma"] == 0.1
    assert manifest["round3"]["action_noise_ou_tau_s"] == 0.2
    config = jobs[0].config
    period_s = 0.02
    make_noise = episode_runner.OrnsteinUhlenbeckActionNoise
    noise = make_noise(
        action_noise_rng({"episode_seed": 26, "seed": 7}),
        period_s,
        sigma=config.action_noise_ou_sigma,
        tau_s=config.action_noise_ou_tau_s,
    )
    offsets = np.array([noise.step() for _ in range(12_000)])
    assert offsets.shape == (12_000, 16)
    assert offsets.dtype == np.float32
    np.testing.assert_allclose(offsets.std(), 0.1, atol=0.003)
    lag_ticks = round(0.2 / period_s)
    correlation = np.corrcoef(offsets[:-lag_ticks].ravel(), offsets[lag_ticks:].ravel())[0, 1]
    np.testing.assert_allclose(-0.2 / np.log(correlation), 0.2, atol=0.02)
    for episode_seed in (26, 27):
        other = make_noise(
            action_noise_rng({"episode_seed": episode_seed, "seed": 7}),
            period_s,
            sigma=0.1,
            tau_s=0.2,
        )
        assert np.array_equal(other.step(), offsets[0]) == (episode_seed == 26)


def _scene():
    return SimpleNamespace(
        model=SimpleNamespace(geom_friction=np.ones((1, 3))),
        data=SimpleNamespace(xfrc_applied=np.zeros((1, 6)), warning=[SimpleNamespace(number=0)]),
        index=SimpleNamespace(base_id=0),
        wheel_geom_ids=[0],
        mass_kg=9.0,
        deck_height_m=0.0,
        mujoco_api=SimpleNamespace(
            mjtWarning=SimpleNamespace(**dict.fromkeys(episode_runner.WARNING_NAMES, 0))
        ),
        joint_torque_nm=lambda: np.ones(16),
        joint_speed_rad_s=lambda: np.full(16, 20),
    )


def test_patch_changes_override_count_and_apply_at_rest(output_dir):
    jobs, manifest = _run_cli(output_dir / "patches", "--patch-changes", "4")
    assert manifest["round3"]["patch_changes"] == 4
    parameters = jobs[0].episodes[0][1]
    assert parameters["patch_count"] == 4
    assert parameters["patch_depth"] > 0
    scene = _scene()
    world = episode_runner.EpisodeWorld(
        scene, parameters, {"mu": 1.0}, 12.0, np.random.default_rng(7)
    )
    world.use_timed_patches(10)
    changed_ticks = []
    previous_grip = world.grip
    for tick_index in range(1, 10):
        world.update_grip(np.zeros(3), 1.2, next_tick_index=tick_index)
        if world.grip != previous_grip:
            changed_ticks.append(tick_index)
        assert scene.model.geom_friction[0, 0] == world.grip
        previous_grip = world.grip
    assert changed_ticks == [2, 4, 6, 8]
    assert world.distance_m == 0.0


def _setup_runner(runner, world_parameters, _scene_tag):
    runner._driver = runner.drivers[int(world_parameters["driver"])]
    runner._parameters = timing_on(world_parameters)
    runner._rng = np.random.default_rng(int(world_parameters["seed"]))
    runner._scene = _scene()
    runner._surface = {"mu": 1.0, "stick_n": 0.0}
    runner._spacing_by_field_m = {}
    runner._actuator = EpisodeActuator(
        runner._driver.runtime, runner._driver.policy, runner._parameters
    )
    runner._actuator.configure(2.0, "sim")
    runner._period_s = runner._driver.runtime.policy_dt
    runner._setup_policy_inputs()


def _driver():
    runtime = SimpleNamespace(
        policy=None,
        kp=np.ones(16),
        kd=np.ones(16),
        policy_dt=2.0,
        num_one_step_obs=60,
        num_obs_history=60,
        history_layout="tick",
        term_clips={},
        actuator=SimpleNamespace(effort=np.ones(16), v_nl=np.ones(16), sat=np.ones(16)),
    )
    return episode_runner.DriverRuntime(runtime, None, (np.full(3, -3), np.full(3, 3)))


def _run_worker(job):
    stack = SimpleNamespace(driver_api=SimpleNamespace(LAYOUT_TERM_MAJOR="term"))
    drivers = [_driver() for _ in range(3)]
    runner_class = episode_runner.EpisodeRunner
    tensor_module = SimpleNamespace(tensor=lambda array: SimpleNamespace(unsqueeze=lambda _: array))
    with (
        patch.object(cli, "_load_drivers", return_value=(stack, drivers, [])),
        patch.object(cli, "EPISODES_PER_PART", 1),
        patch.object(cli.signal, "signal"),
        patch.object(cli.signal, "alarm"),
        patch.object(episode_runner, "import_module", return_value=tensor_module),
        patch.object(episode_runner, "EpisodeTruth", _SyntheticTruth),
        patch.object(runner_class, "_setup", _setup_runner),
        patch.object(runner_class, "_rollout", _synthetic_rollout),
        patch.object(
            runner_class, "_driver_action", side_effect=lambda *args: np.ones(16, np.float32)
        ),
    ):
        cli.worker(job)


class _SyntheticTruth:
    first_tilt_s = None
    first_low_clearance_s = None

    def __init__(self, world, _driver_api, actuator, delays, period_s):
        self.world, self.actuator = world, actuator
        self.robot_values = [
            world.world_parameters["payload_kg"],
            world.world_parameters["kt"] * world.world_parameters["voltage"],
            world.world_parameters["battery_r"],
            delays.mean_command_delay_ms,
            1000 * delays.obs_delay_ticks * period_s,
            period_s,
        ]

    def measure(self, *args, **kwargs):
        return np.array(
            [self.actuator.sag, *self.robot_values, self.world.grip], np.float32
        ), np.zeros(3)


def _synthetic_rollout(runner, _initial_command):
    policy_input = SimpleNamespace(numpy=lambda: np.zeros((1, 60), np.float32))
    for _ in range(3):
        runner(policy_input)


def test_worker_saves_tick_arrays_and_carries_robot_values(output_dir):
    run_dir = output_dir / "worker"
    jobs, manifest = _run_cli(
        run_dir,
        "--matched-worlds",
        "3",
        "--carry-robot-values",
        "--action-noise-ou",
        "--exciting-segments",
        "--patch-changes",
        "4",
    )
    assert manifest["round3"]["carry_robot_values"]
    _run_worker(jobs[0])
    previous_episode = None
    previous_truth = None
    episode_seeds = set()
    for part_path in sorted(run_dir.glob("part_*.json")):
        (episode,) = json.loads(part_path.read_text(encoding="utf-8"))["episodes"]
        assert episode["world_group"] == episode["robot_group"] == 0
        assert episode["world_seed"] == jobs[0].episodes[0][1]["seed"]
        episode_seeds.add(episode["seed"])
        with np.load(part_path.with_suffix(".npz")) as archive:
            assert archive["exciting_segment"].dtype == np.uint8
            np.testing.assert_array_equal(archive["exciting_segment"], [0, 1, 2])
            offsets = archive["action_noise_ou"]
            assert offsets.shape == (3, 16) and offsets.dtype == np.float32
            np.testing.assert_allclose(archive["sent"][0], 1 + offsets[0])
            np.testing.assert_array_equal(archive["clean"][1:, :3], 0.0)
            truth = archive["truth"]
        if previous_episode is not None:
            assert episode["bus_sag_start_factor"] == previous_episode["bus_sag_end_factor"]
            np.testing.assert_array_equal(truth[0, :-1], previous_truth[-1, :-1])
        else:
            assert episode["bus_sag_start_factor"] == 1.0
            assert episode["bus_sag_end_factor"] < 1.0
        previous_episode, previous_truth = episode, truth
    assert len(episode_seeds) == 3


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check(output_dir)
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(
        prefix="round3-", dir=sys.argv[1] if len(sys.argv) > 1 else None
    ) as scratch:
        results = run(Path(scratch))
    for name, status, note in results:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(int(any(status != "pass" for _, status, _ in results)))
