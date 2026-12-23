"""Verify S0 terrain geometry packing, per-robot loop_rate timing, and GPU step height."""

import math
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest
from xml.etree import ElementTree

import numpy as np
import torch

from deep.data.collection.terrain import terrain_xml
from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.physics import surface_properties
from deep.s0.sampler import worlds_to_matrix
from deep.s1.physics_channels import DEFAULT_PHYSICS_CALIBRATION
from deep.s4.env.config import S4EnvConfig
from deep.s4.env.mjlab_backend import MjlabBackend, MjlabBackendConfig
from deep.s4.env.mjlab_timing import MjlabTiming
from deep.s4.worlds.planner import FeasibleEpisodePlanner
from deep.s4.worlds.sampler import S4WorldConfig, S4WorldSampler
from deep.s4.worlds.terrain import TerrainPool, collector_terrain
from tests.s3 import run_checks
from tests.s4.test_tick_graph_parity import write_fixture_robot

STEP_HEIGHT_M = 0.16


def _nominal_world(**overrides: float) -> dict[str, float]:
    """Return a nominal S0 world dictionary with optional parameter overrides."""
    world = {parameter.name: float(parameter.nominal_value) for parameter in WORLD_PARAMETERS}
    world["seed"] = 42.0
    world["grip_split_ratio"] = 1.0
    world.update(overrides)
    return world


def _fake_timing_backend(world_count: int, nominal_dt_s: float) -> SimpleNamespace:
    """Build a CPU stub backend providing the Warp attributes MjlabTiming accesses."""
    data = SimpleNamespace(
        nworld=world_count,
        qpos=torch.zeros(world_count, 7),
        qvel=torch.zeros(world_count, 6),
        qacc_warmstart=torch.zeros(world_count, 6),
        time=torch.zeros(world_count),
        act=torch.empty(0),
        history=torch.zeros(world_count, 2, 3),
    )
    wp_model = SimpleNamespace(opt=SimpleNamespace(enableflags=0, timestep=None))
    mj_model = SimpleNamespace(opt=SimpleNamespace(timestep=nominal_dt_s))
    wp_stub = SimpleNamespace(from_torch=lambda tensor: tensor, to_torch=lambda tensor: tensor)
    mjwarp_stub = SimpleNamespace(EnableBit=SimpleNamespace(SLEEP=1))
    return SimpleNamespace(
        sim=SimpleNamespace(wp_model=wp_model, wp_data=data, mj_model=mj_model),
        wp=wp_stub,
        mjwarp=mjwarp_stub,
        device=torch.device("cpu"),
    )


def test_collector_terrain_and_pool_match_collector_xml(_output: Path) -> None:
    """Packed boxes, capsules, and spheres match terrain_xml for a fixed world row."""
    world = _nominal_world(
        step_m=0.14,
        step_tread_m=0.35,
        step_count=4.0,
        step_random=0.15,
        obstacle_m=0.12,
        obstacle_count=3.0,
        wave_m=0.08,
        wave_count=3.0,
        wave_len_m=1.2,
        drop_on=1.0,
        drop_m=0.25,
        bump_m=0.04,
        bump_spacing_m=0.8,
        turf_bump_m=0.02,
        smooth_noise_m=0.03,
        smooth_len_m=2.0,
    )
    rng = np.random.default_rng(int(world["seed"]))
    xml, expected_deck_m, _ = terrain_xml(world, surface_properties(world), rng)
    geoms = [geom for geom in ElementTree.fromstring(xml) if geom.attrib["name"] != "floor"]
    xml_boxes = [geom for geom in geoms if geom.attrib["type"] == "box"]
    xml_capsules = [geom for geom in geoms if geom.attrib["type"] == "capsule"]
    xml_spheres = [geom for geom in geoms if geom.attrib["type"] == "sphere"]

    row = collector_terrain(world)
    pool = TerrainPool.from_worlds([world])

    assert row.deck_height_m == expected_deck_m == 0.25
    assert row.boxes.shape == (len(xml_boxes), 6)
    assert row.capsules.shape == (len(xml_capsules), 5)
    assert row.spheres.shape == (len(xml_spheres), 4)

    for index, geom in enumerate(xml_boxes):
        expected_pos_m = np.fromstring(geom.attrib["pos"], sep=" ")
        expected_size_m = np.fromstring(geom.attrib["size"], sep=" ")
        assert np.allclose(row.boxes[index, :3], expected_pos_m)
        assert np.allclose(row.boxes[index, 3:], expected_size_m)
        assert np.allclose(pool.boxes[0, index, :3], expected_pos_m, atol=1e-6)
        assert np.allclose(pool.boxes[0, index, 3:], expected_size_m, atol=1e-6)

    for index, geom in enumerate(xml_capsules):
        radius_m = float(geom.attrib["size"])
        endpoints_m = np.fromstring(geom.attrib["fromto"], sep=" ").reshape(2, 3)
        center_m = endpoints_m.mean(axis=0)
        assert np.allclose(row.capsules[index, :3], center_m)
        assert np.isclose(row.capsules[index, 3], radius_m)
        assert np.isclose(
            row.capsules[index, 2] + row.capsules[index, 3], world["wave_m"], atol=1e-3
        )
        assert np.allclose(pool.capsules[0, index], row.capsules[index], atol=1e-5)

    assert pool.spheres.shape == (len(xml_spheres), 4)
    assert pool.sphere_slots > 0
    assert np.isclose(pool.deck_heights_m[0], expected_deck_m)


def test_nominal_world_has_empty_geometry_and_switch_off_disables_pool(_output: Path) -> None:
    """Nominal geometry columns emit no primitives, and terrain_geometry=False skips the pool."""
    nominal = _nominal_world()
    row = collector_terrain(nominal)
    pool = TerrainPool.from_worlds([nominal])
    assert row.deck_height_m == 0.0
    assert row.boxes.shape == (0, 6)
    assert row.capsules.shape == (0, 5)
    assert row.spheres.shape == (0, 4)
    assert pool.boxes.shape == (1, 0, 6)
    assert pool.capsules.shape == (1, 0, 5)
    assert pool.spheres.shape == (0, 4)
    assert pool.sphere_slots == 0

    sampler = S4WorldSampler(S4WorldConfig(grip_split_share=0.0, grip_split_ratio_range=(1.0, 1.0)))
    planner = FeasibleEpisodePlanner(sampler, pool_size=4, seed=7, device="cpu")
    plan = planner(count=2)
    assert planner.terrain is None
    assert plan.terrain_indices is None


def test_mjlab_timing_apply_math(_output: Path) -> None:
    """MjlabTiming.apply computes exact period, bounded substep counts, and dt."""
    rates = torch.tensor([-0.3, 0.0, 0.3], dtype=torch.float32)
    for nominal_dt_s, expected_steps in (
        (0.005, torch.tensor([3.0, 4.0, 6.0])),
        (0.002, torch.tensor([7.0, 10.0, 13.0])),
    ):
        backend = _fake_timing_backend(world_count=3, nominal_dt_s=nominal_dt_s)
        timing = MjlabTiming(backend)
        timing.apply(rates)
        expected_period_s = torch.tensor([0.014, 0.020, 0.026])
        assert torch.allclose(timing.period_s, expected_period_s, atol=1e-6)
        assert torch.equal(timing.steps, expected_steps)
        assert torch.allclose(timing.steps * timing.dt, expected_period_s, atol=1e-6)
        assert bool((timing.dt <= nominal_dt_s + 1e-6).all())
        assert bool((timing.steps <= timing.max_steps).all())


def test_mjlab_timing_restore_padding_masks_only_elapsed_worlds(_output: Path) -> None:
    """restore_padding freezes only elapsed worlds and mutates state buffers in place."""
    backend = _fake_timing_backend(world_count=3, nominal_dt_s=0.005)
    timing = MjlabTiming(backend)
    timing.apply(torch.tensor([-0.3, 0.0, 0.3], dtype=torch.float32))
    data = backend.sim.wp_data
    initial_pointers = [live.data_ptr() for live, _ in timing.states]

    for substep in range(timing.max_steps):
        padded = substep >= timing.first_padding_step
        if padded:
            timing.save()
        data.qpos.add_(1.0)
        data.history.add_(1.0)
        data.time.add_(timing.dt)
        if padded:
            timing.restore_padding(substep)

    assert [live.data_ptr() for live, _ in timing.states] == initial_pointers
    assert torch.equal(data.qpos[:, 0], torch.tensor([3.0, 4.0, 6.0]))
    assert torch.equal(data.history[:, 0, 0], torch.tensor([3.0, 4.0, 6.0]))
    assert torch.allclose(data.time, torch.tensor([0.014, 0.020, 0.026]), atol=1e-6)


def test_gpu_base_height_over_step_measured_from_step_top(output: Path) -> None:
    """On GPU, base height over a 0.16 m step is measured from the step top, not the floor."""
    if (
        not torch.cuda.is_available()
        or find_spec("mjlab") is None
        or find_spec("mujoco_warp") is None
    ):
        raise SkipTest("requires CUDA, mjlab, and mujoco_warp")

    world = _nominal_world(step_m=STEP_HEIGHT_M, step_tread_m=1.0, step_count=1.0, step_random=0.0)
    pool = TerrainPool.from_worlds([world])
    robot_xml_path = output / "robot.xml"
    write_fixture_robot(robot_xml_path)  # Mesh-free robot with the S4 joint and body names.
    env_config = S4EnvConfig(
        robot_xml_path=robot_xml_path,
        default_joint_positions_rad=(0.0,) * 16,
        leg_action_bound=1.0,
    )
    options = MjlabBackendConfig(
        joint_reset_noise_rad=0.0,
        reset_keyframe="stand",
        always_delay=False,
        belief_include_commands=False,
        belief_include_physics=False,
        physics_calibration=DEFAULT_PHYSICS_CALIBRATION,
        use_tick_graph=False,
        terrain_pool=pool,
    )
    backend = MjlabBackend(env_config, options, env_count=1, device="cuda", seed=0)
    world_matrix, _ = worlds_to_matrix([world])
    world_row = np.column_stack((world_matrix, [world["grip_split_ratio"]]))
    world_tensor = torch.as_tensor(world_row, dtype=torch.float32, device="cuda")
    mask = torch.tensor([True], device="cuda")

    backend.set_episode_lengths(torch.tensor([10.0], device="cuda"))
    backend.set_terrain_indices(mask, torch.tensor([0], device="cuda"))
    backend.apply_worlds(mask, world_tensor)
    backend.reset(mask)

    base_z_m = 0.50
    over_step_m = torch.tensor([[4.0, 0.0, base_z_m]], device="cuda")
    over_floor_m = torch.tensor([[0.0, 0.0, base_z_m]], device="cuda")
    height_over_step_m = float(backend._height(over_step_m)[0])
    height_over_floor_m = float(backend._height(over_floor_m)[0])
    assert abs(height_over_step_m - (base_z_m - STEP_HEIGHT_M)) < 1e-3
    assert abs(height_over_floor_m - base_z_m) < 1e-3


def test_gpu_slope_world_tilts_simulated_ground(output: Path) -> None:
    """On GPU, a 15 deg slope world tilts the collision ground in the sim, not only the model."""
    if not torch.cuda.is_available() or find_spec("mjlab") is None:
        raise SkipTest("requires CUDA and mjlab")
    robot_xml_path = output / "robot.xml"
    write_fixture_robot(robot_xml_path)
    env_config = S4EnvConfig(
        robot_xml_path=robot_xml_path,
        default_joint_positions_rad=(0.0,) * 16,
        leg_action_bound=1.0,
    )
    options = MjlabBackendConfig(
        joint_reset_noise_rad=0.0,
        reset_keyframe="stand",
        always_delay=False,
        belief_include_commands=False,
        belief_include_physics=False,
        physics_calibration=DEFAULT_PHYSICS_CALIBRATION,
        use_tick_graph=False,
    )
    backend = MjlabBackend(env_config, options, env_count=1, device="cuda", seed=0)
    world_matrix, _ = worlds_to_matrix([_nominal_world(slope_deg=15.0)])
    world_tensor = torch.as_tensor(
        np.column_stack((world_matrix, [1.0])), dtype=torch.float32, device="cuda"
    )
    mask = torch.tensor([True], device="cuda")
    backend.set_episode_lengths(torch.tensor([10.0], device="cuda"))
    backend.apply_worlds(mask, world_tensor)
    backend.reset(mask)
    ground_normal = backend.sim.data.geom_xmat[0, backend._plane].reshape(3, 3)[:, 2]
    torch.testing.assert_close(ground_normal, backend.plane_normal[0], atol=1e-5, rtol=0)
    assert float(ground_normal[2]) < math.cos(math.radians(14.0))


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run every check in this module (the tests.run_all entry point)."""
    return run_checks(output_dir, globals())


if __name__ == "__main__":
    with TemporaryDirectory(prefix="s4-s0-terrain-") as directory:
        results = run(Path(directory))
    for name, status, note in results:
        print(f"{status} {name}")
        if note:
            print(note)
    raise SystemExit(any(status == "FAIL" for _, status, _ in results))
