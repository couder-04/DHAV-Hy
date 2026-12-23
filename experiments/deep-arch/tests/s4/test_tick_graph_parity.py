"""Check S4 actuator stream routing and compare captured and eager CUDA ticks."""

from contextlib import nullcontext
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch

import torch

from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.sampler import worlds_to_matrix
from deep.s1.physics_channels import DEFAULT_PHYSICS_CALIBRATION
from deep.s2.targets import WHEEL_NAMES
from deep.s4.env.config import S4EnvConfig
from deep.s4.env.mjlab_backend import MjlabBackend, MjlabBackendConfig
from tests.s3 import run_checks
from tests.s4.test_state_builder import _reading

ROBOT_COUNT = 2
TICK_COUNT = 10
SEED = 17
TORQUE_TOLERANCE_NM = 1e-4


def test_capture_routes_ctrl_to_capture_stream_and_restores_it(_output):
    warmup_stream, capture_stream, warp_stream = object(), object(), object()
    ctrl = SimpleNamespace(_torch_stream=warmup_stream)
    backend = object.__new__(MjlabBackend)
    backend.sim = SimpleNamespace(data=SimpleNamespace(ctrl=ctrl))
    backend.device = torch.device("cuda:0")
    backend.wp = Mock()
    backend.wp.stream_from_torch.return_value = warp_stream
    backend.wp.ScopedStream.return_value = nullcontext()

    def check_stream():
        backend.wp.capture_begin.assert_called_once_with(
            stream=warp_stream, external=True, capture_mode=backend.wp.CaptureMode.GLOBAL
        )
        assert ctrl._torch_stream is capture_stream

    with patch("torch.cuda.current_stream", return_value=capture_stream):
        backend._physics_tick = Mock(side_effect=check_stream)
        backend._capture_physics_tick()
        backend._physics_tick.assert_called_once_with()
        backend.wp.stream_from_torch.assert_called_once_with(capture_stream)
        backend.wp.ScopedStream.assert_called_once_with(warp_stream, sync_enter=False)
        backend.wp.capture_end.assert_called_once_with(stream=warp_stream)
        assert ctrl._torch_stream is warmup_stream

        backend.wp.reset_mock()
        backend._physics_tick.side_effect = RuntimeError("capture interrupted")
        with TestCase().assertRaisesRegex(RuntimeError, "capture interrupted"):
            backend._capture_physics_tick()
        backend.wp.capture_end.assert_called_once_with(stream=warp_stream)
        assert ctrl._torch_stream is warmup_stream


def write_fixture_robot(path):
    """Write a mesh-free robot XML with S4's joint, body and geom names (shared by S4 GPU tests)."""
    legs = []
    for leg in WHEEL_NAMES:
        x = 0.24 if leg.startswith("F") else -0.24
        y = 0.16 if leg.endswith("L") else -0.16
        legs.append(f"""
            <body name="{leg}_hip_link" pos="{x} {y} 0">
              <joint name="{leg}_hip_joint" axis="1 0 0"/>
              <geom size="0.03" mass="0.25"/>
              <body name="{leg}_thigh_link" pos="0 0 -0.10">
                <joint name="{leg}_thigh_joint" axis="0 1 0"/>
                <geom size="0.03" mass="0.25"/>
                <body name="{leg}_calf_link" pos="0 0 -0.12">
                  <joint name="{leg}_calf_joint" axis="0 1 0"/>
                  <geom size="0.03" mass="0.25"/>
                  <body name="{leg}_wheel" pos="0 0 -0.12">
                    <joint name="{leg}_wheel_joint" axis="0 1 0"/>
                    <geom name="{leg}_wheel_collision" size="0.086" mass="0.35"/>
                  </body>
                </body>
              </body>
            </body>""")
    stand = "0 0 0.6 1 0 0 0 " + "0 " * 16
    path.write_text(
        f"""<mujoco model="tick_graph_parity">
          <default><joint armature="0.02" damping="0.1"/></default>
          <worldbody>
            <body name="base" pos="0 0 0.6">
              <freejoint/>
              <geom type="box" size="0.18 0.12 0.06" mass="3"/>
              {''.join(legs)}
            </body>
          </worldbody>
          <keyframe><key name="stand" qpos="{stand}"/></keyframe>
        </mujoco>""",
        encoding="utf-8",
    )


def _reset_backend(backend):
    nominal = {parameter.name: float(parameter.nominal_value) for parameter in WORLD_PARAMETERS}
    values, _ = worlds_to_matrix([nominal])
    worlds = torch.tensor([*values[0], 1.0], dtype=torch.float32, device=backend.device).expand(
        ROBOT_COUNT, -1
    )
    mask = torch.ones(ROBOT_COUNT, dtype=torch.bool, device=backend.device)
    backend.apply_worlds(mask, worlds)
    backend.set_episode_lengths(torch.full((ROBOT_COUNT,), 8.0, device=backend.device))
    backend.reset(mask)


def _config(output):
    xml = output / "robot.xml"
    write_fixture_robot(xml)
    return S4EnvConfig(
        robot_xml_path=xml,
        default_joint_positions_rad=(0.0,) * 16,
        leg_action_bound=1.0,
        policy_period_s=0.002,  # Four actuator updates per captured policy tick.
    )


def _options():
    return MjlabBackendConfig(
        joint_reset_noise_rad=0.01,
        reset_keyframe="stand",
        always_delay=False,
        belief_include_commands=False,
        belief_include_physics=False,
        physics_calibration=DEFAULT_PHYSICS_CALIBRATION,
    )


def test_contact_match_limit_on_built_model(output):
    if find_spec("mjlab") is None:
        raise SkipTest("requires mjlab")
    config = replace(_config(output), contact_sensor_max_matches=192)
    backend = MjlabBackend(config, _options(), ROBOT_COUNT, "cpu", SEED)
    assert backend.sim.wp_model.opt.contact_sensor_maxmatch == 192


def test_nonterminal_self_contact_preserves_fall_detection(output):
    config = _config(output)
    backend = object.__new__(MjlabBackend)
    backend.config = config
    backend._fall_cos = 0.5
    reading = replace(
        _reading(),
        base_quaternion_wxyz=torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]),
        base_height_m=torch.tensor([0.6, 0.6]),
        self_contact_counts=torch.tensor([1, 0]),
    )
    assert backend._terminated(reading).tolist() == [True, True]
    backend.config = replace(config, is_self_contact_terminal=False)
    assert backend._terminated(reading).tolist() == [False, True]


@torch.no_grad()
def test_tick_graph_matches_eager_on_cuda(output):
    if not torch.cuda.is_available() or find_spec("mjlab") is None:
        raise SkipTest("requires CUDA and mjlab (envs/s4)")
    wp = import_module("warp")
    wp.init()  # stream_from_torch needs the Warp runtime; the backend would init it later.
    device = "cuda:0"
    config, options = _config(output), _options()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        graph = MjlabBackend(config, options, ROBOT_COUNT, device, SEED)
        eager = MjlabBackend(
            config, replace(options, use_tick_graph=False), ROBOT_COUNT, device, SEED
        )
        _reset_backend(graph)
        _reset_backend(eager)
        for field in ("qpos", "qvel"):
            torch.testing.assert_close(
                getattr(graph.sim.data, field)[:], getattr(eager.sim.data, field)[:], rtol=0, atol=0
            )

        generator = torch.Generator(device=device).manual_seed(SEED)
        actions = torch.rand((TICK_COUNT, ROBOT_COUNT, 16), generator=generator, device=device)
        replay_ctrl = []
        for tick, action in enumerate(2 * actions - 1, start=1):
            graph.step(action)
            eager.step(action)
            assert graph._tick_graph_instantiated == (tick >= 2)
            assert not eager._tick_graph_instantiated
            for field in ("ctrl", "qfrc_actuator"):
                torch.testing.assert_close(
                    getattr(graph.sim.data, field)[:],
                    getattr(eager.sim.data, field)[:],
                    rtol=0,
                    atol=TORQUE_TOLERANCE_NM,
                    msg=lambda message, tick=tick, field=field: f"tick {tick} {field}\n{message}",
                )
            if tick > 2:
                replay_ctrl.append(graph.sim.data.ctrl[:].clone())
        assert (torch.stack(replay_ctrl).diff(dim=0).abs() > TORQUE_TOLERANCE_NM).any()


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    return run_checks(output_dir, globals())


if __name__ == "__main__":
    with TemporaryDirectory(prefix="s4-tick-graph-parity-") as directory:
        results = run(Path(directory))
    for name, status, note in results:
        print(f"{status} {name}")
        if note:
            print(note)
    raise SystemExit(any(status == "FAIL" for _, status, _ in results))
