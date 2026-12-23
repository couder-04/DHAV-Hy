"""M0.11 / M0.12 recording checks: self contact on a two-box model, smoothness on a sine trace."""

from pathlib import Path

import mujoco
import numpy as np

from deep.s3.harness.grid import Cell
from deep.s3.harness.run_options import EpisodeRecordingOptions
from deep.s3.harness.timeline import Phase
from deep.s3.metrics.self_contact import CLEARANCE_SEARCH_M, SelfContactProbe
from deep.s3.metrics.smoothness import SMOOTHNESS_KEYS, smoothness_metrics
from tests.s3 import run_checks
from tests.s3.test_harness import _scripted_trace

# Two free boxes, 0.1 m half size: FL_calf is a lower-leg body, FR_thigh another leg.
TWO_BOXES_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 -1"/>
    <body name="trunk" pos="0 0 0.5">
      <freejoint/>
      <geom name="trunk_box" type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
    <body name="FL_calf" pos="0 0 0">
      <freejoint/>
      <geom name="FL_calf_box" type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
    <body name="FR_thigh" pos="{offset_m} 0 0">
      <freejoint/>
      <geom name="FR_thigh_box" type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _probe(offset_m: float) -> tuple[SelfContactProbe, object]:
    model = mujoco.MjModel.from_xml_string(TWO_BOXES_XML.format(offset_m=offset_m))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot = {geom for geom in range(model.ngeom) if model.geom_bodyid[geom] != 0}
    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    return SelfContactProbe(mujoco, model, robot | {0}, trunk_id), data


def test_self_contact_on_touching_and_separate_boxes(_output: Path) -> None:
    probe, data = _probe(0.19)  # 1 cm overlap
    sample = probe.read(data)
    assert sample.contact_count >= 1 and sample.max_normal_force_n > 0
    assert set(sample.pair_names) == {"FL_calf_box | FR_thigh_box"}
    assert np.isclose(sample.min_clearance_m, -0.01, atol=1e-6)
    assert sample.min_clearance_pair == "FL_calf_box | FR_thigh_box"
    probe, data = _probe(0.25)  # 5 cm gap; the floor (world body) is never a robot part
    sample = probe.read(data)
    assert sample.contact_count == 0 and sample.max_normal_force_n == 0
    assert np.isclose(sample.min_clearance_m, 0.05, atol=1e-6)
    probe, data = _probe(1.0)
    assert probe.read(data).min_clearance_m == CLEARANCE_SEARCH_M
    assert probe.read(data).min_clearance_pair is None


def test_smoothness_of_a_sine(_output: Path) -> None:
    period_s, amplitude_rad, frequency_hz = 0.02, 0.3, 2.0
    angular_rad_s = 2 * np.pi * frequency_hz
    time_s = np.arange(500) * period_s  # 10 s: whole cycles
    speed_rad_s = np.zeros((500, 16))
    speed_rad_s[:, 1] = amplitude_rad * angular_rad_s * np.cos(angular_rad_s * time_s)
    trace = {
        "joint_speed_rad_s": speed_rad_s,
        "joint_torque_nm": np.zeros((500, 16)),
        "sent_action": np.zeros((500, 16)),
    }
    metrics = smoothness_metrics(trace, period_s)
    assert tuple(metrics) == SMOOTHNESS_KEYS
    # Thigh group has 4 joints, one moving: RMS over joints is the joint RMS / 2.
    expected_rms = amplitude_rad * angular_rad_s**2 / np.sqrt(2) / 2
    assert np.isclose(metrics["joint_acceleration_rms_rad_s2_thigh"], expected_rms, rtol=0.01)
    peak = metrics["joint_acceleration_peak_rad_s2_thigh"]
    assert np.isclose(peak, amplitude_rad * angular_rad_s**2, rtol=0.01)
    assert metrics["joint_acceleration_rms_rad_s2_hip"] == 0
    assert metrics["joint_acceleration_peak_to_rms_hip"] == 0


def test_episode_rows_only_change_when_recording_is_on(_output: Path) -> None:
    cell = Cell(test="T1", axis="grip", speed_m_s=2)
    plain = _scripted_trace(cell).result({"period_s": 0.02, "mass_kg": 20}, 0.35).row
    assert "self_contact" not in plain and "smoothness" not in plain["phases"]["test"]
    hooks = _scripted_trace(cell)
    hooks.recording = EpisodeRecordingOptions(
        is_self_contact_recorded=True, is_smoothness_recorded=True
    )
    first_test = next(
        index for index, tick in enumerate(hooks.samples) if tick["phase"] == Phase.TEST
    )
    for index, tick in enumerate(hooks.samples):
        is_touching = index in (first_test, first_test + 1)
        tick |= {
            "self_contact_count": int(is_touching),
            "self_contact_force_n": 101.0 if is_touching else 0.0,
            "self_clearance_m": -0.0012 if is_touching else 0.05,
        }
        hooks.self_contact_pairs.append(["FL_calf | FL_hip"] if is_touching else [])
        hooks.self_clearance_pairs.append("FL_calf | FL_hip")
    row = hooks.result({"period_s": 0.02, "mass_kg": 20}, 0.35).row
    metrics = row["self_contact_metrics"]
    assert row["self_contact"] and not row["leg_hit"] and not row["fall"]
    assert metrics["test_self_contact_ticks"] == 2 and metrics["max_normal_force_n"] == 101
    assert metrics["pair_ticks"] == {"FL_calf | FL_hip": 2}
    assert np.isclose(metrics["min_clearance_m"], -0.0012) and metrics["first_phase"] == "test"
    assert set(row["phases"]["test"]["smoothness"]) == set(SMOOTHNESS_KEYS)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the recording checks in the repository suite."""
    return run_checks(output_dir, globals())
