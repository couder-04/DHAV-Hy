"""D109 job C preset (Q12, Q19-Q21) and physics-rate self contact (Q20)."""

from argparse import ArgumentParser
from pathlib import Path

import mujoco
import numpy as np

from deep.jobs.s3_tests.planner import priority_queue
from deep.jobs.s3_tests.presets import JOB_C, JOB_C_SPEEDS, PRESETS
from deep.jobs.s3_tests.run_flags import add_harness_flags, harness_options, last_priority
from deep.s3.harness.command_wrapper import out_of_range
from deep.s3.harness.grid import FLAGSHIP, Cell, ExtraScenarios, GridSpeeds, lines_for_policy
from deep.s3.harness.run_options import EpisodeRecordingOptions, HarnessOptions
from deep.s3.harness.timeline import Timeline
from deep.s3.harness.world_setup import WorldOptions, parameters
from deep.s3.metrics.physics_rate_contact import PhysicsRateSelfContact
from tests.s3 import run_checks
from tests.s3.test_m0_recording import _probe


def _cells(test: str, speeds: GridSpeeds = JOB_C_SPEEDS) -> set[Cell]:
    lines = lines_for_policy(FLAGSHIP, speeds)
    return {cell for line in lines for cell in line if cell.test == test}


def test_job_c_speeds_cover_the_top_band(_output: Path) -> None:
    assert {cell.speed_m_s for cell in _cells("T2")} == {2, 4, 6, 8, 9, 10, 11}
    assert {9, 10, 11} <= {cell.speed_m_s for cell in _cells("T1")}
    assert {cell.speed_m_s for cell in _cells("T5")} == {4, 7, 9, 10, 11}
    assert {cell.speed_m_s for cell in _cells("T8d")} == {3, 5, 9, 10, 11}
    targets = {cell.speed_up_target_m_s for cell in _cells("T8c")}
    assert targets == {None, 9, 10, 11}


def test_job_c_scenarios(_output: Path) -> None:
    standstill = [cell for cell in _cells("T1") if cell.axis == "standstill_slope"]
    assert sorted(cell.slope_deg for cell in standstill) == [15, 25]
    assert all(cell.speed_m_s == 0 for cell in standstill)
    reverse = [cell for cell in _cells("T8a") if cell.axis == "reverse_slope"]
    assert sorted((cell.slope_deg, cell.reverse_target_m_s) for cell in reverse) == [
        (15, -1.0),
        (25, -1.0),
    ]
    payload = sorted(
        (cell for cell in _cells("T1") if cell.axis == "payload_offset"),
        key=lambda cell: cell.speed_m_s,
    )
    assert [cell.speed_m_s for cell in payload] == [4, 5, 6, 7, 8, 9, 11]
    world = parameters(payload[0], 1, WorldOptions())
    assert world["payload_kg"] == 10.0
    assert (world["payload_x"], world["payload_y"], world["payload_z"]) == (0.05, 0.05, 0.10)


def test_v6_cells_keep_their_identity(_output: Path) -> None:
    v6_cells = {cell for line in lines_for_policy(FLAGSHIP) for cell in line}
    job_c_cells = {cell for line in lines_for_policy(FLAGSHIP, JOB_C_SPEEDS) for cell in line}
    assert v6_cells <= job_c_cells
    plain = Cell(test="T1", axis="grip", speed_m_s=4)
    assert "payload_offset_m" not in plain.record()
    assert "speed_up_target_m_s" not in plain.record()
    m0_speeds = GridSpeeds(shared_m_s=(2, 4, 6, 8, 9, 10))
    assert set(m0_speeds.plan_record()) == {"shared_m_s", "brake_m_s", "grip_drop_m_s"}
    queue = priority_queue([FLAGSHIP], JOB_C_SPEEDS)
    assert any("payload_offset_m" in cell for line in queue for cell in line.record()["cells"])


def test_speed_up_target_timeline_and_range(_output: Path) -> None:
    cell = Cell(test="T8c", axis="speed_up_target", speed_m_s=2, acceleration_m_s2=4)
    assert Timeline(cell, 12.0).target_speed_m_s == 6
    targeted = Cell(**{**cell.record(), "speed_up_target_m_s": 10})
    assert Timeline(targeted, 12.0).target_speed_m_s == 10
    assert not out_of_range(targeted, (-3, -3, -3), (12, 3, 3))
    assert out_of_range(targeted, (-3, -3, -3), (9, 3, 3))


def test_preset_flags(_output: Path) -> None:
    parser = ArgumentParser()
    add_harness_flags(parser)
    assert harness_options(parser.parse_args([])) == HarnessOptions()
    parsed = parser.parse_args(["--preset", "job_c_2026_11_30"])
    assert harness_options(parsed) == JOB_C
    assert JOB_C.gains == "official" and JOB_C.actuator_model == "sim"
    assert last_priority(parsed, 6) == 6
    repeat = parser.parse_args(["--preset", "job_c_2026_11_30_p1_measured"])
    assert harness_options(repeat).actuator_model == "measured_mirrored"
    assert last_priority(repeat, 6) == 1
    assert set(PRESETS) == {
        "job_c_2026_11_30",
        "job_c_2026_11_30_p1_measured",
        "job_b_2026_11_30",
    }
    # Briefs 30 Nov: jobs B and C run every cell (no first-fail stop) and record smoothness.
    assert JOB_C.is_all_cells and JOB_C.recording.is_smoothness_recorded
    job_b = harness_options(parser.parse_args(["--preset", "job_b_2026_11_30"]))
    assert job_b.is_all_cells and job_b.gains == "policy"
    assert job_b.actuator_model == HarnessOptions().actuator_model
    assert job_b.speeds.shared_m_s == (2, 4, 6, 8, 9, 10, 11)
    assert job_b.speeds.scenarios == ExtraScenarios()
    assert JOB_C.plan_entries()["recording"]["is_self_contact_physics_rate"] is True
    tick_rate = HarnessOptions(recording=EpisodeRecordingOptions(is_self_contact_recorded=True))
    assert "is_self_contact_physics_rate" not in tick_rate.plan_entries()["recording"]
    try:
        EpisodeRecordingOptions(is_self_contact_physics_rate=True)
    except ValueError:
        pass
    else:
        raise AssertionError("physics rate without self-contact recording must fail")


def test_physics_rate_counts_every_step(_output: Path) -> None:
    probe, data = _probe(0.19)  # 1 cm overlap: every step has the contact
    reader = PhysicsRateSelfContact(probe)
    reader.install()
    try:
        for _ in range(4):
            mujoco.mj_step(probe.model, data)
        window = reader.take()
    finally:
        reader.close()
    assert window.step_count == 4 and window.contact_step_count == 4
    assert window.pair_names == ["FL_calf_box | FR_thigh_box"]
    assert window.max_normal_force_n > 0
    assert reader.take().step_count == 0
    assert mujoco.get_mjcb_control() is None
    far_probe, far_data = _probe(1.0)
    far_reader = PhysicsRateSelfContact(far_probe)
    far_reader.install()
    try:
        mujoco.mj_step(far_probe.model, far_data)
    finally:
        far_reader.close()
    window = far_reader.take()
    assert window.step_count == 1 and window.contact_step_count == 0
    assert np.isclose(window.max_normal_force_n, 0.0)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the job C checks."""
    return run_checks(output_dir, globals())
