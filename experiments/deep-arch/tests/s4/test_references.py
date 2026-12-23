"""M0.13 checks: sprint hooks and recorder with a stub simulator, gait extraction on a sine gait."""

import json
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.episode_hooks import ScriptComplete
from deep.s2.targets import RECORDED_HEAD_NAMES
from deep.s4.references.gait_cycle import JOINT_NAMES, extract_references, run_rhythm
from deep.s4.references.sprint_hooks import SprintHooks, SprintScript
from deep.s4.references.sprint_recorder import SprintPlan, record_sprints

PERIOD_S = 0.02
# Trot: diagonal legs together (FL with RR, FR with RL), rad.
LEG_PHASE_RAD = {"FL": 0.0, "FR": np.pi, "RL": np.pi, "RR": 0.0}


def _sine_gait(frequency_hz: float, duration_s: float, has_fall: bool = False) -> dict:
    """A (tick_count, 12) gait: hip 0.05, thigh 0.4, knee 0.6 rad amplitude per leg."""
    time_s = np.arange(int(duration_s / PERIOD_S)) * PERIOD_S
    amplitudes_rad = {"hip": 0.05, "thigh": 0.4, "knee": 0.6}
    angles_rad = np.column_stack(
        [
            0.1 * index
            + amplitudes_rad[name.split("_")[1]]
            * np.sin(2 * np.pi * frequency_hz * time_s + LEG_PHASE_RAD[name.split("_")[0]])
            for index, name in enumerate(JOINT_NAMES)
        ]
    )
    command = np.zeros((len(time_s), 3))
    command[:, 0] = np.minimum(2.0 * time_s, 6.0)
    fall = np.zeros(len(time_s), dtype=bool)
    fall[-1] = has_fall
    return {
        "time_s": time_s,
        "command": command,
        "joint_position_rad": angles_rad,
        "fall": fall,
    }


def test_sine_gait_gives_back_frequency_amplitude_and_offsets(_output: Path) -> None:
    trace = _sine_gait(2.3, 20.0)
    rhythm = run_rhythm(trace["joint_position_rad"][250:], trace["time_s"][250:])
    # Tolerances: f within 0.02 Hz (FFT bin with 16x padding ~0.003 Hz); A within 2 %;
    # offsets within 0.05 rad.
    assert abs(rhythm.frequency_hz - 2.3) < 0.02
    expected_rad = np.tile([0.05, 0.4, 0.6], 4)
    np.testing.assert_allclose(rhythm.amplitude_rad, expected_rad, rtol=0.02)
    offsets = np.array([LEG_PHASE_RAD[leg] for leg in ("FL", "FR", "RL", "RR")])
    error = np.angle(np.exp(1j * (rhythm.leg_phase_offset_rad - offsets)))
    assert np.max(np.abs(error)) < 0.05
    # FL thigh mean cycle is a sine in its own phase: 0.1 + 0.4 sin(phase).
    centres_rad = (np.arange(50) + 0.5) * 2 * np.pi / 50
    np.testing.assert_allclose(
        rhythm.mean_cycle_rad[:, 1], 0.1 + 0.4 * np.sin(centres_rad), atol=0.03
    )


def test_short_steady_window_raises_before_fft(_output: Path) -> None:
    for count in (0, 1):
        try:
            run_rhythm(np.zeros((count, 12)), np.arange(count) * 0.02)
        except ValueError as error:
            assert "at least two steady ticks" in str(error)
        else:
            raise AssertionError("a gait cycle needs at least two samples")


def test_recorder_and_extractor_with_a_stub_simulator(output: Path) -> None:
    def stub_sprint(speed_m_s: float, seed: int) -> dict[str, NDArray]:
        return _sine_gait(1.5 + 0.1 * speed_m_s, 12.0, has_fall=seed % 3 == 0)

    plan = SprintPlan(speeds_m_s=(6, 7), runs_per_speed=3, duration_s=12.0)
    index = record_sprints(plan, stub_sprint, output / "recording")
    assert len(index) == 6 and len(list((output / "recording").glob("*.npz"))) == 6
    references = extract_references(output / "recording")
    for speed in ("6", "7"):
        rhythm = references["g2_rhythm"][speed]
        fell = sum(run["fell"] for run in index if f"{run['speed_m_s']:g}" == speed)
        assert rhythm["fell"] == fell and rhythm["runs"] == 3
        if rhythm["used_runs"]:
            assert abs(rhythm["frequency_hz"] - (1.5 + 0.1 * int(speed))) < 0.02
            assert len(references["g1_mean_cycle_rad"][speed]) == 50
    json.dumps(references)


def test_sprint_hooks_ramp_record_and_stop(_output: Path) -> None:
    script = SprintScript(target_speed_m_s=8.0, duration_s=1.0, command_upper=(7.5, 1.0, 1.0))
    hooks = SprintHooks(script)
    qpos = np.arange(16, dtype=float)
    scene = SimpleNamespace(
        data=SimpleNamespace(qpos=qpos),
        index=SimpleNamespace(qpos_idx=list(range(16))),
        joint_speed_rad_s=lambda: np.arange(16, dtype=float) * 10,
    )
    hooks.bind(SimpleNamespace(scene=scene), None)
    hooks.script = SprintScript(target_speed_m_s=8.0, duration_s=20.0, command_upper=(7.5, 1, 1))
    assert hooks.command(0.5)[0] == 0  # 1 s stand, then 2 m/s^2 ramp, clipped at the range
    assert np.isclose(hooks.command(2.0)[0], 2.0) and hooks.command(10.0)[0] == 7.5
    truth = np.zeros(len(RECORDED_HEAD_NAMES), np.float32)
    truth[RECORDED_HEAD_NAMES.index("vx_com")] = 7.4
    truth[RECORDED_HEAD_NAMES.index("contact_RL")] = 1
    hooks.record(SimpleNamespace(elapsed_s=10.0, truth=truth), np.zeros(16))
    trace = hooks.trace()
    np.testing.assert_array_equal(
        trace["joint_position_rad"][0], [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    )
    np.testing.assert_array_equal(trace["wheel_speed_rad_s"][0], [30, 70, 110, 150])
    assert trace["base_speed_m_s"][0] == np.float32(7.4) and trace["contact"][0].tolist() == [
        0,
        0,
        1,
        0,
    ]
    try:
        hooks.script = script
        hooks.command(1.0)
    except ScriptComplete:
        return
    raise AssertionError("the sprint did not end at its duration")


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the reference checks in isolated scratch folders."""
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            scratch = output_dir / name
            scratch.mkdir(parents=True, exist_ok=True)
            try:
                check(scratch)
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results
