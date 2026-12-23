"""Exercise the collector fall sidecar with synthetic terrain coordinates."""

import argparse
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deep.data.collection.config import CollectionConfig, add_round3_arguments
from deep.data.collection.episode_parts import RecordedTick
from deep.data.collection.episode_runner import WARNING_NAMES, EpisodeRunner
from deep.data.collection.excitation import ExcitingSegment
from deep.data.collection.fall_context import FallContext
from deep.s2.targets import RECORDED_COLUMN_BY_NAME, RECORDED_HEAD_NAMES

PERIOD_S = 0.02


def _tick(tick_index, segment=None, *, has_fall=False):
    truth = np.zeros(len(RECORDED_HEAD_NAMES), np.float32)
    truth[RECORDED_COLUMN_BY_NAME["fall"]] = has_fall
    frame = np.zeros(60, np.float32)
    return RecordedTick(
        seen_frame=frame,
        clean_frame=frame,
        sent_action=np.zeros(16, np.float32),
        truth=truth,
        elapsed_s=tick_index * PERIOD_S,
        episode_index=0,
        exciting_segment=segment,
    )


def _runner(config):
    runner = EpisodeRunner(None, [], config, SimpleNamespace(append=lambda tick: None))
    warning_values = SimpleNamespace(**dict.fromkeys(WARNING_NAMES, 0))
    runner._scene = SimpleNamespace(
        data=SimpleNamespace(warning=[SimpleNamespace(number=0)], xpos=np.zeros((1, 3))),
        index=SimpleNamespace(base_id=0),
        terrain_rotation=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        mujoco_api=SimpleNamespace(mjtWarning=warning_values),
        deck_height_m=0.1,
        mass_kg=9.0,
    )
    runner._episode_index = 0
    runner._parameters = {"seed": 7}
    runner._spacing_by_field_m = {}
    runner._period_s = PERIOD_S
    runner._truth = SimpleNamespace(first_tilt_s=None, first_low_clearance_s=None)
    runner._delays = SimpleNamespace(action=lambda action: action)
    runner._torch = SimpleNamespace(
        tensor=lambda action: SimpleNamespace(unsqueeze=lambda _: action)
    )
    runner._configure_round3()
    return runner


def test_opt_in_records_terrain_frame_exit_and_segment_without_changing_legacy_summary():
    config = CollectionConfig(
        scripts_dir="scripts",
        driver_dirs=("driver",),
        output_dir=Path("unused"),
        duration_s=0.1,
        command_mode="uniform",
        hold="uniform",
        episode_timeout_s=1.0,
    )
    parser = argparse.ArgumentParser()
    add_round3_arguments(parser, is_help_requested=False)
    assert "record_fall_context" not in vars(parser.parse_args([]))
    assert "record_fall_context" not in config.to_dict()
    assert not config.round3_metadata()
    arguments = vars(parser.parse_args(["--record-fall-context"]))
    enabled = CollectionConfig.from_dict(config.to_dict() | arguments)
    assert enabled == replace(config, is_fall_context_recorded=True)
    off, on = _runner(config), _runner(enabled)
    for runner in (off, on):
        runner._finish_tick(_tick(0))
        runner._scene.data.xpos[0] = [-7, 0, 0]
        runner._finish_tick(_tick(1, ExcitingSegment.HARD_BRAKE))
        runner._finish_tick(_tick(2, ExcitingSegment.WHEEL_SPIN, has_fall=True))
        runner._finish_tick(_tick(3, ExcitingSegment.WHEEL_SPIN, has_fall=True))
    expected = {
        "t_fall": 0.04,
        "t_off_terrain": 0.02,
        "fall_after_off_terrain": True,
        "fall_segment": "WHEEL_SPIN",
        "segment_seconds": {"NONE": 0.02, "HARD_BRAKE": 0.02, "WHEEL_SPIN": 0.04},
    }
    assert not expected.keys() & off._summary().keys()
    assert on._summary() == off._summary() | expected


def test_finite_plane_boundary_and_simultaneous_fall():
    context = FallContext(PERIOD_S, plane_half_size_m=2.0)
    context.record(_tick(0), np.array([2.0, -2.0, 0]))
    assert context.metadata()["t_off_terrain"] is None
    context.record(_tick(1, has_fall=True), np.array([0, -2.01, 0]))
    assert context.metadata()["t_off_terrain"] == context.metadata()["t_fall"] == PERIOD_S
    assert context.metadata()["fall_after_off_terrain"] is False
    assert context.metadata()["fall_segment"] == "NONE"


def run():
    results = []
    for check in (
        test_opt_in_records_terrain_frame_exit_and_segment_without_changing_legacy_summary,
        test_finite_plane_boundary_and_simultaneous_fall,
    ):
        try:
            check()
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    results = run()
    for name, status, note in results:
        print(status, name, note)
    raise SystemExit(int(any(status != "pass" for _, status, _ in results)))
