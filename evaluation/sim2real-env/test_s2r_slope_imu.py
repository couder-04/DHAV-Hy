"""In-process benches stand the robot on a geometric slope. Gravity stays world-down, and the IMU
is the body quaternion. pytest sim2real_bench/test_s2r_slope_imu.py"""
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def _rot_from_quat(q):
    """Same matrix as copykit drv._rot_from_quat / the rollout."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _proj_grav(q):
    return _rot_from_quat(q).T @ np.array([0.0, 0.0, -1.0])


def test_a_level_body_reads_a_level_imu():
    g = _proj_grav(np.array([1.0, 0.0, 0.0, 0.0]))
    assert g == pytest.approx([0.0, 0.0, -1.0])


def test_a_body_standing_on_a_ramp_reads_that_slope():
    th = np.radians(15.0)
    q = np.array([np.cos(th / 2), 0.0, np.sin(th / 2), 0.0])   # pitch about +y
    g = _proj_grav(q)
    assert g[0] == pytest.approx(np.sin(th))
    assert g[1] == pytest.approx(0.0)
    assert g[2] == pytest.approx(-np.cos(th))
    tilt = np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0)))
    assert tilt == pytest.approx(15.0)


def test_in_process_benches_do_not_tilt_gravity():
    """A tilted-gravity slope with a level body quaternion is the bug the rig fixed with imu_quat.
    These benches build real ramps and never assign model.opt.gravity."""
    for name in ("s2r_rollout.py", "s2r.py", "drive_world_s2r.py", "bench_std.py"):
        src = (HERE / name).read_text()
        assert "opt.gravity" not in src, name
    roll = (HERE / "s2r_rollout.py").read_text()
    assert "rot.T @ np.array([0.0, 0.0, -1.0])" in roll
