import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

XT = Path(__file__).resolve().parents[3]
POLICY = XT / "dark" / "submission" / "final.pt"
NJ = 16


@pytest.fixture(scope="session")
def replay(tmp_path_factory):
    pytest.importorskip("mujoco")
    out = tmp_path_factory.mktemp("rp") / "replay.csv"
    cmd = [sys.executable, str(XT / "ops_kit" / "bench" / "run_case.py"), "--dark", str(XT / "dark"),
           "--scene", "flat", "--", "--policy", str(POLICY), "--cmd-vel", "1", "0", "0",
           "--duration", "2", "--replay-out", str(out),
           "--analyze", "--analyze-dir", str(out.parent / "an"), "--no-csv", "--plot-format", "none",
           "--no-analyze-rewards"]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "MUJOCO_GL": "disable"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    import csv
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 90
    return rows


def _col(row, prefix, n):
    return np.array([float(row[f"{prefix}{i}"]) for i in range(n)], dtype=np.float32)


def test_matches_sim2sim_replay(replay):
    from controller import OnboardController
    c = OnboardController(str(POLICY))
    O = c.num_one_step_obs
    H = c.num_obs_history
    for row in replay:
        if row["reset"] == "1":
            c.reset()
        out = c.step(
            q=_col(row, "q_", NJ), dq=_col(row, "dq_", NJ),
            quat_wxyz=np.array([float(row[k]) for k in ("quat_w", "quat_x", "quat_y", "quat_z")]),
            gyro=np.array([float(row[k]) for k in ("gyro_x", "gyro_y", "gyro_z")], dtype=np.float32),
            cmd_vel=np.array([float(row[k]) for k in ("cmd_vx", "cmd_vy", "cmd_vyaw")], dtype=np.float32),
            cmd_pose=np.array([float(row[k]) for k in ("pose_h", "pose_pitch", "pose_roll")], dtype=np.float32))
        s = row["step"]
        np.testing.assert_allclose(out.obs, _col(row, "obs_", O), atol=1e-5, err_msg=f"obs step {s}")
        np.testing.assert_allclose(out.history, _col(row, "hist_", H), atol=1e-5, err_msg=f"hist step {s}")
        np.testing.assert_allclose(out.actions, _col(row, "act_", NJ), atol=1e-4, err_msg=f"act step {s}")
        np.testing.assert_allclose(out.targets, _col(row, "tgt_", NJ), atol=1e-4, err_msg=f"tgt step {s}")


def _still(c):
    return dict(q=c.default_joint_pos.copy(), dq=np.zeros(NJ, np.float32), quat_wxyz=np.array([1.0, 0, 0, 0]),
                gyro=np.zeros(3, np.float32), cmd_vel=np.zeros(3, np.float32), cmd_pose=c.nominal_pose)


def test_nonfinite_actions_become_zero():
    from controller import OnboardController
    c = OnboardController(str(POLICY))
    c._policy_fn = lambda x: np.full(NJ, np.nan, np.float32)
    out = c.step(**_still(c))
    assert np.all(out.actions == 0)
    np.testing.assert_allclose(out.targets, c.default_targets(), atol=1e-6)


def test_reset_clears_history():
    from controller import OnboardController
    c = OnboardController(str(POLICY))
    first = c.step(**_still(c)).history.copy()
    moved = _still(c); moved["gyro"] = np.array([0.5, 0.0, 0.0], np.float32)
    assert not np.allclose(c.step(**moved).history, first)
    c.reset()
    np.testing.assert_allclose(c.step(**_still(c)).history, first, atol=1e-6)


def test_policy_warm_at_start():
    """TorchScript optimises on its first calls (~1 s each); the onboard loop must not pay that on the robot."""
    import time
    from controller import OnboardController
    c = OnboardController(str(POLICY))
    t = time.perf_counter()
    c.step(**_still(c))
    assert time.perf_counter() - t < 0.2


def test_rejects_multithread_on_cu_aarch64_wheel():
    from controller import check_torch_threads
    with pytest.raises(ValueError, match="threads=1"):
        check_torch_threads(threads=2, torch_version="2.15.0+cu132", machine="aarch64")
    # 1 thread on +cu132 aarch64 is allowed, and +cpu at 2 threads is allowed
    check_torch_threads(threads=1, torch_version="2.15.0+cu132", machine="aarch64")
    check_torch_threads(threads=2, torch_version="2.15.0+cpu", machine="aarch64")


def test_reset_preserves_stateful_policy_by_default_matching_organiser():
    import types
    from controller import OnboardController

    c_keep = OnboardController(str(POLICY))
    est_resets = []
    c_keep._policy = types.SimpleNamespace(
        estimator=types.SimpleNamespace(reset=lambda: est_resets.append(1)),
        __call__=c_keep._policy,
    )
    c_keep.reset()
    c_keep.step(**_still(c_keep))
    assert est_resets == []                      # DARK_ORG_RESET=0 default: TorchScript state persists across episodes!

    c_rst = OnboardController(str(POLICY), reset_policy_state=True)
    c_rst._policy = types.SimpleNamespace(
        estimator=types.SimpleNamespace(reset=lambda: est_resets.append(1)),
        __call__=c_rst._policy,
    )
    c_rst.reset()
    c_rst.step(**_still(c_rst))
    assert len(est_resets) == 1


def test_history_init_can_fly_either_answer_to_the_open_organiser_question():
    from controller import OnboardController

    c_zero = OnboardController(str(POLICY), history_init="zeros")
    assert c_zero.backfill_history() is False
    h = c_zero.step(**_still(c_zero)).history
    o = c_zero.num_one_step_obs
    assert np.abs(h[:o]).max() > 0                       # newest slot is this tick's observation
    np.testing.assert_allclose(h[o:], 0.0, atol=1e-7)    # the rest of the history starts empty

    c_cur = OnboardController(str(POLICY), history_init="current")
    assert c_cur.backfill_history() is True
    h2 = c_cur.step(**_still(c_cur)).history
    for k in range(c_cur.num_obs_history // o):          # every slot holds the same first observation
        np.testing.assert_allclose(h2[k * o:(k + 1) * o], h2[:o], atol=1e-7)

    assert OnboardController(str(POLICY)).history_init == "auto"
    with pytest.raises(ValueError, match="history_init"):
        OnboardController(str(POLICY), history_init="backfilled")
