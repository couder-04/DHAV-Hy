from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import recorder  # noqa: E402


def test_flag_parsing():
    assert recorder.parse_flag_text("", 10, "chase") == (10.0, "chase")
    assert recorder.parse_flag_text("5 side", 10, "chase") == (5.0, "side")
    assert recorder.parse_flag_text("top 7.5", 10, "chase") == (7.5, "top")
    assert recorder.parse_flag_text("9999", 10, "chase")[0] == 120.0 and recorder.parse_flag_text("0", 10, "chase")[0] == 0.5


def test_poll_flag_consumes_the_file(tmp_path):
    f = tmp_path / "record.flag"
    assert recorder.poll_flag(f, 10, "chase") is None
    f.write_text("6 side")
    assert recorder.poll_flag(f, 10, "chase") == (6.0, "side") and not f.exists()


def test_http_trigger_writes_flag_and_binds_localhost(tmp_path):
    f = tmp_path / "record.flag"
    srv = recorder.start_http_trigger(f, 0)            # port 0: any free port
    try:
        port = srv.server_address[1]
        assert srv.server_address[0] == "127.0.0.1"
        urllib.request.urlopen(f"http://127.0.0.1:{port}/record?seconds=4&camera=top", timeout=3).read()
        time.sleep(0.1)
        assert recorder.poll_flag(f, 10, "chase") == (4.0, "top")
    finally:
        srv.shutdown()


def test_camera_maths():
    cfg = {"cameras": {"chase": {"offset": [-4, 0, 1.6], "look_at_offset": [1, 0, 0.3]}}}
    eye, tgt = recorder.camera_pose(cfg, "chase", [10, 0, 0.44], 0.0)
    assert np.allclose(eye, [6, 0, 2.04]) and np.allclose(tgt, [11, 0, 0.74])
    eye, tgt = recorder.camera_pose(cfg, "chase", [0, 0, 0], np.pi / 2)         # heading +y: camera behind, at -y
    assert np.allclose(eye, [0, -4, 1.6], atol=1e-9)
    m = recorder.look_at_matrix(eye, tgt)
    assert np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-9)
    assert np.allclose(m[:3, 3], eye)
    fwd = -m[:3, 2]
    assert np.allclose(fwd, (tgt - eye) / np.linalg.norm(tgt - eye))


def test_yaw_from_quat():
    a = 0.7
    assert recorder.yaw_from_quat_wxyz([np.cos(a / 2), 0, 0, np.sin(a / 2)]) == pytest.approx(a)


def test_video_writer_png_fallback_or_mp4(tmp_path):
    w = recorder.VideoWriter(tmp_path / "x.mp4", (64, 48), 25)
    for _ in range(5):
        w.write(np.random.randint(0, 255, (48, 64, 4), dtype=np.uint8))
    out = w.close()
    assert w.n == 5
    if w.proc:
        assert (tmp_path / "x.mp4").stat().st_size > 100


def test_record_control_builds_safe_commands():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import record_control as rc
    cmd = rc.trigger_cmd("1.2.3.4", 2222, "root", None, 10, "side")
    assert cmd[:3] == ["ssh", "-p", "2222"] and cmd[-2] == "root@1.2.3.4" and "10 side" in cmd[-1] and "/workspace/record.flag" in cmd[-1]
    with pytest.raises(AssertionError):
        rc.ssh_base("1.2.3.4; rm -rf /", 22, "root", None)
    with pytest.raises(AssertionError):
        rc.trigger_cmd("h", 22, "root", None, 10, "evil; x")
    f = rc.fetch_cmd("1.2.3.4", 2222, "root", None, "results/videos")
    assert f[0] == "rsync" and f[-2].startswith("root@1.2.3.4:/workspace/isaac_eval/results/")
    assert "127.0.0.1:8765/record?seconds=7&camera=top" in rc.http_cmd("h", 22, "root", None, 7, "top", 8765)[-1]
    assert rc.main(["trigger", "--host", "1.2.3.4", "--dry-run"]) == 0
