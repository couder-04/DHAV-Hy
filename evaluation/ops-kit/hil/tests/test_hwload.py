import time

import pytest

from hwload import LoadSim, resolve_load_sim


def test_resolve_load_sim_auto_only_runs_on_the_pi():
    assert resolve_load_sim("hw", "x86_64", "Darwin") is True
    assert resolve_load_sim("off", "aarch64", "Linux") is False
    assert resolve_load_sim("auto", "aarch64", "Linux") is True        # the Pi
    assert resolve_load_sim("auto", "arm64", "Darwin") is False        # an Apple Silicon dev Mac is not the robot
    assert resolve_load_sim("auto", "x86_64", "Linux") is False
    with pytest.raises(ValueError):
        resolve_load_sim("sometimes", "aarch64", "Linux")


def test_burst_touches_a_cache_line_strided_buffer():
    ls = LoadSim(buf_kb=64)
    ls.burst("motor")
    buf = ls._bufs["motor"]
    assert buf.size == 64 * 1024 // 8
    assert buf[0] == 1.0 and buf[8] == 1.0
    assert buf[1] == 0.0                      # only one float per 64 B line is written
    ls.burst("motor")
    assert buf[0] == 2.0 and ls.ticks["motor"] == 2


def test_all_three_daemons_wake_at_their_own_rates():
    ls = LoadSim(buf_kb=32)
    ls.start()
    try:
        time.sleep(0.4)
    finally:
        ls.close()
    s = ls.summary()
    assert s["enabled"] is True
    assert set(s["daemons"]) == {"motor", "imu", "rc"}
    # 0.4 s of 200 Hz motor + IMU and 50 Hz RC, with generous slack for a loaded CI box
    assert s["wakeups"]["motor"] >= 20 and s["wakeups"]["imu"] >= 20
    assert s["wakeups"]["rc"] >= 5
    assert s["wakeups"]["motor"] > s["wakeups"]["rc"]
    assert not ls._threads


def test_disabled_load_sim_starts_nothing():
    ls = LoadSim(enabled=False)
    ls.start()
    try:
        time.sleep(0.1)
    finally:
        ls.close()
    assert ls.summary()["wakeups"] == {"motor": 0, "imu": 0, "rc": 0}
