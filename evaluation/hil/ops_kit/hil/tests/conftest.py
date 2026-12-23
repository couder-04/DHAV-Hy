import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]                       # the xTerra folder (or ~/xterra on the Pi)
for p in (HIL, XT / "dark" / "scripts", XT / "ops_kit" / "bench", XT / "ops_kit" / "rpi4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

BENCH = XT / "sim2real_bench"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

POLICY = str(XT / "dark" / "submission" / "final.pt")
PY = sys.executable


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def local_pi():
    """onboard.py on this Mac (127.0.0.1) with the deploy policy; yields (sensor_port, target_port)."""
    sp, tp = free_port(), free_port()
    pi = subprocess.Popen(
        [
            PY,
            str(HIL / "onboard.py"),
            "--policy",
            POLICY,
            "--listen",
            "127.0.0.1",
            "--sensor-port",
            str(sp),
            "--target-port",
            str(tp),
            "--js",
            "none",
            "--log",
            "",
            "--duration",
            "300",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    time.sleep(2.0)
    try:
        yield sp, tp
    finally:
        pi.terminate()
        try:
            pi.wait(10)
        except subprocess.TimeoutExpired:
            pi.kill()
