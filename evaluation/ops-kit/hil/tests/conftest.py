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
def local_pi(tmp_path):
    """onboard.py on this Mac (127.0.0.1) with the deploy policy; yields (sensor_port, target_port) once it says it
    is listening. Loading torch and the policy takes well over 2 s on a busy Mac, and a world that starts before the
    brain loses its first sensor packets: a bit-for-bit comparison then fails for a reason that is not the code's."""
    sp, tp = free_port(), free_port()
    log = tmp_path / "onboard.log"
    with open(log, "w") as fh:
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
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
    t0 = time.monotonic()
    while "listening" not in log.read_text() and pi.poll() is None and time.monotonic() - t0 < 60:
        time.sleep(0.1)
    if "listening" not in log.read_text():
        pi.kill()
        pytest.fail(f"onboard.py did not start listening within 60 s:\n{log.read_text()[-2000:]}")
    try:
        yield sp, tp
    finally:
        pi.terminate()
        try:
            pi.wait(10)
        except subprocess.TimeoutExpired:
            pi.kill()
