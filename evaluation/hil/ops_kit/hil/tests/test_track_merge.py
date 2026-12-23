import subprocess
import sys
from pathlib import Path

import numpy as np

# conftest is a pytest plugin; make it importable for HIL / POLICY constants
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim2real_bench"))
import track_list as TL
from conftest import HIL, POLICY

BASE = ["flat", "slippery", "rough", "field course", "obstacles", "temple", "drag strip", "hills", "pitch",
        "marble hall", "washboard", "slalom", "gusts"]


def test_base_tracks_are_the_std2_tracks():
    t = TL.tracks(extra=False, terra=False)
    assert [n for n, _ in t] == BASE
    assert [y for _, y in t] == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 130.0]


def test_extra_and_terra_indices_are_stable():
    t = TL.tracks(extra=True, terra=True)
    assert t[13] == ("ramp 15", 150.0) and t[14] == ("ramp 25", 160.0)
    assert [n for n, _ in t[15:25]] == [f"rand {i:02d}" for i in range(1, 11)]
    assert [y for _, y in t[15:25]] == [170.0 + 10.0 * i for i in range(10)]
    assert t[25:30] == [("soft turf", 280.0), ("wet grass", 290.0), ("dry sand", 300.0), ("mud", 310.0),
                        ("mixed soft", 320.0)]
    assert TL.tracks(extra=False, terra=True) == t
    assert TL.index("mud") == 28 and TL.needs(28) == (True, True) and TL.needs(14) == (True, False)
    assert TL.needs(6) == (False, False)


def test_merged_world_matches_reference_when_flags_are_off(local_pi, tmp_path):
    sp, tp = local_pi
    r = subprocess.run([sys.executable, str(HIL / "s2r_hil.py"), "run", "--policy", POLICY, "--case", "hold_5",
                        "--secs", "4", "--profile", "off", "--sensor-noise", "clean", "--seed", "0", "--clock", "sim",
                        "--delay-from", "fixed", "--fixed-delay-ms", "10", "--pi", "127.0.0.1",
                        "--sensor-port", str(sp), "--target-port", str(tp), "--log", str(tmp_path / "l.npz"),
                        "--csv", ""], capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    ref = np.load(HIL / "tests" / "data" / "ref_hold5_off.npz")["log"]
    assert np.array_equal(ref, np.load(tmp_path / "l.npz")["log"])
