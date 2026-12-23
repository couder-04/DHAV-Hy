import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# conftest is a pytest plugin; make it importable for HIL / POLICY constants
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim2real_bench"))
import track_list as TL
from conftest import HIL, POLICY

BASE = ["flat", "slippery", "rough", "field course", "obstacles", "temple", "drag strip", "hills", "pitch",
        "marble hall", "washboard", "slalom", "gusts"]


def _ref_path() -> Path:
    """This machine's golden trace.

    A closed feedback loop amplifies the last bit: an arm64 Mac and an x86-64 Linux box run different torch and
    MuJoCo kernels and will not agree bit for bit, however correct both are. So each machine checks against a
    trace it recorded itself, which still catches the thing this test is for — a change in the rig altering the
    world. `ref_hold5_off.npz` is this Mac's, kept under its original name."""
    d = Path(__file__).resolve().parent / "data"
    key = f"{platform.system()}-{platform.machine()}"
    named = d / f"ref_hold5_off__{key}.npz"
    return named if named.is_file() or key != "Darwin-arm64" else d / "ref_hold5_off.npz"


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
    """The merged track world steps bit-for-bit like the reference world. The reference log was recorded on the
    deploy.yaml wheel (45 rad/s), so this one run asks for --wheel-model legacy; the default is the measured
    34 rad/s wheel and is covered by test_envelope.py. The reference predates the two self-contact columns (peak
    robot-on-robot force, substeps in contact) the drive world now appends; they are zero on this run. Re-recorded
    6 Dec with the compulsory 20 ms command to motor (fixed 10 + controller 10); with that minimum at 0 the run
    still matched the original reference bit for bit."""
    sp, tp = local_pi
    r = subprocess.run([sys.executable, str(HIL / "s2r_hil.py"), "run", "--policy", POLICY, "--case", "hold_5",
                        "--secs", "4", "--profile", "off", "--sensor-noise", "clean", "--seed", "0", "--clock", "sim",
                        "--wheel-model", "legacy",
                        "--delay-from", "fixed", "--fixed-delay-ms", "10", "--pi", "127.0.0.1",
                        "--sensor-port", str(sp), "--target-port", str(tp), "--log", str(tmp_path / "l.npz"),
                        "--csv", ""], capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    log = np.load(tmp_path / "l.npz")["log"]
    ref_path = _ref_path()
    if os.environ.get("HIL_RECORD_REF") == "1" and not ref_path.is_file():
        np.savez_compressed(ref_path, log=log)
        print(f"[ref] recorded {ref_path.name} on {platform.system()}/{platform.machine()}")
    if not ref_path.is_file():
        pytest.skip(f"no golden trace for {platform.system()}/{platform.machine()} yet: this machine's world "
                    f"is unchecked until one is recorded with HIL_RECORD_REF=1 (commit {ref_path.name})")
    ref = np.load(ref_path)["log"]
    extra = log.shape[1] - ref.shape[1]         # a reference recorded before the two self-contact columns
    assert extra in (0, 2) and log.shape[0] == ref.shape[0]
    assert np.array_equal(ref, log[:, :ref.shape[1]])
    assert not log[:, ref.shape[1]:].any()
