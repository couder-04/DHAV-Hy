"""The lane rules against a brain that is actually running (onboard.py on this Mac).

A rehearsal: the brain is on this laptop, so the timing is this Mac's and no pass rate here means anything.
What it does prove is the part that only shows up in the real loop — a resumed lane does not re-run episodes
it already scored, a lane whose brain is gone stops instead of grinding through the rest of the bench, and
preflight answers before either of those costs an hour.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
POLICY = str(XT / "dark" / "submission" / "final.pt")
PY = sys.executable

sys.path.insert(0, str(HIL))
import lanes as LN  # noqa: E402

# Short std cases so the rehearsal is seconds, not minutes. Lane A is the resumed lane; lane B is three jobs
# so a dead board can be seen stopping the lane with jobs still to go.
MINI = """name: mini
wall_factor: 1.6
jobs:
  - {case: std/push_5, set: 1, lane: A, seed: 0}
  - {case: gate/push_2, set: 1, lane: A, seed: 0}
  - {case: gate/hip_push_6, set: 1, lane: B, seed: 0}
  - {case: gate/push_5, set: 1, lane: B, seed: 0}
  - {case: gate/spin, set: 1, lane: B, seed: 0}
"""


def _hil(*args, timeout=600):
    return subprocess.run([PY, str(HIL / "hil.py"), *args], capture_output=True, text=True, timeout=timeout)


def _bench(jobs, out, lane, sp, tp, *extra):
    return _hil("bench", "--policy", POLICY, "--jobs-file", str(jobs), "--lane", lane, "--gate", "off",
                "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                "--out", str(out), *extra)


def test_a_resumed_lane_keeps_what_it_already_scored(local_pi, tmp_path):
    sp, tp = local_pi
    jobs = tmp_path / "mini.yaml"
    jobs.write_text(MINI)
    out = tmp_path / "laneA"

    first = _bench(jobs, out, "A", sp, tp)
    assert first.returncode in (0, 1, 3), first.stderr
    rep = json.loads((out / "report.json").read_text())
    assert len(rep["runs"]) == 2 and rep["meta"]["n_resumed"] == 0
    assert rep["meta"]["wall_s"] > 0 and rep["meta"]["started_at"] and rep["meta"]["finished_at"]
    assert rep["meta"]["experiment_id"].startswith("mini-")
    assert len(list(out.glob("*_jobs/*.log"))) == 2            # P2-11: a log per job, not a 400-char tail

    done = sorted(out.glob("*_jobs/*" + LN.DONE_SUFFIX))
    assert len(done) == 2

    second = _bench(jobs, out, "A", sp, tp)
    assert second.returncode == first.returncode
    assert second.stdout.count("already done, kept") == 2      # no episode ran a second time
    rep2 = json.loads((out / "report.json").read_text())
    assert rep2["meta"]["n_resumed"] == 2 and len(rep2["runs"]) == 2

    third = _bench(jobs, out, "A", sp, tp, "--fresh")
    assert "already done, kept" not in third.stdout            # --fresh runs them again


def test_a_lane_whose_brain_is_gone_stops_and_says_so(local_pi, monkeypatch, tmp_path):
    """No brain on this port: the lane reports INTERRUPTED (exit 3) instead of scoring every job ERROR.

    One unanswered job is a hiccup and is allowed; the second in a row ends the lane with a job still to go.
    HIL_PI_WAIT_S keeps the six handshake waits that takes to seconds instead of the field's 60 s each."""
    _sp, tp = local_pi
    monkeypatch.setenv("HIL_PI_WAIT_S", "4")
    jobs = tmp_path / "mini.yaml"
    jobs.write_text(MINI)
    out = tmp_path / "laneB"
    dead_sensor = 1          # nothing listens here, and the world gives up on the handshake
    r = _bench(jobs, out, "B", dead_sensor, tp, "--pass-fixed", "0.0")
    assert r.returncode == 3, r.stdout[-2000:]
    rep = json.loads((out / "report.json").read_text())
    assert rep["verdict"] == "INTERRUPTED"
    assert rep["detail"]["interrupted"]["after"] == 2 and rep["detail"]["partial"] is True
    assert len(rep["runs"]) == 2                                # it stopped, it did not grind through all 3
    assert "INTERRUPTED" in (out / "report.md").read_text()


def test_preflight_passes_on_a_live_brain_and_refuses_a_dead_one(local_pi, tmp_path):
    sp, tp = local_pi
    ok = _hil("preflight", "--policy", POLICY, "--lane", "A", "--pi", "127.0.0.1",
              "--sensor-port", str(sp), "--target-port", str(tp), "--timeout-s", "20",
              "--out", str(tmp_path / "pfA"))
    stamp = json.loads((tmp_path / "pfA" / "preflight_ok.json").read_text())
    assert stamp["pi_handshake"]["threads"] == 1
    assert stamp["pi_handshake"]["policy_sha256"] == stamp["policy_sha256"]
    # this Mac has no fresh threads.json for the deploy policy, so preflight refuses the lane and says why
    assert ok.returncode == 2 and "threads.json" in ok.stderr and stamp["ok"] is False

    dead = _hil("preflight", "--policy", POLICY, "--lane", "B", "--pi", "127.0.0.1",
                "--sensor-port", "1", "--target-port", str(tp + 1), "--timeout-s", "3",
                "--out", str(tmp_path / "pfB"))
    assert dead.returncode == 2 and "no handshake" in dead.stderr


def _hil_mod():
    """hil.py by path: plain `import hil` finds the ops_kit/hil package, not the script."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("hil_script", HIL / "hil.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(i, *, rig="pi", passed=True, **kw):
    r = {"id": f"std/c{i}", "job": f"{i:04d}_c", "pass": passed, "status": "PASS" if passed else "FAIL",
         "stress": "", "ideal": "", "rig": rig, "card_sha": "c" * 64 if rig == "emu" else "", "lane": "A"}
    r.update(kw)
    return r


def test_a_bench_answered_by_an_emulator_cannot_carry_a_readiness_verdict(tmp_path):
    """A replayed brain joins stress and ideal worlds as a reason a bench is screening: the compute these runs
    were scored against is a board's earlier measurement, not a measurement of them."""
    H = _hil_mod()
    meta = {"suite": "quick", "policy": POLICY, "policy_sha256": "a" * 64, "pass_fixed": 0.9}

    board = tmp_path / "pi"
    v, det = H.write_report(board, [_row(i) for i in range(10)], meta)
    assert v == "PASS" and det["readiness"] is True and det["emu_runs"] == 0
    assert "SCREENING" not in (board / "report.md").read_text()

    emu = tmp_path / "emu"
    v, det = H.write_report(emu, [_row(i, rig="emu") for i in range(10)], meta)
    assert det["readiness"] is False and det["emu_runs"] == 10 and det["emu_cards"] == ["cccccccccccc"]
    md = (emu / "report.md").read_text()
    assert "SCREENING — not a readiness verdict" in md and "re-run them on a board" in md
    assert "cccccccccccc" in md                       # which card, so a stale one can be traced
    assert v == "PASS"                                # the scores still stand; only the verdict's standing drops

    one = tmp_path / "one"
    _, det = H.write_report(one, [_row(0, rig="emu"), *[_row(i) for i in range(1, 10)]], meta)
    assert det["readiness"] is False and det["emu_runs"] == 1   # a single replayed run is enough


def test_a_stress_bench_still_reads_as_stress_not_as_screening(tmp_path):
    H = _hil_mod()
    meta = {"suite": "quick", "policy": POLICY, "policy_sha256": "a" * 64, "pass_fixed": 0.9}
    _, det = H.write_report(tmp_path / "s", [_row(i, stress="push 400 N") for i in range(10)], meta)
    assert det["readiness"] is False and det["emu_runs"] == 0
    md = (tmp_path / "s" / "report.md").read_text()
    assert "STRESS / DIAGNOSTIC" in md and "SCREENING" not in md

    # both at once: the stress wording wins, and the emulator is still named
    _, det = H.write_report(tmp_path / "b", [_row(0, stress="push 400 N"), *[_row(i, rig="emu")
                                                                            for i in range(1, 10)]], meta)
    md = (tmp_path / "b" / "report.md").read_text()
    assert "STRESS / DIAGNOSTIC" in md and "EMULATED brain" in md and det["emu_runs"] == 9


def _stamp(lane, laptop, **brain):
    hs = {"policy_sha256": "aa", "threads": 1, "load_sim": "hw", "brain_machine": "Linux/aarch64",
          "brain_python": "3.11.2", "brain_torch": "2.15.0+cpu", "rig": "pi"}
    hs.update(brain)
    return {"lane": lane, "ok": True, "code_sha": "c", "machine": laptop, "pi_handshake": hs}


def test_two_laptops_with_alike_boards_are_one_bench():
    """Lane C runs its physics on the other laptop, so the laptops differ by design. What has to match is the
    board: before this, `machine` was the laptop's and three identical boards were refused."""
    import preflight as PF
    assert PF.compare([_stamp("A", "Darwin/arm64"), _stamp("B", "Darwin/arm64"),
                       _stamp("C", "Linux/x86_64")]) == []
    assert "machine" not in " ".join(PF.MATCH_KEYS).replace("brain_machine", "")


def test_preflight_compare_catches_an_unlike_board_and_an_emulator():
    """P1-5 on the fields that describe the brain: a +cu wheel is ~17% faster at one thread and SIGILLs at two,
    and a replayed board must never merge with a real one."""
    import preflight as PF
    cu = PF.compare([_stamp("A", "Darwin/arm64"), _stamp("C", "Linux/x86_64", brain_torch="2.15.0+cu132")])
    assert len(cu) == 1 and "brain_torch" in cu[0]
    emu = PF.compare([_stamp("A", "Darwin/arm64"), _stamp("C", "Linux/x86_64", rig="emu")])
    assert len(emu) == 1 and "rig" in emu[0]
    old = PF.compare([_stamp("A", "Darwin/arm64"), _stamp("C", "Linux/x86_64", brain_machine="")])
    assert len(old) == 1 and "not reported" in old[0]        # an older brain is told apart, not waved through


def test_two_laptops_replaying_one_card_are_one_bench_but_two_cards_are_not():
    """When the brain is the laptop, the laptop's torch is no longer a measurement of the robot: the compute
    time comes from the card. So the card is what these lanes must agree on, and it is compared strictly."""
    import preflight as PF
    emu = dict(rig="emu", card_sha256="c" * 64)
    mac = _stamp("A", "Darwin/arm64", brain_machine="Darwin/arm64", brain_torch="2.15.0", **emu)
    peer = _stamp("C", "Linux/x86_64", brain_machine="Linux/x86_64", brain_torch="2.15.0+cpu", **emu)
    assert PF.compare([mac, peer]) == []

    other = _stamp("C", "Linux/x86_64", brain_machine="Linux/x86_64", brain_torch="2.15.0+cpu",
                   rig="emu", card_sha256="d" * 64)
    diff = PF.compare([mac, other])
    assert len(diff) == 1 and "card_sha256" in diff[0]

    # one lane on a board, one replaying a card: still refused, because `rig` is compared either way
    board = _stamp("B", "Darwin/arm64")
    assert any("rig" in d for d in PF.compare([mac, board]))


def test_tree_sha_is_a_code_identity_for_a_tree_that_is_not_a_checkout(tmp_path):
    """The other laptop gets its files by rsync, so git_sha there is "" and P1-7 would pass by comparing
    nothing. tree_sha hashes the code itself."""
    for d in (tmp_path / "ops_kit" / "hil", tmp_path / "sim2real_bench"):
        d.mkdir(parents=True)
    (tmp_path / "ops_kit" / "hil" / "a.py").write_text("x = 1\n")
    (tmp_path / "sim2real_bench" / "b.py").write_text("y = 2\n")
    first = LN.tree_sha(tmp_path)
    assert first and LN.tree_sha(tmp_path) == first          # stable
    (tmp_path / "ops_kit" / "hil" / "a.py").write_text("x = 2\n")
    assert LN.tree_sha(tmp_path) != first                    # an edited lane is a different tree
    assert LN.git_sha(tmp_path) == ""                        # and it is not a checkout


def test_preflight_compare_catches_two_different_boards(tmp_path):
    a = tmp_path / "A"
    b = tmp_path / "B"
    for d, sha in ((a, "aa"), (b, "bb")):
        d.mkdir()
        (d / "preflight_ok.json").write_text(json.dumps({
            "lane": d.name, "ok": True, "code_sha": "c", "machine": "Darwin/arm64",
            "pi_handshake": {"policy_sha256": sha, "threads": 1, "load_sim": "hw"},
        }))
    r = _hil("preflight", "--compare", str(a), str(b))
    assert r.returncode == 2 and "policy_sha256" in r.stderr

    (b / "preflight_ok.json").write_text((a / "preflight_ok.json").read_text())
    same = _hil("preflight", "--compare", str(a), str(b))
    assert same.returncode == 0
