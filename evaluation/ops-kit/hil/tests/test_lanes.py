"""Three boards, one bench: the lane lock, the directory claim, resume, and the merge checks.

Every test here stands for a way three machines stop being one bench without anyone noticing until the
report is written: a board that ran every lane, two boards in one directory, a restart that repeated
finished episodes, a lane that died halfway, or a lane that ran a different file.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
POLICY = str(XT / "dark" / "submission" / "final.pt")
JOBS = HIL / "benches" / "rpi45.yaml"
PY = sys.executable

sys.path.insert(0, str(HIL))
import lanes as LN  # noqa: E402


def _hil(*args, timeout=300):
    return subprocess.run([PY, str(HIL / "hil.py"), *args], capture_output=True, text=True, timeout=timeout)


def _dry(tmp_path, lane, *extra, jobs=None):
    return _hil("bench", "--policy", POLICY, "--jobs-file", str(jobs or JOBS), "--lane", lane,
                "--gate", "off", "--dry-run", "--out", str(tmp_path), *extra)


def _job_ids(out: Path):
    ids = set()
    for p in out.glob("*_jobs/*.json"):
        j = json.loads(p.read_text())
        ids.add((j["case"]["id"], j["set_id"], j["seed"]))
    return ids


# ------------------------------------------------------------------------------- P0-1: the lane is explicit

def test_a_jobs_file_without_a_lane_runs_nothing(tmp_path):
    """Without --lane every board would run all 308 jobs: three copies of the bench, not a three-way split."""
    r = _hil("bench", "--policy", POLICY, "--jobs-file", str(JOBS), "--gate", "off", "--dry-run",
             "--out", str(tmp_path / "x"))
    assert r.returncode == 2 and "needs --lane" in r.stderr
    assert not list((tmp_path / "x").glob("*_jobs/*.json")) if (tmp_path / "x").exists() else True


def test_an_unknown_lane_is_refused(tmp_path):
    r = _dry(tmp_path / "d", "D")
    assert r.returncode == 2 and "must be one of A, B, C" in r.stderr


def test_a_lane_needs_its_own_out(tmp_path):
    r = _hil("bench", "--policy", POLICY, "--jobs-file", str(JOBS), "--lane", "A", "--gate", "off", "--dry-run")
    assert r.returncode == 2 and "own --out" in r.stderr


def test_lane_without_a_jobs_file_is_refused(tmp_path):
    """A sharded suite splits with --shard k/n; --lane there would silently do nothing."""
    r = _hil("bench", "--policy", POLICY, "--suite", "quick", "--lane", "A", "--gate", "off", "--dry-run",
             "--out", str(tmp_path))
    assert r.returncode == 2 and "--shard" in r.stderr


def test_the_three_lanes_are_disjoint_and_cover_the_bench(tmp_path):
    ids = {}
    for lane in ("A", "B", "C"):
        out = tmp_path / f"lane{lane}"
        r = _dry(out, lane)
        assert r.returncode == 0, r.stderr
        ids[lane] = _job_ids(out)
        assert ids[lane]
    assert not (ids["A"] & ids["B"]) and not (ids["A"] & ids["C"]) and not (ids["B"] & ids["C"])
    bench = LN.load_jobs_file(JOBS)
    assert len(ids["A"] | ids["B"] | ids["C"]) == len(bench["rows"])


def test_a_jobs_file_refuses_a_second_split_or_a_batch(tmp_path):
    shard = _dry(tmp_path / "s", "A", "--shard", "0/3")
    assert shard.returncode == 2 and "lane" in shard.stderr
    batch = _dry(tmp_path / "b", "A", "--batch", "4")
    assert batch.returncode == 2 and "already names a factor set" in batch.stderr


# ------------------------------------------------------------------------- P0-2: one directory, one lane

def test_a_second_lane_may_not_write_the_first_lanes_directory(tmp_path):
    out = tmp_path / "shared"
    assert _dry(out, "A").returncode == 0
    clash = _dry(out, "B")
    assert clash.returncode == 2 and "never share a directory" in clash.stderr


def test_the_same_lane_may_re_enter_its_own_directory(tmp_path):
    out = tmp_path / "laneA"
    assert _dry(out, "A").returncode == 0
    again = _dry(out, "A")
    assert again.returncode == 0
    stamp = json.loads((out / LN.STAMP_NAME).read_text())
    assert stamp["lane"] == "A" and stamp["resumed_at"]


def test_an_edited_jobs_file_does_not_land_in_the_same_directory(tmp_path):
    out = tmp_path / "laneA"
    assert _dry(out, "A").returncode == 0
    edited = tmp_path / "edited.yaml"
    body = JOBS.read_text().replace("name: rpi45", "name: rpi45\n# edited")
    edited.write_text(body)
    clash = _dry(out, "A", jobs=edited)
    assert clash.returncode == 2 and "jobs_sha256" in clash.stderr


def test_fresh_takes_the_directory_back(tmp_path):
    out = tmp_path / "laneA"
    assert _dry(out, "A").returncode == 0
    assert _dry(out, "B", "--fresh").returncode == 0
    assert json.loads((out / LN.STAMP_NAME).read_text())["lane"] == "B"


def test_every_lane_derives_the_same_experiment_id(tmp_path):
    """The boards start minutes apart and one is on another laptop: the id may not come from a clock."""
    ids = set()
    for lane in ("A", "B", "C"):
        out = tmp_path / f"lane{lane}"
        assert _dry(out, lane).returncode == 0
        ids.add(json.loads((out / LN.STAMP_NAME).read_text())["experiment_id"])
    assert len(ids) == 1


# --------------------------------------------------------------------------------------- P0-4: resume

def test_resume_keeps_a_finished_job_and_reruns_a_rig_fault(tmp_path):
    job = tmp_path / "0001_case.json"
    job.write_text("{}")
    log, timing = tmp_path / "0001_case.npz", tmp_path / "0001_case.timing.json"
    log.write_text("x")
    timing.write_text("{}")
    row = {"id": "std/hold_5", "pass": True, "status": "PASS"}
    LN.save_done(job, row, policy_sha="abc", experiment_id="e", log_path=log, timing_path=timing)

    assert LN.load_done(job, "abc")["status"] == "PASS"
    assert LN.load_done(job, "other-policy") is None          # another policy is another result
    log.unlink()
    assert LN.load_done(job, "abc") is None                   # the log it was scored from is gone

    log.write_text("x")
    LN.save_done(job, {"id": "x", "rig_fault": True, "status": "ERROR"}, policy_sha="abc",
                 experiment_id="e", log_path=log, timing_path=timing)
    assert LN.load_done(job, "abc") is None                   # a rig fault is not a result


def test_resume_does_not_carry_a_result_across_brains_or_cards(tmp_path):
    """A row a card produced is not a row a board produced. Resuming across them would leave a lane holding
    some screened runs and some real ones, with nothing in the report saying which were which."""
    job = tmp_path / "0001_case.json"
    job.write_text("{}")
    log, timing = tmp_path / "0001_case.npz", tmp_path / "0001_case.timing.json"
    log.write_text("x")
    timing.write_text("{}")
    row = {"id": "std/hold_5", "pass": True, "status": "PASS"}

    LN.save_done(job, row, policy_sha="abc", experiment_id="e", log_path=log, timing_path=timing)
    assert LN.load_done(job, "abc", rig="pi")["status"] == "PASS"
    assert LN.load_done(job, "abc", rig="emu", card_sha="c" * 64) is None   # a board's row, not a card's

    LN.save_done(job, row, policy_sha="abc", experiment_id="e", log_path=log, timing_path=timing,
                 rig="emu", card_sha="c" * 64)
    assert LN.load_done(job, "abc", rig="emu", card_sha="c" * 64)["status"] == "PASS"
    assert LN.load_done(job, "abc", rig="emu", card_sha="d" * 64) is None   # the card was re-recorded
    assert LN.load_done(job, "abc") is None                                 # and a board will not take it


# ------------------------------------------------------------------------------- the bench file itself

def test_the_bench_file_is_real_cases_and_real_sets():
    import catalog as CAT
    import factor_sets as FS

    cases = CAT.load(11.0, 4.0)
    bench = LN.load_jobs_file(JOBS)
    for r in bench["rows"]:
        c = cases.get(r["case"])
        assert c is not None, f"{r['case']} is not in the catalog"
        assert not c.stress, f"{r['case']} is a stress case: it cannot be part of a readiness verdict"
        FS.get_set(r["set_id"])


def test_each_lane_is_about_forty_five_minutes_and_they_match():
    import catalog as CAT

    cases = CAT.load(11.0, 4.0)
    bench = LN.load_jobs_file(JOBS)
    mins = [LN.wall_minutes(LN.rows_for_lane(bench, lane), cases, bench["wall_factor"])
            for lane in ("A", "B", "C")]
    assert max(mins) <= 45.0, f"the longest lane is {max(mins):.1f} min at factor {bench['wall_factor']}"
    assert max(mins) - min(mins) <= 2.0, f"the lanes are {mins} min: a board would sit idle"


def test_the_bench_covers_every_ladder_case():
    import catalog as CAT

    bench = LN.load_jobs_file(JOBS)
    seen = {r["case"] for r in bench["rows"]}
    ladder = {cid for ids in CAT.stage_membership().values() for cid in ids}
    assert ladder <= seen, f"missing from the 45-minute bench: {sorted(ladder - seen)[:5]}"


def test_a_duplicated_job_is_refused(tmp_path):
    """The same (case, set, seed) in two lanes would be run twice and merged twice."""
    bad = tmp_path / "dup.yaml"
    bad.write_text("name: dup\njobs:\n"
                   "  - {case: std/hold_5, set: 1, lane: A}\n"
                   "  - {case: std/hold_5, set: 1, lane: B}\n")
    with pytest.raises(LN.LaneError, match="appears twice"):
        LN.load_jobs_file(bad)


# ------------------------------------------------------------------------------- P1-8 / P2-14: the merge

def _lane_report(d: Path, *, lane: str, shard: str, jobs: list[str], manifest: list[str] | None = None,
                 experiment="rpi45-deadbeef", jobs_sha="s", code_sha="c", interrupted=None, wall_s=60.0,
                 rig="pi", card_sha=""):
    d.mkdir(parents=True, exist_ok=True)
    runs = {}
    for j in jobs:
        case, set_id, seed = j.split("|")
        runs[f"{lane}_{case}"] = {"id": case, "set_id": int(set_id[3:]), "seed": int(seed[1:]),
                                  "pass": True, "status": "PASS", "job": f"{lane}_{case}", "lane": shard,
                                  "pi": "10.42.0.2:47011", "rig": rig, "card_sha": card_sha}
    meta = {"suite": "rpi45", "shard": shard, "lane": lane, "bench": "rpi45", "policy": "p",
            "policy_sha256": "pp", "experiment_id": experiment, "jobs_sha256": jobs_sha,
            "code_sha": code_sha, "pass_fixed": 0.9, "pass_random": 0.8, "wall_s": wall_s,
            "rig": rig, "card_sha": card_sha,
            "manifest": manifest if manifest is not None else jobs}
    if interrupted:
        meta["interrupted"] = interrupted
    (d / "report.json").write_text(json.dumps(
        {"verdict": "PASS", "readiness": True, "detail": {}, "meta": meta,
         "unresolved_rig_faults": 0, "runs": runs}))
    return d


def test_merge_refuses_lanes_that_ran_a_different_jobs_file(tmp_path):
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"])
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"], jobs_sha="other")
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "jobs file" in r.stderr


def test_merge_refuses_lanes_built_from_different_code(tmp_path):
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"])
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"], code_sha="other")
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "code sha" in r.stderr


def test_merge_refuses_a_boards_lane_beside_a_replayed_one(tmp_path):
    """One lane's compute is its board's, the other's is a card's. A merged verdict would rest on both without
    saying which runs were only screened."""
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"])
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"],
                     rig="emu", card_sha="c" * 64)
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "EMULATOR" in r.stderr and "separately" in r.stderr


def test_merge_refuses_two_lanes_replaying_different_cards(tmp_path):
    """Two cards are two unlike boards, however alike the laptops running them are."""
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"],
                     rig="emu", card_sha="a" * 64)
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"],
                     rig="emu", card_sha="b" * 64)
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "different timing cards" in r.stderr


def test_merge_accepts_emulated_lanes_that_replayed_the_same_card(tmp_path):
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"],
                     rig="emu", card_sha="c" * 64)
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"],
                     rig="emu", card_sha="c" * 64)
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 0, r.stderr[-2000:]
    md = (tmp_path / "m" / "report.md").read_text()
    assert "SCREENING" in md and "cccccccccccc" in md       # merged, and still not a readiness verdict


def test_merge_refuses_a_lane_whose_brain_changed_part_way_through(tmp_path):
    """A lane that lost its board and finished on an emulator (or the reverse) holds both kinds of row, and
    nothing in a merged verdict would say which was which."""
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"],
                     rig="mixed:pi,emu")
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"])
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "more than one brain" in r.stderr


def test_merge_refuses_a_manifest_job_that_no_lane_reported(tmp_path):
    """A lane that stopped early reports fewer rows than it planned; the shard check cannot see that."""
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"],
                     manifest=["std/hold_5|set1|s0", "std/push_5|set1|s0"])
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"])
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "never reported" in r.stderr

    part = _hil("merge", str(a), str(b), "--partial", "--out", str(tmp_path / "m"))
    rep = json.loads((tmp_path / "m" / "report.json").read_text())
    assert part.returncode == 3 and rep["detail"]["partial"] is True
    assert "PARTIAL" in (tmp_path / "m" / "report.md").read_text()


def test_merge_refuses_an_interrupted_lane_and_labels_a_partial_one(tmp_path):
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"],
                     manifest=["std/hold_5|set1|s0"],
                     interrupted={"job": "0007_x", "why": "link_dead after 3 attempts", "after": 7, "of": 103})
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"])
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "stopped on a dead link" in r.stderr

    part = _hil("merge", str(a), str(b), "--partial", "--out", str(tmp_path / "m"))
    rep = json.loads((tmp_path / "m" / "report.json").read_text())
    assert part.returncode == 3 and rep["verdict"] == "INTERRUPTED"
    assert "INTERRUPTED" in (tmp_path / "m" / "report.md").read_text()


def test_merge_refuses_a_run_that_is_not_in_the_manifest(tmp_path):
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"], manifest=[])
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"],
                     manifest=["std/dash100|set1|s0"])
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 2 and "not in the manifest" in r.stderr


def test_merge_keeps_the_wall_time_of_each_lane(tmp_path):
    a = _lane_report(tmp_path / "A", lane="A", shard="0/2", jobs=["std/hold_5|set1|s0"], wall_s=2400.0)
    b = _lane_report(tmp_path / "B", lane="B", shard="1/2", jobs=["std/dash100|set1|s0"], wall_s=2700.0)
    r = _hil("merge", str(a), str(b), "--out", str(tmp_path / "m"))
    assert r.returncode == 0
    meta = json.loads((tmp_path / "m" / "report.json").read_text())["meta"]
    assert meta["lane_wall_s"] == {"A": 2400.0, "B": 2700.0} and meta["wall_s"] == 2700.0
    assert "Wall time measured: 45.0 min" in (tmp_path / "m" / "report.md").read_text()
