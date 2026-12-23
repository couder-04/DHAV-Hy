"""Lane-locked benches: a hand-picked jobs file, one board per lane, resume, and the experiment stamp.

`hil.py bench --jobs-file F --lane A` runs only the rows of F whose lane is A. Three boards run the same file,
one lane each, into three directories, and `hil.py merge` scores them as one bench. Every rule here exists
because of a way three machines can quietly stop being one bench:

- **A lane is never implied.** Without `--lane` each board would run every row and the three-way split would be
  three copies of the same bench, three times the wall time, and three rows per job in the merge.
- **A lane directory is stamped.** Two boards writing one directory overwrite each other's job files, and the
  merge then reads one lane twice instead of two lanes once.
- **A finished job is not run again.** An interrupted lane is restarted with the same command; only the jobs
  that never produced a result cost time. A rig fault is not a result.
- **The jobs file is hashed.** Lane C is run on someone else's laptop from a copy of the file. If that copy is
  not this file, the three lanes are not one bench, and the merge says so instead of averaging them.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

LANES: tuple[str, ...] = ("A", "B", "C")
LANE_INDEX: dict[str, int] = {name: i for i, name in enumerate(LANES)}
# One per finished job, next to its job file. Holds the scored row, so a resumed lane neither re-runs the
# episode nor re-scores a log that is already graded.
DONE_SUFFIX = ".done.json"
STAMP_NAME = "lane_stamp.json"
EXPERIMENT_NAME = "experiment.json"


class LaneError(RuntimeError):
    """A usage error that must stop the lane before any episode runs."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(root: str | Path) -> str:
    """HEAD of the tree that holds ops_kit, or '' when it is not a checkout. Lanes must run the same code."""
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def git_dirty(root: str | Path) -> bool:
    """True when the tree has uncommitted changes: the sha alone then does not describe the code that ran."""
    try:
        r = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and bool(r.stdout.strip())


# What `tree_sha` hashes: the code a lane actually runs. Assets and policies are covered by their own hashes.
TREE_GLOBS: tuple[str, ...] = ("ops_kit/hil/*.py", "ops_kit/hil/benches/*.yaml", "ops_kit/rpi4/*.py",
                               "sim2real_bench/*.py", "dark/scripts/*.py",
                               # the worlds, the leg curve and the organisers' package: all three decide what a
                               # run does, and all three reach the peer by rsync like the rest
                               "sim2real-bench/envsuite/**/*.py", "dark/sf28_full/sim/copykit/*.py",
                               "ops_kit/official_bench_package/*.py")


def tree_sha(root: str | Path, globs: tuple[str, ...] = TREE_GLOBS) -> str:
    """A code identity for a tree that is not a git checkout.

    The other laptop is given the files it needs by rsync, not by `git clone`, so `git_sha` there is "" and
    P1-7's "same code" check would pass by having nothing to compare. This hashes the files themselves, in a
    fixed order, so two trees that rsync'd from the same commit agree and an edited one does not."""
    root = Path(root)
    h = hashlib.sha256()
    for pattern in globs:
        for p in sorted(root.glob(pattern)):
            if not p.is_file():
                continue
            h.update(str(p.relative_to(root)).encode())
            h.update(b"\0")
            h.update(sha256_file(p).encode())
            h.update(b"\n")
    return h.hexdigest()


def load_jobs_file(path: str | Path) -> dict[str, Any]:
    """Parse a bench file into rows, with its sha256. Raises LaneError on anything a lane cannot run."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise LaneError(f"no jobs file at {p}")
    try:
        doc = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as e:
        raise LaneError(f"{p}: not readable as YAML ({e})") from e
    if not isinstance(doc, dict):
        raise LaneError(f"{p}: the top level must be a mapping with a `jobs:` list")
    raw = doc.get("jobs")
    if not isinstance(raw, list) or not raw:
        raise LaneError(f"{p}: no `jobs:` list")

    rows: list[dict[str, Any]] = []
    seen: dict[tuple[str, int, int], int] = {}
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise LaneError(f"{p}: job {i} is not a mapping (want case/set/lane)")
        try:
            case = str(item["case"]).strip()
            set_id = int(item["set"])
            lane = str(item["lane"]).strip().upper()
        except (KeyError, TypeError, ValueError) as e:
            raise LaneError(f"{p}: job {i} needs case, set and lane ({e})") from e
        seed = int(item.get("seed", 0))
        if lane not in LANES:
            raise LaneError(f"{p}: job {i} has lane {lane!r}; the lanes are {', '.join(LANES)}")
        key = (case, set_id, seed)
        if key in seen:
            raise LaneError(f"{p}: {case} set {set_id} seed {seed} appears twice (jobs {seen[key]} and {i}); "
                            "the same job in two lanes would be run twice and merged twice")
        seen[key] = i
        rows.append({"i": i, "case": case, "set_id": set_id, "lane": lane, "seed": seed})

    return {
        "path": str(p),
        "name": str(doc.get("name") or p.stem),
        "sha256": sha256_file(p),
        "wall_factor": float(doc.get("wall_factor", 1.6)),
        "profile": str(doc.get("profile") or "organiser"),
        "rows": rows,
        "lanes": sorted({r["lane"] for r in rows}, key=lambda n: LANE_INDEX[n]),
        "note": str(doc.get("note") or ""),
    }


def rows_for_lane(bench: dict[str, Any], lane: str) -> list[dict[str, Any]]:
    """The rows this board runs. An unknown lane, or a lane with no rows, is a usage error, never an empty run."""
    lane = str(lane or "").strip().upper()
    if lane not in LANES:
        raise LaneError(f"--lane must be one of {', '.join(LANES)}; got {lane!r}")
    rows = [r for r in bench["rows"] if r["lane"] == lane]
    if not rows:
        raise LaneError(f"lane {lane} has no jobs in {bench['path']}")
    return rows


def lane_shard(lane: str, bench: dict[str, Any]) -> str:
    """`k/n` for a lane, so a jobs-file bench merges through the same missing-lane check as a sharded one."""
    names = list(bench["lanes"])
    return f"{names.index(str(lane).upper())}/{len(names)}"


def sim_seconds(rows: list[dict[str, Any]], cases: dict) -> float:
    total = 0.0
    for r in rows:
        c = cases.get(r["case"])
        spec = (getattr(c, "spec", None) or {}) if c is not None else {}
        total += float(spec.get("secs") or spec.get("duration_s") or 12.0)
    return total


def wall_minutes(rows: list[dict[str, Any]], cases: dict, factor: float = 1.6) -> float:
    """Estimated wall minutes. The factor is a measurement of one Mac, not a promise about any other."""
    return sim_seconds(rows, cases) * float(factor) / 60.0


# ------------------------------------------------------------------ the experiment and its lane directories

def experiment_id(bench: str = "", *, jobs_sha: str = "", policy_sha: str = "") -> str:
    """`<bench>-<12 hex of jobs file + policy>`.

    Derived, not stamped with the clock: the three boards start minutes apart, and one of them is on someone
    else's laptop. A clock-based id would differ per lane and the merge would refuse three lanes that are in
    fact one bench. Two deliberate runs of the same bench on the same policy are told apart with
    `--experiment-id`; re-running one into its own directory is a resume, which is the common case."""
    tag = hashlib.sha256(f"{jobs_sha}|{policy_sha}".encode()).hexdigest()[:12]
    return f"{bench or 'bench'}-{tag}"


def build_stamp(*, experiment_id: str, lane: str, bench_name: str, jobs_sha: str, policy: str,
                policy_sha: str, deploy_sha: str = "", code_sha: str = "", code_dirty: bool = False,
                pi: str = "", n_jobs: int = 0, rig: str = "pi", card_sha: str = "") -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "lane": str(lane).upper(),
        "bench": bench_name,
        "jobs_sha256": jobs_sha,
        "policy": str(policy),
        "policy_sha256": policy_sha,
        "deploy_sha": deploy_sha,
        "code_sha": code_sha,
        "code_dirty": bool(code_dirty),
        "pi": pi,
        # Which brain answered this lane: a board, or a laptop replaying a timing card. Part of the stamp, so
        # resuming a lane on a different brain is refused and merging unlike lanes is caught.
        "rig": str(rig or "pi"),
        "card_sha": str(card_sha or ""),
        "n_jobs": int(n_jobs),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


# What makes two stamps the same bench. `pi`, `n_jobs` and the timestamps may differ between a first run and
# the resume of it; these may not. `rig` and `card_sha` are deliberately not here: pointing a lane at another
# brain is allowed, and a resume adopts the new one, because every finished job's own record carries the brain
# that produced it and so is not reused across a change (see load_done).
STAMP_KEYS: tuple[str, ...] = ("experiment_id", "lane", "bench", "jobs_sha256", "policy_sha256")


def claim_dir(out: str | Path, stamp: dict[str, Any], *, fresh: bool = False) -> dict[str, Any]:
    """Take a directory for this lane, or refuse it.

    A directory belongs to one (experiment, lane, jobs file, policy). Re-running the same lane into it is a
    resume. Anything else — the other board's lane, another experiment, an edited jobs file, another policy —
    stops here, before a single episode, instead of mixing two benches in one report."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / STAMP_NAME
    if path.is_file() and not fresh:
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            raise LaneError(f"{path} is unreadable ({e}); use a new --out or --fresh") from e
        bad = [k for k in STAMP_KEYS if str(old.get(k, "")) != str(stamp.get(k, ""))]
        if bad:
            detail = ", ".join(f"{k}: here {old.get(k)!r} vs now {stamp.get(k)!r}" for k in bad)
            raise LaneError(
                f"{out} already holds another run ({detail}). Two lanes must never share a directory; "
                f"use a separate --out per lane, or --fresh to overwrite this one.")
        # when the lane first started is a record of the experiment, not a field a resume may refresh
        old.update({k: v for k, v in stamp.items() if k not in STAMP_KEYS and k != "created_at"})
        old["resumed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        path.write_text(json.dumps(old, indent=2) + "\n")
        return old
    path.write_text(json.dumps(stamp, indent=2) + "\n")
    return dict(stamp)


def write_experiment(out: str | Path, stamp: dict[str, Any]) -> None:
    """`experiment.json` in the lane directory and, when it exists, beside the sibling lanes."""
    out = Path(out)
    body = json.dumps({k: v for k, v in stamp.items() if k != "lane"}, indent=2) + "\n"
    (out / EXPERIMENT_NAME).write_text(body)
    parent = out.parent
    if parent.is_dir() and parent != out:
        try:
            (parent / EXPERIMENT_NAME).write_text(body)
        except OSError:
            pass


# ------------------------------------------------------------------------------------------------- resume

def done_path(job_path: str | Path) -> Path:
    return Path(str(Path(job_path).with_suffix("")) + DONE_SUFFIX)


def save_done(job_path: str | Path, row: dict, *, policy_sha: str, experiment_id: str,
              log_path: str | Path | None, timing_path: str | Path | None, rig: str = "pi",
              card_sha: str = "") -> None:
    """Record a finished job. Only called for a run that produced a scored result on this policy."""
    done_path(job_path).write_text(json.dumps({
        "policy_sha256": policy_sha,
        "experiment_id": experiment_id,
        # Which brain scored it. A row replayed from one card is not a row from another, nor from a board, so a
        # resumed lane must not mix them: the card is part of what produced the result.
        "rig": str(rig or "pi"),
        "card_sha": str(card_sha or ""),
        "log": str(log_path) if log_path else "",
        "timing": str(timing_path) if timing_path else "",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "row": row,
    }, indent=2, default=str) + "\n")


def load_done(job_path: str | Path, policy_sha: str, *, rig: str = "pi", card_sha: str = "") -> dict | None:
    """The scored row of a job already finished under this policy, or None when it must run again.

    None for: no record, a record from another policy, a record from a different brain (a board where this lane
    now replays a card, or a different card), or a record whose log or timing file is gone. A rig fault never
    reaches save_done, so a lane that died on a dead link re-runs the job it died on."""
    p = done_path(job_path)
    if not p.is_file():
        return None
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if str(rec.get("policy_sha256") or "") != str(policy_sha):
        return None
    if str(rec.get("rig") or "pi") != str(rig or "pi"):
        return None
    if str(rec.get("card_sha") or "") != str(card_sha or ""):
        return None
    for key in ("log", "timing"):
        ref = rec.get(key)
        if ref and not Path(ref).exists():
            return None
    row = rec.get("row")
    if not isinstance(row, dict) or row.get("rig_fault"):
        return None
    return row
