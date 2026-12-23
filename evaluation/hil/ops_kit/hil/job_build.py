"""Build replayable job dicts: case_spec + allowed_factor_overlays (+ Halton draw)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import catalog as CAT
import factor_sets as FS
import hil_factors as HF
from factor_registry import batch_wheel_pin


def official_min_1_job(
    *,
    seed: int = 0,
    link: dict[str, Any] | None = None,
    extra_with: list[str] | None = None,
) -> dict[str, Any]:
    """
    Independent official nominal job.
    batch=none, randomize=none, overlays=none unless extra_with is passed.
    """
    overlays: dict[str, Any] = {}
    factors = None
    if extra_with:
        factors = HF.resolve(with_=extra_with, case_id="ob/pi_nominal", case_spec={})
        overlays = dict(factors.values)

    return {
        "case": {
            "id": "ob/pi_nominal",
            "catalog": "ob",
            "backend": "official",
            "scorer": "official",
            "spec": {"tag": "pi_nominal"},
        },
        "seed": seed,
        "profile": None,
        "realism": None,
        "batch": None,
        "set_id": None,
        "set_name": None,
        "factors": overlays,
        "draw": None,
        "link": link or {},
        "notes": [
            "official_min_1: package timing keys stripped on rig; "
            "Batch 5 not applied; overlays only if explicitly requested",
        ],
    }


def build_job(
    case_id: str,
    *,
    set_id: int | None = None,
    seed: int = 0,
    profile: dict[str, Any] | None = None,
    case_spec: dict[str, Any] | None = None,
    link: dict[str, Any] | None = None,
    realism: str | None = None,
) -> dict[str, Any]:
    """resolved_job = case_spec + allowed_factor_overlays (named set)."""
    with_: list[str] = []
    without: list[str] = []
    set_name = None
    batch = None
    if set_id is not None:
        sid, set_name, with_, without, set_realism = FS.get_set(set_id)
        batch = next(b for b, rows in FS.BATCHES.items() if any(r[0] == sid for r in rows))
        if realism is None:
            realism = set_realism

    resolved = HF.resolve(
        profile=profile,
        with_=with_,
        without=without,
        case_id=case_id,
        case_spec=case_spec,
    )

    catalog = case_id.split("/", 1)[0]
    job = {
        "case": {
            "id": case_id,
            "catalog": catalog,
            "backend": "drive" if catalog != "ob" else "official",
            "spec": dict(case_spec or {}),
        },
        "seed": seed,
        "profile": profile,
        "realism": realism,
        "batch": batch,
        "set_id": set_id,
        "set_name": set_name,
        "factors": dict(resolved.values),
        "pinned": sorted(resolved.pinned),
        "excluded": sorted(resolved.excluded),
        "draw": resolved.draw,
        "link": link or {},
        "notes": list(resolved.notes),
    }
    if "wheel_max_speed" in resolved.values:
        job["wheel_params"] = HF.wheel_params(
            float(resolved.values["wheel_max_speed"]),
            str(resolved.values["wheel_speed_mode"]),
        )
    return job


def build_stage_jobs(
    stage: str,
    *,
    seed: int = 0,
    link: dict[str, Any] | None = None,
    include_official_min: bool = False,
) -> list[dict[str, Any]]:
    """Full batch × stage cases. Stage 7 optionally appends official_min_1 once."""
    if stage not in FS.STAGE_BATCH:
        raise KeyError(f"unknown stage {stage!r}")
    batch = FS.STAGE_BATCH[stage]
    membership = CAT.stage_membership()
    cases = membership[stage]
    jobs: list[dict[str, Any]] = []
    for set_id, _name, _w, _wo, _r in FS.batch_sets(batch):
        for case_id in cases:
            jobs.append(build_job(case_id, set_id=set_id, seed=seed, link=link))
    if include_official_min and stage == "stage7_organiser":
        jobs.append(official_min_1_job(seed=seed, link=link))
    return jobs


def write_jobs(jobs: list[dict[str, Any]], out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, job in enumerate(jobs):
        cid = job["case"]["id"].replace("/", "_")
        sid = job.get("set_id")
        name = f"{i:04d}_{cid}_set{sid}.json" if sid is not None else f"{i:04d}_{cid}_official.json"
        path = out / name
        path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths


def ladder_job_count(*, with_official: bool = True) -> int:
    """2500 drive (case,set) + optional 1 official."""
    n = 250 * 10
    return n + (1 if with_official else 0)
