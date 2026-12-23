"""Add environments and scoring to a farm, check them, lock releases, re-score old runs."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from .farms import ROOT, load_farm
from .scoring_md import ScoringError, parse_scoring

NAME = re.compile(r"^[a-z0-9][a-z0-9_]*$")
ENV_TEMPLATE = """# {name}. Use one of these forms:
#   uses: dash_standing                    an existing scenario, unchanged
#   course: {{bumps_m: 0.05, friction: 0.6}}  a 100 m run at full stick
# Course fields: title, friction, bumps_m, cell_m, seed.
course: {{title: "{name}"}}
"""


@dataclass
class Problem:
    where: str
    problem: str


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _seal(rel: dict) -> str:
    return _sha(json.dumps({k: v for k, v in rel.items() if k != "seal"}, sort_keys=True))


def _versions(folder: Path) -> list[int]:
    found = (re.fullmatch(r"scoring_v(\d+)\.md", p.name) for p in (folder / "scoring").glob("*.md"))
    return sorted(int(m.group(1)) for m in found if m)


def _releases(folder: Path) -> list[int]:
    return sorted(int(p.stem) for p in (folder / "releases").glob("*.yaml")) if (folder / "releases").is_dir() else []


def _farm_folder(farm: str, root) -> Path:
    folder = Path(root) / farm
    if not (folder / "farm.yaml").is_file():       # a typo must not create a stray farm folder
        known = sorted(p.parent.name for p in Path(root).glob("*/farm.yaml"))
        raise ValueError(f"unknown farm {farm!r}; choose from {known}")
    return folder


def new_env(farm: str, name: str, root=ROOT) -> Path:
    if not NAME.fullmatch(name):
        raise ValueError(f"bad environment name {name!r}: use a-z, 0-9 and _")
    _farm_folder(farm, root)
    folder = Path(root) / farm / "environments" / name
    if folder.exists():
        raise ValueError(f"{farm} already has {name}")
    folder.mkdir(parents=True)
    path = folder / "env.yaml"
    path.write_text(ENV_TEMPLATE.format(name=name), encoding="utf-8")
    return path


def new_scoring(farm: str, root=ROOT) -> Path:
    folder = _farm_folder(farm, root)
    if not _versions(folder):
        raise ValueError(f"{farm} has no scoring file to copy yet")
    latest = _versions(folder)[-1]
    target = folder / "scoring" / f"scoring_v{latest + 1}.md"
    shutil.copyfile(folder / "scoring" / f"scoring_v{latest}.md", target)
    return target


def check(farm: str, root=ROOT) -> list[Problem]:
    folder, problems = Path(root) / farm, []
    current = None
    try:
        current = load_farm(farm, root=root)
    except (ValueError, KeyError, TypeError) as e:
        problems.append(Problem(farm, str(e)))
    for path in sorted((folder / "scoring").glob("*.md")):
        try:
            parse_scoring(path)
        except ScoringError as e:
            problems.append(Problem(path.name, f"{path.name}: {e}"))
    for number in _releases(folder):
        rel = yaml.safe_load((folder / "releases" / f"{number}.yaml").read_text(encoding="utf-8"))
        if rel.get("seal") != _seal(rel):
            problems.append(Problem(f"release {number}", f"release {number} was edited by hand"))
            continue
        scoring = folder / "scoring" / rel["scoring"]
        if not scoring.is_file() or _sha(scoring.read_text(encoding="utf-8")) != rel["scoring_sha256"]:
            problems.append(Problem(rel["scoring"], f"{rel['scoring']} changed after it was released in @{number}. "
                                                    "Put changes in a new version: xterra farm new-scoring"))
    return problems


def release(farm: str, root=ROOT) -> int:
    """Lock the current environments and the newest scoring file as the next release."""
    folder = Path(root) / farm
    problems = check(farm, root=root)
    if problems:
        raise ValueError("fix these first: " + "; ".join(p.problem for p in problems))
    meta = yaml.safe_load((folder / "farm.yaml").read_text(encoding="utf-8"))
    scoring = f"scoring_v{_versions(folder)[-1]}.md"
    current = load_farm(farm, root=root)
    done = _releases(folder)
    if done:
        last = yaml.safe_load((folder / "releases" / f"{done[-1]}.yaml").read_text(encoding="utf-8"))
        if last["digests"] == current.digests and last["scoring"] == scoring:
            raise ValueError(f"nothing changed since {farm}@{done[-1]}")
    number = (done[-1] if done else 0) + 1
    text = (folder / "scoring" / scoring).read_text(encoding="utf-8")
    rel = {"release": number, "suite": current.suite, "scoring": scoring, "scoring_sha256": _sha(text), "digests": current.digests}
    rel["seal"] = _seal(rel)
    (folder / "releases").mkdir(exist_ok=True)
    (folder / "releases" / f"{number}.yaml").write_text(yaml.safe_dump(rel, sort_keys=True), encoding="utf-8")
    meta.update(release=number, scoring=scoring)
    (folder / "farm.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return number


def rescore(farm: str, results_dir, root=ROOT) -> list[dict]:
    """Score every stored run with the farm's current scoring, and save it next to the run."""
    if not Path(results_dir).is_dir():
        raise ValueError(f"no such folder: {results_dir}")
    current = load_farm(farm, root=root)
    scoring = parse_scoring(current.scoring_path)
    rows = []
    for path in sorted(Path(results_dir).rglob("results.json")):
        got = scoring.score(json.loads(path.read_text(encoding="utf-8")))
        row = {"run": path.parent.name, "farm": farm, "release": current.release, "scoring": current.scoring_path.name,
               "score": got.value, "needs_rerun": got.missing, "note": got.note}
        (path.parent / f"{farm}@{current.release}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
        rows.append(row)
    return rows
