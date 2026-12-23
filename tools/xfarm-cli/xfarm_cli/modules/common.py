"""What the modules share: finding the sibling repos and running their tools."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MAX_BUNDLE_BYTES = 50 * 1024 * 1024
SUBMITTER = os.environ.get("XTERRA_ALIAS") or "team"


def repo(name: str, root: Path | None = None) -> Path:
    return (root or ROOT).parent / name


def assets_dir(root: Path | None = None) -> str:
    """The robot's files, from the dark repo next to this one, unless DHAV_ASSETS_DIR says otherwise."""
    return os.environ.get("DHAV_ASSETS_DIR") or str(repo("dark", root) / "xterra_loco" / "mjlab" / "assets" / "dhav1w")


def run_tool(repo_names: list[str], args: list[str], root: Path | None = None, **kw) -> int:
    """Run a sibling repo's module with this Python, without installing that repo."""
    path = os.pathsep.join(str(repo(n, root)) for n in repo_names)
    env = dict(os.environ, PYTHONPATH=path, DHAV_ASSETS_DIR=assets_dir(root))
    return subprocess.call([sys.executable, "-m", *args], env=env, **kw)


def gpu_runner(args: list[str], root: Path | None = None) -> int:
    runner = repo("GPU_Runner", root)
    return run_tool(["GPU_Runner"], ["gpu_runner.cli", *args], root, cwd=runner)


def farm_names(root: Path | None = None) -> list[str]:
    folder = repo("environments", root) / "envsuite" / "farms"
    return sorted(p.name for p in folder.iterdir() if (p / "farm.yaml").is_file())


def env_names(farm: str, root: Path | None = None) -> list[str]:
    folder = repo("environments", root) / "envsuite" / "farms" / farm / "environments"
    return sorted(p.name for p in folder.iterdir() if (p / "env.yaml").is_file()) if folder.is_dir() else []


SERVERS = ("auto", "a100", "h100", "rudra")


def parse_bots(value) -> "str | int":
    """`auto` or a whole number above 0. Anything else stops with a plain message, not a traceback."""
    if value in (None, "", "auto"):
        return "auto"
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 0
    if n < 1:
        raise SystemExit(f"--bots: use auto or a whole number above 0, not {value!r}")
    return n


def check_server(value) -> str:
    value = value or "auto"
    if value not in SERVERS:
        raise SystemExit(f"--server: choose from {', '.join(SERVERS)}, not {value!r}")
    return value


def parse_split(text, envs: list[str]):
    """JSON shares per environment. Every name must be one of the chosen environments."""
    if not text:
        return None
    try:
        split = json.loads(text)
    except ValueError as e:
        raise SystemExit(f"--split isn't valid JSON ({e}). Example: '{{\"course_flat\": 0.5, \"course_grass\": 0.5}}'")
    if not isinstance(split, dict) or not split:
        raise SystemExit("--split must be a JSON object of environment: share")
    unknown = sorted(set(split) - set(envs))
    if unknown:
        raise SystemExit(f"--split names {unknown}, which aren't in the chosen environments: {', '.join(envs)}")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in split.values()):
        raise SystemExit("--split shares must be numbers above 0")
    return split


def ask(prompt: str, default: str | None = None, choices: list[str] | None = None) -> str:
    """One question. Pressing Enter takes the default; numbers pick from the choices."""
    if choices:
        for i, c in enumerate(choices, 1):
            print(f"  {i}. {c}")
    tail = f" [{default}]" if default else ""
    while True:
        try:
            answer = input(f"{prompt}{tail}: ").strip() or (default or "")
        except EOFError:
            raise SystemExit(f"\nNeeds an answer to: {prompt.strip()}. There is no terminal to ask on, so give it as a flag.")
        if choices and answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]
        if answer and (not choices or answer in choices):
            return answer
        print("Please choose one of the options." if choices else "This one is needed.")


def memory_fields(bots, root: Path | None = None) -> dict:
    """A fixed bot count needs a memory figure so a job that can't fit never starts. `auto` works it out itself."""
    if bots == "auto":
        return {}
    data = yaml.safe_load((repo("GPU_Runner", root) / "templates" / "defaults.yaml").read_text(encoding="utf-8"))
    return {"vram_base_gib": data["memory"]["base_gib"], "vram_per_bot_mib": data["memory"]["per_bot_mib"]}


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def bundle_files(name: str, files: dict[str, Path], root: Path | None = None) -> str:
    """Copy files into GPU_Runner's code folder for a job. Returns the card's `code` path."""
    total = sum(Path(f).stat().st_size for f in files.values())
    if total > MAX_BUNDLE_BYTES:
        raise SystemExit(f"These files add up to {total // 1024 // 1024} MB, and the limit for git is 50 MB.")
    rel = f"release-src/{name}"
    folder = repo("GPU_Runner", root) / rel
    folder.mkdir(parents=True, exist_ok=False)
    for target, source in files.items():
        (folder / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, folder / target)
    return rel


def write_card(name: str, card: dict, root: Path | None = None) -> Path:
    path = repo("GPU_Runner", root) / "jobs" / f"{name}.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    return path


def plan_cards(paths: list[Path], root: Path | None = None, label: bool = False) -> int:
    """Run the plan for each card. Stops at the first one that can't run, and gives its exit code."""
    for path in paths:
        if label:
            print(f"\n{path.name}")
        code = gpu_runner(["plan", str(path.relative_to(repo("GPU_Runner", root)))], root)
        if code != 0:
            return code
    return 0


def discard(paths: list[Path], bundle: Path) -> None:
    """Remove the cards and the code bundle that a run made but will not use."""
    for path in paths:
        path.unlink(missing_ok=True)
    shutil.rmtree(bundle, ignore_errors=True)


def submit_cards(paths: list[Path], now: bool, root: Path | None = None) -> int:
    """`now` starts it from the bridge machine. Otherwise the cards are pushed for the bridge."""
    for path in paths:
        rel = str(path.relative_to(repo("GPU_Runner", root)))
        code = gpu_runner(["run", rel, "--follow"] if now else ["submit", rel], root)
        if code != 0:
            return code
    return 0


def job_result(job: str, root: Path | None = None) -> Path:
    return repo("GPU_Runner", root) / "results" / job


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
