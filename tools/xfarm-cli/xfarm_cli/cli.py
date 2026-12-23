"""xterra: one command for testing, training, simulating and shipping policies."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from .doctor import run_doctor

ROOT = Path(__file__).resolve().parent.parent
# Name, what it does, and the build step that adds it.
MODULES = (
    ("test", "score a policy on a farm", None),
    ("train", "train a policy on the GPU servers", None),
    ("simulate", "smoke test, then run a policy on the Pi with the gamepad", None),
    ("ship", "check a policy with dark, then prepare the submission", None),
    ("gpu_bench", "free GPUs, running and queued jobs", None),
    ("cpu_bench", "free CPU cores, running and queued CPU jobs", None),
)
PASSTHROUGH = ("gpu_bench", "cpu_bench", "farm", "test", "train", "ship", "simulate")
OTHER = (("farm", "add environments and scoring, make releases", None),)


def not_built(name: str, step: str) -> int:
    print(f"`xterra {name}` is not built yet. It arrives in {step} of the build plan.")
    return 2


def cmd_doctor() -> int:
    checks = run_doctor(ROOT)
    for c in checks:
        print(f"{'ok  ' if c.ok else 'FAIL'}  {c.name}" + (f"  (warning: {c.warning})" if c.warning else ""))
        if c.fix and (not c.ok or c.warning):
            print(f"      fix: {c.fix}")
    failed = sum(not c.ok for c in checks)
    print("All good." if not failed else f"{failed} to fix.")
    return 1 if failed else 0


def cmd_bench(name: str, args: list[str]) -> int:
    """Uses GPU_Runner from next to this repo, without installing it."""
    runner = ROOT.parent / "GPU_Runner"
    if not (runner / "gpu_runner").is_dir():
        print(f"GPU_Runner with gpu_runner/ isn't at {runner}. Run: git -C {runner} pull, or python bootstrap.py")
        return 1
    env = dict(os.environ, PYTHONPATH=str(runner))
    return subprocess.call([sys.executable, "-m", "gpu_runner.cli", name, *args], env=env, cwd=runner)


def cmd_farm(args: list[str]) -> int:
    envs = ROOT.parent / "environments"
    if not (envs / "envsuite" / "farms.py").is_file():
        print(f"environments with farms isn't at {envs}. Run: git -C {envs} pull, or python bootstrap.py")
        return 1
    env = dict(os.environ, PYTHONPATH=str(envs))
    return subprocess.call([sys.executable, "-m", "envsuite", "farm", *(args or ["list"])], env=env, cwd=envs)


def run(name: str, extra: list[str] | None = None) -> int:
    if name == "doctor":
        return cmd_doctor()
    if name == "farm":
        return cmd_farm(extra or [])
    if name == "train":
        from .modules.train import main as train_main
        return train_main(extra or ["--help"])
    if name == "ship":
        from .modules.ship import main as ship_main
        return ship_main(extra or [])
    if name == "simulate":
        from .modules.simulate import main as simulate_main
        return simulate_main(extra or [])
    if name == "test":
        from .modules.test import main as test_main
        return test_main(extra or [])
    if name in ("gpu_bench", "cpu_bench"):
        return cmd_bench(name, extra or [])
    for module, _, step in MODULES + OTHER:
        if module == name:
            return not_built(name, step)
    raise ValueError(name)


def menu() -> int:
    print("xterra")
    for i, (name, about, _) in enumerate(MODULES, 1):
        print(f"  {i}. {name:10s} {about}")
    while True:
        try:
            choice = input("Choose a number, or q to quit: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return 0
        if choice == "q":
            return 0
        if choice.isdigit() and 1 <= int(choice) <= len(MODULES):
            return run(MODULES[int(choice) - 1][0])
        print(f"Choose 1 to {len(MODULES)}, or q.")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return menu()
    ap = argparse.ArgumentParser(prog="xterra", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check repos, tools and GitHub access")
    for name, about, _ in MODULES + OTHER:
        sub.add_parser(name, help=about, add_help=name not in PASSTHROUGH)
    args, extra = ap.parse_known_args(argv)
    if extra and args.cmd not in PASSTHROUGH:
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    return run(args.cmd, extra)


if __name__ == "__main__":
    sys.exit(main())
