"""xterra test: a many-bot GPU screen, then reference scoring on CPU, for a policy on a farm."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import common as C

CPU_CORES = 16
HOURS_FULL_FARM_16_CORES = 1.0      # rough until runs are measured


def _pick_envs(farm: str, given: str | None, root) -> list[str]:
    known = C.env_names(farm, root)
    asked = given is None
    if asked:
        print(f"Available environments in {farm} ({len(known)}):")
        for i, name in enumerate(known, 1):
            print(f"  {i:2d}. {name}")
    while True:
        text = C.ask("Environments (names or numbers, comma-separated, or all)", "all") if asked else given
        if text.strip() == "all":
            return known
        chosen = [known[int(e) - 1] if e.strip().isdigit() and 1 <= int(e) <= len(known) else e.strip()
                  for e in text.split(",") if e.strip()]
        chosen = list(dict.fromkeys(chosen))      # a name typed twice runs once
        unknown = sorted(set(chosen) - set(known))
        if not unknown:
            return chosen
        message = f"{farm} has no {unknown}. It has: {', '.join(known)}"
        if not asked:
            raise SystemExit(message)
        print(message)


def make_cards(name, code, farm, envs, bots, split, server, screen, root=None) -> list[dict]:
    joined = ",".join(envs)
    cards = []
    if screen:
        command = (f"python -m envsuite screen --policy final.pt --deploy deploy.yaml --farm {farm} --scenarios {joined} "
                   f"--bots ${{XTERRA_BOTS:-{bots}}} --out $XTERRA_OUT/screen")
        if split:
            command += f" --split '{json.dumps(split)}'"
        cards.append((f"{name}-screen", {"goal": f"GPU screen on {farm}", "submitter": C.SUBMITTER, "code": code, "command": command,
                                         "est_hours": 0.3, "bots": bots, **C.memory_fields(bots, root), "gpus": 1, "cpus": 4, "server": server}))
    after = {"after": f"jobs/{name}-screen.yaml"} if screen else {}
    hours = round(max(0.1, HOURS_FULL_FARM_16_CORES * len(envs) / 23), 2)
    command = (f"python -m envsuite run --policy final.pt --deploy deploy.yaml --farm {farm} --scenarios {joined} --no-video "
               f"--workers {CPU_CORES} --plots first --out $XTERRA_OUT/reference")
    cards.append((f"{name}-score", {"goal": f"Reference score on {farm}", "submitter": C.SUBMITTER, "code": code, "command": command,
                                    "est_hours": hours, "gpus": 0, "cpus": CPU_CORES, "server": server, **after}))
    return cards


def cmd_run(a, root=None) -> int:
    policy = Path(a.policy or C.ask("Policy file (final.pt)"))
    if not policy.is_file():
        raise SystemExit(f"No such policy file: {policy}")
    deploy = Path(a.deploy) if a.deploy else policy.parent / "deploy.yaml"
    if not deploy.is_file():
        raise SystemExit(f"No deploy.yaml next to the policy. Give it with --deploy. Looked at: {deploy}")
    farms = C.farm_names(root)
    farm = a.farm or C.ask("Farm", "farm_base", farms)
    if farm not in farms:
        raise SystemExit(f"Unknown farm {farm}. Choose from: {', '.join(farms)}")
    envs = _pick_envs(farm, a.envs, root)
    if not envs:
        raise SystemExit(f"{farm} has no environments yet.")
    split = C.parse_split(a.split, envs)
    bots = C.parse_bots(a.bots)
    server = C.check_server(a.server)
    name = f"test-{policy.stem}-{C.stamp()}"
    code = C.bundle_files(name, {"final.pt": policy, "deploy.yaml": deploy}, root)
    cards = make_cards(name, code, farm, envs, bots, split, server, not a.no_screen, root)
    paths = [C.write_card(n, card, root) for n, card in cards]
    failed = C.plan_cards(paths, root, label=True)
    if failed:
        C.discard(paths, C.repo("GPU_Runner", root) / code)
        print("\nNot starting: the plan above says this can't run. Nothing was started or kept.")
        return failed
    if a.plan_only:
        print("\nPlan only. Nothing was started.")
        return 0
    if not a.yes and C.ask("\nStart this? (y/n)", "y") != "y":
        C.discard(paths, C.repo("GPU_Runner", root) / code)
        print("Cancelled.")
        return 0
    return C.submit_cards(paths, a.now, root)


def cmd_video(a, root=None) -> int:
    """Film chosen environments of a finished test. Rendering needs a GPU, even for CPU-scored runs."""
    code_dir = C.repo("GPU_Runner", root) / "release-src" / a.code
    if not (code_dir / "final.pt").is_file():
        raise SystemExit(f"No policy at {code_dir}. Give the bundle's name, like test-final-20261107-120000.")
    farms = C.farm_names(root)
    if a.farm not in farms:
        raise SystemExit(f"Unknown farm {a.farm}. Choose from: {', '.join(farms)}")
    a.envs = ",".join(_pick_envs(a.farm, a.envs, root))
    a.server = C.check_server(a.server)
    command = (f"python -m envsuite run --policy final.pt --deploy deploy.yaml --farm {a.farm} --scenarios {a.envs} "
               f"--video-scenarios {a.envs} --episodes 1 --no-step-logs --plots none --out $XTERRA_OUT/video")
    card = {"goal": f"Videos on {a.farm}: {a.envs}", "submitter": C.SUBMITTER, "code": f"release-src/{a.code}",
            "command": command, "est_hours": 0.2, "est_vram_gib": 1, "gpus": 1, "cpus": 4, "server": a.server or "auto"}
    path = C.write_card(f"{a.code}-video-{C.stamp()}", card, root)
    code = C.submit_cards([path], a.now, root)
    if code == 0:
        print("Videos are not copied into git. When the job is done they stay on the server, in ~/IITM15/xterra/<job>/out/video/. "
              "The job's number is in: xterra gpu_bench. The scores come back through git as usual.")
    return code


def publish_args(job: str, experiment: str, root=None) -> list[str]:
    return ["xfarm_cli.modules.publish_run", str(C.job_result(job, root) / "out" / "reference" / "results.json"),
            str(C.repo("benchmarks", root)), experiment, job]


def cmd_publish(a, root=None) -> int:
    path = C.job_result(a.job, root) / "out" / "reference" / "results.json"
    if not path.is_file():
        raise SystemExit(f"No reference results for {a.job} at {path}. Run: git -C {C.repo('GPU_Runner', root)} pull")
    code = subprocess.call([sys.executable, "-m", *publish_args(a.job, a.experiment, root)],
                           env={**os.environ, "PYTHONPATH": os.pathsep.join([str(C.repo("xfarm", root)), str(C.ROOT)])})
    if code == 0:
        print(f"Committed in benchmarks, not pushed. To publish it: git -C {C.repo('benchmarks', root)} push")
    return code


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="xterra test", description=__doc__)
    sub = ap.add_subparsers(dest="action")
    p = sub.add_parser("run")
    p.add_argument("--policy")
    p.add_argument("--deploy")
    p.add_argument("--farm")
    p.add_argument("--envs", help="comma-separated, or all")
    p.add_argument("--bots", help="auto (default), or a number")
    p.add_argument("--split", help='JSON: bots per environment, e.g. {"course_flat": 0.5, "course_grass": 0.5}')
    p.add_argument("--server")
    p.add_argument("--no-screen", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--now", action="store_true", help="start from the bridge machine, instead of pushing")
    p = sub.add_parser("video")
    p.add_argument("code", help="the test's bundle name")
    p.add_argument("--farm", required=True)
    p.add_argument("--envs", required=True)
    p.add_argument("--server")
    p.add_argument("--now", action="store_true")
    p = sub.add_parser("publish")
    p.add_argument("job")
    p.add_argument("--experiment", required=True)
    args = ap.parse_args(["run", *argv] if not argv or argv[0] not in ("run", "video", "publish") else argv)
    return {"run": cmd_run, "video": cmd_video, "publish": cmd_publish}[args.action](args)
