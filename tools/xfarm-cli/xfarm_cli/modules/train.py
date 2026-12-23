"""xterra train: from a filled-in card to a named GPU job, with its finish time."""
import argparse
import importlib.util
import json
import re
import shutil
import sys
import time
from pathlib import Path

import yaml

from . import common as C

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
TASK_MODULE = "xterra_loco.mjlab.tasks.velocity.config.dhav1w"
# Measured on an idle A100 80 GB (job xterra_1032): seconds per iteration at each bot count. The card's
# est_hours is for one idle A100, and the runner slows it down for busy GPUs.
SECONDS_PER_ITERATION = {256: 1.3, 1024: 1.4, 4096: 1.86}
AUTO_BOTS_FOR_ESTIMATE = 4096
DEFAULT_ITERATIONS = 2000


def seconds_per_iteration(bots: int) -> float:
    """Straight lines between measured points; beyond them, time grows in step with the bots."""
    points = sorted(SECONDS_PER_ITERATION.items())
    if bots <= points[0][0]:
        return points[0][1]
    for (a, ta), (b, tb) in zip(points, points[1:]):
        if bots <= b:
            return ta + (tb - ta) * (bots - a) / (b - a)
    return points[-1][1] * bots / points[-1][0]


def estimate_hours(bots, iterations: int) -> float:
    n = AUTO_BOTS_FOR_ESTIMATE if bots == "auto" else int(bots)
    return max(0.01, round(iterations * seconds_per_iteration(n) / 3600, 2))      # the job check needs more than 0


def queue_wait_hours(board: dict | None, now: float) -> float:
    """Time until a new job could start: what's ahead in the queue, after the soonest running job ends."""
    jobs = (board or {}).get("jobs") or []
    left = []
    for j in jobs:
        if j.get("state") in ("running", "pending") and j.get("started") is not None and j.get("est_hours"):
            left.append(max(0.0, j["est_hours"] - (now - j["started"]) / 3600))
    queued = sum(float(j.get("est_hours") or 0) for j in jobs if j.get("state") == "queued")
    return round((min(left) if left and queued else 0.0) + queued, 2)


def finish_text(wait_h: float, run_h: float, now: float) -> str:
    done = time.strftime("%a %H:%M", time.localtime(now + (wait_h + run_h) * 3600))
    start = "starts as soon as it's picked up" if wait_h == 0 else f"about {wait_h:g} h in the queue"
    return f"{start}, then about {run_h:g} h of training. Final checkpoint and logs by about {done}."


NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def _exp_dir(name, root) -> Path:
    if not NAME_RE.match(str(name)):
        raise SystemExit(f"bad experiment name {name!r}: use a-z, 0-9, '-', '_' (max 40)")
    return C.repo("xfarm", root) / "experiments" / name


def make_bundle(exp: str, card: dict, root=None, also: str | None = None) -> str:
    """The experiment (and, for a pair, the second one), a config naming the task, and the wrapper.
    Runs on a server with no other setup."""
    src = _exp_dir(exp, root)
    name = f"train-{exp}-{C.stamp()}"
    folder = C.repo("GPU_Runner", root) / "release-src" / name
    shutil.copytree(src, folder / "experiments" / exp, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if also:
        shutil.copytree(_exp_dir(also, root), folder / "experiments" / also, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (folder / "config").mkdir()
    (folder / "config" / "xfarm.yaml").write_text(yaml.safe_dump({"train": {"task_id": TASK, "task_module": TASK_MODULE}}), encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("train_job.py"), folder / "train_job.py")
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    if size > C.MAX_BUNDLE_BYTES:
        shutil.rmtree(folder)
        raise SystemExit(f"The experiment folder is {size // 1024 // 1024} MB, and the limit for git is 50 MB.")
    return f"release-src/{name}"


def make_card(exp, code, card, bots, iterations, server, root=None, gpu_mode=None, pair=None, pair_label=None, gpus=1) -> dict:
    out = {"goal": f"Train {card.get('policy_name') or exp}" + (f" + {pair_label or pair}" if pair else ""), "submitter": C.SUBMITTER, "code": code,
           "command": f"python train_job.py {exp}", "est_hours": estimate_hours(bots, iterations), "bots": bots,
           **C.memory_fields(bots, root), "gpus": gpus, "cpus": 8, "server": server}
    if gpu_mode:       # only with gpus: 2, which only Rudra can give
        out["gpu_mode"] = gpu_mode
    if pair:
        out["command2"] = f"python train_job.py {pair}"
    return out


GPU_MODES = ("parallel", "pair")


def choose_gpus(a, card, server) -> tuple[int, str | None, str | None]:
    """On Rudra the person chooses how many of a node's two GPUs to reserve: one or both. Returns (gpus, mode, pair).

    One: nothing more to decide. Rudra's Slurm gives a job all of a node's memory, so the node's other GPU stays idle (no other
         Slurm job can start there). With both: both must be used, and the person says how: `parallel` (one training across
         both) or `pair` (two trainings side by side, `--pair OTHER`)."""
    gpus, mode, pair = getattr(a, "gpus", None), getattr(a, "gpu_mode", None), getattr(a, "pair", None)
    if gpus is None and (mode or pair):
        gpus = 2                                   # a mode or a partner only makes sense with both GPUs
    if gpus is not None and gpus not in (1, 2):
        raise SystemExit(f"--gpus: 1 or 2, not {gpus!r}")
    if gpus is None:
        if server != "rudra":
            return 1, None, None
        print("A Rudra node has 2 GPUs. Reserve one, or both?\n"
              "  1  one GPU. Rudra gives a job the whole node's memory, so the other GPU stays idle: no other job can start there.\n"
              "  2  both GPUs, and both will be used: one training across them (parallel) or two trainings side by side (pair).")
        if not sys.stdin.isatty():
            raise SystemExit("Choose with --gpus 1, or --gpus 2 with --gpu-mode parallel, or --gpus 2 --gpu-mode pair --pair OTHER_EXPERIMENT.")
        gpus = int(C.ask("How many GPUs", "2", ["1", "2"]))
    if gpus == 1:
        if mode or pair:
            raise SystemExit("--gpu-mode and --pair only apply with --gpus 2: with one GPU there is nothing to split")
        return 1, None, None
    if server not in ("rudra", "auto", None):
        raise SystemExit(f"--gpus 2 needs Rudra, which has two GPUs per node; {server} gives one GPU per job. Use --server rudra.")
    if pair and not mode:
        mode = "pair"
    if mode == "pair" and not pair:
        raise SystemExit("--gpu-mode pair needs --pair OTHER_EXPERIMENT: the second training that runs on the node's second GPU")
    if mode and mode not in GPU_MODES:
        raise SystemExit(f"--gpu-mode: {' or '.join(GPU_MODES)}, not {mode!r}")
    if pair and mode != "pair":
        raise SystemExit("--pair only goes with --gpu-mode pair")
    if not mode:
        if not sys.stdin.isatty():
            raise SystemExit("With both GPUs, say how they are used: --gpu-mode parallel (one training across both) "
                             "or --gpu-mode pair --pair OTHER_EXPERIMENT (two trainings side by side).")
        mode = C.ask("How should it use them? parallel = one training on both, pair = two trainings side by side", "pair", list(GPU_MODES))
        if mode == "pair":
            pair = C.ask("The second experiment, to run on the second GPU")
    if mode == "parallel" and not card.get("entry"):
        raise SystemExit("xfarm's built-in trainer runs on one GPU, so it cannot spread one training over two. Use "
                         "--gpu-mode pair --pair OTHER_EXPERIMENT, or give this experiment an `entry` script whose trainer "
                         "supports several GPUs (it is started with CUDA_VISIBLE_DEVICES=0,1 and XTERRA_NUM_GPUS=2).")
    return 2, mode, pair


def _card_problems(exp, root) -> list[str]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("xfarm_intake", C.repo("xfarm", root) / "xfarm" / "intake.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.validate_card(_exp_dir(exp, root))


def _load_card(exp, root) -> dict:
    return yaml.safe_load((_exp_dir(exp, root) / "train_card.yaml").read_text(encoding="utf-8")) or {}


def cmd_run(a, root=None) -> int:
    if not _exp_dir(a.exp, root).is_dir():
        raise SystemExit(f"No experiment called {a.exp}. Create it with: xterra train new {a.exp}")
    problems = _card_problems(a.exp, root)
    if problems:
        raise SystemExit("train_card.yaml isn't ready, so training won't start:\n  " + "\n  ".join(problems))
    card = _load_card(a.exp, root)
    resume = card.get("resume")
    if resume and not (_exp_dir(a.exp, root) / str(resume)).is_file():
        raise SystemExit(f"resume: no such checkpoint in the experiment folder: {resume}")
    server = C.check_server(a.server or card.get("gpu"))
    if a.bots is not None:     # the person's override wins over the card and the suggestion
        card["bots"] = C.parse_bots(a.bots)
    if a.iterations is not None:
        card["iterations"] = a.iterations
    bots = C.parse_bots(card.get("bots"))
    iterations = card.get("iterations")
    iterations = DEFAULT_ITERATIONS if iterations is None else int(iterations)
    if iterations < 1:
        raise SystemExit(f"--iterations: use a whole number above 0, not {iterations}")
    gpus, mode, pair = choose_gpus(a, card, server)
    if pair:
        if pair == a.exp:
            raise SystemExit("--pair needs a different experiment from the first one")
        if not _exp_dir(pair, root).is_dir():
            raise SystemExit(f"No experiment called {pair}. Create it with: xterra train new {pair}")
        other = _card_problems(pair, root)
        if other:
            raise SystemExit(f"{pair}'s train_card.yaml isn't ready, so the pair won't start:\n  " + "\n  ".join(other))
    code = make_bundle(a.exp, card, root, also=pair)
    folder = C.repo("GPU_Runner", root) / code
    (folder / "experiments" / a.exp / "train_card.yaml").write_text(yaml.safe_dump({**card, "bots": bots, "iterations": iterations}, sort_keys=False), encoding="utf-8")
    if pair:       # the partner trains with the same bots and iterations unless its own card says otherwise
        other_card = _load_card(pair, root)
        (folder / "experiments" / pair / "train_card.yaml").write_text(
            yaml.safe_dump({**other_card, "bots": C.parse_bots(other_card.get("bots") or bots), "iterations": int(other_card.get("iterations") or iterations)},
                           sort_keys=False), encoding="utf-8")
    label = (_load_card(pair, root).get("policy_name") or pair) if pair else None
    job_card = make_card(a.exp, code, card, bots, iterations, server, root, gpu_mode=mode, pair=pair, pair_label=label, gpus=gpus)
    if gpus == 2:
        how = f"two trainings side by side ({a.exp} on GPU 0, {pair} on GPU 1)" if mode == "pair" else "one training across both GPUs"
        print(f"This reserves both GPUs of a Rudra node and uses both: {how}.")
    elif server == "rudra":
        print("This reserves one GPU of a Rudra node. The node's other GPU stays idle: Rudra gives a job the whole node's memory.")
    path = C.write_card(code.split("/")[-1], job_card, root)
    failed = C.plan_cards([path], root)
    if failed:
        C.discard([path], folder)
        print("\nNot starting: the plan above says this can't run. Nothing was started or kept.")
        return failed
    board_path = C.repo("GPU_Runner", root) / "gpus.json"
    board = C.read_json(board_path) if board_path.exists() else None
    now = time.time()
    print("\n" + finish_text(queue_wait_hours(board, now), job_card["est_hours"], now))
    if a.plan_only:
        print("Plan only. Nothing was started.")
        return 0
    if not a.yes and C.ask("Start this? (y/n)", "y") != "y":
        C.discard([path], folder)
        print("Cancelled.")
        return 0
    return C.submit_cards([path], a.now, root)


def final_row(metrics: Path) -> dict:
    """The last iteration's main numbers from a run's metrics.jsonl."""
    rows = [json.loads(x) for x in metrics.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        return {}
    last = rows[-1]
    out = {"iterations": len(rows), "reward_total": round(sum(v for k, v in last.items() if k.startswith("reward/") and isinstance(v, (int, float))), 3)}
    for key in ("achieved/speed_mps", "achieved/cot", "achieved/tilt_deg", "explained_variance", "steps_per_s", "done_rate"):
        if isinstance(last.get(key), (int, float)):
            out[key] = round(last[key], 3)
    return out


def cmd_compare(a, root=None) -> int:
    table, missing = {}, []
    for job in a.jobs:
        found = sorted(C.job_result(job, root).rglob("metrics.jsonl"))
        pipes = {m.relative_to(C.job_result(job, root)).parts: m for m in found}
        labelled = {next((x[-1] for x in parts if x.startswith("pipe_")), ""): m for parts, m in pipes.items() if any(x.startswith("pipe_") for x in parts)}
        if labelled:                   # a pair job: one column per pipeline
            for tag, m in sorted(labelled.items()):
                table[f"{job}/{tag.removeprefix('pipe_')}"] = final_row(m)
        elif found:
            table[job] = final_row(found[0])
        else:
            missing.append(job)
    keys = sorted({k for r in table.values() for k in r})
    print(("metric".ljust(24)) + "".join(j.ljust(16) for j in table))
    for key in keys:
        print(key.ljust(24) + "".join(str(table[j].get(key, "-")).ljust(16) for j in table))
    for job in missing:
        print(f"{job}: no metrics.jsonl. Run: git -C {C.repo('GPU_Runner', root)} pull")
    return 1 if missing and not table else 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="xterra train", description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("new", help="create an experiment and its train_card.yaml")
    p.add_argument("exp")
    p.add_argument("--from", dest="base")
    p = sub.add_parser("card", help="is the card complete?")
    p.add_argument("exp")
    p = sub.add_parser("terrains", help="the terrains it trains on, and the bots on each")
    p.add_argument("exp")
    p = sub.add_parser("run", help="plan and start training")
    p.add_argument("exp")
    p.add_argument("--bots", help="auto, or a number. Overrides the card")
    p.add_argument("--iterations", type=int)
    p.add_argument("--server")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--now", action="store_true", help="start from the bridge machine, instead of pushing")
    p.add_argument("--gpus", type=int, choices=(1, 2), help="on Rudra: reserve 1 GPU or both GPUs of a node. Asked if you leave it out")
    p.add_argument("--gpu-mode", choices=GPU_MODES, help="with --gpus 2: parallel = one training across both, pair = two trainings side by side")
    p.add_argument("--pair", metavar="EXPERIMENT", help="with --gpu-mode pair: the second training, on the node's second GPU")
    p = sub.add_parser("compare", help="compare finished runs")
    p.add_argument("jobs", nargs="+")
    a = ap.parse_args(argv)
    if a.action in ("card", "terrains") and not _exp_dir(a.exp, None).is_dir():
        raise SystemExit(f"No experiment called {a.exp}. Create it with: xterra train new {a.exp}")
    if a.action == "terrains" and importlib.util.find_spec("mjlab") is None:
        raise SystemExit("`train terrains` needs mjlab, which this Python doesn't have. Install the version dark pins:\n"
                         f"  {sys.executable} -m pip install mjlab==1.5.3")
    if a.action in ("new", "card", "terrains"):
        args = ["xfarm", a.action, a.exp] + (["--from", a.base] if getattr(a, "base", None) else [])
        return C.run_tool(["xfarm", "environments"], args, cwd=C.repo("xfarm"))
    return {"run": cmd_run, "compare": cmd_compare}[a.action](a)
