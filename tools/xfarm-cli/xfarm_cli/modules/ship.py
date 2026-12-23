"""xterra ship: check a named policy with dark, replace dark/submission, commit, and ask before pushing."""
import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from . import common as C
from .ship_check import FILES

CHECK_HOURS = 1.0       # rough until runs are measured
CHECK_CORES = 8


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _dirty(repo) -> list[str]:
    lines = _git(repo, "status", "--porcelain").stdout.splitlines()
    return [x[3:] for x in lines if not x.endswith(".DS_Store")]


def policy_folder(a, root=None) -> Path:
    """The person names the policy: a finished job, or a folder holding its files."""
    folder = C.job_result(a.job, root) / "out" / "export" if a.job else Path(a.policy or C.ask("Folder with final.pt, final_weights.pt, deploy.yaml, agent.yaml"))
    missing = [n for n in FILES if not (folder / n).is_file()]
    if missing:
        raise SystemExit(f"{folder} is missing: {', '.join(missing)}")
    return folder


def leaderboard(root=None, top=10) -> list[dict]:
    path = C.repo("benchmarks", root) / "LEADERBOARD.csv"
    return list(csv.DictReader(path.open(newline="")))[:top] if path.is_file() else []


def show_leaderboard(root=None) -> None:
    rows = leaderboard(root)
    if not rows:
        print("No leaderboard yet.")
    for r in rows:
        print(f"  {r.get('rank', ''):>3} {r.get('farm', ''):14} {r.get('run_id', '')[:40]:40} score {r.get('score', '')} gate {r.get('gate', '')}")


def cmd_check(a, root=None) -> int:
    dark = C.repo("dark", root)
    changed = _dirty(dark)
    if changed:
        raise SystemExit(f"dark has uncommitted changes ({', '.join(changed[:5])}). Commit or discard them, so the check matches what gets submitted.")
    server = C.check_server(a.server)
    folder = policy_folder(a, root)
    problem = verify_torchscript(folder / "final.pt")
    if problem:      # an hour of server time is too much to spend finding this out
        raise SystemExit(f"{problem}, so the check was not submitted.")
    name = f"ship-{C.stamp()}"
    files = {n: folder / n for n in FILES}
    files["ship_check.py"] = Path(__file__).with_name("ship_check.py")
    code = C.bundle_files(name, files, root)
    card = {"goal": "Strict check with dark before submitting", "submitter": C.SUBMITTER, "code": code, "command": "python ship_check.py",
            "est_hours": CHECK_HOURS, "gpus": 0, "cpus": CHECK_CORES, "server": server}
    path = C.write_card(name, card, root)
    commit = _git(dark, "rev-parse", "--short", "HEAD").stdout.strip()
    print(f"Checking with dark at {commit}. The servers need that commit: gpu-runner install-server --code-only")
    return C.submit_cards([path], a.now, root)


def verify_torchscript(path: Path) -> str | None:
    """A problem with final.pt, or None. dark does not import code, so it must be TorchScript."""
    import zipfile
    if not zipfile.is_zipfile(path):
        return "final.pt is not a TorchScript file"
    names = zipfile.ZipFile(path).namelist()
    return None if any("/code/" in n for n in names) else "final.pt holds no TorchScript code. It looks like a raw checkpoint"


def model_card(folder: Path, summary: str) -> str:
    own = folder / "MODEL_CARD.md"
    if own.is_file():
        return own.read_text(encoding="utf-8")
    return f"# Model card\n\n{summary}\n"


def cmd_generate(a, root=None) -> int:
    dark = C.repo("dark", root)
    changed = _dirty(dark)
    if changed:
        raise SystemExit(f"dark has uncommitted changes ({', '.join(changed[:5])}). Nothing was replaced.")
    report_path = C.job_result(a.check, root) / "out" / "ship_report.json"
    if not report_path.is_file():
        raise SystemExit(f"No check results for {a.check}. Run the check first: xterra ship check. Then: git -C {C.repo('GPU_Runner', root)} pull")
    report = C.read_json(report_path)
    if not report.get("pass"):
        raise SystemExit("The check did not pass, so nothing was generated:\n  " + "\n  ".join(report.get("fell", [])[:10]))
    folder = policy_folder(a, root)
    problem = verify_torchscript(folder / "final.pt")
    if problem:
        raise SystemExit(problem)
    if report.get("policy_sha256") != hashlib.sha256((folder / "final.pt").read_bytes()).hexdigest():
        raise SystemExit(f"{a.check} checked a different final.pt from the one in {folder}, so nothing was generated. Check this policy first.")
    print(f"The check passed: {report['runs']} runs with no falls, top speed {report.get('max_vx')} m/s.")
    print(report["self_collision"] + ".")
    if not getattr(a, "no_collisions", True):       # off when the flag is missing, so older callers and tests don't run a simulation
        print("Checking self-collision in MuJoCo (about a minute)...", flush=True)
        try:
            from .collisions import flag_text, measure
            flag = flag_text(measure(folder, root=root))
            print(flag or "No part of the robot touched another in the 3 collision scenarios.")
        except SystemExit as e:        # a failed report must never stop the generate
            print(f"Collision report skipped: {e}")
    if folder.resolve() == (dark / "submission").resolve():
        print(f"{folder} is already dark's submission folder, so there is nothing to replace or commit. "
              "The check passed for exactly these files.")
        return 0
    if not a.yes and C.ask(f"Replace the files in {dark / 'submission'}? (y/n)", "n") != "y":
        print("Nothing changed.")
        return 0
    sub = dark / "submission"
    for name in FILES:
        shutil.copyfile(folder / name, sub / name)
    (sub / "MODEL_CARD.md").write_text(model_card(folder, f"Passed dark's evaluation with no falls. Top speed {report.get('max_vx')} m/s."), encoding="utf-8")
    if not a.no_verify:
        check = subprocess.run([sys.executable, "scripts/export_final.py", "--check", "submission/final.pt"], cwd=dark, capture_output=True, text=True)
        if check.returncode != 0:
            _git(dark, "checkout", "--", "submission")
            raise SystemExit(f"dark's export_final.py --check failed, so submission/ was put back:\n{check.stderr[-500:]}")
    _git(dark, "add", "submission")
    done = _git(dark, "commit", "-q", "-m", a.message or "Update the submission")
    if done.returncode != 0:
        print(f"Nothing to commit: {done.stdout.strip() or done.stderr.strip()}")
        return 0
    print("Committed in dark. Not pushed.")
    print("Before submitting: if the architecture changed, its code belongs in this commit too, and deploy.yaml's velocity limits must match training.")
    return ask_push(a, root)


def ask_push(a, root=None) -> int:
    dark = C.repo("dark", root)
    answer = "y" if getattr(a, "yes_push", False) else C.ask("Push to dark now? (y/n)", "n")
    if answer != "y":
        print(f"Not pushed. When you're ready: xterra ship push")
        return 0
    pushed = _git(dark, "push")
    if pushed.returncode != 0:
        raise SystemExit(f"Push failed: {pushed.stderr.strip()}")
    print("Pushed. Next, the Checkpoint workflow copies it to the IIT fork:")
    print("  Dry run:  gh workflow run checkpoint.yml -R energy-dust/dark -f dry_run=true")
    print('  Real run: gh workflow run checkpoint.yml -R energy-dust/dark -f message="Update solution"')
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="xterra ship", description=__doc__)
    sub = ap.add_subparsers(dest="action")
    sub.add_parser("board", help="show the leaderboard")
    p = sub.add_parser("check", help="strict check with dark, on a server's CPU")
    p.add_argument("--job", help="a finished training job")
    p.add_argument("--policy", help="or a folder with the policy's files")
    p.add_argument("--server")
    p.add_argument("--now", action="store_true", help="start from the bridge machine, instead of pushing")
    p = sub.add_parser("generate", help="after a passed check: replace dark/submission and commit")
    p.add_argument("--check", required=True, help="the check's job")
    p.add_argument("--job")
    p.add_argument("--policy")
    p.add_argument("--message")
    p.add_argument("--yes", action="store_true", help="skip the question before replacing files; never skips the push question")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-collisions", action="store_true", help="skip the self-collision flag (saves about a minute)")
    sub.add_parser("push", help="push dark, after asking")
    sub.add_parser("collisions", help="report self- and leg-collision time in MuJoCo (never blocks anything)", add_help=False)
    if argv and argv[0] == "collisions":
        from .collisions import main as collisions_main
        return collisions_main(argv[1:])
    a = ap.parse_args(argv or ["board"])
    if a.action == "board":
        show_leaderboard()
        print("\nName the policy to ship: xterra ship check --job xterra_#### (or --policy FOLDER)")
        return 0
    return {"check": cmd_check, "generate": cmd_generate, "push": ask_push}[a.action](a)
