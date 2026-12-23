"""Runs on a server's CPU. Checks a policy using only what is in dark: its scripts, robot and evaluator."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

FILES = ("final.pt", "final_weights.pt", "deploy.yaml", "agent.yaml")


def summarise(run_csvs: dict[str, Path]) -> dict:
    """Falls and top speed from dark's runs.csv files."""
    report = {"runs": 0, "falls": 0, "fell": [], "max_vx": None, "passes": {}}
    for name, path in run_csvs.items():
        rows = list(csv.DictReader(path.open(newline=""))) if path.is_file() else []
        fell = [r for r in rows if str(r.get("fell")).strip().lower() in ("true", "1")]
        report["runs"] += len(rows)
        report["falls"] += len(fell)
        report["passes"][name] = {"runs": len(rows), "falls": len(fell)}
        report["fell"] += [f"{name}: {r.get('terrain')} {r.get('axis')} vx={r.get('cmd_vx')} vy={r.get('cmd_vy')} wz={r.get('cmd_wz')}" for r in fell]
        speeds = [float(r["vx_mean"]) for r in rows if r.get("vx_mean") not in (None, "") and r not in fell]
        if speeds:
            report["max_vx"] = max(report["max_vx"] or 0.0, max(speeds))
        if not rows:
            report["passes"][name]["missing"] = True
    report["pass"] = report["runs"] > 0 and report["falls"] == 0 and not any(p.get("missing") for p in report["passes"].values())
    report["self_collision"] = "dark's evaluator does not report self-collision, so this check cannot judge it"
    return report


def main() -> int:
    out = Path(os.environ["XTERRA_OUT"])
    tools = Path(os.environ["HOME"]) / "IITM15" / "xterra" / "tools"
    work = Path(os.environ["TMPDIR"]) / "dark"
    shutil.copytree(tools / "src" / "dark", work, ignore=shutil.ignore_patterns("logs", "analysis", "*.mp4"))
    for name in FILES:
        shutil.copyfile(name, work / "submission" / name)
    env = dict(os.environ, PY=sys.executable, TERRAIN="1", OUT=str(out / "dark_eval"), PYTHONPATH=str(work))
    print("[ship] dark's evaluation, with the terrain pass", flush=True)
    code = subprocess.call(["bash", "scripts/eval_hs_dhav1w.sh", "submission/final.pt"], cwd=work, env=env)
    print("[ship] dark's evaluator with a 10 kg payload", flush=True)
    payload = subprocess.call([sys.executable, "scripts/eval_policy_dhav1w.py", "--policy", "submission/final.pt", "--terrain", "flat",
                               "--axes", "forward", "--payload-kg", "10", "--duration", "8", "--transient", "2.5",
                               "--out", str(out / "dark_eval" / "payload")], cwd=work, env=env)
    report = summarise({p: out / "dark_eval" / p / "runs.csv" for p in ("flat", "terrain", "payload")})
    report["exit_codes"] = {"eval": code, "payload": payload}
    report["policy_sha256"] = hashlib.sha256(Path("final.pt").read_bytes()).hexdigest()     # ties the pass to this policy
    report["pass"] = report["pass"] and code == 0 and payload == 0
    (out / "ship_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"[ship] {'PASS' if report['pass'] else 'FAIL'}: {report['falls']} falls in {report['runs']} runs, top speed {report['max_vx']}", flush=True)
    return 0 if report["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
