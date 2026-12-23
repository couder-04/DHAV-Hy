"""xterra ship collisions: how long the robot's own parts touch each other, from MuJoCo contacts in envsuite.

dark's evaluator (used by `ship check`) doesn't report this, but envsuite's does: every simulation step it asks
MuJoCo whether two robot bodies touch (self-collision) and whether two different legs do (leg-collision, which
the farm scores as a penalty). This command only reports. It never blocks `ship check`, `generate` or `push`.
"""
import argparse
import json
import tempfile
from pathlib import Path

from . import common as C

DEFAULT_ENVS = ("terrain_sweep_flat", "top_speed_fine", "turn_at_speed")      # scenarios where legs get close; short on a laptop


def summarise(results: dict) -> dict:
    """Seconds of self-collision (summed over every command point) and of leg-collision, per scenario and in total."""
    rows = {}
    for name, sc in (results.get("scenarios") or {}).items():
        self_s = sum(float(p.get("self_collision_s") or 0.0) for row in sc.get("points") or [] for p in row)
        rows[name] = {"self_s": round(self_s, 3), "leg_s": float(sc.get("leg_collision_s") or 0.0),
                      "leg_steps": int(sc.get("leg_collision_steps") or 0), "fell": bool(sc.get("fell"))}
    return {"scenarios": rows, "self_s": round(sum(r["self_s"] for r in rows.values()), 3),
            "leg_s": round(sum(r["leg_s"] for r in rows.values()), 3)}


def render(summary: dict) -> str:
    lines = [f"{'scenario':24s} {'self-collision s':>17s} {'leg-collision s':>16s}"]
    for name, r in summary["scenarios"].items():
        lines.append(f"{name:24s} {r['self_s']:>17.3f} {r['leg_s']:>16.3f}")
    lines.append(f"{'total':24s} {summary['self_s']:>17.3f} {summary['leg_s']:>16.3f}")
    lines.append("")
    if summary["self_s"] or summary["leg_s"]:
        lines.append("The robot's parts touched each other. This is a report only: it does not block ship check, generate or push. "
                     "The farm score already takes 0.5 off a scenario for a full second of leg-collision.")
    else:
        lines.append("No part of the robot touched another in these scenarios. This is a report only.")
    return "\n".join(lines)


def measure(policy_folder, farm="farm_base", envs=DEFAULT_ENVS, root=None) -> dict:
    """Run the scenarios here and sum the collision seconds. Raises SystemExit with a plain message when it can't."""
    folder = Path(policy_folder)
    policy, deploy = folder / "final.pt", folder / "deploy.yaml"
    for path in (policy, deploy):
        if not path.is_file():
            raise SystemExit(f"{path} is missing. Give --policy a folder with final.pt and deploy.yaml.")
    farms = C.farm_names(root)
    if farm not in farms:
        raise SystemExit(f"Unknown farm {farm}. Choose from: {', '.join(farms)}")
    known = C.env_names(farm, root)
    envs = [e.strip() for e in (envs.split(",") if isinstance(envs, str) else envs) if e.strip()]
    unknown = sorted(set(envs) - set(known))
    if unknown:
        raise SystemExit(f"{farm} has no {unknown}. It has: {', '.join(known)}")
    with tempfile.TemporaryDirectory() as tmp:
        code = C.run_tool(["environments"], ["envsuite", "run", "--policy", str(policy), "--deploy", str(deploy), "--farm", farm,
                                             "--scenarios", ",".join(envs), "--episodes", "1", "--no-video", "--no-step-logs", "--plots", "none",
                                             "--out", tmp], root, cwd=tmp)      # MuJoCo writes MUJOCO_LOG.TXT into the folder it runs from
        found = Path(tmp) / "results.json"
        if code != 0 or not found.is_file():
            raise SystemExit("The simulation didn't finish, so there is no collision report (this is not a verdict on the policy).")
        return summarise(json.loads(found.read_text(encoding="utf-8")))


def flag_text(summary: dict) -> str | None:
    """A loud line when any part of the robot touched another, else None. It informs; it never blocks."""
    if not (summary["self_s"] or summary["leg_s"]):
        return None
    worst = max(summary["scenarios"].items(), key=lambda kv: kv[1]["self_s"])
    return (f"FLAG: parts of the robot touched each other for {summary['self_s']:g} s in total ({summary['leg_s']:g} s leg-to-leg); "
            f"most in {worst[0]} ({worst[1]['self_s']:g} s). Nothing is blocked. Details: xterra ship collisions --policy FOLDER")


def cmd_collisions(a, root=None) -> int:
    summary = measure(a.policy, a.farm, a.envs, root)
    print("\n" + render(summary))
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="xterra ship collisions", description=__doc__)
    ap.add_argument("--policy", required=True, help="a folder with final.pt and deploy.yaml")
    ap.add_argument("--farm", default="farm_base")
    ap.add_argument("--envs", default=",".join(DEFAULT_ENVS), help="comma-separated scenarios")
    return cmd_collisions(ap.parse_args(argv))
