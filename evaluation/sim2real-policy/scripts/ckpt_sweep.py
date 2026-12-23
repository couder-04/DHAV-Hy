#!/usr/bin/env python3
"""Phase 2 + gate score for several intermediate phase-1 checkpoints of one run (late-training drift makes the final
checkpoint worse than a middle one in every long run so far).

    python scripts/ckpt_sweep.py --phase1_dir logs/.../<run> --iters 600 700 900 1000 --spec autoloop/cands/<run>/spec.json --name e1
Writes autoloop/cands/<name>_it<N>/ (final.pt, gate/) and a summary table autoloop/sweep_<name>.md.
"""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "bin" / "python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1_dir", required=True); ap.add_argument("--iters", type=int, nargs="+", required=True)
    ap.add_argument("--spec", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--phase2_iters", type=int, default=300)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    env = dict(os.environ); env.update({k: str(v) for k, v in spec["env"].items()})
    rows = []
    for n in a.iters:
        ck = Path(a.phase1_dir) / f"model_{n}.pt"
        cdir = ROOT / "autoloop" / "cands" / f"{a.name}_it{n}"; cdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.spec, cdir / "spec.json")
        if not ck.exists():
            rows.append((n, "missing checkpoint")); continue
        with open(cdir / "phase2.log", "w") as f:
            subprocess.run([PY, "scripts/train_rma9_phase2.py", "--phase1", str(ck), "--task", "xTerra-Mjlab-Velocity-RMA9-Dhav1w",
                            "--iters", str(a.phase2_iters), "--num-envs", "512", "--out", str(cdir)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        with open(cdir / "gate.log", "w") as f:
            subprocess.run([PY, "scripts/gate_score.py", "--policy", str(cdir / "final.pt"), "--out", str(cdir / "gate"), "--workers", "5"],
                           cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        try:
            j = json.loads((cdir / "gate" / "gate.json").read_text()); S, R = j["summary"], j["results"]
            tr = 0
            for r in R:
                if r["group"] in ("lat", "yaw") and not r["reasons"]:
                    k, key = (1, "vy") if r["group"] == "lat" else (2, "wz")
                    c, v = r["cmd"][k], r.get(key, 0.0)
                    tr += int(c * v > 0 and abs(v) >= 0.5 * abs(c))
            rows.append((n, f"gate_fails={S['gate_fails']}/{S['n_cases']} tracked={tr}/10 failed={[x[0] for x in S['failed']]}"))
        except Exception as e:
            rows.append((n, f"scoring failed: {e}"))
        (ROOT / "autoloop" / f"sweep_{a.name}.md").write_text("\n".join(f"- iteration {i}: {t}" for i, t in rows) + "\n")
        print(f"it{n}: {rows[-1][1]}", flush=True)


if __name__ == "__main__":
    main()
