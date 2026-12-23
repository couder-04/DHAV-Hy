"""Make N private kernel folders for parallel Kaggle CPU sessions, one per session number.

    python -m kaggle.make_sessions --sessions 4 --episodes 300 --cmd-mode driver --out <dir>
    then, per folder (each needs the user's OK, then Secrets attached in the editor):
    kaggle kernels push -p <dir>/s0

Each folder holds run.py with JOB set (mode collect, its session number, episodes, cmd mode) and its own
kernel id pulsar-s2-collect-s<k>, private. Seeds never overlap: session s, chunk k uses 7000 + 1000 s + k.
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--cmd-mode", required=True, choices=["independent", "uniform", "driver"])
    ap.add_argument("--first", type=int, default=0, help="first session number (next batch: 4, 8, ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--falltest", action="store_true",
                    help="instead: one fall-test kernel per command mode (all 3 modes, --episodes per arm, same seed)")
    a = ap.parse_args()
    src = (HERE / "run.py").read_text()
    meta = json.loads((HERE / "kernel-metadata.json").read_text())
    if a.falltest:
        for mode in ("independent", "uniform", "driver"):
            job = src
            for key, val in (("mode", '"falltest"'), ("episodes", str(a.episodes)), ("cmd_modes", f'["{mode}"]')):
                job, n = re.subn(rf'^(\s*"{key}":\s*)[^\n]+?,(\s*#)', rf"\g<1>{val},\g<2>", job, count=1, flags=re.M)
                if n != 1:
                    raise SystemExit(f"JOB key {key} not found in run.py")
            d = Path(a.out) / f"falltest_{mode}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "run.py").write_text(job)
            m = dict(meta, id=f"jayinakshavyas/pulsar-s2-falltest-{mode}", title=f"pulsar-s2-falltest-{mode}",
                     is_private=True)
            (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n")
            print(f"{d}: falltest, cmd {mode}, {a.episodes} episodes per arm, id {m['id']} (private)")
        return
    for s in range(a.first, a.first + a.sessions):
        job = src
        for key, val in (("mode", '"collect"'), ("episodes", str(a.episodes)), ("session", str(s)),
                         ("cmd_mode", f'"{a.cmd_mode}"')):
            job, n = re.subn(rf'^(\s*"{key}":\s*)[^,]+,', rf"\g<1>{val},", job, count=1, flags=re.M)
            if n != 1:
                raise SystemExit(f"JOB key {key} not found in run.py")
        d = Path(a.out) / f"s{s}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.py").write_text(job)
        m = dict(meta, id=f"{meta['id']}-s{s}", title=f"{meta['title']}-s{s}", is_private=True)
        (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n")
        print(f"{d}: session {s}, {a.episodes} episodes, cmd {a.cmd_mode}, id {m['id']} (private)")


if __name__ == "__main__":
    main()
