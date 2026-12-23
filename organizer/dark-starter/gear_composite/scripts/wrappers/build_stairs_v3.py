#!/usr/bin/env python3
"""build_stairs_v2.py: wraps IN_DIR/final.pt with StairRouter v2 (walk_v_max speed gate)."""
import argparse, os, sys, shutil, yaml, torch
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stair_router_v3 import StairCleanWrap, StairRouter

ROOT = Path(__file__).resolve().parents[3]
S8 = str(ROOT.parent / "stair_rc" / "analysis" / "hip_tuck" / "exp_s8_3698")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--s8", default=S8)
    ap.add_argument("--fast-recent", type=float, default=0.0)
    ap.add_argument("--fast-settle", type=float, default=2.0)
    ap.add_argument("--low-max", type=float, default=2.4)
    ap.add_argument("--walk-v-max", type=float, default=2.0)
    ap.add_argument("--st-v-max", type=float, default=2.2)
    ap.add_argument("--cmd-gate", type=float, default=3.5)
    ap.add_argument("--no-blocked", action="store_true"); ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--no-fk", action="store_true"); ap.add_argument("--fk-need", type=float, default=10.0)
    ap.add_argument("--fk-need-after", type=float, default=5.0); ap.add_argument("--blocked-steps", type=float, default=60.0)
    ap.add_argument("--pitch-trig", type=float, default=0.0)
    ap.add_argument("--fade-step", type=float, default=0.2)
    ap.add_argument("--scmd-slew", type=float, default=0.0)
    a = ap.parse_args()
    db = yaml.safe_load(open(os.path.join(a.inp, "deploy.yaml")))
    ds = yaml.safe_load(open(os.path.join(a.s8, "deploy.yaml")))
    for k in ("stiffness", "default_joint_pos", "history_layout", "history_size", "num_one_step_obs"):
        assert db[k] == ds[k], f"deploy.yaml mismatch between base and stair on {k}"
    T = lambda v: torch.tensor(v, dtype=torch.float32)
    sc = []
    for leg in ("FL", "FR", "RL", "RR"):
        sc += db["actions"]["Pos_" + leg]["scale"] + [5.0]
    base = torch.jit.load(os.path.join(a.inp, "final.pt"), map_location="cpu").eval()
    s8 = torch.jit.load(os.path.join(a.s8, "final.pt"), map_location="cpu").eval()
    wrap = StairCleanWrap(s8, T(ds["damping"]), T(db["damping"]), T(db["stiffness"]).clamp(min=1.0), T(sc)).eval()
    eager = StairRouter(base, wrap, T(db["default_joint_pos"]), low_max=a.low_max, cmd_gate=a.cmd_gate,
                        fast_recent_s=a.fast_recent, fast_settle_s=a.fast_settle,
                        use_blocked=not a.no_blocked, use_head=not a.no_head, use_fk=not a.no_fk,
                        blocked_steps=a.blocked_steps, fk_need=a.fk_need, fk_need_after=a.fk_need_after,
                        pitch_trig_deg=a.pitch_trig, fade_step=a.fade_step, scmd_slew=a.scmd_slew,
                        walk_v_max=a.walk_v_max, st_v_max=a.st_v_max).eval()
    sc_ = torch.jit.script(eager)
    os.makedirs(a.out, exist_ok=True)
    sc_.save(os.path.join(a.out, "final.pt"))
    shutil.copyfile(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    print(f"[ok] {a.out}/final.pt (walk_v_max={a.walk_v_max})")


if __name__ == "__main__":
    main()
