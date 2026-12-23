#!/usr/bin/env python3
"""build_stairs.py IN_DIR OUT_DIR [--s8 DIR] [--low-max 2.4] [--cmd-gate 3.5] [--no-blocked] [--no-head] [--no-fk]

Wraps IN_DIR/final.pt (+ deploy.yaml) with the stair router and saves OUT_DIR/final.pt + deploy.yaml.
deploy.yaml of IN_DIR is kept unchanged; the stair net's deploy.yaml must agree with it on
stiffness, default_joint_pos, history_layout, history_size, num_one_step_obs (asserted; damping may differ, the
wrapper compensates it exactly as the old composite did)."""
import argparse, os, sys, shutil, yaml, torch
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stair_router import StairCleanWrap, StairRouter

S8 = str(Path(__file__).resolve().parents[1] / "components" / "stair_s8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--s8", default=S8)
    ap.add_argument("--fast-recent", type=float, default=0.0, help="s: settle rule after stick > 3.5 (0 = off)")
    ap.add_argument("--fast-settle", type=float, default=2.0)
    ap.add_argument("--low-max", type=float, default=2.4, help="route |vx| 0.15..this to s8 (0 = off)")
    ap.add_argument("--cmd-gate", type=float, default=3.5)
    ap.add_argument("--no-blocked", action="store_true"); ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--no-fk", action="store_true"); ap.add_argument("--fk-need", type=float, default=10.0); ap.add_argument("--fk-need-after", type=float, default=5.0); ap.add_argument("--blocked-steps", type=float, default=60.0)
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
    eager = StairRouter(base, wrap, T(db["default_joint_pos"]), low_max=a.low_max, cmd_gate=a.cmd_gate, fast_recent_s=a.fast_recent, fast_settle_s=a.fast_settle,
                        use_blocked=not a.no_blocked, use_head=not a.no_head, use_fk=not a.no_fk,
                        blocked_steps=a.blocked_steps, fk_need=a.fk_need, fk_need_after=a.fk_need_after).eval()
    sc_ = torch.jit.script(eager)
    os.makedirs(a.out, exist_ok=True)
    sc_.save(os.path.join(a.out, "final.pt"))
    shutil.copyfile(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    # parity: eager vs reloaded, and pass-through bit-identity (router with stair off vs inner on the same stream)
    re = torch.jit.load(os.path.join(a.out, "final.pt"), map_location="cpu").eval()
    inner = torch.jit.load(os.path.join(a.inp, "final.pt"), map_location="cpu").eval()
    off = StairRouter(torch.jit.load(os.path.join(a.inp, "final.pt"), map_location="cpu").eval(), wrap, T(db["default_joint_pos"]),
                      low_max=0.0, cmd_gate=3.5, use_blocked=False, use_head=False, use_fk=False).eval()
    off = torch.jit.script(off)
    torch.manual_seed(0); inner.reset(); off.reset(); re.reset(); eager.reset()
    md = 0.0; mp = 0.0
    with torch.no_grad():
        for s in range(60):
            o = torch.randn(1, 360) * 0.2
            o[0, 15] = 0.5 + 0.02 * s  # forward command
            if s in (0, 30):
                o[0, 326:342] = 0.0
            md = max(md, float((eager(o) - re(o)).abs().max()))
            mp = max(mp, float((off(o) - inner(o)).abs().max()))
    print(f"[ok] {a.out}/final.pt  reload parity {md:.2e}  pass-through vs inner (all stair triggers off) max diff {mp:.2e}")
    assert mp == 0.0, "not bit identical"


if __name__ == "__main__":
    main()
