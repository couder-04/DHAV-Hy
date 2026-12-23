"""Offline reward-composition check (CPU MJX), run before every training change.

Runs a policy (deterministic mean, mirror-averaged) in the MK8 env and prints, per situation (standing, cruise, turning,
sidewalk/omni, recovering from a push), the mean weighted value of every reward term per second, its share of the total
|reward|, and the positive / negative balance. Use it to check that:
  * no single penalty dominates the tracking reward in normal driving (rule of thumb: < 50 % of the positive reward),
  * every term is active somewhere (a term that is always 0 does nothing),
  * the posture terms are large where the posture is wrong (warm start crouches) and small where it is right.

    python reward_check.py [--policy ../warmstart/safe_ffb_r0_model.pt] [--envs 64] [--steps 400]
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("ROBOT_ROOT", str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import constants as C  # noqa: E402
from env import MjxEnv  # noqa: E402
from model import ActorCritic, load_weights  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=str(HERE.parent / "warmstart" / "safe_ffb_r0_model.pt"))
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    ac = ActorCritic()
    kind = load_weights(ac, torch.load(a.policy, map_location="cpu", weights_only=False)["model"])
    env = MjxEnv(a.envs, device="cpu", seed=a.seed)
    obs, _, aux = env.reset()
    names = list(C.REWARD_WEIGHTS)
    cats = ("standing", "cruise", "turning", "step_mode", "recovering")
    acc = {c: {n: 0.0 for n in names} for c in cats}
    cnt = {c: 0.0 for c in cats}
    gate = {c: {"h_err": 0.0, "hip_abs": 0.0, "pose_err": 0.0, "joint_acc_rms": 0.0, "lat_slide": 0.0} for c in cats}
    falls = 0
    for t in range(a.steps):
        with torch.no_grad():
            act = ac.mean_action(obs.float(), aux["step_state"].float())
        obs, _, aux, rew, term, trunc, met = env.step(act)
        falls += int(term.sum().item())
        m = {k: v.float().numpy() for k, v in met.items() if k != "terminal_critic_obs"}
        rec = m["rec"] >= 1.0
        cmdvx = np.abs(m["cmd_vx"])
        sel = {"standing": (m["standing"] > 0.5) & rec, "recovering": ~rec,
               "step_mode": ((m["step_mode"] > 0.5) | (m["gate"] > 0.5)) & rec,
               "turning": (m["mode"] == 2) & rec & (m["step_mode"] < 0.5),
               "cruise": ((m["mode"] == 1) | (m["mode"] == 6)) & rec & (m["step_mode"] < 0.5) & (cmdvx > 0.2)}
        for c in cats:
            s = sel[c] & (m["settled"] > 0.5) if c != "recovering" else sel[c]
            n = s.sum()
            if n == 0:
                continue
            cnt[c] += n
            for k in names:
                acc[c][k] += m["r_" + k][s].sum()
            for k in gate[c]:
                gate[c][k] += m[k][s].sum()
    print(f"policy {a.policy} ({kind}), {a.envs} envs x {a.steps} steps, falls {falls}")
    for c in cats:
        if cnt[c] == 0:
            print(f"\n== {c}: no samples")
            continue
        v = {k: acc[c][k] / cnt[c] for k in names}
        pos = sum(x for x in v.values() if x > 0)
        neg = sum(x for x in v.values() if x < 0)
        tot = sum(abs(x) for x in v.values())
        g = {k: round(gate[c][k] / cnt[c], 3) for k in gate[c]}
        print(f"\n== {c}: {int(cnt[c])} samples | positive {pos:.2f}/s  negative {neg:.2f}/s  net {pos + neg:.2f}/s | {g}")
        for k in sorted(names, key=lambda k: -abs(v[k])):
            if abs(v[k]) > 1e-4:
                flag = "  <-- > 50% of positive" if v[k] < 0 and pos > 0 and -v[k] > 0.5 * pos else ""
                print(f"   {k:22s} {v[k]:9.4f}/s  {100 * abs(v[k]) / tot:5.1f} %{flag}")
        dead = [k for k in names if abs(v[k]) <= 1e-4]
        if dead:
            print(f"   (zero here: {', '.join(dead)})")


if __name__ == "__main__":
    main()
