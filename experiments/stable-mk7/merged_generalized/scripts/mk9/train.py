"""Train the MK9 adaptive base policy (MK8_Stable + hardware adaptation).

    MK9_CFG=cfg/adapt.json python train.py --run_name adapt --warm_start <MK8 stage-2 model_last.pt> --max_iterations 800
    (stage1 / stage2 configs are MK8's, for a from-scratch run)

Writes <logdir>/<run_name>/: model_<it>.pt, policy_<it>.pt (TorchScript, term-major), deploy.yaml, metrics.csv, config.json.
metrics.csv has, per iteration: fall rate, reward and every reward term (weighted, per second), tracking errors per command
mode, and the gate quantities (height error, hip angle, knee / wheel clearances, joint acceleration, legs > 80 % torque).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import constants as C
from env import MjxEnv
from model import ActorCritic, export_policy, load_weights
from ppo import PPO, Rollout
from return_targets import timeout_values

HERE = Path(__file__).resolve().parent

if os.environ.get("TORCH_MEM_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["TORCH_MEM_FRACTION"]))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--max_iterations", type=int, default=1500)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--warm_start", default=None, help="weights only: safe_ffb_r0 or an MK8 checkpoint")
    p.add_argument("--resume", default=None, help="MK8 checkpoint: weights, optimisers, iteration")
    p.add_argument("--save_interval", type=int, default=100)
    p.add_argument("--max_hours", type=float, default=0.0, help="wall-clock budget: save and stop cleanly when reached (0 = off; Kaggle sessions end at 12 h)")
    p.add_argument("--logdir", default=str(HERE.parent / "logs"))
    return p.parse_args()


def write_deploy(run_dir: Path) -> Path:
    d = yaml.safe_load(C.DEPLOY_TEMPLATE.read_text())
    for block in d["actions"].values():
        if block["kind"] == "velocity":
            for jn in block["clip"]:
                # MK9: the evaluator clips wheel targets here; allow the fastest trained wheel. The policy's own limiter
                # caps the target at the no-load speed it assumes (45 unless the descriptor says otherwise).
                wclip = max(float(C.WHEEL_TARGET_CLIP), float(C.WHEEL_NOLOAD_RANGE[1]))
                block["clip"][jn] = [-wclip, wclip]
    d["stiffness"] = [float(v) for v in C.KP]                 # MK9: the gains the policy was trained with (sprint uses its own damping)
    d["damping"] = [float(v) for v in C.KD]
    d["twist_command"]["lin_vel_x"] = [float(C.VX_MIN), float(C.VX_MAX)]
    d["twist_command"]["lin_vel_y"] = [-float(C.VY_MAX), float(C.VY_MAX)]
    d["twist_command"]["ang_vel_z"] = [-float(C.WZ_MAX), float(C.WZ_MAX)]
    d["commands"]["vx_max"] = float(C.VX_MAX)
    assert d["history_size"] == C.HISTORY_LEN and d["history_layout"] == "term_major_oldest_first"
    assert [float(v) for v in d["default_joint_pos"]] == [float(v) for v in C.DEFAULT_JOINT_POS]
    out = run_dir / "deploy.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


GATE_KEYS = ("gate", "h_err", "hip_abs", "pose_err", "knee_min", "same_min", "lr_min", "tilt_deg", "pitch_deg", "joint_acc_rms",
             "sat80_leg", "power", "lat_slide", "n_air", "lvl", "flight", "short_lo", "liftoffs", "prior_raw", "td_skid_v", "stall")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path(args.logdir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "overrides": C.OVERRIDES, "weights": C.REWARD_WEIGHTS,
                                                     "constants": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(C).items()
                                                                   if k.isupper() and isinstance(v, (int, float, str, tuple, list, dict, np.ndarray))
                                                                   and k not in ("OFFICIAL_XML", "DEPLOY_TEMPLATE")}}, indent=1, default=str))
    write_deploy(run_dir)

    env = MjxEnv(args.num_envs, device=args.device, seed=args.seed)
    ac = ActorCritic().to(device)
    ppo = PPO(ac)
    start_it = 0
    if args.warm_start:
        ck = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        kind = load_weights(ac, ck["model"])
        print(f"warm start ({kind}): {args.warm_start}", flush=True)
        with torch.no_grad():
            if C.INIT_STD_LEGS > 0:
                ac.log_std[C.LEG_IDX] = float(np.log(C.INIT_STD_LEGS))
            if C.INIT_STD_WHEELS > 0:
                ac.log_std[C.WHEEL_IDX] = float(np.log(C.INIT_STD_WHEELS))
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_weights(ac, ck["model"])
        ppo.opt.load_state_dict(ck["opt"])
        ppo.est_opt.load_state_dict(ck["est_opt"])
        ppo.lr = max(float(ck["lr"]), C.LR_MIN)
        start_it = int(ck["iteration"])
        ppo.n_updates = 10 ** 9                      # no critic warm-up on a resume
        print(f"resumed {args.resume} at iteration {start_it}", flush=True)

    ro = Rollout(args.num_envs, device)
    obs, critic_obs, aux = env.reset()
    # smooth_gallop curriculum (constants.REWARD_RAMP): weights move from start to end only while the sprint speed holds
    ramp_p, speed_ref, speed_hist = 0.0, None, []
    if args.resume and C.REWARD_RAMP:
        ramp_p = float(ck.get("ramp_p", 0.0))
        speed_ref = ck.get("speed_ref")

    bad = set(C.REWARD_RAMP) - set(C.REWARD_WEIGHTS)
    assert not bad, f"REWARD_RAMP terms not in REWARD_WEIGHTS: {sorted(bad)}"

    def ramp_weights(pr: float) -> dict:
        return {n: w0 + (w1 - w0) * pr for n, (w0, w1) in C.REWARD_RAMP.items()}
    if C.REWARD_RAMP:
        env.set_weights(ramp_weights(ramp_p))
    csv_file = open(run_dir / "metrics.csv", "a", newline="")
    writer = None
    t0 = time.time()
    for it in range(start_it + 1, start_it + args.max_iterations + 1):
        acc: dict[str, float] = {}
        n_term = n_trunc = 0.0
        mode_err = {m: [0.0, 0.0, 0.0, 0.0] for m in range(len(C.MODES))}    # sum e_vx, e_vy, e_wz, count (settled, no push)
        push_term = push_steps = 0.0
        mins = {"knee_min": 9.0, "same_min": 9.0, "lr_min": 9.0}
        sp = [0.0, 0.0, 0.0]                                                   # sprinting (gate > 0.5): sum vx, sum cmd vx, count
        with torch.no_grad():
            for _ in range(C.NUM_STEPS):
                dist = ac.distribution(obs, aux["step_state"])
                actions = dist.sample()
                log_probs = dist.log_prob(actions).sum(-1)
                values = ac.value(critic_obs)
                next_obs, next_critic, next_aux, rew, term, trunc, met = env.step(actions)
                rew = rew.float()
                term_f, trunc_f = term.float(), trunc.float()
                done = torch.clamp(term_f + trunc_f, max=1.0)
                final_values = timeout_values(ac.value, met["terminal_critic_obs"], trunc_f)
                ro.add(obs, critic_obs, aux, actions, log_probs, values, rew + C.GAMMA * final_values * trunc_f, done, dist.mean, dist.stddev)
                obs, critic_obs, aux = next_obs, next_critic, next_aux

                n_term += term_f.sum().item()
                n_trunc += trunc_f.sum().item()
                rec_low = (met["rec"].float() < 1.0).float()
                push_steps += rec_low.sum().item()
                push_term += (term_f * rec_low).sum().item()
                for k, v in met.items():
                    if k.startswith("r_") or k in GATE_KEYS:
                        acc[k] = acc.get(k, 0.0) + v.float().mean().item() / C.NUM_STEPS
                for k in mins:
                    mins[k] = min(mins[k], met[k].float().min().item())
                sel_sp = (met["sprint_g"].float() > 0.5).float()
                sp[0] += (sel_sp * met["vx"].float()).sum().item()
                sp[1] += (sel_sp * met["cmd_vx"].float()).sum().item()
                sp[2] += sel_sp.sum().item()
                ok = (met["settled"].float() * (met["rec"].float() >= 1.0).float())
                mode = met["mode"].long()
                for m in range(len(C.MODES)):
                    sel = ok * (mode == m).float()
                    c = sel.sum().item()
                    if c > 0:
                        e = mode_err[m]
                        e[0] += (sel * met["e_vx"].float()).sum().item()
                        e[1] += (sel * met["e_vy"].float()).sum().item()
                        e[2] += (sel * met["e_wz"].float()).sum().item()
                        e[3] += c
            ro.compute_returns(ac.value(critic_obs))
        stats = ppo.update(ro)

        elapsed = time.time() - t0
        if C.REWARD_RAMP and sp[2] > 0:
            v_now = sp[0] / sp[2]
            speed_hist.append(v_now)
            if speed_ref is None and len(speed_hist) >= 20:
                speed_ref = float(np.mean(speed_hist[-20:]))
            if speed_ref is not None:
                v_avg = float(np.mean(speed_hist[-10:]))
                step = 1.0 / max(1, C.RAMP_ITERS)
                ramp_p = min(1.0, ramp_p + step) if v_avg >= C.SPEED_GUARD * speed_ref else max(0.0, ramp_p - 0.5 * step)
                env.set_weights(ramp_weights(ramp_p))
        row = {"iteration": it, "time_s": round(elapsed, 1), "ramp_p": ramp_p, "speed_ref": speed_ref or float("nan"),
               "fall": n_term / max(1.0, n_term + n_trunc),
               "fall_after_push": push_term / max(1.0, push_steps) * 50.0,       # falls per second spent recovering from pushes
               "reward": ro.rewards.mean().item(), "std_legs": ac.std()[C.LEG_IDX].mean().item(), "std_wheels": ac.std()[C.WHEEL_IDX].mean().item(),
               **acc, **{k + "_worst": v for k, v in mins.items()}, **stats,
               "sprint_vx": sp[0] / sp[2] if sp[2] > 0 else float("nan"), "sprint_cmd": sp[1] / sp[2] if sp[2] > 0 else float("nan"),
               "short_stance_share": acc.get("short_lo", 0.0) / max(acc.get("liftoffs", 0.0), 1e-6)}
        for m, name in enumerate(C.MODES):
            e = mode_err[m]
            for j, ax in enumerate(("vx", "vy", "wz")):
                row[f"err_{name}_{ax}"] = e[j] / e[3] if e[3] > 0 else float("nan")
        if writer is None:
            writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()), extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()
        writer.writerow(row)
        csv_file.flush()
        if it % 5 == 0 or it == start_it + 1:
            print(f"it {it:5d} | fall {row['fall']:.3f} push-fall {row['fall_after_push']:.3f} | rew {row['reward']:.3f} | "
                  f"err cruise vx {row['err_cruise_vx']:.2f} turn wz {row['err_turn_wz']:.2f} side vy {row['err_sidewalk_vy']:.2f} stand v {row['err_stand_vx']:.2f} | "
                  f"h_err {acc.get('h_err', 0):.3f} hip {acc.get('hip_abs', 0):.3f} knee {mins['knee_min']:.3f} lr {mins['lr_min']:.3f} "
                  f"jacc {acc.get('joint_acc_rms', 0):.1f} sat80 {acc.get('sat80_leg', 0):.2f} lvl {acc.get('lvl', 0):.1f} | "
                  f"kl {stats['kl']:.4f} lr {stats['lr']:.1e} V {stats['value']:.3f} | std {row['std_legs']:.2f}/{row['std_wheels']:.2f} | {elapsed/60:.1f} min"
                  + (f" | ramp {ramp_p:.2f}" if C.REWARD_RAMP else "")
                  + (f" | SPRINT vx {row['sprint_vx']:.2f}/{row['sprint_cmd']:.2f} flight {acc.get('flight', 0):.2f} short {row['short_stance_share']:.2f} "
                     f"prior {acc.get('prior_raw', 0):.2f} skid {acc.get('td_skid_v', 0):.2f} stall {acc.get('stall', 0)*1000:.2f}/k anc {stats.get('anchor', 0):.3f}" if sp[2] > 0 else ""), flush=True)
        out_of_time = args.max_hours > 0 and elapsed > args.max_hours * 3600.0
        if out_of_time:
            print(f"time budget of {args.max_hours} h reached at iteration {it}: saving and stopping", flush=True)
        last = it == start_it + args.max_iterations or out_of_time
        if it % args.save_interval == 0 or last:
            torch.save({"model": ac.state_dict(), "opt": ppo.opt.state_dict(), "est_opt": ppo.est_opt.state_dict(),
                        "lr": ppo.lr, "iteration": it, "ramp_p": ramp_p, "speed_ref": speed_ref}, run_dir / f"model_{it}.pt")
            export_policy(ac, run_dir / f"policy_{it}.pt")
            if last:                                   # stable names for the next stage / the gate
                torch.save({"model": ac.state_dict(), "opt": ppo.opt.state_dict(), "est_opt": ppo.est_opt.state_dict(),
                            "lr": ppo.lr, "iteration": it, "ramp_p": ramp_p, "speed_ref": speed_ref}, run_dir / "model_last.pt")
                export_policy(ac, run_dir / "policy_last.pt")
        if out_of_time:
            break
    csv_file.close()
    print("finished", args.run_name, flush=True)


if __name__ == "__main__":
    main()
