"""Train the v2 Aux-PPO pipeline (terrain, grass friction).

    python train.py --num_envs 4096 --max_iterations 3000 --run_name stageA
    python train.py --num_envs 4096 --max_iterations 2000 --run_name stageA --resume logs/stageA/model_3000.pt
    # fine-tune from existing weights with a fresh optimizer and curriculum
    python train.py --run_name ft --warm_start logs/stageA/model_3000.pt --level_start 0.75

Writes to logs/<run_name>/:
    model_<it>.pt   full training checkpoint (resume from these)
    policy_<it>.pt  TorchScript deploy policy (term-major input)
    final.pt        copy of the last policy_<it>.pt
    deploy.yaml     contract for the official evaluator
    agent.yaml      every hyperparameter + architecture
    metrics.csv     one row per iteration
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import constants as C
from env import MjxEnv
from model import ActorCritic, export_policy
from ppo import PPO, Rollout


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--max_iterations", type=int, default=3000)
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--resume", type=str, default=None, help="path to a model_<it>.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warm_start", type=str, default=None, help="load network weights only (new optimizer, new curriculum)")
    p.add_argument("--anchor_path", type=str, default=None, help="path to frozen teacher model (e.g. stageA/model_3000.pt)")
    p.add_argument("--anchor_coef", type=float, default=0.0, help="initial weight for self-anchor loss")
    p.add_argument("--level_start", type=float, default=0.0, help="initial speed-curriculum level (0..1)")
    p.add_argument("--save_interval", type=int, default=100)
    return p.parse_args()


def _plain(v):
    """Convert numpy arrays / tuples to plain lists so yaml.safe_dump accepts them."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def write_contract_files(run_dir: Path, args) -> None:
    with open(C.DEPLOY_TEMPLATE) as f:
        deploy = yaml.safe_load(f)
    # Fail loudly if the official contract and our constants disagree.
    assert deploy["decimation"] == C.DECIMATION, deploy["decimation"]
    assert abs(deploy["sim_dt"] - C.SIM_DT) < 1e-9, deploy["sim_dt"]
    assert deploy["history_layout"] == "term_major_oldest_first"
    assert deploy["num_one_step_obs"] == C.ONE_STEP_OBS
    assert deploy["action_joint_order"] == C.JOINT_NAMES
    assert np.allclose(deploy["default_joint_pos"], C.DEFAULT_JOINT_POS)
    assert np.allclose(deploy["stiffness"], C.KP), deploy["stiffness"]
    assert np.allclose(deploy["damping"], C.KD), deploy["damping"]
    assert np.allclose(deploy["effort_limit"], C.EFFORT_LIMIT)
    assert np.allclose(deploy["actuator"]["saturation_effort"], C.SATURATION_EFFORT)
    assert np.allclose(deploy["actuator"]["velocity_limit"], C.VELOCITY_LIMIT)
    assert abs(deploy["pose_command"]["nominal_height"] - C.NOMINAL_HEIGHT) < 1e-6
    deploy["history_size"] = C.HISTORY_LEN
    deploy["history_length"] = C.HISTORY_LEN
    deploy["twist_command"] = {
        "lin_vel_x": [C.VX_MIN, C.VX_MAX_END],
        "lin_vel_y": [-C.VY_RANGE, C.VY_RANGE],
        "ang_vel_z": [-C.WZ_RANGE, C.WZ_RANGE],
    }
    with open(run_dir / "deploy.yaml", "w") as f:
        yaml.safe_dump(deploy, f, sort_keys=False)

    agent = {
        "algorithm": "aux_ppo_v2",
        "args": vars(args),
        "architecture": {
            "activation": "elu",
            "estimator": "Conv1d(60,64,k3,p1)-ELU-Conv1d(64,32,k3,p1)-ELU-Flatten-Linear(32*H,128)-ELU;"
                         " vel_head 128-64-3; z_head 128-16 (L2-normalized); aux heads on z",
            "actor_input": "current_frame(60) + v_hat(3) + z(16) = 79",
            "actor_hidden": list(C.ACTOR_HIDDEN),
            "critic_input": "clean_frame(60) + priv(38) = 98",
            "critic_hidden": list(C.CRITIC_HIDDEN),
            "deploy_input_layout": "term_major_oldest_first, 360",
        },
        "constants": {k: _plain(v) for k, v in vars(C).items()
                      if k.isupper() and not isinstance(v, Path)},
    }
    with open(run_dir / "agent.yaml", "w") as f:
        yaml.safe_dump(agent, f, sort_keys=False)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    run_dir = Path(__file__).resolve().parent / "logs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_contract_files(run_dir, args)

    env = MjxEnv(args.num_envs, device="cuda", seed=args.seed)
    ac = ActorCritic().to(device)
    ac_anchor = None
    if args.anchor_path:
        ac_anchor = ActorCritic().to(device)
        ck_a = torch.load(args.anchor_path, map_location=device)
        ac_anchor.load_state_dict(ck_a["model"])
        print(f"loaded frozen self-anchor teacher from {args.anchor_path} (initial coef {args.anchor_coef})")
    ppo = PPO(ac, ac_anchor=ac_anchor, anchor_coef=args.anchor_coef)
    level, start_it = args.level_start, 0
    if args.warm_start:
        ck = torch.load(args.warm_start, map_location=device)
        ac.load_state_dict(ck["model"])
        with torch.no_grad():
            ac.log_std[C.LEG_IDX] = torch.clamp(ac.log_std[C.LEG_IDX], min=float(np.log(0.50)))
            ac.log_std[C.WHEEL_IDX] = torch.clamp(ac.log_std[C.WHEEL_IDX], min=float(np.log(0.35)))
        print(f"warm start: weights from {args.warm_start}, curriculum level {level:.2f}")
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        ac.load_state_dict(ck["model"])
        ppo.opt.load_state_dict(ck["opt"])
        ppo.est_opt.load_state_dict(ck["est_opt"])
        ppo.lr = max(float(ck["lr"]), C.LR_MIN)
        for g in ppo.opt.param_groups:
            g["lr"] = ppo.lr
        level = ck["level"]
        start_it = ck["iteration"]
        print(f"resumed {args.resume} at iteration {start_it}, level {level:.2f}")
    env.set_level(level)

    ro = Rollout(args.num_envs, device)
    obs, critic_obs, aux = env.reset()
    csv_file = open(run_dir / "metrics.csv", "a", newline="")
    writer = None
    ep_return = torch.zeros(args.num_envs, device=device)
    t0 = time.time()

    for it in range(start_it + 1, start_it + args.max_iterations + 1):
        n_term = n_trunc = 0.0
        low_term = low_done = 0.0       # falls / episodes at terrain level <= TERRAIN_SPEED_GATE_LEVEL
        n_prom = n_dem = 0.0
        err_sum = err_cnt = 0.0
        finished_returns = []
        vx_sum = 0.0
        vsweep_sum = 0.0
        with torch.no_grad():
            for _ in range(C.NUM_STEPS):
                dist = ac.distribution(obs)
                actions = dist.sample()
                log_probs = dist.log_prob(actions).sum(-1)
                values = ac.value(critic_obs)
                next_obs, next_critic, next_aux, rew, term, trunc, met = env.step(actions)
                rew = rew.float()
                term_f, trunc_f = term.float(), trunc.float()
                # Bug fix: bootstrap through time-outs instead of treating them as falls
                rew_ppo = rew + C.GAMMA * values * trunc_f
                done = torch.clamp(term_f + trunc_f, max=1.0)
                ro.add(obs, critic_obs, aux, actions, log_probs, values, rew_ppo, done,
                       dist.mean, dist.stddev, cat_discount=met.get("cat_discount"))
                obs, critic_obs, aux = next_obs, next_critic, next_aux

                ep_return += rew
                ended = done.bool()
                if ended.any():
                    finished_returns.append(ep_return[ended].mean().item())
                ep_return[ended] = 0.0
                n_term += term_f.sum().item()
                n_trunc += trunc_f.sum().item()
                low = (met["lvl"] <= C.TERRAIN_SPEED_GATE_LEVEL).float()
                low_term += (term_f * low).sum().item()
                low_done += (done * low).sum().item()
                n_prom += met["promote"].sum().item()
                n_dem += met["demote"].sum().item()
                mask = met["top_band"].float()
                err_sum += (met["abs_err_vx"].float() * mask).sum().item()
                err_cnt += mask.sum().item()
                vx_sum += met["vx"].float().mean().item()
                vsweep_sum += met["v_sweep"].float().mean().item()
            ro.compute_returns(ac.value(critic_obs))

        stats = ppo.update(ro)
        if args.anchor_coef > 0:
            frac = (it - start_it) / float(args.max_iterations)
            ppo.anchor_coef = max(C.ANCHOR_COEF_FINAL, args.anchor_coef * (1.0 - frac))

        # ---------------- curriculum (performance-gated) ----------------
        fall_frac = n_term / max(1.0, n_term + n_trunc)
        gate_fall = low_term / max(1.0, low_done)          # judged on easy terrain only
        top_err = err_sum / err_cnt if err_cnt > 0 else float("nan")
        if err_cnt > 0 and top_err < C.CURRICULUM_UP_ERR and gate_fall < C.CURRICULUM_UP_FALL:
            level = min(1.0, level + C.CURRICULUM_STEP)
        elif (err_cnt > 0 and top_err > C.CURRICULUM_DOWN_ERR) or gate_fall > C.CURRICULUM_DOWN_FALL:
            level = max(0.0, level - C.CURRICULUM_STEP)
        env.set_level(level)

        # ---------------- logging ----------------
        elapsed = time.time() - t0
        row = {
            "iteration": it, "time_s": round(elapsed, 1), "level": round(level, 3),
            "vx_max_cmd": round(C.VX_MAX_START + (C.VX_MAX_END - C.VX_MAX_START) * level, 3),
            "mean_step_reward": ro.rewards.mean().item(),
            "mean_episode_return": float(np.mean(finished_returns)) if finished_returns else float("nan"),
            "fall_frac": fall_frac, "gate_fall": gate_fall, "top_band_err_vx": top_err,
            "mean_vx": vx_sum / C.NUM_STEPS, "mean_vsweep": vsweep_sum / C.NUM_STEPS,
            "promote_rate": n_prom / max(1.0, n_prom + n_dem + n_trunc), "demote_rate": n_dem / max(1.0, n_term + n_trunc),
            "std_legs": ac.std()[C.LEG_IDX].mean().item(), "std_wheels": ac.std()[C.WHEEL_IDX].mean().item(),
            **stats,
        }
        if it % 10 == 0 or it == start_it + 1:
            ts = env.terrain_stats()
            row.update({f"lvl_{k}": round(v, 2) for k, v in ts.items()})
        if writer is None:
            writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()), extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()
        writer.writerow(row)
        csv_file.flush()
        if it % 10 == 0 or it == start_it + 1:
            print(f"it {it:5d} | lvl {level:.2f} (vx<={row['vx_max_cmd']:.2f}) | "
                  f"rew {row['mean_step_reward']:.4f} | fall {fall_frac:.3f} (easy {gate_fall:.3f}) | "
                  f"vx {row['mean_vx']:.2f} vsweep {row['mean_vsweep']:.2f} | "
                  f"top_err {top_err:.3f} | kl {stats['kl']:.4f} lr {stats['lr']:.1e} | "
                  f"V {stats['value']:.4f} | est_vel {stats['est_vel']:.4f} | "
                  f"std L/W {row['std_legs']:.2f}/{row['std_wheels']:.2f} | {elapsed/60:.1f} min")

        last = it == start_it + args.max_iterations
        if it % args.save_interval == 0 or last:
            torch.save({"model": ac.state_dict(), "opt": ppo.opt.state_dict(),
                        "est_opt": ppo.est_opt.state_dict(), "lr": ppo.lr, "level": level,
                        "iteration": it}, run_dir / f"model_{it}.pt")
            export_policy(ac, run_dir / f"policy_{it}.pt")
            shutil.copyfile(run_dir / f"policy_{it}.pt", run_dir / "final.pt")
            print(f"saved model_{it}.pt, policy_{it}.pt, final.pt")
    csv_file.close()


if __name__ == "__main__":
    main()
