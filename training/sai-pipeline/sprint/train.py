"""Train the sprint policy.

    python train.py --run_name teacher --warm_start ../submission/final_weights.pt \
        --anchor_path ../submission/final_weights.pt --max_iterations 150 --num_envs 4096

Writes logs/<run_name>/: model_<it>.pt, policy_<it>.pt, deploy.yaml, metrics.csv, config.json, screen_<it>.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

import constants as C
from env import MjxEnv
from model import ActorCritic, ParentPolicy, export_policy, load_weights
from ppo import PPO, Rollout
from return_targets import timeout_values

HERE = Path(__file__).resolve().parent


if os.environ.get("TORCH_MEM_FRACTION") and torch.cuda.is_available():   # a hard VRAM cap on a shared machine
    torch.cuda.set_per_process_memory_fraction(float(os.environ["TORCH_MEM_FRACTION"]))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--max_iterations", type=int, default=150)
    p.add_argument("--run_name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--warm_start", default=None, help="weights only: a parent or sprint checkpoint")
    p.add_argument("--resume", default=None, help="sprint checkpoint: weights, optimizers, frontier, iteration")
    p.add_argument("--anchor_path", default=None, help="frozen rolling parent for the anchor loss")
    p.add_argument("--teacher_path", default=None, help="stateless TorchScript teacher (deploy layout) copied below DISTILL_V_MAX; needs DISTILL_COEF > 0")
    p.add_argument("--teacher2_path", default=None, help="second stateless TorchScript teacher, copied on settled straight sprints (DISTILL2_COEF)")
    p.add_argument("--level_start", type=float, default=0.0)
    p.add_argument("--closed_ramp", type=int, default=0, help="iterations to ramp CLOSED_FRAC in over")
    p.add_argument("--save_interval", type=int, default=50)
    p.add_argument("--screen", type=int, default=1, help="grade each saved policy in evaluator physics, in the background")
    p.add_argument("--screen_procs", type=int, default=2)
    p.add_argument("--logdir", default=str(HERE / "logs"))
    return p.parse_args()


def write_deploy(run_dir: Path, vx_max: float) -> Path:
    d = yaml.safe_load((HERE / "deploy_template.yaml").read_text())
    for block in d["actions"].values():
        if block["kind"] == "velocity":
            for jn in block["clip"]:
                block["clip"][jn] = [-float(C.WHEEL_TARGET_CLIP), float(C.WHEEL_TARGET_CLIP)]
    d["twist_command"]["lin_vel_x"] = [float(C.VX_MIN), float(vx_max)]
    d["commands"]["vx_max"] = float(vx_max)
    assert d["actuator"]["velocity_limit"][3] == 45.0
    out = run_dir / "deploy.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


class Screener:
    """One gauntlet at a time in the background, so a GPU run never waits on the CPU."""

    def __init__(self, run_dir: Path, deploy: Path, procs: int):
        self.run_dir, self.deploy, self.procs = run_dir, deploy, procs
        self.proc = None
        self.queue: list[tuple[int, Path, float]] = []

    def add(self, it: int, policy: Path, stick: float):
        self.queue = self.queue[-1:] + [(it, policy, stick)]   # only the newest two wait
        self.pump()

    def pump(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.proc = None
        if self.queue:
            it, pol, stick = self.queue.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
            self.proc = subprocess.Popen(
                [sys.executable, str(HERE / "gauntlet.py"), "--policy", str(pol), "--deploy", str(self.deploy),
                 "--stick", f"{stick:.2f}", "--tier", "screen", "--procs", str(self.procs),
                 "--out", str(self.run_dir / f"screen_{it}.json")],
                env=env, stdout=open(self.run_dir / "screen.log", "a"), stderr=subprocess.STDOUT)

    def finish(self):
        while self.proc is not None or self.queue:
            if self.proc is not None:
                self.proc.wait()
            self.proc = None
            self.pump()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path(args.logdir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "overrides": C.OVERRIDES, "gait": C.GAIT,
                                                     "weights": C.REWARD_WEIGHTS}, indent=1))
    deploy = write_deploy(run_dir, C.VX_MAX_END)

    env = MjxEnv(args.num_envs, device=args.device, seed=args.seed)
    ac = ActorCritic().to(device)
    parent = None
    if args.anchor_path:
        parent = ParentPolicy(torch.load(args.anchor_path, map_location="cpu", weights_only=False)["model"]).to(device)
    from model import DeployPolicy, frame_major_to_term_major

    class _Teacher(torch.nn.Module):
        """The low-speed gearbox (TorchScript). It runs on the CPU, once per rollout, on a bounded subset (PPO.label_teacher)."""
        def __init__(self, path):
            super().__init__()
            self.m = torch.jit.load(path, map_location="cpu").eval()

        @torch.no_grad()
        def forward(self, obs):
            return self.m(frame_major_to_term_major(obs.float().cpu())).to(obs.device)

    class _BaseTeacher(torch.nn.Module):
        """A frozen eager copy of the network the run starts from, with the nominal wheel-braking bound. No TorchScript."""
        def __init__(self, net):
            super().__init__()
            self.p = DeployPolicy(copy.deepcopy(net).cpu()).eval()
            self.p.brake_rho = 1.0
            for q in self.p.parameters():
                q.requires_grad = False

        @torch.no_grad()
        def forward(self, obs):
            return self.p(frame_major_to_term_major(obs))
    teacher = _Teacher(args.teacher_path) if args.teacher_path else None
    teacher2 = None            # built after the warm start is loaded (the base network itself)
    if teacher is not None:
        print(f"distillation teacher: {args.teacher_path} (below {C.DISTILL_V_MAX} m/s, coef {C.DISTILL_COEF}, actual speed <= {C.DISTILL_ACTUAL_MAX}, at most {C.DISTILL_MAX_SAMPLES} labels per rollout)")
    base_d1, base_d2 = C.DISTILL_COEF, C.DISTILL2_COEF
    ppo = PPO(ac, parent=parent, teacher=teacher, teacher2=teacher2)
    level, start_it = args.level_start, 0
    if args.warm_start:
        ck = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        kind = load_weights(ac, ck["model"])
        print(f"warm start ({kind}): {args.warm_start}")
        if C.DISTILL2_COEF > 0.0:
            ppo.teacher2 = _BaseTeacher(ac).to(device)
            print(f"second teacher: the warm-start network itself, frozen (settled straight sprints, coef {C.DISTILL2_COEF})")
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
        level, start_it = ck["level"], ck["iteration"]
        print(f"resumed {args.resume} at iteration {start_it}, level {level:.3f}")
    for src in (args.warm_start, args.resume):
        if src:
            old = torch.load(src, map_location="cpu", weights_only=False).get("gait")
            if old is not None and old != dict(C.GAIT):
                print(f"GAIT CHANGED against {src}: {old} -> {C.GAIT}", flush=True)
    env.set_level(level)

    screener = Screener(run_dir, deploy, args.screen_procs) if args.screen else None
    ro = Rollout(args.num_envs, device)
    obs, critic_obs, aux = env.reset()
    csv_file = open(run_dir / "metrics.csv", "a", newline="")
    writer = None
    t0 = time.time()
    perm = torch.randperm(args.num_envs, device=device)

    low_alpha = 0
    for it in range(start_it + 1, start_it + args.max_iterations + 1):
        frac = C.CLOSED_FRAC * (min(1.0, (it - start_it) / args.closed_ramp) if args.closed_ramp > 0 else 1.0)
        if C.DISTILL_ANNEAL_ITERS > 0:        # kickstarting: the teachers' pull fades so the student can pass them
            f_ = C.DISTILL_FLOOR_FRAC + (1.0 - C.DISTILL_FLOOR_FRAC) * max(0.0, 1.0 - (it - start_it) / C.DISTILL_ANNEAL_ITERS)
            C.DISTILL_COEF, C.DISTILL2_COEF = base_d1 * f_, base_d2 * f_
        closed = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
        closed[perm[:int(frac * args.num_envs)]] = True

        acc: dict[str, float] = {}
        n_term = n_trunc = spr_term = spr_done = 0.0
        top_sum = top_cnt = 0.0
        with torch.no_grad():
            for _ in range(C.NUM_STEPS):
                ph_true = aux["phase"]
                ph_in = torch.where(closed.unsqueeze(-1), ac.phase_estimate(obs), ph_true) if frac > 0 else ph_true
                aux["phase_labeled"] = (~closed).float()
                critic_obs = critic_obs.clone()
                critic_obs[:, -3:-1] = ph_in
                dist = ac.distribution(obs, ph_in)
                actions = dist.sample()
                log_probs = dist.log_prob(actions).sum(-1)
                values = ac.value(critic_obs)
                next_obs, next_critic, next_aux, rew, term, trunc, met = env.step(actions, ph_in)
                rew = rew.float()
                term_f, trunc_f = term.float(), trunc.float()
                done = torch.clamp(term_f + trunc_f, max=1.0)
                final_values = timeout_values(ac.value, met["terminal_critic_obs"], trunc_f,
                                              phase_fn=ac.phase_estimate, final_actor=met["terminal_actor_obs"], closed=closed)
                ro.add(obs, critic_obs, aux, ph_in, actions, log_probs, values, rew + C.GAMMA * final_values * trunc_f, done, dist.mean, dist.stddev)
                obs, critic_obs, aux = next_obs, next_critic, next_aux

                n_term += term_f.sum().item()
                n_trunc += trunc_f.sum().item()
                spr = met["sprint"].float()
                spr_term += (term_f * spr).sum().item()
                spr_done += (done * spr).sum().item()
                band = met["top_band"].float()
                top_sum += (met["vx"].float() * band).sum().item()
                top_cnt += band.sum().item()
                for k, v in met.items():
                    if k.startswith("r_") or k in ("alpha", "v_sweep", "contact_frac", "slip_v", "wheel_w", "h_rel", "sat80_leg", "sat80_wheel", "cross_min", "torque_violation", "lane_exit"):
                        v = v.float()
                        vv = (v * spr).sum() / spr.sum().clamp(min=1.0) if not k.startswith("r_") else v.mean()
                        acc[k] = acc.get(k, 0.0) + vv.item() / C.NUM_STEPS
                acc["sat_run_max_s"] = max(acc.get("sat_run_max_s", 0.0), met["sat_run_max"].float().max().item())
                acc["cross_track_max_m"] = max(acc.get("cross_track_max_m", 0.0), met["cross_track"].float().abs().max().item())
                stops = met["stop_sample"].float()
                acc["stop_samples"] = acc.get("stop_samples", 0.0) + stops.sum().item()
                acc["stop_speed_sum"] = acc.get("stop_speed_sum", 0.0) + (stops * met["stop_speed"].float()).sum().item()
            last_phase = torch.where(closed.unsqueeze(-1), ac.phase_estimate(obs), aux["phase"]) if frac > 0 else aux["phase"]
            last_critic = critic_obs.clone()
            last_critic[:, -3:-1] = last_phase
            ro.compute_returns(ac.value(last_critic))

        ppo.label_teacher(ro)                 # teacher actions, once per rollout, for the samples that need them
        stats = ppo.update(ro)
        acc["stop_speed_mps"] = acc.pop("stop_speed_sum", 0.0) / max(1.0, acc.get("stop_samples", 0.0))

        # ---------------- frontier: rises only when the robot really reaches it, falls when dashes fall ----------------
        fall_sprint = spr_term / max(1.0, spr_done)
        frontier = env._vx_max(level)
        top_vx = top_sum / top_cnt if top_cnt > 0 else float("nan")
        if top_cnt > 0 and spr_done > 0:
            if top_vx > frontier - C.CURRICULUM_UP_GAP and fall_sprint < C.CURRICULUM_UP_FALL:
                level = min(1.0, level + C.CURRICULUM_STEP)
            elif fall_sprint > C.CURRICULUM_DOWN_FALL:
                level = max(0.0, level - C.CURRICULUM_STEP)
        env.set_level(level)

        elapsed = time.time() - t0
        row = {"iteration": it, "time_s": round(elapsed, 1), "level": round(level, 4), "frontier": round(float(env._vx_max(level)), 3),
               "top_vx": top_vx, "fall_sprint": fall_sprint, "fall_all": n_term / max(1.0, n_term + n_trunc),
               "closed_frac": frac, "reward": ro.rewards.mean().item(),
               "std_legs": ac.std()[C.LEG_IDX].mean().item(), "std_wheels": ac.std()[C.WHEEL_IDX].mean().item(), **acc, **stats}
        if writer is None:
            writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()), extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()
        writer.writerow(row)
        csv_file.flush()
        if it % 5 == 0 or it == start_it + 1:
            print(f"it {it:5d} | frontier {row['frontier']:.2f} top_vx {top_vx:.2f} | fall {fall_sprint:.3f} (all {row['fall_all']:.3f}) | "
                  f"alpha {acc.get('alpha', 0):.2f} sweep {acc.get('v_sweep', 0):.2f} contact {acc.get('contact_frac', 0):.2f} slip {acc.get('slip_v', 0):.2f} "
                  f"w {acc.get('wheel_w', 0):.1f} h {acc.get('h_rel', 0):.3f} | sat80 L {acc.get('sat80_leg', 0):.2f} W {acc.get('sat80_wheel', 0):.2f} | "
                  f"phase_err {stats['phase_err_deg']:.0f} deg (labeled {stats['phase_labeled_frac']:.2f}) | kl {stats['kl']:.4f} lr {stats['lr']:.1e} V {stats['value']:.3f} | "
                  f"std {row['std_legs']:.2f}/{row['std_wheels']:.2f} | {elapsed/60:.1f} min", flush=True)

        # a stride that has faded does not come back, and everything after it is wasted GPU time
        low_alpha = low_alpha + 1 if (C.STOP_ALPHA > 0 and it - start_it >= C.STOP_ALPHA_AFTER and acc.get("alpha", 1.0) < C.STOP_ALPHA) else 0
        stop = low_alpha >= C.STOP_ALPHA_ITERS
        if stop:
            print(f"stride faded: blend under {C.STOP_ALPHA} for {low_alpha} iterations, stopping at {it}", flush=True)
        last = it == start_it + args.max_iterations or stop
        if it % args.save_interval == 0 or last:
            torch.save({"model": ac.state_dict(), "opt": ppo.opt.state_dict(), "est_opt": ppo.est_opt.state_dict(),
                        "lr": ppo.lr, "level": level, "iteration": it, "gait": dict(C.GAIT)}, run_dir / f"model_{it}.pt")
            export_policy(ac, run_dir / f"policy_{it}.pt")
            if screener:
                screener.add(it, run_dir / f"policy_{it}.pt", max(float(env._vx_max(level)) + 0.3, 3.5))
        if screener:
            screener.pump()
        if stop:
            break
    csv_file.close()
    if screener:
        screener.finish()
    print("finished", args.run_name, flush=True)


if __name__ == "__main__":
    main()
