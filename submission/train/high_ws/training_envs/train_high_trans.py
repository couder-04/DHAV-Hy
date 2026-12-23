#!/usr/bin/env python3
"""Transition-aware gallop trainer: wraps train_tcn.py with frozen V2_MID -> V2_HIGH blend.

Extra flags (all remaining flags pass straight through to train_tcn / train_sf):
  --trans_mid_pt PATH       TorchScript V2_MID policy (default ./workspace/v2_general/out/V2_MID/exports/iter_999/final.pt)
  --trans_frac F            fraction of episodes starting with V2_MID -> V2_HIGH blend (default 0.60)
  --trans_min_s S           min V2_MID duration in seconds before trigger (default 1.0)
  --trans_max_s S           max V2_MID min-duration sample in seconds (default 2.0)
  --trans_vx_thresh V       body vx threshold (m/s) to begin V2_MID -> V2_HIGH ramp (default 4.5)
  --trans_max_wait_s S      safety max wait in V2_MID before forced ramp (default 4.0)
  --trans_ramp_min K        min ramp steps (default 15, 0.30 s at 50 Hz)
  --trans_ramp_max K        max ramp steps (default 30, 0.60 s at 50 Hz)
  --trans_rp_w W            extra roll/pitch smoothness penalty weight during 0.05 < w < 0.95 (default 1.0)
  --trans_mid_vx_cap V      vx command cap passed to frozen V2_MID (default 7.5)
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--trans_mid_pt", type=str, default="./workspace/v2_general/out/V2_MID/exports/iter_999/final.pt")
ap.add_argument("--trans_frac", type=float, default=0.60)
ap.add_argument("--trans_min_s", type=float, default=1.0)
ap.add_argument("--trans_max_s", type=float, default=2.0)
ap.add_argument("--trans_vx_thresh", type=float, default=4.5)
ap.add_argument("--trans_max_wait_s", type=float, default=4.0)
ap.add_argument("--trans_ramp_min", type=int, default=15)
ap.add_argument("--trans_ramp_max", type=int, default=30)
ap.add_argument("--trans_rp_w", type=float, default=1.0)
ap.add_argument("--trans_mid_vx_cap", type=float, default=7.5)
HT, REST = ap.parse_known_args()
sys.argv = [sys.argv[0]] + REST

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "train"))
import train_tcn as TCN  # noqa: E402
import train_unified as TU  # noqa: E402


def trans_roll_pitch_smooth(env) -> torch.Tensor:
    """Extra roll/pitch tilt, angular-rate, and angular-accel penalty while 0.05 < w < 0.95."""
    in_trans = getattr(env, "_ht_in_trans", None)
    if in_trans is None:
        return torch.zeros(env.num_envs, device=env.device)
    data = env.scene["robot"].data
    g = data.projected_gravity_b
    ang = data.root_link_ang_vel_b
    rp_tilt = g[:, 0].square() + g[:, 1].square()
    rp_rate = ang[:, 0].square() + ang[:, 1].square()
    prev_ang = getattr(env, "_ht_prev_rp_rate", None)
    if prev_ang is None or prev_ang.shape[0] != env.num_envs:
        prev_ang = ang[:, :2].detach().clone()
    rp_acc = (ang[:, :2] - prev_ang).square().sum(dim=1)
    if hasattr(env, "episode_length_buf"):
        rp_acc = torch.where(env.episode_length_buf <= 1, torch.zeros_like(rp_acc), rp_acc)
    env._ht_prev_rp_rate = ang[:, :2].detach().clone()
    val = in_trans.float() * (6.0 * rp_tilt + 0.5 * rp_rate + 0.25 * rp_acc)
    return torch.nan_to_num(val, nan=0.0, posinf=10.0, neginf=0.0)


def _install_trans_wrapper(Runner, env_cfg) -> None:
    prev_init = Runner.__init__
    trans_frac = max(0.0, min(1.0, float(HT.trans_frac)))
    min_steps_lo = max(1, int(round(float(HT.trans_min_s) / 0.02)))
    min_steps_hi = max(min_steps_lo, int(round(float(HT.trans_max_s) / 0.02)))
    max_wait_steps = max(min_steps_hi, int(round(float(HT.trans_max_wait_s) / 0.02)))
    ramp_min = max(1, int(HT.trans_ramp_min))
    ramp_max = max(ramp_min, int(HT.trans_ramp_max))
    vx_thresh = float(HT.trans_vx_thresh)
    mid_vx_cap = float(HT.trans_mid_vx_cap)

    def init_with_trans(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        prev_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        uenv = getattr(self.env, "unwrapped", self.env)
        dev = uenv.device
        n_envs = uenv.num_envs

        mid_net = torch.jit.load(HT.trans_mid_pt, map_location=dev).eval()
        for p in mid_net.parameters():
            p.requires_grad_(False)

        uenv._ht_is_trans = torch.zeros(n_envs, dtype=torch.bool, device=dev)
        uenv._ht_phase = torch.full((n_envs,), 2, dtype=torch.long, device=dev)  # 0=mid, 1=blend, 2=high
        uenv._ht_w = torch.ones(n_envs, dtype=torch.float32, device=dev)
        uenv._ht_min_mid_steps = torch.zeros(n_envs, dtype=torch.long, device=dev)
        uenv._ht_ramp_steps = torch.full((n_envs,), ramp_min, dtype=torch.long, device=dev)
        uenv._ht_ramp_pos = torch.zeros(n_envs, dtype=torch.long, device=dev)
        uenv._ht_in_trans = torch.zeros(n_envs, dtype=torch.bool, device=dev)

        def _reset_trans_ids(ids: torch.Tensor) -> None:
            if ids.numel() == 0:
                return
            is_t = torch.rand(ids.numel(), device=dev) < trans_frac
            uenv._ht_is_trans[ids] = is_t
            uenv._ht_phase[ids] = torch.where(is_t, torch.zeros_like(ids), torch.full_like(ids, 2))
            uenv._ht_w[ids] = torch.where(
                is_t, torch.zeros(ids.numel(), device=dev), torch.ones(ids.numel(), device=dev)
            )
            uenv._ht_min_mid_steps[ids] = torch.randint(
                min_steps_lo, min_steps_hi + 1, (ids.numel(),), device=dev, dtype=torch.long
            )
            uenv._ht_ramp_steps[ids] = torch.randint(
                ramp_min, ramp_max + 1, (ids.numel(),), device=dev, dtype=torch.long
            )
            uenv._ht_ramp_pos[ids] = 0
            uenv._ht_in_trans[ids] = False

            # Ensure transition episodes start with an accelerating forward command (>= 6.5 m/s)
            t_ids = ids[is_t]
            if t_ids.numel() > 0:
                term = uenv.command_manager.get_term("twist")
                cmd_vx = term.vel_command_b[t_ids, 0]
                too_low = cmd_vx < 6.0
                if bool(too_low.any()):
                    fix_ids = t_ids[too_low]
                    new_vx = 6.5 + torch.rand(fix_ids.numel(), device=dev) * 5.0
                    term.vel_command_b[fix_ids, 0] = new_vx
                    term.vel_command_w[fix_ids, 0] = new_vx
                    if hasattr(term, "is_standing_env"):
                        term.is_standing_env[fix_ids] = False

        # Initialize state for step 0 and recompute initial obs if commands changed
        all_ids = torch.arange(n_envs, device=dev, dtype=torch.long)
        _reset_trans_ids(all_ids)
        uenv.obs_buf = uenv.observation_manager.compute(update_history=False)

        orig_reset_idx = uenv._reset_idx
        orig_step = uenv.step

        def reset_idx_with_trans(env_self, env_ids):
            orig_reset_idx(env_ids)
            if isinstance(env_ids, torch.Tensor):
                _reset_trans_ids(env_ids.to(device=dev, dtype=torch.long))
            elif env_ids is None:
                _reset_trans_ids(all_ids)
            else:
                _reset_trans_ids(torch.as_tensor(env_ids, device=dev, dtype=torch.long))

        def step_with_trans(env_self, action: torch.Tensor):
            act_high = action.to(dev)
            w = env_self._ht_w
            env_self._ht_in_trans = (w > 0.05) & (w < 0.95)

            need_mid = w < (1.0 - 1e-6)
            if bool(need_mid.any()):
                obs_a = env_self.obs_buf["actor"]
                x_mid = obs_a[need_mid].clone()
                if mid_vx_cap > 0.0:
                    x_mid[:, 0:18:3].clamp_(max=mid_vx_cap)
                with torch.no_grad():
                    a_mid = mid_net(x_mid)
                a_exec = act_high.clone()
                w_m = w[need_mid].unsqueeze(1)
                a_exec[need_mid] = (1.0 - w_m) * a_mid + w_m * act_high[need_mid]
            else:
                a_exec = act_high

            ret = orig_step(a_exec)

            # Advance transition state only for envs that did NOT just reset (episode_length_buf > 0)
            alive = env_self.episode_length_buf > 0
            p0_mask = alive & (env_self._ht_phase == 0)
            if bool(p0_mask.any()):
                vx = env_self.scene["robot"].data.root_link_lin_vel_b[:, 0]
                ready = (
                    p0_mask
                    & (env_self.episode_length_buf >= env_self._ht_min_mid_steps)
                    & ((vx >= vx_thresh) | (env_self.episode_length_buf >= max_wait_steps))
                )
                if bool(ready.any()):
                    env_self._ht_phase[ready] = 1
                    env_self._ht_ramp_pos[ready] = 0

            p1_mask = alive & (env_self._ht_phase == 1)
            if bool(p1_mask.any()):
                env_self._ht_ramp_pos[p1_mask] += 1
                w_new = (env_self._ht_ramp_pos[p1_mask].float() / env_self._ht_ramp_steps[p1_mask].float()).clamp(
                    0.0, 1.0
                )
                env_self._ht_w[p1_mask] = w_new
                done_ramp = p1_mask & (env_self._ht_ramp_pos >= env_self._ht_ramp_steps)
                if bool(done_ramp.any()):
                    env_self._ht_w[done_ramp] = 1.0
                    env_self._ht_phase[done_ramp] = 2

            return ret

        uenv._reset_idx = types.MethodType(reset_idx_with_trans, uenv)
        uenv.step = types.MethodType(step_with_trans, uenv)

        # Log transition phase distribution & s2r_scale per PPO step
        orig_proc = self.alg.process_env_step

        def proc_with_trans(obs, rewards, dones, extras):
            target_log = extras["episode"] if isinstance(extras.get("episode"), dict) else extras.setdefault("log", {})
            target_log["Trans/frac_mid"] = float((uenv._ht_phase == 0).float().mean().item())
            target_log["Trans/frac_blend"] = float(((uenv._ht_w > 0.05) & (uenv._ht_w < 0.95)).float().mean().item())
            target_log["Trans/frac_high"] = float((uenv._ht_phase == 2).float().mean().item())
            target_log["Curriculum/s2r_scale"] = float(getattr(uenv, "_sf_s2r_scale", 1.0))
            return orig_proc(obs, rewards, dones, extras)

        self.alg.process_env_step = proc_with_trans

        print(
            f"[high_trans] installed: frac={trans_frac:.2f} mid={HT.trans_min_s}..{HT.trans_max_s}s "
            f"(vx>={vx_thresh:.2f}, max_wait={HT.trans_max_wait_s}s), ramp={ramp_min}..{ramp_max} steps, "
            f"rp_w={HT.trans_rp_w}, mid_pt={HT.trans_mid_pt}",
            flush=True,
        )

    Runner.__init__ = init_with_trans


def patched_run_train(orig):
    def run(task_id, cfg, log_dir):
        from mjlab.managers.reward_manager import RewardTermCfg

        if float(HT.trans_rp_w) > 0.0:
            cfg.env.rewards["ht_trans_rp_smooth"] = RewardTermCfg(
                func=trans_roll_pitch_smooth,
                weight=-float(HT.trans_rp_w),
            )
            print(
                f"[high_trans] added ht_trans_rp_smooth w=-{float(HT.trans_rp_w):g} (active on 0.05 < w < 0.95)",
                flush=True,
            )

        Runner = TU._resolve_teacher_symbols()["runner_cls"]
        _install_trans_wrapper(Runner, cfg.env)
        return orig(task_id, cfg, log_dir)

    return run


def main() -> None:
    import mjlab.scripts.train as MT

    MT.run_train = patched_run_train(MT.run_train)
    TCN.main()


if __name__ == "__main__":
    main()
