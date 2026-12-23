import copy, gc, math, shutil, subprocess, sys, time
from dataclasses import replace
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/xterra_s4/repo")
from deep.s4.distill.team import TeamTeacher
from deep.s4.export.guards import DEFAULT_JOINT_POSITIONS_RAD, planar_fk_clearance_loss
from deep.s4.export.pipeline import FRAME_TERM_WIDTHS, history_frames
from deep.s4.env.config import HIP_ACTION_SCALE_RAD, THIGH_CALF_ACTION_SCALE_RAD, WHEEL_ACTION_SCALE_RAD_S
from deep.s4.robot_config import load_robot_config
from deep.s4.robot_learner import build_constraint
from deep.s4.robot_train import _environment

OUT = Path("/workspace/xterra_s4/results/u13a_fast_mlp_kxb")
U6A = Path("/workspace/xterra_s4/results/ultimate6a_r4a_zero_sc_ppo")
DEPLOY_SRC = U6A / "exported_u200/deploy.yaml"

TERM_WIDTHS = list(FRAME_TERM_WIDTHS)
HIP_IDX = [0, 4, 8, 12]
CALF_IDX = [2, 6, 10, 14]


class FastStatelessMLP(nn.Module):
    obs_mean: torch.Tensor
    obs_inv_std: torch.Tensor
    min_bounds: torch.Tensor
    max_bounds: torch.Tensor

    def __init__(self, hidden=(768, 512, 256)):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(360))
        self.register_buffer("obs_inv_std", torch.ones(360))
        layers = []
        d = 360
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, 16))
        self.net = nn.Sequential(*layers)
        self.register_buffer("min_bounds", torch.tensor([-100.0, -100.0, -5.5, -100.0] * 4))
        self.register_buffer("max_bounds", torch.full((16,), 100.0))

    @torch.jit.export
    def reset(self) -> None:
        return

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        is_1d = obs.dim() == 1
        x_in = obs.unsqueeze(0) if is_1d else obs
        x = ((x_in - self.obs_mean) * self.obs_inv_std).clamp(-10.0, 10.0)
        y = self.net(x).clamp(self.min_bounds, self.max_bounds)
        return y.squeeze(0) if is_1d else y


class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def pack_term_major_oldest_first(hist: torch.Tensor) -> torch.Tensor:
    return torch.cat([blk.flatten(1) for blk in hist.split(TERM_WIDTHS, dim=2)], dim=1)


def verify_packer():
    h = torch.randn(8, 6, 60)
    packed = pack_term_major_oldest_first(h)
    unpacked = history_frames(packed, 6, True, TERM_WIDTHS)
    diff = (unpacked - h).abs().max().item()
    assert diff == 0.0, f"packer mismatch: {diff}"
    print(f"Verified packer bit-exact diff={diff}", flush=True)


def export_mlp(model: FastStatelessMLP, out_dir: Path, tag: str, hidden=(768, 512, 256)):
    out_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = FastStatelessMLP(hidden)
    m_cpu.load_state_dict(model.state_dict())
    m_cpu.eval().cpu()
    scripted = torch.jit.script(m_cpu)
    pt_path = out_dir / "final.pt"
    scripted.save(str(pt_path))
    m_a = torch.jit.load(str(pt_path), map_location="cpu").eval()
    m_b = torch.jit.load(str(pt_path), map_location="cpu").eval()
    torch.manual_seed(0)
    seq = [torch.randn(1, 360) for _ in range(6)]
    with torch.no_grad():
        for x in seq:
            _ = m_a(x)
        m_a.reset()
        ya = m_a(seq[0]).clone()
        yb = m_b(seq[0]).clone()
        assert (ya - yb).abs().max().item() == 0.0 and torch.isfinite(ya).all()
    with torch.inference_mode():
        m_a.reset()
        for x in seq:
            _ = m_a(x)
        m_a.reset()
        yc = m_a(seq[0]).clone()
        m_a.reset()
        yd = m_a(seq[0].squeeze(0)).clone()
        assert (yc - yb).abs().max().item() == 0.0 and (yc.squeeze(0) - yd).abs().max().item() == 0.0
    pcount = sum(p.numel() for p in m_cpu.parameters())
    assert pcount <= 1_000_000, f"params {pcount} > 1M"
    shutil.copy2(DEPLOY_SRC, out_dir / "deploy.yaml")
    torch.save(m_cpu.state_dict(), out_dir / f"weights_{tag}.pt")
    print(f"[{tag}] Exported {pt_path} ({pt_path.stat().st_size:,} B, params={pcount:,}, rvf=0.0, inf_mode=PASS)", flush=True)


def main():
    verify_packer()
    device = torch.device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream(device=device))
    torch.manual_seed(23)

    cfg = load_robot_config(U6A / "ppo_config.json")
    cfg = replace(
        cfg,
        device="cuda:0",
        robot=replace(
            cfg.robot,
            robot_xml_path=Path("/workspace/xterra_s4/assets/robot/xmls/dhav1w.xml"),
            is_self_contact_terminal=True,
            ipsilateral_floor_m=0.14,
            calf_action_min=-5.5,
        ),
        backend=replace(cfg.backend, offcenter_push_share=0.92, thermal_derate_max=0.10),
        stages=replace(cfg.stages, belief_path=None),
        ppo=replace(cfg.ppo, env_count=384),
        world=replace(cfg.world, base=replace(cfg.world.base, nominal_share=0.45)),
        commands=replace(cfg.commands, turn_share=0.22, band_weights=(0.04, 0.10, 0.22, 0.24, 0.18, 0.22)),
        costs=replace(
            cfg.costs,
            fk_clearance_floors_m=(0.08, 0.25, 0.24),
            clearance_penalty_weight=2.6,
            hip_limit_rad=0.13,
            torque_shaping_weight=0.25,
            torque_overload_fraction=0.83,
            torque_overload_run_s=0.06,
        ),
    )

    N = 384
    kxb_settings = {
        "name": "primary_KXB",
        "policy_path": "/workspace/xterra_s4/results/dark_compare/primary_KXB_R6_WTX/final.pt",
        "deploy_path": "/workspace/xterra_s4/results/dark_compare/primary_KXB_R6_WTX/deploy.yaml",
        "scripts_dir": "/workspace/xterra_s4/assets/teachers/scripts",
        "wheel_shim": "velocity_ratio",
    }
    print("U13A: Loading pure primary_KXB teacher (worker_count=16)...", flush=True)
    kxb = TeamTeacher(kxb_settings, cfg.robot, N, device, worker_count=16)
    constraint = build_constraint(cfg.constraint, "cuda:0")
    env = _environment(cfg, constraint, zero_belief=True)

    actor_obs, critic_obs = env.reset()
    hist = actor_obs[:, :60].unsqueeze(1).repeat(1, 6, 1)
    prev_speed = env.parts.backend.reading.joint_velocities_rad_s[:N].clone()
    ones_active = torch.ones(N, dtype=torch.bool, device=device)

    hidden = (768, 512, 256)
    student = FastStatelessMLP(hidden).to(device)
    def_pos = torch.tensor(DEFAULT_JOINT_POSITIONS_RAD, device=device)
    act_scales = torch.tensor([HIP_ACTION_SCALE_RAD, THIGH_CALF_ACTION_SCALE_RAD, THIGH_CALF_ACTION_SCALE_RAD, WHEEL_ACTION_SCALE_RAD_S] * 4, device=device)
    j_weights = torch.tensor([1.5, 2.0, 2.0, 0.5] * 4, device=device)

    # ===== STAGE 1: 3-ROUND CLEAN STATELESS DAGGER (ZERO GRU DRIFT, ZERO STATIC CLAMP) =====
    betas = [1.0, 0.55, 0.20]
    ticks_per_round = 240
    all_x, all_y = [], []
    opt = torch.optim.Adam(student.parameters(), lr=1e-3, weight_decay=1e-5)

    for r_idx, beta in enumerate(betas):
        t0 = time.time()
        ep_obs = [[] for _ in range(N)]
        ep_act = [[] for _ in range(N)]
        ep_bad = [False] * N
        safe_x, safe_y = [], []
        dropped_eps = 0
        uses_t = (torch.rand(N, device=device) < beta)
        student.eval()

        with torch.no_grad():
            for t in range(ticks_per_round):
                obs_360 = pack_term_major_oldest_first(hist)
                cur_frame = actor_obs[:, :60]
                backend = env.parts.backend
                speed = backend.reading.joint_velocities_rad_s[:N]
                worlds = backend.worlds[:N]
                starts = env.last_reset_mask[:N]

                kxb.submit(cur_frame, speed, prev_speed, backend.last_actions[:N], worlds, starts, ones_active)
                s_act = student(obs_360)
                t_act = kxb.collect()
                prev_speed.copy_(speed)

                t_act = torch.clamp(t_act, student.min_bounds, student.max_bounds)
                exec_act = t_act if r_idx == 0 else torch.where(uses_t.unsqueeze(1), t_act, s_act)

                step_obs_cpu = obs_360.cpu()
                step_act_cpu = t_act.cpu()
                finite_mask = torch.isfinite(obs_360).all(1) & torch.isfinite(t_act).all(1)

                step = env.step(exec_act, torch.full_like(exec_act, 0.1))
                terminated = (step.dones & ~step.time_outs) | env.last_measured_fall_mask | env.last_measured_self_contact_mask | env.last_nonfinite_mask | (~finite_mask)

                f_np = finite_mask.cpu().tolist()
                term_np = terminated.cpu().tolist()
                done_np = step.dones.cpu().tolist()
                for i in range(N):
                    if not f_np[i]:
                        ep_bad[i] = True
                    else:
                        ep_obs[i].append(step_obs_cpu[i])
                        ep_act[i].append(step_act_cpu[i])
                    if term_np[i]:
                        ep_bad[i] = True
                    if done_np[i]:
                        if (not ep_bad[i]) and len(ep_obs[i]) >= 8:
                            safe_x.append(torch.stack(ep_obs[i]))
                            safe_y.append(torch.stack(ep_act[i]))
                        elif ep_bad[i]:
                            dropped_eps += 1
                        ep_obs[i].clear()
                        ep_act[i].clear()
                        ep_bad[i] = False

                uses_t = torch.where(step.dones, torch.rand(N, device=device) < beta, uses_t)
                actor_obs, critic_obs = step.actor_observations, step.critic_observations
                nf = actor_obs[:, :60]
                hist = torch.where(step.dones[:, None, None], nf.unsqueeze(1), torch.cat([hist[:, 1:], nf.unsqueeze(1)], dim=1))

            for i in range(N):
                if (not ep_bad[i]) and len(ep_obs[i]) >= 20:
                    safe_x.append(torch.stack(ep_obs[i]))
                    safe_y.append(torch.stack(ep_act[i]))

        rx = torch.cat(safe_x, dim=0)
        ry = torch.cat(safe_y, dim=0)
        all_x.append(rx)
        all_y.append(ry)
        ds_x = torch.cat(all_x, dim=0)
        ds_y = torch.cat(all_y, dim=0)

        if r_idx == 0:
            mu = ds_x.mean(dim=0).to(device)
            sd = ds_x.std(dim=0).clamp_min(1e-3).to(device)
            student.obs_mean.copy_(mu)
            student.obs_inv_std.copy_(1.0 / sd)

        student.train()
        lr_now = 1e-3 if r_idx < 2 else 3.0e-4
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        epochs = 18 if r_idx < 2 else 24
        n_samp = ds_x.shape[0]
        last_loss = 0.0
        for ep_i in range(epochs):
            perm = torch.randperm(n_samp)
            losses = []
            for idx in perm.split(2048):
                bx = ds_x[idx].to(device)
                by = ds_y[idx].to(device)
                pred = student(bx)
                el = F.smooth_l1_loss(pred, by, reduction="none", beta=0.15)
                loss = (el * j_weights).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
                losses.append(float(loss.detach()))
            last_loss = sum(losses) / len(losses)
        print(f"U13A DAGGER r{r_idx} beta={beta:.2f} samples+={rx.shape[0]} total={n_samp} dropped={dropped_eps} loss={last_loss:.5f} ({time.time()-t0:.1f}s)", flush=True)

    del kxb, all_x, all_y, ds_x, ds_y, rx, ry, env
    gc.collect()
    torch.cuda.empty_cache()

    export_mlp(student, OUT / "exported_dagger", "u13a_dagger", hidden)
    subprocess.Popen(
        [
            "bash", "-c",
            f"nice -n 15 /workspace/xterra_s4/venv/bin/python /workspace/eval_bundle/eval_smoke_proxy.py --dir {OUT}/exported_dagger --delay-ms 25 > {OUT}/smoke_dagger.log 2>&1 && "
            f"nice -n 15 /workspace/xterra_s4/venv/bin/python /workspace/eval_bundle/official_bench_package/run_benchmark.py "
            f"--policy {OUT}/exported_dagger/final.pt --deploy {OUT}/exported_dagger/deploy.yaml "
            f"--out {OUT}/ob_realistic_dagger --mode all --n-random 60 --workers 24 --include-uneven --realistic "
            f"> {OUT}/ob_realistic_dagger.log 2>&1"
        ],
        start_new_session=True,
    )

    # ===== STAGE 2: WARM-CRITIC PPO (SLAM PENALTY + ZERO SC/FALL + SPRINT UNLOCK) =====
    print("Starting Stage 2: U13A Stateless PPO (N=512, impact-velocity slam penalty + sprint unlock)...", flush=True)
    N = 512
    cfg2 = replace(cfg, ppo=replace(cfg.ppo, env_count=N))
    constraint2 = build_constraint(cfg2.constraint, "cuda:0")
    env = _environment(cfg2, constraint2, zero_belief=True)
    actor_obs, critic_obs = env.reset()
    hist = actor_obs[:, :60].unsqueeze(1).repeat(1, 6, 1)

    anchor_mlp = copy.deepcopy(student).eval()
    for p in anchor_mlp.parameters():
        p.requires_grad_(False)

    log_std = nn.Parameter(torch.full((16,), math.log(0.11), device=device))
    critic = Critic(critic_obs.shape[1]).to(device)
    lr_actor = 4.0e-5
    actor_opt = torch.optim.Adam(list(student.parameters()) + [log_std], lr=lr_actor)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1.5e-3)

    tnames = env.term_names
    R_cnt = env.reward_term_count
    rw_map = {
        "R1_forward_0-1": 12.0, "R1_forward_1-3": 26.0, "R1_forward_3-5": 95.0,
        "R1_forward_5-8": 110.0, "R1_forward_8-9": 140.0, "R1_forward_9+": 180.0,
        "R2_progress": 32.0, "R3_high_speed": 75.0, "R4_backward": 12.0,
        "R5_sideways": 10.0, "R6_turning": 50.0, "R7_heading": 55.0,
        "R8_pose": 10.0, "R_wheel_prespin": 2.0, "R_stance_retract_vel": 2.0,
        "R_highstride_air_time": 1.0, "R_alive_bonus": 3.0,
    }
    cw_map = {
        "C1_fall": 95.0, "C2_leg_hit": 95.0, "C3_torque": 6.5,
        "C4_joint_acceleration": 1e-5, "C5a_action_jitter": 0.02,
        "C5b_speed_scaled_jitter": 0.007, "C6_body_jerk": 0.2,
        "C7_attitude": 7.0, "C8_height_hips": 7.5, "C9_wheels": 0.3,
        "C10_stance": 0.0, "C11_cost_of_transport": 0.12,
        "C12_standstill": 12.0, "C13_policy_spread": 0.0,
    }
    term_weights = torch.tensor(
        [rw_map.get(n, 0.0) if i < R_cnt else -cw_map.get(n, 0.0) for i, n in enumerate(tnames)],
        device=device, dtype=torch.float32,
    )

    T_steps = 48
    gamma, lam = 0.99, 0.95
    WARMUP = 15
    TOTAL_UPDS = WARMUP + 80

    for upd in range(1, TOTAL_UPDS + 1):
        t0 = time.time()
        b_obs = torch.zeros(T_steps, N, 360, device=device)
        b_cobs = torch.zeros(T_steps, N, critic_obs.shape[1], device=device)
        b_act = torch.zeros(T_steps, N, 16, device=device)
        b_logp = torch.zeros(T_steps, N, device=device)
        b_rew = torch.zeros(T_steps, N, device=device)
        b_done = torch.zeros(T_steps, N, device=device)
        b_val = torch.zeros(T_steps, N, device=device)

        ep_falls = 0
        ep_scs = 0
        ep_cols = 0
        ep_slams = 0
        student.eval()
        critic.eval()
        with torch.no_grad():
            std = torch.exp(log_std.clamp(math.log(0.06), math.log(0.18)))
            for s in range(T_steps):
                o360 = pack_term_major_oldest_first(hist)
                b_obs[s] = o360
                b_cobs[s] = critic_obs
                mu = student(o360)
                val = critic(critic_obs)
                dist = torch.distributions.Normal(mu, std)
                raw_a = dist.sample()
                logp = dist.log_prob(raw_a).sum(-1)
                exec_a = raw_a.clamp(student.min_bounds, student.max_bounds)

                step = env.step(exec_a, std.unsqueeze(0).expand_as(exec_a))
                r = (step.term_values * term_weights).sum(dim=1)
                r = torch.where(torch.isfinite(r), r, torch.zeros_like(r))

                sc_hit = env.last_measured_self_contact_mask
                any_col = sc_hit | env.last_contact_mask
                fall_hit = env.last_measured_fall_mask
                q_cur = def_pos + step.actor_observations[:, 9:25]
                dq_cur = step.actor_observations[:, 25:41] * 20.0
                calf_q = q_cur[:, CALF_IDX]
                calf_dq = dq_cur[:, CALF_IDX]
                slam_mask = (calf_q > -1.00) & (calf_dq > 2.5)
                slam_e = torch.where(slam_mask, (calf_dq - 2.5).square(), torch.zeros_like(calf_dq)).sum(1).clamp_max(200.0)
                r = r - 0.15 * slam_e
                r = torch.where(any_col, r - 25.0, r)
                r = torch.where(fall_hit, r - 35.0, r)

                b_act[s] = raw_a
                b_logp[s] = logp
                b_rew[s] = r * 0.01
                b_done[s] = step.dones.float()
                b_val[s] = val
                ep_falls += int(fall_hit.sum().item())
                ep_scs += int(sc_hit.sum().item())
                ep_cols += int(any_col.sum().item())
                ep_slams += int(slam_mask.any(1).sum().item())

                actor_obs, critic_obs = step.actor_observations, step.critic_observations
                nf = actor_obs[:, :60]
                hist = torch.where(step.dones[:, None, None], nf.unsqueeze(1), torch.cat([hist[:, 1:], nf.unsqueeze(1)], dim=1))

            next_val = critic(critic_obs)
            adv = torch.zeros_like(b_rew)
            last_gae = 0.0
            for s in reversed(range(T_steps)):
                nv = next_val if s == T_steps - 1 else b_val[s + 1]
                nonterm = 1.0 - b_done[s]
                delta = b_rew[s] + gamma * nv * nonterm - b_val[s]
                last_gae = delta + gamma * lam * nonterm * last_gae
                adv[s] = last_gae
            ret = adv + b_val

        f_obs = b_obs.reshape(-1, 360)
        f_cobs = b_cobs.reshape(-1, critic_obs.shape[1])
        f_act = b_act.reshape(-1, 16)
        f_old_lp = b_logp.reshape(-1)
        f_adv = (adv.reshape(-1) - adv.mean()) / adv.std().clamp_min(1e-6)
        f_ret = ret.reshape(-1)
        with torch.no_grad():
            f_anchor = anchor_mlp(f_obs)
            low_or_turn = (f_obs[:, 15] <= 5.5) | (f_obs[:, 17].abs() > 0.25)
            f_anch_w = torch.where(low_or_turn, 0.008, 0.0)

        critic.train()
        if upd <= WARMUP:
            v_losses = []
            for ep_i in range(4):
                perm = torch.randperm(f_obs.shape[0], device=device)
                for idx in perm.split(4096):
                    vl = F.mse_loss(critic(f_cobs[idx]), f_ret[idx])
                    critic_opt.zero_grad()
                    vl.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()
                    v_losses.append(float(vl.detach()))
            if upd in (1, 10, 15):
                vx_m = float(env.last_achieved_vx_m_s.nanmean().item()) if env.last_achieved_vx_m_s is not None else 0.0
                print(f"WARMUP u{upd:02d}: vloss={sum(v_losses)/len(v_losses):.3f} vx={vx_m:.2f} falls={ep_falls} sc={ep_scs} col={ep_cols} slams={ep_slams} ({time.time()-t0:.1f}s)", flush=True)
            continue

        student.train()
        kls = []
        stop_early = False
        for ep_i in range(4):
            if stop_early:
                break
            perm = torch.randperm(f_obs.shape[0], device=device)
            for idx in perm.split(4096):
                mu = student(f_obs[idx])
                std_now = torch.exp(log_std.clamp(math.log(0.06), math.log(0.18)))
                dist = torch.distributions.Normal(mu, std_now)
                lp = dist.log_prob(f_act[idx]).sum(-1)
                ratio = torch.exp((lp - f_old_lp[idx]).clamp(-4.0, 4.0))
                kl = float((f_old_lp[idx] - lp).mean().detach())
                kls.append(kl)
                a_b = f_adv[idx]
                pg_loss = -torch.min(ratio * a_b, ratio.clamp(0.85, 1.15) * a_b).mean()
                v_loss = F.mse_loss(critic(f_cobs[idx]), f_ret[idx])
                anch = ((mu - f_anchor[idx]).square().mean(1) * f_anch_w[idx]).mean()
                q_tgt = def_pos + act_scales * mu
                hip_pen = F.relu(q_tgt[:, HIP_IDX].abs() - 0.14).square().mean()
                fk = planar_fk_clearance_loss(mu, def_pos, act_scales, 0.24)
                a_loss = pg_loss + anch + 0.35 * hip_pen + 0.35 * fk - 0.001 * dist.entropy().mean()
                actor_opt.zero_grad()
                critic_opt.zero_grad()
                a_loss.backward()
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(list(student.parameters()) + [log_std], 0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                actor_opt.step()
                critic_opt.step()
                if kl > 0.022:
                    stop_early = True
                    break

        mean_kl = sum(kls) / max(1, len(kls))
        if mean_kl > 0.016:
            lr_actor = max(1.2e-5, lr_actor * 0.85)
        elif mean_kl < 0.006:
            lr_actor = min(6.0e-5, lr_actor * 1.1)
        for pg in actor_opt.param_groups:
            pg["lr"] = lr_actor

        act_upd = upd - WARMUP
        if act_upd % 10 == 0 or act_upd in (1, 5):
            vx_m = float(env.last_achieved_vx_m_s.nanmean().item()) if env.last_achieved_vx_m_s is not None else 0.0
            print(f"PPO u{act_upd:03d}: rew={float(b_rew.mean()):.3f} vx={vx_m:.2f} falls={ep_falls} sc={ep_scs} col={ep_cols} slams={ep_slams} kl={mean_kl:.4f} lr={lr_actor:.1e} ({time.time()-t0:.1f}s)", flush=True)

        if act_upd in (30, 60, 80):
            edir = OUT / f"exported_u{act_upd}"
            export_mlp(student, edir, f"u13a_u{act_upd}", hidden)
            subprocess.Popen(
                ["bash", "-c", f"nice -n 15 /workspace/xterra_s4/venv/bin/python /workspace/eval_bundle/eval_smoke_proxy.py --dir {edir} --delay-ms 25 > {OUT}/smoke_u{act_upd}.log 2>&1"],
                start_new_session=True,
            )


if __name__ == "__main__":
    main()
