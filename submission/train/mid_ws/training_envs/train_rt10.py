#!/usr/bin/env python3
"""Robust-terrain trainer: train_smooth9 (same physics, P50 legs, symmetry loss, export) plus
  * terrain mix (--terrains JSON, the launch env's RLX_TERRAINS menu) instead of the infinite plane,
    with a no-penalty time-out near the edge of the terrain grid (a fall-penalised edge teaches PPO to slow down),
  * base height terms measured above the terrain (terrain_scan sensor) instead of world z,
  * force pushes on the base (--fpush N_LO,N_HI, mostly sideways in the body frame, 0.08-0.25 s) instead of
    velocity kicks; while a push acts and for --yield_s after it, the anti-sway / lane / heading penalties are
    scaled by --yield_keep (the robot may move with the push instead of fighting it),
  * planted low-speed rolling: leg joint speed penalty on straight commands below --still_v (ramped out by
    --still_v + 1 m/s), skipped while pushed,
  * optional pitch-rate penalty (--pitch_rate_w) for calmer braking.

usage: run_rt10.sh RUN WARM_CKPT [train_rt10 flags] [train_smooth9 flags]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

UP50_DIR = Path(__file__).resolve().parent
if str(UP50_DIR) not in sys.path:
    sys.path.insert(0, str(UP50_DIR))

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--terrains", type=str, default="")
ap.add_argument("--edge_margin", type=float, default=4.0)
ap.add_argument("--fpush", type=str, default="")  # "150,350" N
ap.add_argument("--fpush_dur", type=str, default="0.08,0.25")
ap.add_argument("--fpush_cool", type=str, default="2.0,5.0")
ap.add_argument("--fpush_side", type=float, default=0.8)  # share of pushes within +-30 deg of body-lateral
ap.add_argument("--yield_s", type=float, default=1.2)
ap.add_argument("--yield_keep", type=float, default=0.1)
ap.add_argument("--still_v", type=float, default=0.0)  # 0 = off
ap.add_argument("--still_w", type=float, default=0.02)
ap.add_argument("--still_pose", type=float, default=0.0)
ap.add_argument("--still_roll", type=float, default=0.0)
ap.add_argument("--pitch_rate_w", type=float, default=0.0)
ap.add_argument("--z_rel", type=int, default=1)
ap.add_argument("--z_floor", type=float, default=0.38)
ap.add_argument("--stop_frac", type=float, default=0.0)  # share of resamples from >= stop_vmin that become 0
ap.add_argument("--stop_vmin", type=float, default=2.0)
ap.add_argument("--over_w", type=float, default=0.0)
RT, REST = ap.parse_known_args()
sys.argv = [sys.argv[0]] + REST

if RT.terrains:
    os.environ["RLX_TERRAINS"] = RT.terrains

import train_smooth9 as SM  # noqa: E402
import train_unified as TU  # noqa: E402

YIELD_TERMS = (
    "sm9_lat_vel",
    "sm9_lat_acc",
    "sm9_roll_rate",
    "sm9_roll_wall",
    "sm9_roll",
    "x_lane",
    "track_ang_vel_z",
    "yaw_two_scale_tracking",
    "strafe_two_scale_tracking",
    "sm9_lr_sync",
)


# --------------------------------------------------------------------------- ULTRA v2 stance terms
_HIP_OUT_SIGN = (1.0, -1.0, 1.0, -1.0)  # FL FR RL RR: hip axis is +x for all legs -> +q moves a foot toward +y


def make_hip_splay_asym(out_free: float):
    """hip_splay_guard_speed_cond with the OUTWARD side free up to max(q_lim, out_free). Inward stays as before."""

    def hip_splay_guard_asym(env, q_max_low: float = 0.06, q_max_high: float = 0.20, strafe_relax: float = 0.35):
        import rewards as REW

        ids = REW._get_ids(env)
        q_hip = env.scene["robot"].data.joint_pos[:, ids["hip_jids"]]
        sgn = torch.tensor(_HIP_OUT_SIGN, device=q_hip.device, dtype=q_hip.dtype)
        q_out = q_hip * sgn
        cmd = env.command_manager.get_command("twist")
        s_vx = torch.clamp((cmd[:, 0].abs() - 4.0) / 3.0, 0.0, 1.0)
        s_vy = torch.clamp((cmd[:, 1].abs() - 0.08) / 0.12, 0.0, 1.0)
        q_lim = (q_max_low + s_vx * (q_max_high - q_max_low) + strafe_relax * s_vy).unsqueeze(1)
        ex_in = torch.clamp(-q_out - q_lim, min=0.0)
        ex_out = torch.clamp(q_out - torch.clamp(q_lim, min=out_free), min=0.0)
        w_speed = (3.0 - 2.0 * s_vx) * (1.0 - 0.85 * s_vy)
        if not getattr(env, "_ultra_asym_logged", False):
            env._ultra_asym_logged = True
            print(
                f"[rt10v2] hip_splay_guard_asym ACTIVE out_free={out_free} mean q_out={float(q_out.mean()):.3f}",
                flush=True,
            )
        return w_speed * (torch.square(ex_in) + torch.square(ex_out)).sum(dim=1)

    return hip_splay_guard_asym


def hip_wide_target(env, a_star: float = 0.10, v_on: float = 2.5, v_full: float = 3.5) -> torch.Tensor:
    """(q_out - a_star)^2 summed over the 4 hips, faded in with |cmd vx| from v_on to v_full (gallop band)."""
    import rewards as REW

    ids = REW._get_ids(env)
    q_hip = env.scene["robot"].data.joint_pos[:, ids["hip_jids"]]
    sgn = torch.tensor(_HIP_OUT_SIGN, device=q_hip.device, dtype=q_hip.dtype)
    cmd = env.command_manager.get_command("twist")
    g = torch.clamp((cmd[:, 0].abs() - v_on) / max(1e-3, v_full - v_on), 0.0, 1.0)
    out = g * torch.square(q_hip * sgn - a_star).sum(dim=1)
    if not getattr(env, "_ultra_wide_logged", False):
        env._ultra_wide_logged = True
        print(
            f"[rt10v2] hip_wide_target ACTIVE a*={a_star} v_on={v_on}; mean q_out now {float((q_hip * sgn).mean()):.3f}",
            flush=True,
        )
    return out


# --------------------------------------------------------------------------- ULTRA v3: H10 "steer into the skid"
# Evidence (2026-12-06, shipped V5 bench traces, 181 gallop pushes): max body sideslip |beta| in the 1 s after a push
# separates outcomes (<=10 deg: 0/47 bad; >30 deg: 74 % bad; >45 deg: 9/9 bad). Training charged heading drift and
# rewarded stride yaw tracking THROUGH the push window and paid sf_yield_track for lateral body-frame velocity along the
# push, i.e. it paid for sideslip. v3 (SF_SKID_W>0): pay small |beta| inside the push window, gate heading-drift and
# yaw-EMA there (heading-drift integrator re-zeroed in the window, so the new heading is the reference afterwards),
# and drop sf_yield_track (SF_SKID_YT_OFF=1 default).
def skid_align(env, window_s: float = 0.8, sigma_deg: float = 20.0, v_min: float = 1.0) -> torch.Tensor:
    robot = env.scene["robot"]
    v = robot.data.root_link_lin_vel_b
    vxy = torch.linalg.norm(v[:, :2], dim=1)
    beta = torch.atan2(v[:, 1], torch.clamp(v[:, 0], min=0.3))
    sig = float(sigma_deg) * 3.141592653589793 / 180.0
    win = (_push_age(env) < float(window_s)) & (vxy > float(v_min)) & (-robot.data.projected_gravity_b[:, 2] > 0.7)
    if hasattr(env, "episode_length_buf"):
        win = win & (env.episode_length_buf > 1)
    out = win.float() * torch.exp(-torch.square(beta / sig))
    if not getattr(env, "_ultra_skid_logged", False) and bool(win.any()):
        env._ultra_skid_logged = True
        print(
            f"[rt10v3] skid_align ACTIVE: {int(win.sum())} envs in window, median |beta| there "
            f"{float(beta[win].abs().median()) * 57.2958:.1f} deg",
            flush=True,
        )
    return out


def _skid_hd(func, keep: float):
    assert not isinstance(func, type), "sf_heading_drift is expected to be a plain function"

    def g(env, **kw):
        out = func(env, **kw)
        win = yield_gate(env) > 0.5
        st = getattr(env, "_sf_hd_state", None)
        if st is not None and st["psi"].shape[0] == env.num_envs:
            st["psi"] = torch.where(win, torch.zeros_like(st["psi"]), st["psi"])
        return out * (1.0 - (1.0 - keep) * win.float())

    g.__name__ = "skid_heading_drift"
    return g


def install_skid(r) -> None:
    from mjlab.managers.reward_manager import RewardTermCfg

    w = float(os.environ.get("SF_SKID_W", "0") or 0.0)
    if w <= 0.0:
        return
    keep = float(os.environ.get("SF_SKID_GATE", "0.0"))
    sig = float(os.environ.get("SF_SKID_SIG", "20"))
    done = []
    if "sf_heading_drift" in r:
        r["sf_heading_drift"].func = _skid_hd(r["sf_heading_drift"].func, keep)
        done.append("sf_heading_drift(+psi reset)")
    if "sf_yaw_ema" in r:
        r["sf_yaw_ema"].func = gated(r["sf_yaw_ema"].func, keep)
        done.append("sf_yaw_ema")
    if os.environ.get("SF_SKID_YT_OFF", "1") == "1" and "sf_yield_track" in r:
        r.pop("sf_yield_track")
        done.append("sf_yield_track REMOVED")
    r["rt_skid_align"] = RewardTermCfg(
        func=skid_align, weight=w, params={"window_s": float(RT.yield_s), "sigma_deg": sig, "v_min": 1.0}
    )
    print(
        f"[rt10v3] H10 skid: rt_skid_align w={w} sigma={sig} deg window={RT.yield_s} s; in-window keep {keep}: {done}",
        flush=True,
    )


# --------------------------------------------------------------------------- push state
def _push_age(env) -> torch.Tensor:
    t = getattr(env, "_rt_push_age", None)
    if t is None or t.shape[0] != env.num_envs:
        t = torch.full((env.num_envs,), 1e3, device=env.device)
        env._rt_push_age = t
    return t


def yield_gate(env) -> torch.Tensor:
    """1 while pushed and for yield_s after the push started, else 0."""
    return (_push_age(env) < RT.yield_s).float()


def make_lateral_push():
    from mjlab.envs.mdp.events import apply_body_impulse

    class LateralForcePush(apply_body_impulse):
        """Horizontal force on the base: magnitude U(force_range), mostly sideways in the body frame."""

        def __call__(
            self, env, env_ids, force_range, torque_range, duration_s, cooldown_s, asset_cfg, body_point_offset=None
        ):
            dt = self._step_dt
            age = _push_age(env)
            age += dt
            if hasattr(env, "episode_length_buf"):
                age[env.episode_length_buf <= 1] = 1e3
            self._time_remaining[self._active] -= dt
            expired = self._active & (self._time_remaining <= 0)
            if expired.any():
                ids = expired.nonzero(as_tuple=False).squeeze(-1)
                z = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
                self._asset.write_external_wrench_to_sim(z, z, env_ids=ids, body_ids=self._body_ids)
                self._active[ids] = False
                self._time_remaining[ids] = 0.0
                self._interval_time_left[ids] = self._sample_cooldown(len(ids))
            self._interval_time_left -= dt
            elig = (~self._active) & (self._interval_time_left <= 0)
            if not elig.any():
                return
            ids = elig.nonzero(as_tuple=False).squeeze(-1)
            n = len(ids)
            mag = torch.rand(n, device=self._device) * (force_range[1] - force_range[0]) + force_range[0]
            side = torch.rand(n, device=self._device) < RT.fpush_side
            ang_side = (torch.rand(n, device=self._device) - 0.5) * (math.pi / 3.0)
            sgn = torch.where(torch.rand(n, device=self._device) < 0.5, -1.0, 1.0)
            ang_b = torch.where(
                side, sgn * (math.pi / 2.0) + ang_side, (torch.rand(n, device=self._device) * 2.0 - 1.0) * math.pi
            )
            q = self._asset.data.root_link_quat_w[ids]  # w x y z
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            a = yaw + ang_b
            f = torch.zeros((n, self._num_bodies, 3), device=self._device)
            f[:, :, 0] = (mag * torch.cos(a)).unsqueeze(1)
            f[:, :, 1] = (mag * torch.sin(a)).unsqueeze(1)
            mk9_push = os.environ.get("SF_MK9_PUSH", "0").strip().lower() in ("1", "true", "yes")
            if mk9_push:
                down_p = float(os.environ.get("SF_PUSH_DOWN_P", "0.25"))
                down_frac = float(os.environ.get("SF_PUSH_DOWN_FRAC", "0.5"))
                is_down = torch.rand(n, device=self._device) < down_p
                fz = -torch.rand(n, device=self._device) * down_frac * mag
                f[:, :, 2] = torch.where(is_down, fz, torch.zeros_like(fz)).unsqueeze(1)
            tq = torch.zeros_like(f)
            if mk9_push and body_point_offset is None:
                # MK9 hit sites: CoM (default 0.30), 4 hips (default 0.50; SF_PUSH_HIP_P), trunk (remainder) -> roll/yaw torque
                from mjlab.utils.lab_api.math import quat_apply  # noqa: PLC0415

                u_site = torch.rand(n, device=self._device)
                hip_p = max(0.0, min(0.85, float(os.environ.get("SF_PUSH_HIP_P", "0.50"))))
                com_p = max(0.0, 0.80 - hip_p)
                # hip_link origin relative to the base CoM, base LINK frame (bench: xpos[hip] - xipos[base])
                hips = torch.tensor(
                    [
                        [0.2235, 0.0535, 0.0116],
                        [0.2235, -0.0535, 0.0116],
                        [-0.2235, 0.0535, 0.0116],
                        [-0.2235, -0.0535, 0.0116],
                    ],
                    device=self._device,
                    dtype=torch.float32,
                )
                # ULTRA v2: SF_PUSH_REAR_P = probability a hip push hits a REAR hip (0.5 = uniform, the old behaviour)
                _rear_p = max(0.0, min(1.0, float(os.environ.get("SF_PUSH_REAR_P", "0.5"))))
                _rear = (torch.rand(n, device=self._device) < _rear_p).long()
                _side = torch.randint(0, 2, (n,), device=self._device)
                hip_off = hips[2 * _rear + _side]  # rows: 0 FL, 1 FR, 2 RL, 3 RR
                trunk_off = (torch.rand((n, 3), device=self._device) * 2.0 - 1.0) * torch.tensor(
                    [0.30, 0.12, 0.08], device=self._device, dtype=torch.float32
                )
                off = torch.zeros((n, 3), device=self._device, dtype=torch.float32)
                off = torch.where(
                    (u_site >= com_p).unsqueeze(-1) & (u_site < com_p + hip_p).unsqueeze(-1), hip_off, off
                )
                off = torch.where((u_site >= com_p + hip_p).unsqueeze(-1), trunk_off, off)
                off = off.unsqueeze(1).expand(n, self._num_bodies, 3).reshape(n * self._num_bodies, 3)
                # LINK frame, not body_com_quat_w: that one is the principal-axes frame (xquat * body_iquat) and the
                # base's is turned 180 deg about (x+z), which maps an offset (x, y, z) to (z, -y, x).
                bq = self._asset.data.body_link_quat_w[ids][:, self._body_ids]
                ow = quat_apply(bq.reshape(-1, 4), off).reshape(n, self._num_bodies, 3)
                tq = torch.cross(ow, f, dim=-1)
                if n >= 32 and not getattr(self, "_rt_site_logged", False):
                    is_hip = (u_site >= com_p) & (u_site < com_p + hip_p)
                    tz = tq[:, 0, 2].abs()
                    print(
                        f"[rt10] push sites (n={n}): com {float((u_site < com_p).float().mean()):.2f} "
                        f"hip {float(is_hip.float().mean()):.2f} trunk {float((u_site >= com_p + hip_p).float().mean()):.2f}; "
                        f"hip pushes: |yaw torque| / force = {float((tz[is_hip] / mag[is_hip].clamp(min=1.0)).mean()) if bool(is_hip.any()) else 0.0:.3f} m "
                        f"(a purely sideways push at a hip gives 0.224); rear share of hip pushes "
                        f"{float(_rear[is_hip].float().mean()) if bool(is_hip.any()) else 0.0:.2f}",
                        flush=True,
                    )
                    self._rt_site_logged = True
            elif body_point_offset is not None:
                off = torch.tensor(body_point_offset, device=self._device, dtype=torch.float32).expand(
                    n * self._num_bodies, 3
                )
                from mjlab.utils.lab_api.math import quat_apply  # noqa: PLC0415

                bq = self._asset.data.body_com_quat_w[ids][:, self._body_ids]
                ow = quat_apply(bq.reshape(-1, 4), off).reshape(n, self._num_bodies, 3)
                tq = torch.cross(ow, f, dim=-1)
            self._asset.write_external_wrench_to_sim(f, tq, env_ids=ids, body_ids=self._body_ids)
            self._time_remaining[ids] = (
                torch.rand(n, device=self._device) * (duration_s[1] - duration_s[0]) + duration_s[0]
            )
            self._active[ids] = True
            cool = self._sample_cooldown(n)
            if mk9_push:
                burst_p = float(os.environ.get("SF_PUSH_BURST_P", "0.35"))
                burst_gap = torch.rand(n, device=self._device) * 1.0 + 0.5  # 0.5-1.5 s burst interval
                cool = torch.where(torch.rand(n, device=self._device) < burst_p, burst_gap, cool)
            self._interval_time_left[ids] = cool
            age[ids] = 0.0

    return LateralForcePush


# --------------------------------------------------------------------------- RA-RL-lite push adversary
def make_adv_push():
    """ULTRA RA-RL-lite (2026-12-06): a learned, spec-bounded push adversary (on when SF_ADV_P > 0 and SF_MK9_PUSH=1).

    With probability SF_ADV_P a push trigger is handed to a small policy nu(a|s). It sees the robot state at the trigger
    (body velocity, angular velocity, gravity, command, leg joint positions/velocities, wheel contacts) and picks the hit
    site (CoM, FL/FR/RL/RR hip, trunk front, trunk rear), the body-frame direction (8 sectors, +-22.5 deg jitter), the
    magnitude (0.70 / 0.85 / 1.00 x the force-range maximum) and a delay of 0..SF_ADV_DELAY_MAX policy steps in steps of
    2 (which gait phase it hits). Duration, cooldown, burst rule, force cap and the downward component are the same as
    for the random pushes, so the adversary stays inside the training push spec. The rest of the pushes stay random.
    nu is trained by REINFORCE with a learned baseline on the damage in the SF_ADV_WIN s after the push starts:
    1 for an episode failure (any non-timeout termination: fall, self-strike, ...) + 0.5 x self-contact seen (when no
    failure) + 0.3 x min(max sideslip / 0.8 rad, 1) + 0.2 x min(max tilt / 1 rad, 1). The protagonist PPO is unchanged.
    Outcomes of random pushes are tracked with the same rule, for the log only."""
    Base = make_lateral_push()
    N_SITE, N_DIR, N_MAG = 7, 8, 3
    MAGS = (0.70, 0.85, 1.00)
    SITE_NAMES = ("com", "FL", "FR", "RL", "RR", "trunkF", "trunkR")

    class AdvForcePush(Base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            dev, n = self._device, self._num_envs
            self._adv_p = float(os.environ.get("SF_ADV_P", "0.5"))
            self._adv_win = float(os.environ.get("SF_ADV_WIN", "2.0"))
            self._adv_dstep = 2
            self._n_delay = int(os.environ.get("SF_ADV_DELAY_MAX", "20")) // self._adv_dstep + 1
            self._adv_ent = float(os.environ.get("SF_ADV_ENT", "0.01"))
            self._adv_epochs = max(1, int(os.environ.get("SF_ADV_EPOCHS", "1") or 1))  # v5: passes per batch (v4 = 1)
            self._adv_batch = int(os.environ.get("SF_ADV_BATCH", "2048"))
            self._nh = N_SITE + N_DIR + N_MAG + self._n_delay
            self._fdim = 40
            self._net = torch.nn.Sequential(
                torch.nn.Linear(self._fdim, 128), torch.nn.ELU(), torch.nn.Linear(128, 128), torch.nn.ELU()
            ).to(dev)
            self._head = torch.nn.Linear(128, self._nh + 1).to(dev)
            with torch.no_grad():
                self._head.weight.mul_(0.01)
                self._head.bias.zero_()
            self._params = list(self._net.parameters()) + list(self._head.parameters())
            self._opt = torch.optim.Adam(self._params, lr=float(os.environ.get("SF_ADV_LR", "3e-4")))
            self._fm = torch.zeros(self._fdim, device=dev)
            self._fv = torch.ones(self._fdim, device=dev)
            self._fc = 1e-4
            self._sites = torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [0.2235, 0.0535, 0.0116],
                    [0.2235, -0.0535, 0.0116],
                    [-0.2235, 0.0535, 0.0116],
                    [-0.2235, -0.0535, 0.0116],
                    [0.25, 0.0, 0.05],
                    [-0.25, 0.0, 0.05],
                ],
                device=dev,
                dtype=torch.float32,
            )
            self._wait = torch.full((n,), -1, dtype=torch.long, device=dev)
            self._dec = torch.zeros((n, 4), dtype=torch.long, device=dev)
            self._x = torch.zeros((n, self._fdim), device=dev)
            self._win = torch.full((n,), -1.0, device=dev)
            self._wadv = torch.zeros(n, dtype=torch.bool, device=dev)
            self._bmax = torch.zeros(n, device=dev)
            self._tmax = torch.zeros(n, device=dev)
            self._scs = torch.zeros(n, device=dev)
            self._buf, self._nbuf = [], 0
            self._leg = None
            self._st = dict(an=0, af=0.0, ad=0.0, rn=0, rf=0.0, rd=0.0, upd=0)
            print(
                f"[rt10adv] RA-RL-lite push adversary ON: p={self._adv_p} window {self._adv_win} s, delay 0-"
                f"{(self._n_delay - 1) * self._adv_dstep} steps, sites {SITE_NAMES}, {N_DIR} dirs, mags {MAGS}, "
                f"batch {self._adv_batch}, entropy {self._adv_ent}",
                flush=True,
            )

        # ---------------------------------------------------------------- helpers
        def _features(self, env, ids):
            a = self._asset.data
            if self._leg is None:
                self._leg = torch.as_tensor(
                    self._asset.find_joints((".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))[0],
                    device=self._device,
                    dtype=torch.long,
                )
                assert self._leg.numel() == 12, self._leg
            m = len(ids)
            try:
                cmd = env.command_manager.get_command("twist")[ids][:, :3]
            except Exception:  # noqa: BLE001
                cmd = torch.zeros((m, 3), device=self._device)
            try:
                wc = env.scene["wheels_ground_contact"].data.found[ids]
                if wc.dim() > 2:
                    wc = wc.flatten(2).amax(-1)
                wc = (wc.reshape(m, -1)[:, :4] > 0).float()
            except Exception:  # noqa: BLE001
                wc = torch.zeros((m, 4), device=self._device)
            jp = a.joint_pos[ids][:, self._leg] - a.default_joint_pos[ids][:, self._leg]
            jv = a.joint_vel[ids][:, self._leg] * 0.1
            return torch.cat(
                [a.root_link_lin_vel_b[ids], a.root_link_ang_vel_b[ids], a.projected_gravity_b[ids], cmd, jp, jv, wc],
                dim=1,
            ).float()

        def _normalise(self, f):
            bm, bv, bc = f.mean(0), f.var(0, unbiased=False), float(f.shape[0])
            d = bm - self._fm
            tot = self._fc + bc
            nm = self._fm + d * bc / tot
            nv = (self._fv * self._fc + bv * bc + d * d * self._fc * bc / tot) / tot
            self._fm.copy_(nm)  # in place: state tensors stay normal tensors under inference mode
            self._fv.copy_(nv)
            self._fc = tot
            return torch.clamp((f - self._fm) / torch.sqrt(self._fv + 1e-6), -5.0, 5.0)

        def _split(self, out):
            k = [N_SITE, N_DIR, N_MAG, self._n_delay]
            o, res = 0, []
            for kk in k:
                res.append(out[:, o : o + kk])
                o += kk
            return res, out[:, o]

        def _apply(self, env, ids, mag, ang_b, off, duration_s):
            from mjlab.utils.lab_api.math import quat_apply  # noqa: PLC0415

            n, dev = len(ids), self._device
            prev = torch.zeros(self._num_envs, dtype=torch.bool, device=dev)
            prev[ids] = True
            self._finalise(prev & (self._win >= 0.0), torch.zeros_like(prev))  # burst inside an open window
            q = self._asset.data.root_link_quat_w[ids]
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            ang = yaw + ang_b
            f = torch.zeros((n, self._num_bodies, 3), device=dev)
            f[:, :, 0] = (mag * torch.cos(ang)).unsqueeze(1)
            f[:, :, 1] = (mag * torch.sin(ang)).unsqueeze(1)
            down_p = float(os.environ.get("SF_PUSH_DOWN_P", "0.25"))
            down_frac = float(os.environ.get("SF_PUSH_DOWN_FRAC", "0.5"))
            is_down = torch.rand(n, device=dev) < down_p
            fz = -torch.rand(n, device=dev) * down_frac * mag
            f[:, :, 2] = torch.where(is_down, fz, torch.zeros_like(fz)).unsqueeze(1)
            offx = off.unsqueeze(1).expand(n, self._num_bodies, 3).reshape(n * self._num_bodies, 3)
            bq = self._asset.data.body_link_quat_w[ids][:, self._body_ids]
            ow = quat_apply(bq.reshape(-1, 4), offx).reshape(n, self._num_bodies, 3)
            tq = torch.cross(ow, f, dim=-1)
            self._asset.write_external_wrench_to_sim(f, tq, env_ids=ids, body_ids=self._body_ids)
            self._time_remaining[ids] = torch.rand(n, device=dev) * (duration_s[1] - duration_s[0]) + duration_s[0]
            self._active[ids] = True
            cool = self._sample_cooldown(n)
            burst_p = float(os.environ.get("SF_PUSH_BURST_P", "0.35"))
            burst_gap = torch.rand(n, device=dev) * 1.0 + 0.5
            cool = torch.where(torch.rand(n, device=dev) < burst_p, burst_gap, cool)
            self._interval_time_left[ids] = cool
            _push_age(env)[ids] = 0.0
            self._win[ids] = 0.0
            self._bmax[ids] = 0.0
            self._tmax[ids] = 0.0
            self._scs[ids] = 0.0

        def _random(self, n, force_range):
            """Same sampling as LateralForcePush with SF_MK9_PUSH=1 (direction, magnitude, CoM/hip/trunk site)."""
            dev = self._device
            mag = torch.rand(n, device=dev) * (force_range[1] - force_range[0]) + force_range[0]
            side = torch.rand(n, device=dev) < RT.fpush_side
            ang_side = (torch.rand(n, device=dev) - 0.5) * (math.pi / 3.0)
            sgn = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
            ang_b = torch.where(
                side, sgn * (math.pi / 2.0) + ang_side, (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
            )
            u_site = torch.rand(n, device=dev)
            hip_p = max(0.0, min(0.85, float(os.environ.get("SF_PUSH_HIP_P", "0.50"))))
            com_p = max(0.0, 0.80 - hip_p)
            rear_p = max(0.0, min(1.0, float(os.environ.get("SF_PUSH_REAR_P", "0.5"))))
            rear = (torch.rand(n, device=dev) < rear_p).long()
            sd = torch.randint(0, 2, (n,), device=dev)
            hip_off = self._sites[1:5][2 * rear + sd]
            trunk_off = (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * torch.tensor([0.30, 0.12, 0.08], device=dev)
            off = torch.zeros((n, 3), device=dev)
            off = torch.where(((u_site >= com_p) & (u_site < com_p + hip_p)).unsqueeze(-1), hip_off, off)
            off = torch.where((u_site >= com_p + hip_p).unsqueeze(-1), trunk_off, off)
            return mag, ang_b, off

        def _finalise(self, mask, fail):
            if not bool(mask.any()):
                return
            dmg = (
                fail.float()
                + (1.0 - fail.float()) * 0.5 * self._scs
                + 0.3 * torch.clamp(self._bmax / 0.8, max=1.0)
                + 0.2 * torch.clamp(self._tmax / 1.0, max=1.0)
            )
            am, rm = mask & self._wadv, mask & ~self._wadv
            if bool(am.any()):
                self._buf.append((self._x[am].clone(), self._dec[am].clone(), dmg[am].clone()))
                self._nbuf += int(am.sum())
                self._st["an"] += int(am.sum())
                self._st["af"] += float(fail[am].float().sum())
                self._st["ad"] += float(dmg[am].sum())
            if bool(rm.any()):
                self._st["rn"] += int(rm.sum())
                self._st["rf"] += float(fail[rm].float().sum())
                self._st["rd"] += float(dmg[rm].sum())
            self._win[mask] = -1.0
            self._wadv[mask] = False

        def _track(self, env, term, tout, dt):
            act = self._win >= 0.0
            if not bool(act.any()):
                return
            ended = act & (term | tout)
            self._finalise(ended, term)
            on = act & ~(term | tout)
            if not bool(on.any()):
                return
            a = self._asset.data
            lv = a.root_link_lin_vel_b
            sp = lv[:, :2].norm(dim=1)
            beta = torch.where(
                sp > 1.0, torch.atan2(lv[:, 1].abs(), lv[:, 0].abs().clamp(min=1e-3)), torch.zeros_like(sp)
            )
            tilt = torch.acos(torch.clamp(-a.projected_gravity_b[:, 2], -1.0, 1.0))
            self._bmax.copy_(torch.where(on, torch.maximum(self._bmax, beta), self._bmax))
            self._tmax.copy_(torch.where(on, torch.maximum(self._tmax, tilt), self._tmax))
            try:
                fh = env.scene["self_collision"].data.force_history
                scn = (torch.norm(fh, dim=-1) > 0.05).flatten(1).any(dim=1).float()
                self._scs.copy_(torch.where(on, torch.maximum(self._scs, scn), self._scs))
            except Exception:  # noqa: BLE001
                pass
            self._win.copy_(torch.where(on, self._win + dt, self._win))
            self._finalise(on & (self._win >= self._adv_win), torch.zeros_like(on))

        def _update(self):
            if self._nbuf < self._adv_batch:
                return
            with torch.inference_mode(False), torch.enable_grad():
                X = torch.cat([b[0] for b in self._buf]).clone()
                D = torch.cat([b[1] for b in self._buf]).clone()
                Y = torch.cat([b[2] for b in self._buf]).clone()
                self._buf, self._nbuf = [], 0
                with torch.no_grad():
                    (ls0, ld0, lm0, lt0), _ = self._split(self._head(self._net(X)))
                    logp_old = sum(
                        torch.distributions.Categorical(logits=lg).log_prob(D[:, k])
                        for k, lg in enumerate((ls0, ld0, lm0, lt0))
                    )
                for _ep in range(self._adv_epochs):
                    (ls, ld, lm, lt), v = self._split(self._head(self._net(X)))
                    cats = [torch.distributions.Categorical(logits=lg) for lg in (ls, ld, lm, lt)]
                    logp = sum(c.log_prob(D[:, k]) for k, c in enumerate(cats))
                    ent = sum(c.entropy() for c in cats)
                    adv = Y - v.detach()
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                    if self._adv_epochs > 1:
                        # several passes over one batch: PPO-style clipped ratio keeps the reuse on-policy enough
                        ratio = torch.exp(logp - logp_old)
                        pg = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                    else:
                        pg = -(adv * logp).mean()
                    loss = pg - self._adv_ent * ent.mean() + 0.5 * torch.square(v - Y).mean()
                    self._opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._params, 1.0)
                    self._opt.step()
            self._st["upd"] += 1
            if self._st["upd"] % 10 == 1:
                s = self._st
                with torch.no_grad():
                    ps = [torch.softmax(lg, -1).mean(0) for lg in (ls, ld, lm, lt)]
                site = " ".join(f"{nm} {float(p):.2f}" for nm, p in zip(SITE_NAMES, ps[0]))
                dirs = " ".join(f"{float(p):.2f}" for p in ps[1])
                mags = " ".join(f"{float(p):.2f}" for p in ps[2])
                dl = float((ps[3] * torch.arange(self._n_delay, device=ps[3].device)).sum()) * self._adv_dstep
                print(
                    f"[rt10adv] upd {s['upd']}: adversary n={s['an']} fail {s['af'] / max(1, s['an']):.3f} dmg "
                    f"{s['ad'] / max(1, s['an']):.3f} | random n={s['rn']} fail {s['rf'] / max(1, s['rn']):.3f} dmg "
                    f"{s['rd'] / max(1, s['rn']):.3f} | entropy {float(ent.mean()):.2f} | site [{site}] | dir(0=fwd,"
                    f" 45 deg steps ccw) [{dirs}] | mag [{mags}] | delay mean {dl:.1f} steps",
                    flush=True,
                )
                for k in ("an", "af", "ad", "rn", "rf", "rd"):
                    s[k] = 0 if k in ("an", "rn") else 0.0

        def _fire(self, env, ids, force_range, duration_s):
            d = self._dec[ids]
            mag = torch.tensor(MAGS, device=self._device)[d[:, 2]] * float(force_range[1])
            ang_b = d[:, 1].float() * (math.pi / 4.0) + (torch.rand(len(ids), device=self._device) - 0.5) * (
                math.pi / 4.0
            )
            self._apply(env, ids, mag, ang_b, self._sites[d[:, 0]], duration_s)
            self._wadv[ids] = True

        # ---------------------------------------------------------------- tick
        def __call__(
            self, env, env_ids, force_range, torque_range, duration_s, cooldown_s, asset_cfg, body_point_offset=None
        ):
            dt, dev = self._step_dt, self._device
            age = _push_age(env)
            age += dt
            if hasattr(env, "episode_length_buf"):
                age[env.episode_length_buf <= 1] = 1e3
            z = torch.zeros(self._num_envs, dtype=torch.bool, device=dev)
            term = getattr(env, "reset_terminated", None)
            tout = getattr(env, "reset_time_outs", None)
            term = z if term is None else term.to(dev).bool()
            tout = z if tout is None else tout.to(dev).bool()
            canc = (self._wait >= 0) & (term | tout)
            if bool(canc.any()):
                self._wait[canc] = -1
                self._interval_time_left[canc] = self._sample_cooldown(int(canc.sum()))
            self._track(env, term, tout, dt)
            self._update()
            # expire active pushes (as the base class)
            self._time_remaining[self._active] -= dt
            expired = self._active & (self._time_remaining <= 0)
            if bool(expired.any()):
                ids = expired.nonzero(as_tuple=False).squeeze(-1)
                zz = torch.zeros((len(ids), self._num_bodies, 3), device=dev)
                self._asset.write_external_wrench_to_sim(zz, zz, env_ids=ids, body_ids=self._body_ids)
                self._active[ids] = False
                self._time_remaining[ids] = 0.0
                self._interval_time_left[ids] = self._sample_cooldown(len(ids))
            self._interval_time_left -= dt
            # delayed adversarial pushes
            pend = self._wait >= 0
            if bool(pend.any()):
                self._wait[pend] -= 1
                fire = pend & (self._wait < 0) & ~self._active
                if bool(fire.any()):
                    self._fire(env, fire.nonzero(as_tuple=False).squeeze(-1), force_range, duration_s)
            elig = (~self._active) & (self._interval_time_left <= 0) & (self._wait < 0)
            if not bool(elig.any()):
                return
            ids = elig.nonzero(as_tuple=False).squeeze(-1)
            is_adv = torch.rand(len(ids), device=dev) < self._adv_p
            r_ids, a_ids = ids[~is_adv], ids[is_adv]
            if len(r_ids):
                mag, ang_b, off = self._random(len(r_ids), force_range)
                self._apply(env, r_ids, mag, ang_b, off, duration_s)
                self._wadv[r_ids] = False
            if len(a_ids):
                x = self._normalise(self._features(env, a_ids))
                with torch.no_grad():
                    (ls, ld, lm, lt), _ = self._split(self._head(self._net(x)))
                    dec = torch.stack(
                        [torch.distributions.Categorical(logits=lg).sample() for lg in (ls, ld, lm, lt)], 1
                    )
                self._x[a_ids] = x
                self._dec[a_ids] = dec
                dly = dec[:, 3] * self._adv_dstep
                now = dly == 0
                if bool(now.any()):
                    self._fire(env, a_ids[now], force_range, duration_s)
                later = a_ids[~now]
                if len(later):
                    self._wait[later] = dly[~now] - 1
                    self._interval_time_left[later] = 1e9

    return AdvForcePush


# --------------------------------------------------------------------------- reward helpers
def gated(func, keep: float):
    if isinstance(func, type):

        class G(func):
            def __call__(self, env, **kw):
                return super().__call__(env, **kw) * (1.0 - (1.0 - keep) * yield_gate(env))

        G.__name__ = f"Yield{func.__name__}"
        return G

    def g(env, **kw):
        out = func(env, **kw)
        return out * (1.0 - (1.0 - keep) * yield_gate(env))

    g.__name__ = f"yield_{getattr(func, '__name__', 'term')}"
    return g


def leg_still(env, v_on: float = 2.0, pose_k: float = 0.0, roll_k: float = 0.0) -> torch.Tensor:
    """Leg (hip/thigh/calf) joint speed squared on straight low-speed commands (planted rolling); 0 when pushed."""
    import rewards as REW

    ids = REW._get_ids(env)
    jd = env.scene["robot"].data.joint_vel
    leg = torch.cat([jd[:, ids[k]] for k in ("hip_jids", "thigh_jids", "calf_jids")], dim=1)
    cmd = env.command_manager.get_command("twist")
    g = torch.clamp((v_on + 1.0 - cmd[:, 0].abs()) / 1.0, 0.0, 1.0)
    g = g * (cmd[:, 1].abs() < 0.10).float() * (cmd[:, 2].abs() < 0.30).float() * (1.0 - yield_gate(env))
    out = torch.square(leg).sum(dim=1)
    if pose_k > 0.0:
        a = env.scene["robot"].data
        jids = torch.cat([torch.as_tensor(ids[k], device=jd.device) for k in ("hip_jids", "thigh_jids", "calf_jids")])
        dqp = a.joint_pos[:, jids] - a.default_joint_pos[:, jids]
        out = out + pose_k * torch.square(dqp).sum(dim=1)
    if roll_k > 0.0:
        out = out + roll_k * torch.square(env.scene["robot"].data.projected_gravity_b[:, 1])
    return g * out


def pitch_rate_sq(env) -> torch.Tensor:
    return torch.square(env.scene["robot"].data.root_link_ang_vel_b[:, 1])


def _clearance(env, sensor="terrain_scan"):
    """Base-frame height above the ground under it: frame z minus the mean z of the rays that hit."""
    d = env.scene[sensor].data
    hit = (d.distances >= 0).float()
    zg = (d.hit_pos_w[:, :, 2] * hit).sum(dim=1) / hit.sum(dim=1).clamp(min=1.0)
    zg = torch.where(hit.sum(dim=1) > 0, zg, torch.zeros_like(zg))
    return d.pos_w[:, 2] - zg


def base_height_rel(env, command_name: str, max_error: float | None = None, over_height_gain: float = 0.0, **_kw):
    """base_height_command with the height measured above the terrain."""
    a = env.scene["robot"].data
    nominal = env.command_manager.get_term(command_name).cfg.default_height
    err = _clearance(env) - (nominal + env.command_manager.get_command(command_name)[:, 0])
    if max_error is not None:
        err = torch.clamp(err, -max_error, max_error)
    rew = torch.square(err)
    if over_height_gain > 0.0:
        rew = rew + over_height_gain * err.clamp(min=0.0)
    return rew * (torch.clamp(-a.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7)


def overspeed_sq(env, v_max_cmd: float = 7.0, slack: float = 0.15) -> torch.Tensor:
    """Forward speed above the command (low and mid commands only)."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = env.command_manager.get_command("twist")[:, 0]
    g = (cmd < v_max_cmd).float()
    return g * torch.square(torch.clamp(vx - cmd - slack, 0.0, 4.0))


def low_z_floor_rel(env, z_min: float = 0.41) -> torch.Tensor:
    n = getattr(env, "_rt_dbg", 0)
    if n in (5, 200, 2000):
        c = _clearance(env)
        print(
            f"[rt10] clearance step {n}: mean {float(c.mean()):.3f} min {float(c.min()):.3f} max {float(c.max()):.3f}; "
            f"world z mean {float(env.scene['robot'].data.root_link_pos_w[:, 2].mean()):.3f}",
            flush=True,
        )
    env._rt_dbg = n + 1
    return torch.square(torch.clamp(z_min - _clearance(env), min=0.0))


def high_z_ceiling_rel(env, z_max: float = 0.485) -> torch.Tensor:
    return torch.square(torch.clamp(_clearance(env) - z_max, min=0.0))


def make_edge_term(half_x: float, half_y: float, margin: float):
    def near_edge(env) -> torch.Tensor:
        p = env.scene["robot"].data.root_link_pos_w
        return (p[:, 0].abs() > half_x - margin) | (p[:, 1].abs() > half_y - margin)

    return near_edge


def _finite(func):
    def wrapped(env, *a, **k):
        return torch.nan_to_num(func(env, *a, **k), nan=0.0, posinf=0.0, neginf=0.0)

    wrapped.__name__ = getattr(func, "__name__", "term")
    wrapped._is_finite_wrapped = True
    return wrapped


def add_nan_guard(env_cfg):
    """A blown-up env (terrain + force push) put NaN into the critic obs and killed rt_a4 at it 208:
    sanitise obs and function reward terms, and reset non-finite physics the same step."""
    from mjlab.envs.mdp import terminations as MT
    from mjlab.managers.termination_manager import TerminationTermCfg

    n = 0
    for group in env_cfg.observations.values():
        for term in group.terms.values():
            if not isinstance(term.func, type) and not getattr(term.func, "_is_finite_wrapped", False):
                term.func = _finite(term.func)
                n += 1
    for term in env_cfg.rewards.values():
        if not isinstance(term.func, type) and not getattr(term.func, "_is_finite_wrapped", False):
            term.func = _finite(term.func)
            n += 1
    env_cfg.terminations["rt_nan"] = TerminationTermCfg(func=MT.nan_detection)
    print(f"[rt10] nan guard on {n} terms + nan_detection termination", flush=True)


# --------------------------------------------------------------------------- hook into train_smooth9
def patched_run_train(orig):
    def run(task_id, cfg, log_dir):
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.termination_manager import TerminationTermCfg
        from mjlab.tasks.registry import load_env_cfg

        env_cfg = cfg.env
        r = env_cfg.rewards
        if RT.terrains:
            fresh = load_env_cfg(task_id)
            env_cfg.scene.terrain = fresh.scene.terrain
            if "terrain_levels" in fresh.curriculum:
                env_cfg.curriculum["terrain_levels"] = fresh.curriculum["terrain_levels"]
            gen = env_cfg.scene.terrain.terrain_generator
            hx = 0.5 * gen.num_rows * gen.size[0] + float(getattr(gen, "border_width", 0.0))
            hy = 0.5 * gen.num_cols * gen.size[1] + float(getattr(gen, "border_width", 0.0))
            # the robots must stay on the tiles: margin counted from the tile area (border is flat run-off)
            bx, by = 0.5 * gen.num_rows * gen.size[0], 0.5 * gen.num_cols * gen.size[1]
            env_cfg.terminations["rt_edge"] = TerminationTermCfg(
                func=make_edge_term(bx, by, RT.edge_margin), time_out=True
            )
            print(
                f"[rt10] terrain {RT.terrains} rows {gen.num_rows} cols {gen.num_cols} size {gen.size} "
                f"border {getattr(gen, 'border_width', 0.0)} -> tiles +-{bx:.0f} x +-{by:.0f} m (world +-{hx:.0f} x +-{hy:.0f})",
                flush=True,
            )
        if RT.z_rel and RT.terrains:
            if "low_z_floor" in r:
                r["low_z_floor"].func = low_z_floor_rel
            if "high_z_ceiling" in r:
                r["high_z_ceiling"].func = high_z_ceiling_rel
            if "base_height" in r:
                print(
                    "[rt10] base_height func was",
                    getattr(r["base_height"].func, "__name__", r["base_height"].func),
                    flush=True,
                )
                if getattr(r["base_height"].func, "__name__", "") == "base_height_command":
                    r["base_height"].func = base_height_rel
                    r["base_height"].params = {
                        k: v for k, v in r["base_height"].params.items() if k != "height_sensor_name"
                    }
            if "low_z_floor" in r:
                r["low_z_floor"].params = {"z_min": float(RT.z_floor)}
            print(
                "[rt10] height terms terrain-relative:",
                [k for k in ("low_z_floor", "high_z_ceiling", "base_height") if k in r],
                flush=True,
            )
        _so = os.environ.get("SF_SPLAY_OUT", "").strip()
        if _so and "hip_splay_guard_speed_cond" in r:
            r["hip_splay_guard_speed_cond"].func = make_hip_splay_asym(float(_so))
            print(
                f"[rt10v2] hip_splay_guard_speed_cond -> asymmetric, outward free to {float(_so)} rad; params {r['hip_splay_guard_speed_cond'].params}",
                flush=True,
            )
        _ww = float(os.environ.get("SF_WIDE_W", "0") or 0.0)
        if _ww > 0.0:
            r["rt_hip_wide"] = RewardTermCfg(
                func=hip_wide_target,
                weight=-_ww,
                params={
                    "a_star": float(os.environ.get("SF_WIDE_A", "0.10")),
                    "v_on": float(os.environ.get("SF_WIDE_VON", "2.5")),
                    "v_full": float(os.environ.get("SF_WIDE_VFULL", "3.5")),
                },
            )
            print(f"[rt10v2] rt_hip_wide weight -{_ww} params {r['rt_hip_wide'].params}", flush=True)
        if RT.fpush:
            lo, hi = (float(x) for x in RT.fpush.split(","))
            d0, d1 = (float(x) for x in RT.fpush_dur.split(","))
            c0, c1 = (float(x) for x in RT.fpush_cool.split(","))
            env_cfg.events.pop("push_robot", None)
            # SF_MK9_PUSH=1 samples the hit site itself and needs body_point_offset=None; with the fixed offset
            # below its hip branch was never reached, so every push so far acted at one point near the CoM.
            _mk9 = os.environ.get("SF_MK9_PUSH", "0").strip().lower() in ("1", "true", "yes")
            _advp = float(os.environ.get("SF_ADV_P", "0") or 0.0)
            env_cfg.events["rt_force_push"] = EventTermCfg(
                func=make_adv_push() if (_advp > 0.0 and _mk9) else make_lateral_push(),
                mode="step",
                params={
                    "force_range": (lo, hi),
                    "torque_range": (0.0, 0.0),
                    "duration_s": (d0, d1),
                    "cooldown_s": (c0, c1),
                    "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                    "body_point_offset": None if _mk9 else (0.0, 0.0, 0.05),
                },
            )
            print(
                f"[rt10] force pushes {lo}-{hi} N, {d0}-{d1} s, every {c0}-{c1} s; yield {RT.yield_s} s keep {RT.yield_keep}",
                flush=True,
            )
            for k in YIELD_TERMS:
                if k in r:
                    r[k].func = gated(r[k].func, RT.yield_keep)
            # ULTRA (2026-12-06): SF_YIELD_HIP=<keep> also relaxes the hip STYLE terms inside the push window.
            # Rollover physics: after a hip push the robot survives only if it widens its stance fast (hip abduction);
            # these terms charge ~20 (splay) + ~66 (hip velocity) per leg per step for a 0.3 rad / 10 rad/s abduction,
            # i.e. they forbid the recovery. The organiser grader already excludes push+1.5 s from its hip-splay check.
            _yh = os.environ.get("SF_YIELD_HIP", "").strip()
            if _yh:
                _keep_h = float(_yh)
                _hip_terms = [
                    k
                    for k in (
                        "joint_deviation_hip",
                        "hip_splay_guard_speed_cond",
                        "hip_velocity_penalty",
                        "hip_action_rate_penalty",
                        "rt_hip_wide",
                    )
                    if k in r
                ]
                for k in _hip_terms:
                    r[k].func = gated(r[k].func, _keep_h)
                print(f"[rt10] yield hip style terms keep {_keep_h}: {_hip_terms}", flush=True)
        if RT.still_v > 0:
            r["rt_leg_still"] = RewardTermCfg(
                func=leg_still,
                weight=-float(RT.still_w),
                params={"v_on": float(RT.still_v), "pose_k": float(RT.still_pose), "roll_k": float(RT.still_roll)},
            )
        if RT.stop_frac > 0:
            tw = env_cfg.commands["twist"]
            tw.rel_stop_envs = float(RT.stop_frac)
            tw.stop_vx_min = float(RT.stop_vmin)
            print(f"[rt10] stop lane {RT.stop_frac} from >= {RT.stop_vmin} m/s", flush=True)
        if RT.over_w > 0:
            r["rt_overspeed"] = RewardTermCfg(func=overspeed_sq, weight=-float(RT.over_w))
        if RT.pitch_rate_w > 0:
            r["rt_pitch_rate"] = RewardTermCfg(func=pitch_rate_sq, weight=-float(RT.pitch_rate_w))
        add_nan_guard(env_cfg)
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "rt10_args.json"), "w") as f:
            json.dump({"rt": vars(RT), "rest": REST}, f, indent=1)
        return orig(task_id, cfg, log_dir)

    return run


def main() -> None:
    import mjlab.scripts.train as MT

    MT.run_train = patched_run_train(MT.run_train)
    SM.main()


if __name__ == "__main__":
    main()
