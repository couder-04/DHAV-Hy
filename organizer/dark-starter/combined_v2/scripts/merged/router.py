"""MK9 merged policy: base network (everything slow / static) + sprint network (gallop), one TorchScript, one deploy.yaml.

    python merged/router.py BASE.pt SPRINT_SHIMMED.pt OUT.pt

Input / output are exactly the base policy's: TERM-MAJOR observation (B, 600) -> action (B, 16). The deploy.yaml is the
base's (official gains) with the command range widened to vx <= 6 m/s. The sprint network must already carry the damping
shim (merged/kd_shim.py), because the file's damping is the official one.

Modes per robot (buffer `mode`): 0 BASE, 1 SPRINT, 2 HANDBACK.
  BASE -> SPRINT ("arm"): the operator asks for more than the base can do (vx command >= REQ_V) with no lateral / turn
  command, the robot is already rolling fast (base estimator >= ARM_V) and the ride is smooth (gyro roll / pitch rates and
  tilt small over the 10-frame history), all held for ARM_STEPS. The sprint network then always sees a 6 m/s command (its
  reliable regime: a 4 m/s command is an unstable half-gallop). Its actions are cross-faded in over BLEND_STEPS.
  SPRINT -> HANDBACK when the operator lowers the command (< REQ_V - HYST) or adds turn / lateral, when the gallop has not
  engaged after ENGAGE_STEPS (sprint estimator < ENGAGED_V), or when the body tilts / rolls too much.
  HANDBACK: the sprint network stays in charge with its command ramped down at BRAKE m/s^2 (it decelerates without falling,
  by measurement) until the estimated speed is below HANDOFF_V; then the base takes over (cross-fade) at a speed it was
  trained for. After a failed engagement re-arming waits COOLDOWN_STEPS.
The base network runs every step (its stepping phase, gate and command slew stay current) and sees the operator command
clamped by its own governor (<= 3 m/s), so the hand-back is continuous.
"""

from __future__ import annotations

import argparse
from typing import Tuple

import torch
import torch.nn as nn

DT = 0.02


class PayloadHead(nn.Module):
    """The base estimator's payload output (env aux head, trained on payload / 10 kg), which the exported base policy does not
    compute. Frame-major (B, 600) -> estimated payload (B,) in kg. The estimate is compressed (0 kg reads ~3, 10 kg ~7 at
    2.8 m/s): PL_MAX is set from measurements, not from the nominal scale."""

    def __init__(self, est: nn.Module):
        super().__init__()
        self.encoder = est.encoder
        self.z_head = est.z_head
        self.env_head = est.env_head

    def forward(self, obs_fm: torch.Tensor) -> torch.Tensor:
        x = obs_fm.reshape(-1, 10, 60).transpose(1, 2)
        z = torch.nn.functional.normalize(self.z_head(self.encoder(x)), dim=-1)
        return self.env_head(z)[:, 1] * 10.0


class Router(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule, sprint: torch.jit.ScriptModule, payload: nn.Module, sprint_est: torch.jit.ScriptModule):
        super().__init__()
        self.base = base
        self.sprint = sprint
        self.payload = payload
        self.sprint_est = sprint_est       # the sprint network's own estimator (innermost of its wrappers)
        # tunables (buffers: editable in the exported file)
        self.register_buffer("p", torch.tensor([
            3.2,    # 0 REQ_V       operator vx command that requests the sprint
            0.4,    # 1 HYST        command must drop below REQ_V - HYST to cancel
            2.5,    # 2 ARM_V       base-estimated speed needed to hand over
            10.0,   # 3 ARM_STEPS   conditions held (0.2 s)
            0.6,    # 4 ARM_GYRO    max |roll / pitch rate| (rad/s) over the history: smooth ground
            8.0,    # 5 ARM_TILT    max tilt (deg) over the history
            5.0,    # 6 BLEND_STEPS cross-fade length (0.1 s)
            100.0,  # 7 ENGAGE_STEPS time the gallop gets to engage (2 s)
            3.3,    # 8 ENGAGED_V   sprint-estimated speed that counts as engaged
            3.0,    # 9 BRAKE       m/s^2 command ramp-down in HANDBACK (to HB_CMD)
            2.8,    # 10 HANDOFF_V  sprint-estimated speed below which the base takes over (inside its trained range)
            150.0,  # 11 COOLDOWN_STEPS after a failed engagement (3 s)
            25.0,   # 12 ABORT_TILT deg: tilt that aborts the sprint
            6.0,    # 13 SPRINT_CMD m/s command the sprint network sees
            1.0,    # 14 ENABLED    0 = base only (sprint never arms)
            0.10,   # 15 LAT_CMD    |vy| command that blocks / cancels the sprint
            0.20,   # 16 TURN_CMD   |wz| command that blocks / cancels the sprint
            3.0,    # 17 BASE_CAP   the base governor cap (its estimator is shown commands clamped to it)
            2.0,    # 18 HB_CMD     command the sprint network brakes to in HANDBACK
            200.0,  # 19 HB_TIMEOUT steps (4 s): hand over to the base even if the estimate stays high
            50.0,   # 20 COOL_OK    cool-down after a normal hand-back (1 s) before the sprint can re-arm
            2.0,    # 21 HEAD_K     heading hold: yaw-rate command per rad of heading error (gyro-integrated, from arming)
            0.30,   # 22 HEAD_MAX   rad/s limit of the heading-hold command (0.3 tested: no falls, sprint turns ~0.3x the command)
            0.0,    # 23 TRACK      1 = the sprint sees the operator's command clamped to [TRACK_MIN, SPRINT_CMD] (speed tracking)
            3.5,    # 24 TRACK_MIN  lowest command shown to the sprint when tracking
            5.9,    # 25 PL_MAX     estimated payload (kg, compressed scale) above which the sprint does not arm
            0.02,   # 26 PL_ALPHA   payload estimate smoothing per step (~1 s)
            1.0,    # 27 HEAD_KI    integral gain of the course hold (the gallop turns only ~0.3x a yaw command: P alone leaves an offset)
            6.0,    # 28 LINE_L     m: line hold look-ahead (course aims back at the arming line; 0 = course hold only)
            0.1,    # 29 VY_ALPHA   smoothing of the sprint estimator's lateral speed (per step)
            0.3,    # 30 HEAD_IMAX  integral clamp (rad s)
            0.0,    # 31 WHEEL_STEER wheel-speed differential (action units per rad/s of steering demand) added to the
                    #    sprint's wheel targets: direct yaw authority (the gallop turns only ~0.3x a yaw command)
            0.0,    # 32 LEAD_CTRL  1 = choose the gallop lead (plain slides left, mirror slides right) to hold the line
            0.5,    # 33 LEAD_Y     m: lateral offset that switches the lead (hysteresis +-LEAD_Y)
            100.0,  # 34 LEAD_DWELL steps (2 s) between lead switches
            10.0,   # 35 LEAD_TILT  deg: a lead switch only while tilt is below this
            1.0,    # 36 BETA_W     weight of the slip angle in the course hold (0 with lead control: the slide is wanted)
            0.0,    # 37 HEAD_KD    derivative (damping) gain: yaw-rate command per rad/s of heading-rate error (wz_meas - wz_u)
            0.3,    # 38 KD_ALPHA   smoothing of the measured yaw rate for the D term (per step; the gallop's yaw rate is noisy)
        ]))
        self.wz_f = torch.zeros(1)
        self.lead = torch.zeros(1)
        self.lead_cnt = torch.zeros(1)
        self.u_steer = torch.zeros(1)
        self.register_buffer("steer_sign", torch.tensor([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]))
        self.pl_avg = torch.zeros(1)
        self.vy_s = torch.zeros(1)
        self.vy_f = torch.zeros(1)         # smoothed lateral speed (sprint estimator), m/s
        self.y_off = torch.zeros(1)        # lateral offset from the arming line, m
        self.e_int = torch.zeros(1)        # course-error integral
        self.mode = torch.zeros(1, dtype=torch.long)
        self.cnt = torch.zeros(1)          # arm counter (BASE) / steps in mode (SPRINT, HANDBACK)
        self.blend = torch.zeros(1)        # sprint share of the action, 0..1
        self.scmd = torch.zeros(1)         # command shown to the sprint network
        self.cool = torch.zeros(1)
        self.v_est = torch.zeros(1)
        self.v_avg = torch.zeros(1)
        self.v_b = torch.zeros(1)
        self.v_s = torch.zeros(1)
        self.v_w = torch.zeros(1)
        self.yaw = torch.zeros(1)          # gyro-integrated heading error since arming (rad)
        self.dbg = torch.zeros(1, 3)       # diagnostics: rough (rad/s), tilt_max (deg), arm counter

    def _reset(self, b: int, dev: torch.device):
        self.mode = torch.zeros(b, dtype=torch.long, device=dev)
        self.cnt = torch.zeros(b, device=dev)
        self.blend = torch.zeros(b, device=dev)
        self.scmd = torch.zeros(b, device=dev)
        self.cool = torch.zeros(b, device=dev)
        self.v_est = torch.zeros(b, device=dev)
        self.v_avg = torch.zeros(b, device=dev)
        self.yaw = torch.zeros(b, device=dev)
        self.pl_avg = torch.zeros(b, device=dev)
        self.vy_s = torch.zeros(b, device=dev)
        self.vy_f = torch.zeros(b, device=dev)
        self.y_off = torch.zeros(b, device=dev)
        self.e_int = torch.zeros(b, device=dev)
        self.lead = torch.zeros(b, device=dev)
        self.lead_cnt = torch.zeros(b, device=dev)
        self.wz_f = torch.zeros(b, device=dev)

    @staticmethod
    def _with_cmd(obs: torch.Tensor, vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
        """TERM-MAJOR obs with the command of all 10 history frames replaced."""
        b = obs.shape[0]
        c = torch.stack([vx, vy, wz], dim=1).unsqueeze(1).expand(b, 10, 3).reshape(b, 30)
        return torch.cat([c, obs[:, 30:]], dim=1)

    @staticmethod
    def _frame_major(obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        f = torch.cat([obs[:, 0:30].reshape(b, 10, 3), obs[:, 30:60].reshape(b, 10, 3), obs[:, 60:90].reshape(b, 10, 3),
                       obs[:, 90:250].reshape(b, 10, 16), obs[:, 250:410].reshape(b, 10, 16), obs[:, 410:570].reshape(b, 10, 16),
                       obs[:, 570:600].reshape(b, 10, 3)], dim=-1)
        return f.reshape(b, 600)

    def _speeds(self, obs_b: torch.Tensor, obs_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vb, _ = self.base.estimator(self._frame_major(obs_b))
        # the sprint is a MirrorAlt (merged/mirror_alt.py): while its mirror image drives, read the estimator in the mirrored
        # frame (that is the state its gallop knows) and flip the lateral speed back
        mir = self.sprint.mirrored > 0.5
        obs_e = torch.where(mir.unsqueeze(1), self.sprint.mirror_obs(obs_s), obs_s)
        vs, _ = self.sprint_est(self._frame_major(obs_e))
        self.vy_s = torch.where(mir, -vs[:, 1], vs[:, 1])
        return vb[:, 0], vs[:, 0]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.mode.shape[0] != b:
            self._reset(b, obs.device)
        p = self.p
        fresh = obs[:, 410 + 9 * 16:410 + 10 * 16].abs().sum(dim=1) == 0.0     # last action all zero: a new episode
        if bool(fresh.any()):
            z = torch.zeros_like(self.cnt)
            self.mode = torch.where(fresh, torch.zeros_like(self.mode), self.mode)
            self.cnt = torch.where(fresh, z, self.cnt)
            self.blend = torch.where(fresh, z, self.blend)
            self.cool = torch.where(fresh, z, self.cool)
            self.v_avg = torch.where(fresh, z, self.v_avg)

        vx_u, vy_u, wz_u = obs[:, 27], obs[:, 28], obs[:, 29]                 # newest operator command (frame 9 of the cmd term)
        gyro = obs[:, 30:60].reshape(b, 10, 3) / 0.25
        grav = obs[:, 60:90].reshape(b, 10, 3)
        # atan2 form: arccos(-g_z) turns +-0.05 of gravity-vector noise into up to 18 deg near upright
        tilt = torch.rad2deg(torch.atan2(torch.sqrt(grav[:, :, 0] ** 2 + grav[:, :, 1] ** 2), -grav[:, :, 2]))
        rough = gyro[:, :, 0:2].abs().amax(dim=(1, 2))
        tilt_max = tilt.amax(dim=1)

        request = (vx_u >= p[0]) & (vy_u.abs() < p[15]) & (wz_u.abs() < p[16]) & (p[14] > 0.5)
        keep = (vx_u >= p[0] - p[1]) & (vy_u.abs() < p[15]) & (wz_u.abs() < p[16]) & (p[14] > 0.5)

        # base: the raw observation (its own governor caps vx at 3 m/s); its estimator gets the same cap per history frame
        obs_b = obs
        cmd_hist = obs[:, 0:30].reshape(b, 10, 3)
        vx_c = torch.clamp(cmd_hist[:, :, 0:1], max=float(p[17]))
        obs_b_est = torch.cat([torch.cat([vx_c, cmd_hist[:, :, 1:3]], dim=2).reshape(b, 30), obs[:, 30:]], dim=1)
        sc = torch.where(self.mode == 0, torch.full_like(self.scmd, float(p[13])), self.scmd)
        # heading hold: the reference heading follows the operator's (small) yaw command; the sprint sees a yaw-rate
        # command that steers the gyro-integrated heading back to it
        g_, w_ = grav[:, -1, :], gyro[:, -1, :]
        # ZYX-Euler heading rate from body rates + gravity (exact; plain body-z or vertical-axis integration drifts ~1 deg/s
        # in the gallop's roll / pitch oscillation)
        wz_meas = -(w_[:, 1] * g_[:, 1] + w_[:, 2] * g_[:, 2]) / torch.clamp(g_[:, 1] * g_[:, 1] + g_[:, 2] * g_[:, 2], min=0.25)
        in_sp = self.mode >= 1
        zz = torch.zeros_like(self.yaw)
        self.yaw = torch.where(in_sp, self.yaw + (wz_meas - wz_u) * 0.02, zz)
        # course + line hold: the direction of TRAVEL (heading + slip angle from the sprint estimator) is steered back to
        # the arming line; the gallop crabs 2-8 deg sideways, which a heading hold alone leaves uncorrected
        self.vy_f = torch.where(in_sp, self.vy_f + p[29] * (self.vy_s - self.vy_f), zz)
        vx_f = torch.clamp(self.v_s, min=1.0)
        beta = torch.atan2(self.vy_f, vx_f)
        steering = wz_u.abs() > 0.02                                   # the operator steers: no line to hold
        self.y_off = torch.where(in_sp & (~steering), self.y_off + (vx_f * torch.sin(self.yaw) + self.vy_f * torch.cos(self.yaw)) * 0.02, zz)
        course_ref = torch.where(p[28] > 0.0, -torch.atan(self.y_off / torch.clamp(p[28], min=0.1)), zz)
        lead_on = p[32] > 0.5
        e_c = self.yaw + p[36] * beta - torch.where(lead_on, zz, course_ref)
        # lead control: the gallop's own sideways slide is the lateral actuator (0.2-0.6 m/s), switched with hysteresis,
        # at least LEAD_DWELL apart, only in SPRINT (never during the hand-back) and only while the body is steady
        self.lead_cnt = torch.where(in_sp, self.lead_cnt + 1.0, zz)
        steady = (tilt[:, -1] < p[35]) & (self.lead_cnt >= p[34]) & (self.mode == 1)
        want_m = self.y_off > p[33]                                    # left of the line -> mirror (slides right)
        want_p = self.y_off < -p[33]                                   # right of the line -> plain (slides left)
        sw_m = lead_on & steady & want_m & (self.lead < 0.5)
        sw_p = lead_on & steady & want_p & (self.lead > 0.5)
        self.lead = torch.where(sw_m, torch.ones_like(self.lead), torch.where(sw_p, torch.zeros_like(self.lead), self.lead))
        self.lead_cnt = torch.where(sw_m | sw_p, zz, self.lead_cnt)
        self.lead = torch.where(in_sp, self.lead, zz)                  # every sprint starts with the plain lead
        self.sprint.ext = self.lead
        self.e_int = torch.where(in_sp, torch.clamp(self.e_int + e_c * 0.02, min=-float(p[30]), max=float(p[30])), zz)
        self.wz_f = torch.where(in_sp, self.wz_f + p[38] * ((wz_meas - wz_u) - self.wz_f), zz)
        wz_s = torch.clamp(wz_u - p[21] * e_c - p[27] * self.e_int - p[37] * self.wz_f, min=-(p[22] + wz_u.abs()), max=p[22] + wz_u.abs())
        self.u_steer = torch.where(in_sp, wz_s - wz_u, zz)
        wz_s = torch.where(self.mode >= 1, wz_s, torch.zeros_like(wz_s))
        obs_s = self._with_cmd(obs, sc, torch.zeros_like(sc), wz_s)
        v_b, v_s = self._speeds(obs_b_est, obs_s)
        pl = self.payload(self._frame_major(obs_b_est))
        self.pl_avg = torch.where(self.mode == 0, self.pl_avg + p[26] * (pl - self.pl_avg), self.pl_avg)   # base mode only
        self.pl_avg = torch.where(fresh, pl, self.pl_avg)
        v = torch.where(self.mode == 0, v_b, v_s)
        self.v_est = v
        self.v_b = v_b
        self.v_s = v_s
        w = obs[:, 250 + 9 * 16:250 + 10 * 16][:, 3::4] / 0.05 * 0.086          # wheel rim speeds (m/s)
        self.v_w = torch.median(w, dim=1).values
        self.v_avg = 0.9 * self.v_avg + 0.1 * v

        # while the sprint drives, the base is shown the measured speed as its command, so its command slew is at the
        # real speed when it takes over (else it has already ramped to the operator's stop and brakes far too hard)
        v_track = torch.clamp(v_s, min=0.0, max=float(p[17]))
        obs_b = torch.where((self.mode >= 1).unsqueeze(1), self._with_cmd(obs, v_track, vy_u, wz_u), obs_b)
        a_b = self.base(obs_b)
        a_s = self.sprint(obs_s)

        one = torch.ones_like(self.cnt)
        zero = torch.zeros_like(self.cnt)
        mode = self.mode.clone()
        cnt = self.cnt.clone()
        self.cool = torch.clamp(self.cool - 1.0, min=0.0)

        # BASE -> SPRINT
        ok = (mode == 0) & request & (v_b >= p[2]) & (rough < p[4]) & (tilt_max < p[5]) & (self.cool <= 0.0) & (self.pl_avg < p[25])
        cnt = torch.where(mode == 0, torch.where(ok, cnt + 1.0, zero), cnt)
        go = (mode == 0) & (cnt >= p[3])
        self.dbg = torch.stack([rough, tilt_max, cnt], dim=1)
        mode = torch.where(go, torch.ones_like(mode), mode)
        cnt = torch.where(go, zero, cnt)
        s_want = torch.where(p[23] > 0.5, torch.clamp(vx_u, min=float(p[24]), max=float(p[13])), torch.full_like(vx_u, float(p[13])))
        self.scmd = torch.where(go, s_want, self.scmd)

        # SPRINT -> HANDBACK
        in_s = (mode == 1) & (~go)
        self.scmd = torch.where(in_s, s_want, self.scmd)                 # tracking: the operator changes the sprint speed
        cnt = torch.where(in_s, cnt + 1.0, cnt)
        not_engaged = in_s & (cnt >= p[7]) & (self.v_avg < p[8])
        unstable = in_s & (tilt[:, -1] > p[12])
        back = in_s & ((~keep) | not_engaged | unstable)
        self.cool = torch.where(back, torch.where(not_engaged | unstable, torch.full_like(self.cool, float(p[11])),
                                                  torch.full_like(self.cool, float(p[20]))), self.cool)
        mode = torch.where(back, torch.full_like(mode, 2), mode)
        cnt = torch.where(back, zero, cnt)

        # HANDBACK: sprint command ramps down; base takes over below HANDOFF_V
        in_h = (mode == 2) & (~back)
        self.scmd = torch.where(in_h, torch.clamp(self.scmd - p[9] * 0.02, min=float(p[18])), self.scmd)
        cnt = torch.where(in_h, cnt + 1.0, cnt)
        done = in_h & ((v_s < p[10]) | (cnt >= p[19]))
        mode = torch.where(done, torch.zeros_like(mode), mode)
        cnt = torch.where(done, zero, cnt)
        # an operator who asks again during the hand-back resumes the sprint (still galloping, no cool-down pending)
        resume = in_h & (~done) & request & (self.cool <= 0.0) & (v_s >= p[8])
        mode = torch.where(resume, torch.ones_like(mode), mode)
        self.scmd = torch.where(resume, s_want, self.scmd)
        cnt = torch.where(resume, float(p[7]) * one, cnt)       # already engaged once: judge engagement immediately

        step = 1.0 / torch.clamp(p[6], min=1.0)
        tgt = (mode >= 1).float()
        self.blend = self.blend + torch.clamp(tgt - self.blend, -step, step)
        self.mode = mode
        self.cnt = cnt
        w = self.blend.unsqueeze(1)
        # wheel steering: + demand = turn left -> left wheels (FL 3, RL 11) slower, right (FR 7, RR 15) faster
        ws = (p[31] * self.u_steer).unsqueeze(1)
        a_s = a_s + ws * self.steer_sign
        return (1.0 - w) * a_b + w * a_s


def payload_head(base_ckpt: str, base_cfg: str) -> nn.Module:
    import os
    import sys
    from pathlib import Path
    os.environ["MK9_CFG"] = base_cfg
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mk9"))
    from model import ActorCritic, load_weights
    ac = ActorCritic()
    load_weights(ac, torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"])
    return PayloadHead(ac.estimator).eval()


def build(base_path: str, sprint_path: str, out: str, base_ckpt: str, base_cfg: str, track: bool = False) -> None:
    base = torch.jit.load(base_path, map_location="cpu")
    sprint = torch.jit.load(sprint_path, map_location="cpu")
    assert hasattr(sprint, "mirrored"), "sprint must be wrapped: merged/kd_shim.py, then merged/mirror_alt.py"
    sprint.mirrored = torch.zeros(1)
    head = payload_head(base_ckpt, base_cfg)
    with torch.no_grad():                                     # the head must belong to THIS base: same encoder weights
        enc_b = dict(base.estimator.encoder.named_parameters())
        for n, t in head.encoder.named_parameters():
            assert torch.equal(enc_b[n], t), f"payload head encoder {n} differs from the base's: wrong --base_ckpt"
    inner = sprint
    while hasattr(inner, "inner"):                            # MirrorAlt -> (ActFilter) -> KdShim -> sprint DeployPolicy
        inner = inner.inner
    r = Router(base, sprint, head, inner.estimator).eval()
    if track:
        r.p[23] = 1.0
    s = torch.jit.script(r)
    s.save(out)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("sprint"); ap.add_argument("out")
    ap.add_argument("--base_ckpt", required=True, help="the base's model_*.pt (for the payload head)")
    ap.add_argument("--base_cfg", required=True, help="the MK9_CFG the base was trained with")
    ap.add_argument("--track", action="store_true", help="sprint tracks the operator's command (sprint trained for it: h5+)")
    a = ap.parse_args()
    build(a.base, a.sprint, a.out, a.base_ckpt, a.base_cfg, a.track)
