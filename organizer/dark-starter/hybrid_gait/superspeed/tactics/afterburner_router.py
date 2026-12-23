#!/usr/bin/env python3
"""v2 of package_f3_afterburner.py: same blind base -> afterburner router, with smoother switch-in and braking.

Changes against v1 (v1 file untouched; every new behaviour is a parameter, defaults reproduce v1 = all off):
  Braking (brake_rate > 0): the forward command both nets see is rate-limited on the way DOWN. When the stick drops,
    the effective command v_ref starts at min(previous effective command, brake_start) and falls at brake_rate m/s^2
    until it meets the stick. Rises pass straight through. Both nets get a 6-frame history of the effective command.
    Stops to zero from 8-9 m/s fell in v1 (the base net was handed a zero command at full speed); partial releases
    to 5-8 m/s never fell, so a ramp keeps the base net inside what it already handles.
  hold_sprint (1): while braking, the sprint net keeps driving until the effective command reaches vx_thresh, then the
    usual crossfade hands back to the base net (v1 handed back the moment the stick dropped).
  Switch-in: fade_up (crossfade step per tick; v1 0.125 = 0.16 s), up_start/up_rate (the sprint net's command starts
    at up_start when it takes over and rises at up_rate m/s^2 to the stick, instead of jumping to 11),
    match_tol/match_wait (start the crossfade only when the two nets' leg targets differ by less than match_tol
    (RMS, action units), waiting at most match_wait ticks), calm_roll_rate (extra calm-pose gate on |roll rate|).

    python tactics/afterburner_router.py --sprint policies/sprint --out build --params '{"brake_rate": 4.0, "hold_sprint": 1}'
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
import yaml

REL = Path(__file__).resolve().parents[1]      # the release folder (policies/, tactics/)
CHECK = os.environ.get("EXPORT_CHECK")          # optional: path to the exporter's --check script (private package)

DEFAULTS = dict(
    vx_thresh=7.5, v_on=5.55, v_off=4.80, alpha=0.04, dwell=8, fade_up=0.125, fade_down=0.10, base_vx_max=7.5,
    brake_rate=0.0, brake_start=11.0, hold_sprint=0, up_start=11.0, up_rate=0.0, match_tol=1e9, match_wait=0,
    calm_roll_rate=1e9, dt=0.02, hold_cmd_max=4.0, hold_until_v=2.5, sprint_mask=1,
    fade_up_wheel=-1.0, fade_down_wheel=-1.0, match_hip=0, calm_roll_g=0.05, payload_fix=0, base_yaw_off=0, brake_any_v=0.0, brake_gap=0.0, brake_floor_v=3.0,
)


class BlindAfterburnerRouterV2(nn.Module):
    def __init__(self, base_net, sprint_net, p: dict):
        super().__init__()
        self.base = base_net
        self.sprint = sprint_net
        self.vx_thresh = float(p["vx_thresh"])
        self.v_on = float(p["v_on"])
        self.v_off = float(p["v_off"])
        self.alpha = float(p["alpha"])
        self.dwell_need = float(p["dwell"])
        self.fade_up = float(p["fade_up"])
        self.fade_down = float(p["fade_down"])
        self.base_vx_max = float(p["base_vx_max"])
        self.brake_dv = float(p["brake_rate"]) * float(p["dt"])
        self.brake_start = float(p["brake_start"])
        self.hold_sprint = bool(int(p["hold_sprint"]))
        self.up_start = float(p["up_start"])
        self.up_dv = float(p["up_rate"]) * float(p["dt"])
        self.match_tol = float(p["match_tol"])
        self.match_wait = float(p["match_wait"])
        self.calm_roll_rate = float(p["calm_roll_rate"])
        self.hold_cmd_max = float(p["hold_cmd_max"])
        self.hold_until_v = float(p["hold_until_v"])
        self.sprint_mask = bool(int(p["sprint_mask"]))   # 0: sprint net sees the applied actions while idle
        # wheel velocity targets get their own crossfade rates (<0: same as the legs). The base net drives the wheels
        # near the 45 rad/s cap, the sprint net about 50 rad/s lower: a fast wheel handover is a hard wheel brake.
        self.match_hip = bool(int(p["match_hip"]))       # 1: match on the 4 hip targets only
        self.calm_roll_g = float(p["calm_roll_g"])        # calm-pose limit on |g_y| (v1 0.05)
        # payload_fix 1: the standing knee-torque payload test runs only when truly standing still (all three commands
        # near zero AND the blind speed estimate < 0.3) for 75 steps (the torque EMA has settled), and it is re-decided
        # on every such stand. v1 measured whenever |vx cmd| < 0.2, so strafing, spinning or braking latched
        # "payload" (torque 12-16 N m) and locked the sprint out until reset.
        self.payload_fix = bool(int(p["payload_fix"]))
        # brake_any_v > 0: the brake ramp also covers base-net stops while the blind speed estimate is above it
        self.brake_any_v = float(p["brake_any_v"])
        # brake_gap > 0: while ramping, the command never falls more than brake_gap below the blind speed estimate,
        # so the ramp follows the real deceleration instead of ending in a hard stop at ~3 m/s (yaw kick at the end)
        self.brake_gap = float(p["brake_gap"])
        self.brake_floor_v = float(p["brake_floor_v"])   # the speed-following floor only applies above this estimate
        self.fade_up_wheel = float(p["fade_up_wheel"]) if float(p["fade_up_wheel"]) > 0.0 else float(p["fade_up"])
        self.fade_down_wheel = float(p["fade_down_wheel"]) if float(p["fade_down_wheel"]) > 0.0 else float(p["fade_down"])

        self.register_buffer("q_def_t", torch.tensor([0.65, 0.65, 0.87, 0.87]))
        self.register_buffer("q_def_c", torch.tensor([-1.44, -1.44, -1.37528, -1.37528]))
        self.register_buffer("idx_t", torch.tensor([1, 5, 9, 13], dtype=torch.long))
        self.register_buffer("idx_c", torch.tensor([2, 6, 10, 14], dtype=torch.long))
        self.register_buffer("idx_w", torch.tensor([3, 7, 11, 15], dtype=torch.long))
        self.register_buffer("leg_mask", torch.tensor([1.0, 1.0, 1.0, 0.0] * 4))
        self.register_buffer("hip_mask", torch.tensor([1.0, 0.0, 0.0, 0.0] * 4))

        self.register_buffer("engaged", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))
        self.register_buffer("w_wh", torch.zeros(1))
        self.register_buffer("dwell", torch.zeros(1))
        self.register_buffer("wait", torch.zeros(1))
        self.register_buffer("eng_ticks", torch.zeros(1))
        self.register_buffer("disarm_dwell", torch.zeros(1))
        self.register_buffer("stand_ticks", torch.zeros(1))
        self.register_buffer("payload_latched", torch.zeros(1))
        self.register_buffer("v_ema", torch.zeros(1))
        self.register_buffer("h_ema", torch.tensor([0.36]))
        self.register_buffer("qc_ema", torch.zeros(1))
        self.register_buffer("tauc_ema", torch.tensor([6.8]))
        self.register_buffer("wy2_ema", torch.zeros(1))
        self.register_buffer("gx2_ema", torch.zeros(1))
        self.register_buffer("gy2_ema", torch.zeros(1))
        self.register_buffer("v_ref", torch.zeros(1))      # braking-limited forward command
        self.register_buffer("v_up", torch.zeros(1))       # sprint-net command during switch-in
        self.register_buffer("cmd_hist", torch.zeros(6))   # effective forward command, oldest first
        self.register_buffer("up_hist", torch.zeros(6))    # sprint forward command, oldest first
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("braking", torch.zeros(1))    # a sprint-speed release is being ramped down
        self.register_buffer("holding", torch.zeros(1))    # sprint net kept on to brake a hard stop
        self.register_buffer("d_leg_last", torch.zeros(1)) # debug: leg-target gap between the two nets

        self.register_buffer("base_last", torch.zeros(6, 16))
        self.register_buffer("sprint_last", torch.zeros(6, 16))
        self.register_buffer("base_foreign", torch.zeros(6))
        self.register_buffer("sprint_foreign", torch.zeros(6))

    @torch.jit.export
    def reset(self):
        self.base.reset()
        self._reset_gate_state()

    def _reset_gate_state(self):
        self.engaged.zero_()
        self.w.zero_()
        self.w_wh.zero_()
        self.dwell.zero_()
        self.wait.zero_()
        self.eng_ticks.zero_()
        self.disarm_dwell.zero_()
        self.stand_ticks.zero_()
        self.payload_latched.zero_()
        self.v_ema.zero_()
        self.h_ema.fill_(0.36)
        self.qc_ema.zero_()
        self.tauc_ema.fill_(6.8)
        self.wy2_ema.zero_()
        self.gx2_ema.zero_()
        self.gy2_ema.zero_()
        self.v_ref.zero_()
        self.v_up.zero_()
        self.cmd_hist.zero_()
        self.up_hist.zero_()
        self.primed.zero_()
        self.holding.zero_()
        self.braking.zero_()
        self.d_leg_last.zero_()
        self.base_last.zero_()
        self.sprint_last.zero_()
        self.base_foreign.zero_()
        self.sprint_foreign.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        cmd = obs[0, 15:18]
        ang_w = 4.0 * obs[0, 33:36]
        g = obs[0, 51:54]
        qrel = obs[0, 134:150]
        dq = 20.0 * obs[0, 230:246]
        aprev = obs[0, 326:342]

        if bool(aprev.abs().max() < 1e-6):
            self.base.reset()
            self._reset_gate_state()

        # ---- braking-limited forward command (rises pass through, falls limited to brake_rate)
        vx_raw = cmd[0]
        # only a release that starts while the sprint net is driving (or one already being ramped) is ramped;
        # plain base-net driving keeps the stick command unchanged
        if self.brake_dv > 0.0:
            if bool(vx_raw >= self.v_ref[0]):
                self.v_ref.fill_(float(vx_raw))
                self.braking.zero_()
            elif (bool(self.braking[0] > 0.5) or bool(self.w[0] > 0.0)
                  or (self.brake_any_v > 0.0 and bool(self.v_ema[0] > self.brake_any_v))):
                self.braking.fill_(1.0)
                start = torch.clamp(self.v_ref, max=self.brake_start)
                nxt = start - self.brake_dv
                if self.brake_gap > 0.0 and bool(self.v_ema[0] > self.brake_floor_v):
                    nxt = torch.maximum(nxt, torch.minimum(start, self.v_ema - self.brake_gap))
                self.v_ref.copy_(torch.maximum(vx_raw.reshape(1), nxt))
            else:
                self.v_ref.fill_(float(vx_raw))
        else:
            self.v_ref.fill_(float(vx_raw))
        vx_eff = self.v_ref[0]
        if self.primed[0] < 0.5:
            self.cmd_hist.copy_(obs[0, 0:18].reshape(6, 3)[:, 0])
            self.up_hist.copy_(self.cmd_hist)
            self.primed.fill_(1.0)
        else:
            self.cmd_hist.copy_(torch.cat([self.cmd_hist[1:], self.v_ref]))

        qt = self.q_def_t + qrel.index_select(0, self.idx_t)
        qc = self.q_def_c + qrel.index_select(0, self.idx_c)
        dqt = dq.index_select(0, self.idx_t)
        dqc = dq.index_select(0, self.idx_c)
        dqw = dq.index_select(0, self.idx_w)
        qrel_c = qrel.index_select(0, self.idx_c)
        aprev_c = aprev.index_select(0, self.idx_c)

        v_leg = 0.086 * dqw + 0.25 * torch.cos(qt) * dqt + 0.22088353 * torch.cos(qt + qc) * (dqt + dqc)
        v_inst = v_leg.max()
        h_fk = (0.25 * torch.cos(qt) + 0.22088353 * torch.cos(qt + qc)).mean()
        tauc = (40.0 * (0.25 * aprev_c - qrel_c) - 0.05 * dqc).mean()

        a = self.alpha
        oma = 1.0 - a
        self.v_ema.mul_(oma).add_(a * v_inst)
        self.h_ema.mul_(oma).add_(a * h_fk)
        self.qc_ema.mul_(oma).add_(a * qrel_c.mean())
        self.tauc_ema.mul_(oma).add_(a * tauc)
        self.wy2_ema.mul_(oma).add_(a * ang_w[1] * ang_w[1])
        self.gx2_ema.mul_(oma).add_(a * g[0] * g[0])
        self.gy2_ema.mul_(oma).add_(a * g[1] * g[1])

        wy_rms = torch.sqrt(self.wy2_ema[0] + 1e-12)
        gx_rms = torch.sqrt(self.gx2_ema[0] + 1e-12)
        gy_rms = torch.sqrt(self.gy2_ema[0] + 1e-12)

        if self.payload_fix:
            still = (bool(cmd[0].abs() < 0.2) and bool(cmd[1].abs() < 0.1) and bool(cmd[2].abs() < 0.1)
                     and bool(self.v_ema[0] < 0.3))
            if still:
                self.stand_ticks.add_(1.0)
                if bool(self.stand_ticks[0] >= 75.0):
                    self.payload_latched.fill_(1.0 if bool(self.tauc_ema[0] > 8.20) else 0.0)
            else:
                self.stand_ticks.zero_()
        elif bool(cmd[0].abs() < 0.2):
            self.stand_ticks.add_(1.0)
            if bool(self.stand_ticks[0] >= 20.0) and bool(self.tauc_ema[0] > 8.20):
                self.payload_latched.fill_(1.0)
        else:
            self.stand_ticks.zero_()

        # ---- both heads run every tick (their own previous actions on foreign frames)
        xb = obs.clone()
        cb = xb[0, 0:18].reshape(6, 3)
        cb[:, 0] = torch.clamp(self.cmd_hist, -0.5, self.base_vx_max)
        xb[0, 0:18] = cb.reshape(-1)
        lab = xb[0, 246:342].reshape(6, 16)
        mb = (self.base_foreign > 0).unsqueeze(1)
        xb[0, 246:342] = torch.where(mb, self.base_last, lab).reshape(-1)
        a_base = self.base(xb)

        # sprint command: effective command, limited on the way up from up_start while switching in
        if self.engaged[0] > 0.5 and self.up_dv > 0.0:
            self.v_up.copy_(torch.minimum(self.v_ref, self.v_up + self.up_dv))
        else:
            self.v_up.copy_(torch.minimum(self.v_ref, torch.full_like(self.v_ref, self.up_start)))
        self.up_hist.copy_(torch.cat([self.up_hist[1:], self.v_up]))
        xs = obs.clone()
        cs = xs[0, 0:18].reshape(6, 3)
        cs[:, 0] = torch.clamp(self.up_hist, min=0.0) if self.hold_sprint else self.up_hist
        xs[0, 0:18] = cs.reshape(-1)
        las = xs[0, 246:342].reshape(6, 16)
        ms = (self.sprint_foreign > 0).unsqueeze(1) if self.sprint_mask else (self.sprint_foreign < 0).unsqueeze(1)
        xs[0, 246:342] = torch.where(ms, self.sprint_last, las).reshape(-1)
        a_sprint = self.sprint(xs)

        if self.match_hip:
            d_leg = torch.sqrt((((a_base - a_sprint).reshape(-1) * self.hip_mask) ** 2).sum() / 4.0)
        else:
            d_leg = torch.sqrt((((a_base - a_sprint).reshape(-1) * self.leg_mask) ** 2).sum() / 12.0)
        self.d_leg_last.copy_(d_leg.reshape(1))

        # ---- arm / disarm
        if self.engaged[0] < 0.5:
            can_arm = (
                bool(cmd[0] > self.vx_thresh)
                and bool(cmd[1].abs() < 0.10)
                and bool(cmd[2].abs() < 0.45)
                and bool(self.v_ema[0] >= self.v_on)
                and bool(self.payload_latched[0] < 0.5)
                and bool(self.h_ema[0] > 0.335)
                and bool(self.qc_ema[0] > 0.070)
                and bool(wy_rms < 1.15)
                and bool(gx_rms < 0.046)
                and bool(gy_rms < 0.100)
                and bool(g[1].abs() < 0.14)
                and bool(g[0].abs() < 0.14)
                and bool(ang_w[2].abs() < 1.50)
            )
            if bool(cmd[0] <= self.vx_thresh):
                self.wait.zero_()
            if can_arm:
                self.dwell.add_(1.0)
                if bool(self.dwell[0] >= self.dwell_need):
                    self.wait.add_(1.0)
                calm_pose = (
                    bool(g[0].abs() < 0.05)
                    and bool(g[1].abs() < self.calm_roll_g)
                    and bool(ang_w[0].abs() < 0.80)
                    and bool(ang_w[0].abs() < self.calm_roll_rate)
                    and bool(ang_w[1].abs() < 1.00)
                    and bool(cmd[2].abs() < 0.15)
                )
                if bool(self.dwell[0] >= self.dwell_need) and calm_pose:
                    matched = bool(d_leg < self.match_tol) or bool(self.wait[0] > self.match_wait)
                    if matched:
                        self.engaged.fill_(1.0)
                        self.eng_ticks.zero_()
                        self.disarm_dwell.zero_()
                        self.wait.zero_()
                        self.v_up.fill_(min(self.up_start, float(self.v_ref[0])))
            else:
                self.dwell.zero_()
        else:
            self.eng_ticks.add_(1.0)
            # hard stop (stick at or below hold_cmd_max, incl. reverse): with hold_sprint the sprint net brakes
            # and hands back only once the blind speed estimate is below hold_until_v (or the robot is upset)
            if self.hold_sprint and bool(cmd[0] <= self.hold_cmd_max):
                self.holding.fill_(1.0)
            elif bool(cmd[0] > self.vx_thresh):
                self.holding.zero_()
            if self.holding[0] > 0.5:
                vx_disarm = bool(self.v_ema[0] < self.hold_until_v)
            else:
                vx_disarm = bool(vx_eff <= self.vx_thresh)
            cmd_disarm = (
                vx_disarm
                or bool(cmd[1].abs() >= 0.10)
                or bool(cmd[2].abs() >= 0.60)
            )
            imu_bad = (
                (bool(self.v_ema[0] < self.v_off) and bool(self.holding[0] < 0.5))
                or bool(g[1].abs() >= 0.45)
                or bool(g[0].abs() >= 0.45)
                or bool(ang_w[2].abs() >= 3.00)
            )
            if bool(self.eng_ticks[0] > 50.0) and imu_bad:
                self.disarm_dwell.add_(1.0)
            else:
                self.disarm_dwell.zero_()
            if cmd_disarm or bool(self.disarm_dwell[0] >= 5.0):
                self.holding.zero_()
                self.engaged.zero_()
                self.dwell.zero_()
                self.eng_ticks.zero_()
                self.disarm_dwell.zero_()

        self.base_last.copy_(torch.cat([self.base_last[1:], a_base.reshape(1, 16)], 0))
        self.sprint_last.copy_(torch.cat([self.sprint_last[1:], a_sprint.reshape(1, 16)], 0))

        tgt = self.engaged[0]
        step = self.fade_up if bool(tgt > self.w[0]) else self.fade_down
        self.w.copy_(torch.clamp(self.w + torch.clamp(tgt - self.w, -step, step), 0.0, 1.0))
        step_wh = self.fade_up_wheel if bool(tgt > self.w_wh[0]) else self.fade_down_wheel
        self.w_wh.copy_(torch.clamp(self.w_wh + torch.clamp(tgt - self.w_wh, -step_wh, step_wh), 0.0, 1.0))
        wj = self.leg_mask * self.w + (1.0 - self.leg_mask) * self.w_wh
        wmax = torch.maximum(self.w, self.w_wh)
        wmin = torch.minimum(self.w, self.w_wh)
        self.base_foreign.copy_(torch.cat([self.base_foreign[1:], (wmax > 0.0).float()]))
        self.sprint_foreign.copy_(torch.cat([self.sprint_foreign[1:], (wmin < 1.0).float()]))
        return (1.0 - wj) * a_base + wj * a_sprint


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sprint", required=True, help="Export dir for sprint policy (final.pt, deploy.yaml, agent.yaml)")
    ap.add_argument("--base", default=str(REL / "policies" / "fast"), help="Base policy dir (F3v13 fast)")
    ap.add_argument("--out", required=True, help="Output root dir")
    ap.add_argument("--vx-max", type=float, default=11.0)
    ap.add_argument("--params", default="{}", help="JSON overrides of DEFAULTS")
    ap.add_argument("--router-only", action="store_true", help="build routed_fast only (no lateral/stair wrappers)")
    args = ap.parse_args()
    p = dict(DEFAULTS)
    extra = json.loads(args.params)
    bad = set(extra) - set(p)
    if bad:
        raise SystemExit(f"unknown params {sorted(bad)}")
    p.update(extra)

    sprint_dir = Path(args.sprint).resolve()
    base_dir = Path(args.base).resolve()
    out = Path(args.out).resolve()
    routed_dir = out / "routed_fast"
    lat_dir = out / "combined_lat"
    final_dir = out / "combined"
    routed_dir.mkdir(parents=True, exist_ok=True)

    base_net = torch.jit.load(str(base_dir / "final.pt"), map_location="cpu")
    if int(p["base_yaw_off"]):          # the outer command stage does the heading hold for every net
        base_net.yaw_k = 0.0
        base_net.yaw_i = 0.0
    sprint_net = torch.jit.load(str(sprint_dir / "final.pt"), map_location="cpu")
    router = torch.jit.script(BlindAfterburnerRouterV2(base_net, sprint_net, p))
    router.save(str(routed_dir / "final.pt"))
    (out / "router_params.json").write_text(json.dumps(p, indent=1))

    d = yaml.safe_load((sprint_dir / "deploy.yaml").read_text())
    d["decimation"] = 4
    d["sim_dt"] = 0.005
    d["twist_command"]["lin_vel_x"] = [-0.5, float(args.vx_max)]
    d["twist_command"]["lin_vel_y"] = [-0.5, 0.5]
    d["twist_command"]["ang_vel_z"] = [-0.5, 0.5]
    d["stateful"] = {"reason": "blind proprioceptive afterburner + braking ramp + lateral + stair switch; resets cleanly"}
    (routed_dir / "deploy.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
    if (sprint_dir / "agent.yaml").is_file():
        shutil.copy2(sprint_dir / "agent.yaml", routed_dir / "agent.yaml")
    if args.router_only:
        print("[ok] router only:", routed_dir / "final.pt")
        return

    subprocess.run(
        [sys.executable, str(REL / "tactics" / "lateral_switch.py"),
         "--sub", str(routed_dir), "--lat", str(REL / "policies" / "lateral"), "--out", str(lat_dir)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(REL / "tactics" / "stair_switch.py"),
         "--base", str(lat_dir), "--stair", str(REL / "policies" / "stair"),
         "--out", str(final_dir), "--params", '{"down_on": 0.07}'],
        check=True,
    )
    if CHECK:
        subprocess.run([sys.executable, CHECK, "--check", str(final_dir / "final.pt")], check=True)
    print("[ok] packaged v2 afterburner policy at:", final_dir / "final.pt")


if __name__ == "__main__":
    main()
