"""Terrain-switched policy: the existing fast policy (with its lateral helper) for normal driving, and a stair
specialist that takes over only when the robot is blocked by a step, then hands back as soon as the ground is flat.
Everything lives inside one TorchScript file and uses only the fast policy's deploy.yaml.

Terrain probe (blind, from proprioception only): forward kinematics of the four legs from the joint positions in
the observation, rotated into a gravity-aligned frame with the projected gravity. Per step it gives
  d_fr = lowest front wheel - lowest rear wheel  (height, m; ~0 on flat ground, 0.1-0.5 on or against stairs)
  d_lr = lowest left wheel  - lowest right wheel
Pair minimums ignore a swing leg, because a trot always keeps one wheel of each pair on the ground.

Switch (all counts in policy steps of 0.02 s):
- enter stair mode when the forward command is > cmd_min and d_fr > up_on for n_enter steps in a row
  (front lifted or pressed up a step while still commanded forward = blocked); optional descent trigger: the same with
  d_fr < -down_on (down_on = 0 disables it, the default); n_reenter steps instead when
  stair mode ended less than reenter_window steps ago (landings between flights);
- in stair mode the specialist gets vx = clamp(cmd, vx_lo, vx_stair) (7.5 m/s command -> 1.2 m/s), vy, wz clamped
  to its own box; the fast policy is fed the same reduced command, so its speed reference is ~1.2 m/s at handback;
- leave stair mode when |d_fr| < flat_tol, |d_lr| < flat_tol and tilt < tilt_flat for n_exit steps in a row
  (all four wheels on one level plane);
- linear crossfade of n_fade steps both ways. Each net sees its own previous actions in its last-action input.
The specialist is wrapped (StairWrap) like the lateral helper: own command history, own last action, damping
compensation from its own kd to the fast policy's kd (legs a' = a - (kd_s - kd_f)/(kp*scale) dq; wheels
v' = dq + kd_s/kd_f (v* - dq)).
"""
import sys, os, shutil, torch, yaml
from torch import nn

O_CMD, O_GYR, O_GRAV, O_Q, O_DQ, O_ACT, O_POSE = 0, 18, 36, 54, 150, 246, 342      # term-major blocks, 6 frames each


class StairWrap(nn.Module):
    def __init__(self, inner, kd_s, kd_f, kp, scale):
        super().__init__()
        self.inner = inner
        self.register_buffer("cmd_hist", torch.zeros(6, 3)); self.register_buffer("act_hist", torch.zeros(6, 16))
        self.register_buffer("primed", torch.zeros(1))
        leg = torch.tensor([i % 4 != 3 for i in range(16)]); self.register_buffer("leg", leg)
        g = torch.zeros(16); g[leg] = (kd_s[leg] - kd_f[leg]) / (kp[leg] * scale[leg]); self.register_buffer("g", g)
        r = torch.ones(16); r[~leg] = kd_s[~leg] / kd_f[~leg]; self.register_buffer("r", r)

    @torch.jit.export
    def reset(self):
        self.cmd_hist.zero_(); self.act_hist.zero_(); self.primed.zero_()

    def forward(self, obs, cmd):
        if self.primed[0] < 0.5:
            self.cmd_hist.copy_(cmd.reshape(1, 3).expand(6, 3)); self.primed.fill_(1.0)
        else:
            self.cmd_hist.copy_(torch.cat([self.cmd_hist[1:], cmd.reshape(1, 3)], 0))
        x = obs.clone()
        x[0, 0:18] = self.cmd_hist.reshape(-1)
        x[0, 246:342] = self.act_hist.reshape(-1)
        a = self.inner(x).reshape(-1)
        self.act_hist.copy_(torch.cat([self.act_hist[1:], a.reshape(1, 16)], 0))
        dq = obs[0, 150:246].reshape(6, 16)[5] / 0.05
        vt = torch.clamp(5.0 * a, -45.0, 45.0)
        a_leg = a - self.g * dq
        a_wh = (dq + self.r * (vt - dq)) / 5.0
        return torch.where(self.leg, a_leg, a_wh).unsqueeze(0)


class TerrainSwitch(nn.Module):
    def __init__(self, base, stair, default_q, p: dict):
        super().__init__()
        self.base = base; self.stair = stair
        self.register_buffer("q0", default_q)
        self.cmd_min = float(p["cmd_min"]); self.up_on = float(p["up_on"]); self.down_on = float(p["down_on"]); self.flat_tol = float(p["flat_tol"])
        self.tilt_flat = float(p["tilt_flat"]); self.n_enter = float(p["n_enter"]); self.n_reenter = float(p["n_reenter"])
        self.reenter_window = float(p["reenter_window"]); self.n_exit = float(p["n_exit"]); self.n_fade = float(p["n_fade"])
        self.vx_stair = float(p["vx_stair"]); self.vx_lo = float(p["vx_lo"]); self.vy_s = float(p["vy_s"]); self.wz_s = float(p["wz_s"])
        for n in ("smode", "w", "c_up", "c_flat", "since_exit", "force", "d_fr", "d_lr"):
            self.register_buffer(n, torch.zeros(1))
        self.since_exit.fill_(1e6)
        self.register_buffer("base_last", torch.zeros(6, 16)); self.register_buffer("foreign", torch.zeros(6))
        hip = torch.tensor([[0.2235, 0.0535, 0.0], [0.2235, -0.0535, 0.0], [-0.2235, 0.0535, 0.0], [-0.2235, -0.0535, 0.0]])
        side = torch.tensor([1.0, -1.0, 1.0, -1.0])
        self.register_buffer("hip", hip); self.register_buffer("side", side)

    @torch.jit.export
    def reset(self):
        self.base.reset(); self.stair.reset()
        self.smode.zero_(); self.w.zero_(); self.c_up.zero_(); self.c_flat.zero_(); self.since_exit.fill_(1e6)
        self.base_last.zero_(); self.foreign.zero_(); self.d_fr.zero_(); self.d_lr.zero_()

    def wheel_heights(self, q, g):
        """q (16,) joint positions, g (3,) projected gravity -> (4,) wheel-centre heights in a gravity frame."""
        qq = q.reshape(4, 4)
        ch, sh = torch.cos(qq[:, 0]), torch.sin(qq[:, 0])
        a1 = qq[:, 1]; a2 = qq[:, 1] + qq[:, 2]
        # thigh/calf rotate about y inside the hip frame; the hip rotates about x
        # point in hip frame after the hip joint: y offset (thigh + wheel), x/z from the two y-rotations
        yl = self.side * (0.0982 + 0.046)
        xl = -0.25 * torch.sin(a1) - 0.2209 * torch.sin(a2)
        zl = -0.25 * torch.cos(a1) - 0.2209 * torch.cos(a2)
        px = self.hip[:, 0] + xl
        py = self.hip[:, 1] + ch * yl - sh * zl
        pz = self.hip[:, 2] + sh * yl + ch * zl
        return -(px * g[0] + py * g[1] + pz * g[2])

    def forward(self, obs):
        cmd = obs[0, 0:18].reshape(6, 3)[5]
        g = obs[0, 36:54].reshape(6, 3)[5]
        q = obs[0, 54:150].reshape(6, 16)[5] + self.q0
        z = self.wheel_heights(q, g)
        d_fr = torch.minimum(z[0], z[1]) - torch.minimum(z[2], z[3])
        d_lr = torch.minimum(z[0], z[2]) - torch.minimum(z[1], z[3])
        self.d_fr.fill_(d_fr); self.d_lr.fill_(d_lr)
        tilt_cos = -g[2] / torch.clamp(g.norm(), min=1e-6)
        # ---- detector
        up = (bool(d_fr > self.up_on) or (self.down_on > 0.0 and bool(d_fr < -self.down_on))) and bool(cmd[0] > self.cmd_min)
        self.c_up.copy_(torch.where(torch.tensor(up), self.c_up + 1.0, torch.zeros(1)))
        flat = bool(d_fr.abs() < self.flat_tol) and bool(d_lr.abs() < self.flat_tol) and bool(tilt_cos > self.tilt_flat)
        self.c_flat.copy_(torch.where(torch.tensor(flat), self.c_flat + 1.0, torch.zeros(1)))
        if self.smode[0] < 0.5:
            self.since_exit.add_(1.0)
            need = self.n_reenter if bool(self.since_exit[0] < self.reenter_window) else self.n_enter
            if bool(self.c_up[0] >= need) or bool(self.force[0] > 0.5):
                self.smode.fill_(1.0); self.c_flat.zero_()
        else:
            if bool(self.c_flat[0] >= self.n_exit) and not bool(self.force[0] > 0.5):
                self.smode.fill_(0.0); self.since_exit.zero_(); self.c_up.zero_()
        step = 1.0 / self.n_fade
        self.w.copy_(torch.clamp(self.w + torch.clamp(self.smode - self.w, -step, step), 0.0, 1.0))
        # ---- reduced command while the stair net has any weight
        scmd = torch.stack([torch.clamp(cmd[0], self.vx_lo, self.vx_stair), torch.clamp(cmd[1], -self.vy_s, self.vy_s),
                            torch.clamp(cmd[2], -self.wz_s, self.wz_s)])
        xb = obs.clone()
        if bool(self.w[0] > 0) or bool(self.smode[0] > 0.5):
            xb[0, 0:18] = scmd.reshape(1, 3).expand(6, 3).reshape(-1)
        la = xb[0, 246:342].reshape(6, 16)
        m = (self.foreign > 0).unsqueeze(1)
        xb[0, 246:342] = torch.where(m, self.base_last, la).reshape(-1)
        a_b = self.base(xb)
        self.base_last.copy_(torch.cat([self.base_last[1:], a_b.reshape(1, 16)], 0))
        a_s = self.stair(obs, scmd)
        self.foreign.copy_(torch.cat([self.foreign[1:], (self.w > 0).float()]))
        return (1 - self.w) * a_b + self.w * a_s


def neutralize(src: str, dst: str):
    """Like lateral_switch.neutralize, but one regex pass (no chained renames) and names that are already neutral
    (netpkgN / modpkN from an earlier build) are kept. Same-length renames keep the pickle strings valid."""
    import zipfile, re
    keep = {"torch", "rsl_rl"}
    with zipfile.ZipFile(src) as zi:
        names = zi.namelist()
        pk = {n.split("/code/__torch__/")[1].split("/")[0].removesuffix(".py") for n in names if "/code/__torch__/" in n}
        pk = sorted(k for k in pk - keep if not re.fullmatch(r"(netpkg|modpk)\d+_*", k))
        ren = {p: ("modpk%d" % i).ljust(len(p), "_") for i, p in enumerate(pk)}
        assert all(len(k) == len(v) and len(k) >= 7 for k, v in ren.items()), ren
        pat = re.compile(rb"(?<![A-Za-z0-9_])(" + b"|".join(re.escape(k.encode()) for k in ren) + rb")(?![A-Za-z0-9_])") if ren else None
        sub = (lambda b: pat.sub(lambda m: ren[m.group(1).decode()].encode(), b)) if pat else (lambda b: b)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
            for it in zi.infolist():
                if it.filename.endswith(".debug_pkl"): continue
                fn = it.filename
                for k, v in ren.items():
                    fn = fn.replace("/" + k + "/", "/" + v + "/").replace("/" + k + ".py", "/" + v + ".py")
                zo.writestr(zipfile.ZipInfo(fn, it.date_time), sub(zi.read(it.filename)))


DEFAULTS = dict(cmd_min=0.3, up_on=0.07, down_on=0.0, flat_tol=0.03, tilt_flat=0.9945, n_enter=30, n_reenter=5,
                reenter_window=150, n_exit=15, n_fade=5, vx_stair=1.2, vx_lo=-0.6, vy_s=0.3, wz_s=0.8)


def build(base_dir, stair_dir, out, params=None, force=False):
    p = dict(DEFAULTS); p.update(params or {})
    db, ds = [yaml.safe_load(open(d + "/deploy.yaml")) for d in (base_dir, stair_dir)]
    for k in ("stiffness", "default_joint_pos", "history_layout", "history_size", "num_one_step_obs"):
        assert db[k] == ds[k], f"deploy mismatch: {k}"
    T = lambda v: torch.tensor(v, dtype=torch.float32)
    sc = []
    for k in ("FL", "FR", "RL", "RR"): sc += db["actions"]["Pos_" + k]["scale"] + [5.0]
    stair = StairWrap(torch.jit.load(stair_dir + "/final.pt"), T(ds["damping"]), T(db["damping"]),
                      T(db["stiffness"]).clamp(min=1), T(sc))
    m = TerrainSwitch(torch.jit.load(base_dir + "/final.pt"), stair, T(db["default_joint_pos"]), p)
    if force: m.force.fill_(1.0)
    m = torch.jit.script(m)
    os.makedirs(out, exist_ok=True); m.save(out + "/raw.pt")
    neutralize(out + "/raw.pt", out + "/final.pt"); os.remove(out + "/raw.pt")
    a, b = torch.jit.load(out + "/final.pt"), torch.jit.load  # reload check: the neutral file must load and match
    ref = m; torch.manual_seed(0)
    for _ in range(50):
        o = torch.randn(1, 360) * 0.05
        assert (a(o) - ref(o)).abs().max().item() == 0.0, "neutralized file differs"
    a.reset(); ref.reset()
    shutil.copy(base_dir + "/deploy.yaml", out); shutil.copy(base_dir + "/agent.yaml", out)
    return out


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Build the terrain-switched file: fast policy (+lateral) + stair net")
    ap.add_argument("--base", required=True, help="folder with the fast policy final.pt + deploy.yaml + agent.yaml")
    ap.add_argument("--stair", required=True, help="folder with the stair net final.pt + deploy.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}", help="JSON overrides of the switch parameters")
    ap.add_argument("--force-stair", action="store_true", help="test build: stair net always on")
    a = ap.parse_args()
    build(a.base, a.stair, a.out, json.loads(a.params), a.force_stair); print("ok")
