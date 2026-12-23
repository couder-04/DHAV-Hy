#!/usr/bin/env python3
"""Export a two-phase RMA policy (+ soft-start ramp + CPG prior + target clipping) as ONE TorchScript module.

forward(obs[1,N]) -> normalized action[1,16] such that the standard contract (default + scale*a, wheel = scale*a)
reproduces what analysis/envsuite_cpg_policy.py applies. Episode start is detected from the observation
(oldest and newest history frames bit-identical) so the internal step counter resets without a reset hook.
usage: POLICY_DIR=<dir with final.pt,deploy.yaml,env.yaml,agent.yaml(tags stripped)> python export_rma_torchscript.py OUT.pt [--ramp 2.0]
"""
import argparse, math, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "analysis")); sys.path.insert(0, str(root / "environments")); sys.path.insert(0, str(root / "scripts"))
import envsuite_cpg_policy as ecp

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--ramp", type=float, default=2.0); a = ap.parse_args()
bp = ecp.BestPolicy(); rt = bp.rt; ev = ecp.ev
inner = rt.policy.to("cpu").eval()
n = 16
a2j = [int(rt.action_to_joint[i]) for i in range(n)]
default = torch.tensor([float(rt.default_joint_pos[a2j[i]]) for i in range(n)])
scale = torch.tensor([float(rt.per_joint_scale[a2j[i]]) for i in range(n)])
is_pos = torch.tensor([1.0 if rt.per_joint_kind[a2j[i]] == "position" else 0.0 for i in range(n)])
lo = torch.tensor([float(rt.target_lo[a2j[i]]) for i in range(n)]); hi = torch.tensor([float(rt.target_hi[a2j[i]]) for i in range(n)])
clipv = float(rt.raw_action_clip) if rt.raw_action_clip is not None else 1e9
names = list(ev.drv.POLICY_JOINT_NAMES)
# CPG tables: per action index -> (leg params, thigh/calf flag)
cp = torch.zeros(n, 12)  # gate_on,gate_off,f0,kf,v0,fmin,fmax,phase,amp_t,amp_tk,amp_tmax,calf_lag ; amp_c in cc
cc = torch.zeros(n, 4)   # amp_c, amp_ck, amp_cmax, kind (1 thigh, 2 calf)
for leg in (rt.cpg_prior or []):
    for jn in leg.get("joint_names", []):
        if jn not in names: continue
        j = names.index(jn); i = a2j.index(j)
        kind = 1.0 if "thigh" in jn else 2.0 if "calf" in jn else 0.0
        if kind == 0: continue
        cp[i] = torch.tensor([leg.get("v_on", 3.0), leg.get("v_off", 3.6), leg.get("f0", 1.5), leg.get("kf", 0.4), leg.get("v0", 3.0),
                              leg.get("f_min", 1.5), leg.get("f_max", 4.0), leg.get("phase_offset", 0.0), leg.get("amp_thigh", 0.15),
                              leg.get("amp_thigh_k", 0.10), leg.get("amp_thigh_max", 0.50), leg.get("calf_lag", 0.20)])
        cc[i] = torch.tensor([leg.get("amp_calf", 0.10), leg.get("amp_calf_k", 0.08), leg.get("amp_calf_max", 0.35), kind])
wm = rt.wheel_mode
HIST = int(getattr(rt, "history_size", 25)) if hasattr(rt, "history_size") else 25

class Deploy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = inner
        for nm, t in (("default", default), ("scale", scale), ("is_pos", is_pos), ("lo", lo), ("hi", hi), ("cp", cp), ("cc", cc)):
            self.register_buffer(nm, t)
        self.register_buffer("step", torch.zeros(1))
        self.ramp = float(a.ramp); self.clipv = clipv; self.la0 = 25 * (3 + 3 + 3 + 16 + 16)  # start of last_action block (term-major, 25 frames)
    def forward(self, obs):
        g = (obs[:, 150:153] - obs[:, 222:225]).abs().max()                     # projected_gravity: frame 0 vs frame 24
        q = (obs[:, 225:241] - obs[:, 225 + 24 * 16:225 + 25 * 16]).abs().max()  # joint_pos_rel: frame 0 vs frame 24
        start = ((g + q) == 0).float()                                           # identical first/last frame => episode start
        self.step.mul_(1.0 - start)                      # reset counter at episode start
        t = self.step * 0.02
        act = self.net.act_inference(obs).clamp(-self.clipv, self.clipv)
        if self.ramp > 0:
            act = act * torch.clamp(t / self.ramp, max=1.0)
        v = obs[:, 72:73]
        tg = self.default * self.is_pos + act * self.scale   # position: default+scale*a ; wheel: scale*a (default 0 for wheels assumed)
        gate = torch.clamp((v - self.cp[:, 0]) / torch.clamp(self.cp[:, 1] - self.cp[:, 0], min=1e-6), 0.0, 1.0)
        f = torch.minimum(torch.maximum(self.cp[:, 2] + self.cp[:, 3] * (v - self.cp[:, 4]), self.cp[:, 5]), self.cp[:, 6])
        phase = torch.remainder(self.cp[:, 7] + 2 * math.pi * f * t, 2 * math.pi)
        vt = torch.clamp(v - 3.0, min=0.0)
        at = torch.clamp(self.cp[:, 8] + self.cp[:, 9] * vt, min=0.0); at = torch.minimum(at, self.cp[:, 10])
        ac = torch.clamp(self.cc[:, 0] + self.cc[:, 1] * vt, min=0.0); ac = torch.minimum(ac, self.cc[:, 2])
        add = torch.where(self.cc[:, 3] == 1.0, gate * at * torch.sin(phase), torch.where(self.cc[:, 3] == 2.0, gate * ac * torch.sin(phase + self.cp[:, 11]), torch.zeros_like(phase)))
        tg = torch.minimum(torch.maximum(tg + add, self.lo), self.hi)
        out = torch.where(self.is_pos > 0.5, (tg - self.default) / self.scale, tg / self.scale)
        self.step.add_(1.0)
        return out

m = Deploy().eval()
ex = torch.zeros(1, int(bp.contract.num_obs)); ex[0, 72] = 1.0
with torch.no_grad():
    ts = torch.jit.trace(m, ex, check_trace=False)
ts.save(a.out); print("saved", a.out, "obs", tuple(ex.shape))
