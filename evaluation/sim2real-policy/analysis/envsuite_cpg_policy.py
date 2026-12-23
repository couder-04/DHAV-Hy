from pathlib import Path
import argparse
import sys, os, math

import numpy as np
import torch

from envsuite.contract import Contract

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import eval_policy_dhav1w as ev  # noqa: E402


class BestPolicy:
    name = "best_rma2_fix_full"
    kind = "python"

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        deploy = Path(os.environ["POLICY_DIR"]) / "deploy.yaml"
        self.contract = Contract.from_deploy_yaml(deploy)
        args = argparse.Namespace(actuator_model="p50", actuator_report=False)
        self.rt = ev.build_runtime(
            "best_rma2_fix_full",
            str(Path(os.environ["POLICY_DIR"]) / "final.pt"),
            None,
            False,
            None,
            height_min=None,
            actuator_args=args,
        )
        self.rt.spawn_yaw = 0.0
        self.rt.policy.to(self.device)
        self.rt.policy.eval()
        print(f"[best_policy] device={self.device} history={self.contract.history_size} "
              f"obs={self.contract.num_obs}")

    def reset(self, seed: int = 0):
        self.step_i = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, -1)
        with torch.no_grad():
            a = self.rt.policy.act_inference(x)
        a = a.reshape(-1).detach().cpu().numpy().astype(np.float64)
        if self.rt.raw_action_clip is not None:
            a = np.clip(a, -self.rt.raw_action_clip, self.rt.raw_action_clip)
        ramp_s = float(os.environ.get("RAMP_S", "0"))
        if ramp_s > 0:
            a = a * min(1.0, (getattr(self, "step_i", 0) * 0.02) / ramp_s)
        if os.environ.get("STAND_GATE", "0") == "1":
            m = float(max(abs(obs[72]), abs(obs[73]), abs(obs[74])))
            a = a * min(1.0, max(0.0, (m - 0.03) / 0.04))   # command ~0 -> default standing posture
        return self._apply_prior(obs, a)

    def _apply_prior(self, obs, actions):
        """Embed the action-layer CPG / wheel brake the training env applies (not part of the plain contract)."""
        rt = self.rt; t = getattr(self, "step_i", 0) * 0.02; self.step_i = getattr(self, "step_i", 0) + 1
        v = float(obs[72])  # newest-frame vx command (term-major, 25-frame history, command first)
        n = len(actions); targets = np.zeros(n)
        for a in range(n):
            j = int(rt.action_to_joint[a])
            if rt.per_joint_kind[j] == "position":
                targets[j] = float(rt.default_joint_pos[j]) + actions[a] * float(rt.per_joint_scale[j])
            else:
                targets[j] = actions[a] * float(rt.per_joint_scale[j])
        if rt.wheel_mode is not None:
            wm = rt.wheel_mode
            gate = float(np.clip((v - float(wm.get("brake_start", 3.10))) / max(float(wm.get("brake_width", 0.30)), 1e-6), 0.0, 1.0))
            for a in range(n):
                j = int(rt.action_to_joint[a])
                if rt.per_joint_kind[j] == "velocity":
                    targets[j] = (1.0 - gate) * targets[j] + gate * float(wm.get("brake_target", 0.0))
        if rt.cpg_prior:
            for leg in rt.cpg_prior:
                gate = float(np.clip((v - float(leg.get("v_on", 3.0))) / max(float(leg.get("v_off", 3.6)) - float(leg.get("v_on", 3.0)), 1e-6), 0.0, 1.0))
                f = float(np.clip(float(leg.get("f0", 1.5)) + float(leg.get("kf", 0.4)) * (v - float(leg.get("v0", 3.0))), float(leg.get("f_min", 1.5)), float(leg.get("f_max", 4.0))))
                phase = (float(leg.get("phase_offset", 0.0)) + 2 * math.pi * f * t) % (2 * math.pi)
                vt = max(0.0, v - 3.0)
                a_t = float(np.clip(float(leg.get("amp_thigh", 0.15)) + float(leg.get("amp_thigh_k", 0.10)) * vt, 0.0, float(leg.get("amp_thigh_max", 0.50))))
                a_c = float(np.clip(float(leg.get("amp_calf", 0.10)) + float(leg.get("amp_calf_k", 0.08)) * vt, 0.0, float(leg.get("amp_calf_max", 0.35))))
                for jn in leg.get("joint_names", []):
                    if jn not in ev.drv.POLICY_JOINT_NAMES: continue
                    j = ev.drv.POLICY_JOINT_NAMES.index(jn)
                    if "thigh" in jn: targets[j] += gate * a_t * math.sin(phase)
                    elif "calf" in jn: targets[j] += gate * a_c * math.sin(phase + float(leg.get("calf_lag", 0.20)))
        out = np.zeros(n)
        for a in range(n):
            j = int(rt.action_to_joint[a])
            tg = float(np.clip(targets[j], rt.target_lo[j], rt.target_hi[j]))
            out[a] = (tg - float(rt.default_joint_pos[j])) / float(rt.per_joint_scale[j]) if rt.per_joint_kind[j] == "position" else tg / float(rt.per_joint_scale[j])
        return out


def make_policy():
    return BestPolicy()
