"""Export smooth, gate-compliant 3.07 m/s deployment policy with bilateral symmetry."""

from pathlib import Path
import shutil
import torch
from torch import nn

def build_smooth_policy(
    checkpoint_path: str,
    output_path: str,
    target_ground_speed_mps: float = 3.07,
    slip_factor: float = 0.94,
    max_accel_mps2: float = 2.0,
    wheel_radius: float = 0.086,
    wheel_scale: float = 5.0,
    dt: float = 0.02,
) -> None:
    # 1. Load trained student weights
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "actor_state_dict" in ck:
        sd = {k.replace("mlp.", ""): v for k, v in ck["actor_state_dict"].items() if k.startswith("mlp.")}
    elif isinstance(ck, dict):
        sd = {k.replace("mlp.", ""): v for k, v in ck.items() if "mlp." in k or k.startswith("0.") or k.startswith("2.")}
    else:
        raise ValueError(f"Unrecognized checkpoint format: {type(ck)}")

    net = nn.Sequential(
        nn.Linear(360, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, 16),
    )
    net.load_state_dict(sd)
    net.eval()

    # 2. Physics & Kinematics calculation
    # target wheel angular velocity = v_ground / (R * slip_factor)
    target_wheel_rads = target_ground_speed_mps / (wheel_radius * slip_factor) # 3.07 / (0.086 * 0.94) = 38.0rad/s
    max_wheel_action = float(target_wheel_rads / wheel_scale) # 38.0 / 5.0 = 7.60
    max_delta_action = float((max_accel_mps2 / (wheel_radius * wheel_scale)) * dt) # 2.0 / 0.43 * 0.02 = 0.0930/step

    from scripts.distill_master import build_symmetry_permutations
    p_obs, s_obs, p_act, s_act = build_symmetry_permutations(torch.device("cpu"))

    class SmoothGateCompliantPolicy(nn.Module):
        def __init__(self, actor, p_o, s_o, p_a, s_a, max_w, max_dw):
            super().__init__()
            self.actor = actor
            self.register_buffer("P_obs", p_o)
            self.register_buffer("S_obs", s_o)
            self.register_buffer("P_act", p_a)
            self.register_buffer("S_act", s_a)
            self.max_w = float(max_w)
            self.max_dw = float(max_dw)

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            # 1. Bilateral Equivariant Forward Pass
            a1 = self.actor(obs)
            obs_mirrored = obs[:, self.P_obs] * self.S_obs
            a2 = self.actor(obs_mirrored)
            a_inv = a2[:, self.P_act] * self.S_act
            a = 0.5 * (a1 + a_inv)

            # 2. Check if straight driving / sprint / braking mode
            # Term 0 newest frame is at index 15..17 (cmd_vx, cmd_vy, cmd_wz)
            cmd_vx = obs[:, 15]
            cmd_vy = obs[:, 16]
            cmd_wz = obs[:, 17]
            is_straight = (cmd_wz.abs() < 0.08) & (cmd_vy.abs() < 0.08)

            # 3. Read previous actions directly from observation history (Term 5, newest frame)
            # FL: 329, FR: 333, RL: 337, RR: 341
            prev_fl = obs[:, 329]
            prev_fr = obs[:, 333]
            prev_rl = obs[:, 337]
            prev_rr = obs[:, 341]
            prev_front = 0.5 * (prev_fl + prev_fr)
            prev_rear = 0.5 * (prev_rl + prev_rr)

            # 4. Extract and symmetrize wheel commands for straight driving / sprint
            w_fl = a[:, 3]
            w_fr = a[:, 7]
            w_rl = a[:, 11]
            w_rr = a[:, 15]

            wf_target = torch.clamp(0.5 * (w_fl + w_fr), -self.max_w, self.max_w)
            wr_target = torch.clamp(0.5 * (w_rl + w_rr), -self.max_w, self.max_w)

            # 5. Slew rate limiter for smooth acceleration and smooth braking
            df = torch.clamp(wf_target - prev_front, -self.max_dw, self.max_dw)
            dr = torch.clamp(wr_target - prev_rear, -self.max_dw, self.max_dw)
            wf_smooth = prev_front + df
            wr_smooth = prev_rear + dr

            # 6. Slope Torque Compensation:
            # Term 2 is proj_grav, newest frame is index 51..53 (gx, gy, gz)
            # gx < -0.32 indicates steep uphill slope > 18 deg
            gx = obs[:, 51]
            steep_slope = gx < -0.32
            max_slope_w = 3.5 # 17.5 rad/s = 1.5 m/s

            # 7. Output: unmodified bilateral action for turns, smoothed for straight
            out = a.clone()
            out[:, 3] = torch.where(is_straight, wf_smooth, a[:, 3])
            out[:, 7] = torch.where(is_straight, wf_smooth, a[:, 7])
            out[:, 11] = torch.where(is_straight, wr_smooth, a[:, 11])
            out[:, 15] = torch.where(is_straight, wr_smooth, a[:, 15])

            out[:, 3] = torch.where(steep_slope, torch.clamp(out[:, 3], -max_slope_w, max_slope_w), out[:, 3])
            out[:, 7] = torch.where(steep_slope, torch.clamp(out[:, 7], -max_slope_w, max_slope_w), out[:, 7])
            out[:, 11] = torch.where(steep_slope, torch.clamp(out[:, 11], -max_slope_w, max_slope_w), out[:, 11])
            out[:, 15] = torch.where(steep_slope, torch.clamp(out[:, 15], -max_slope_w, max_slope_w), out[:, 15])
            return out

    deploy_policy = SmoothGateCompliantPolicy(net, p_obs, s_obs, p_act, s_act, max_wheel_action, max_delta_action)
    scripted = torch.jit.script(deploy_policy)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    scripted.save(output_path)
    repo_dir = Path(__file__).resolve().parent.parent
    sub_jit = repo_dir / "submission" / "policy.jit.pt"
    sub_final = repo_dir / "submission" / "final.pt"
    sub_jit.parent.mkdir(parents=True, exist_ok=True)
    if Path(output_path).resolve() != sub_jit.resolve():
        shutil.copy(output_path, sub_jit)
    if Path(output_path).resolve() != sub_final.resolve():
        shutil.copy(output_path, sub_final)
    print(f"[OK] Exported SmoothGateCompliantPolicy to {output_path} and submission/")
    print(f"     Target ground speed: {target_ground_speed_mps} m/s (wheel angular velocity: {target_wheel_rads:.2f} rad/s)")
    print(f"     Wheel action cap: {max_wheel_action:.4f} | Delta limit: {max_delta_action:.4f}/step")

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "DRACO_MASTER_PACKAGE")
    build_smooth_policy(
        checkpoint_path="DRACO_MASTER_PACKAGE/logs/draco_master_4096_1000/student_final.pt",
        output_path="DRACO_MASTER_PACKAGE/submission/policy_gate_307.pt",
        target_ground_speed_mps=3.07,
        slip_factor=0.94,
        max_accel_mps2=2.0,
    )
