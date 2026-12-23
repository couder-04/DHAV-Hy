"""The exported module must equal the training env + actor, tick for tick."""
import glob, importlib.util, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/scripts")
import xterra_loco.mjlab.tasks.velocity.config.dhav1w as _reg  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import export_gait as eg
from pathlib import Path

ck = sorted(glob.glob(ROOT + "/logs/him_rsl_rl/mjlab/gait/gait/*gsmoke/model_1.pt"))[-1]
pol, d, run = eg.build(Path(ck))
# Launch path: DARK_CPG_LAUNCH=7 exercises the latch through the export as well.
pol.accel_launch = float(os.environ.get("DARK_CPG_LAUNCH", "0"))
pol.tau_launch_f, pol.tau_launch_r = (3.7, 6.7) if pol.accel_launch > 0 else (0.0, 0.0)
pol.rotary = float(os.environ.get("DARK_ROTARY", "0"))
pol.yaw_k = float(os.environ.get("DARK_YAW_K", "0"))
pol.yaw_i = float(os.environ.get("DARK_YAW_I", "0"))
pol.hip_adduct = float(os.environ.get("DARK_HIP_LIM", "0"))
ts = torch.jit.script(pol)
cfg = load_env_cfg("xTerra-Mjlab-Velocity-Gait-Dhav1w", play=False)
cfg.scene.num_envs = 2
cfg.curriculum = {}
cfg.commands["twist"].ranges.lin_vel_x = (2.5, 2.5)
cfg.commands["twist"].ranges.lin_vel_y = (0.0, 0.0)
cfg.commands["twist"].ranges.ang_vel_z = (0.0, 0.0)
cfg.commands["twist"].rel_standing_envs = 0.0
cfg.commands["twist"].rel_atcap_envs = 0.0
cfg.commands["twist"].heading_command = False; cfg.commands["twist"].ranges.heading = None
for g in ("actor",):
    cfg.observations[g].enable_corruption = False
env = ManagerBasedRlEnv(cfg, device="cpu")
obs, _ = env.reset()
gt = env.command_manager.get_term("gait")
H = pol.history
s_act = (3 + 3 + 3 + 16 + 16) * H
worst = 0.0
fed = torch.zeros(2, H, 16)                # what an evaluator feeds as last action
# Align the deployed clock with the env's random reset phase.
ts(torch.zeros(2, 60 * H))
ts.theta = gt.theta.clone(); ts.r = gt.r.clone(); ts.dr = gt.dr.clone(); ts.v_ref = gt.v_ref.clone()
ts.latch = gt.latch.clone()
ts.psi = gt.psi.clone(); ts.psi_i = gt.psi_i.clone(); ts.wz_hist = torch.zeros(2, H)
ts.ff_hist = torch.zeros(2, H, 16)
ts.gait_hist = torch.cat([gt.command.unsqueeze(1)] * H, 1)
with torch.no_grad():
    for k in range(120):
        o = obs["actor"] if isinstance(obs, dict) else obs
        o = o.detach()
        a = pol.actor(o)
        dep = o[:, : 60 * H].clone()
        dep[:, s_act:s_act + 16 * H] = fed.reshape(2, -1)
        dbg_theta = ts.theta.clone()
        out = ts(dep)
        off = gt.offsets / 0.25
        ff = torch.zeros(2, 16)
        ff[:, [1, 5, 9, 13]] = off[:, :, 0]; ff[:, [2, 6, 10, 14]] = off[:, :, 1]
        ff[:, [3, 7, 11, 15]] = gt.wheel_ff / 5.0
        err = (out - (a + ff)).abs().max().item()
        ee = (ts.theta - 0).shape
        if k < 6 or err > 1e-3 and k % 10 == 0:
            print(k, "err", round(err, 5), "|a|", round(a.abs().max().item(), 2), "|ff|", round(ff.abs().max().item(), 2),
                  "ep", env.episode_length_buf.tolist(), "dtheta", round((dbg_theta - gt.theta).abs().max().item(), 5), "vref", gt.v_ref[0].item(), flush=True)
        worst = max(worst, err)
        fed = torch.cat((fed[:, 1:], out.unsqueeze(1)), 1)
        obs, *_ = env.step(a)
print("max |exported - training| over 120 ticks:", worst)
assert worst < 1e-3
print("EXPORT EQUIVALENCE PASSED; gait phase", gt.theta[0].tolist(), "launch", pol.accel_launch, "latch end", gt.latch.tolist())
