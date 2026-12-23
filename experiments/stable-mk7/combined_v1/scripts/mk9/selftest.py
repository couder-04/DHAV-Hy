"""MK9 self-test (CPU, a few minutes). Must end with ALL SELFTESTS PASSED before any GPU run.

  1 warm start   safe_ffb_r0 weights load; the plain network equals safe_ffb_r0's own TorchScript bit for bit
  2 export       exported TorchScript (term-major) == training policy mean (frame-major) + env wheel limiter
  3 symmetry     deploy(mirror(obs)) == mirror(deploy(obs))  (no left/right bias possible)
  4 limiter      env._limit_action (JAX) == DeployPolicy limiter on random actions and wheel speeds
  5 push torque  xfrc [F, (p - com) x F] at the body CoM == the force F applied at point p (MuJoCo mj_applyFT)
  6 environment  CPU MJX env: reset + 60 steps with the warm-started policy: finite obs/rewards, every reward term finite,
                 pushes fire, commands ramp, termination flags sane; deploy.yaml written and consistent
  7 stepping     stepgait in JAX == torch == the TorchScript copy; mirror(ff(p, g, c)) == ff(p + 0.5, g, M c); zero at g = 0;
                 gate moves at most dt/RAMP per step; the swing wheel really lifts by LIFT (forward kinematics)
  8 sequence     the exported (stateful) policy, fed the env's observations step by step, reproduces the env's stepping
                 phase/gate and the training policy's actions + limiter, on sidewalk / turn-in-place commands
  MK9:
  9 motor law    env.motor_limits with gamma 1 == the official dyno law (bit-identical to mjlab) on a speed grid; braking side
                 independent of gamma; drive capacity monotone in speed for every gamma
 10 upgrade      a real MK8 checkpoint loaded into MK9 with an unknown descriptor gives MK8's own actions (MK8 code, subprocess)
 11 governor     inside the trained command ranges the governor changes nothing; outside it clamps
 12 hardware     set_hardware on an exported file changes the descriptor / limiter / cap only; env descriptor statistics sane
 14 recovery     recovery-stepping gate (standing + splayed legs): JAX == torch == TorchScript, triggers only when standing;
                 the stateful export reproduces env gate / phase / actions with recovery on (stand + pushes)
 13 sprint env   sprint commands + sprint terms on: 40 CPU steps finite, sprint terms active, imitation prior in [0, 1], the
                 stance counter / touchdown / lift-off bookkeeping consistent; base weights leave every sprint term at 0
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("ROBOT_ROOT", str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import constants as C  # noqa: E402
from model import (PERM, SIGN, ActorCritic, DeployPolicy, export_policy, frame_major_to_term_major, load_weights,  # noqa: E402
                   mirror_actions, mirror_obs)

import stepgait as SG  # noqa: E402

WARM = HERE.parent / "warmstart" / "safe_ffb_r0_model.pt"
TS_PATH = [""]
WARM_TS = HERE.parent / "warmstart" / "safe_ffb_r0_final.pt"


def np_limiter(a, dq, hw=None):
    """numpy copy of env._limit_action, used as the reference."""
    hw = np.zeros(C.HW_DESC_DIM) if hw is None else np.asarray(hw)
    stall, vnl = (14.0 * (hw[3] * 0.125 + 0.925), hw[4] * 10.0 + 50.0) if hw[0] > 0.5 else (14.0, 45.0)
    clip = max(vnl, C.WHEEL_TARGET_CLIP)
    a = np.clip(a, -C.RAW_ACTION_CLIP, C.RAW_ACTION_CLIP)
    scale = C.ACTION_SCALE
    w = np.maximum(dq, 0.0)
    avail = np.maximum(stall * (1.0 - w / vnl), 0.5)
    vmax = np.minimum(w + C.WHEEL_SAT_LIMIT * avail / 0.5, clip)
    target = np.minimum(a * scale, vmax)
    brake_avail = np.clip(stall * (1.0 + dq / vnl), 0.0, stall)
    vmin = np.clip(dq - C.WHEEL_BRAKE_LIMIT * brake_avail / 0.5, -clip, clip)
    target = np.maximum(target, vmin)
    return np.where(C.WHEEL_MASK > 0.5, target / scale, a)


def rand_obs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(n, C.HISTORY_LEN, C.ONE_STEP_OBS, generator=g) * 0.3
    f[:, :, 0] = torch.rand(n, 1, generator=g) * 3.0                 # vx command 0..3
    f[:, :, 1:3] = (torch.rand(n, 1, 2, generator=g) - 0.5)           # vy, wz commands
    f[:, :, 6:9] = torch.tensor([0.0, 0.0, -1.0]) + 0.05 * torch.randn(n, C.HISTORY_LEN, 3, generator=g)
    f[:, :, [28, 32, 36, 40]] = torch.rand(n, C.HISTORY_LEN, 4, generator=g) * 2.0 - 0.3    # wheel speeds (x0.05 scale): -6..34 rad/s
    return f.reshape(n, -1)


def test_warm_start():
    ck = torch.load(WARM, map_location="cpu", weights_only=False)
    ac = ActorCritic()
    kind = load_weights(ac, ck["model"])
    assert kind == "safe_ffb_r0", kind
    ts = torch.jit.load(str(WARM_TS), map_location="cpu").eval()
    obs = rand_obs(64, 1)
    hw0 = torch.zeros(len(obs), C.HW_DESC_DIM)
    with torch.no_grad():
        a_mine = ac.raw_action(obs, hw0)
        a_ref = ts(frame_major_to_term_major(obs))
        asym = (ac.raw_action(obs, hw0) - mirror_actions(ac.raw_action(mirror_obs(obs), hw0))).abs()
    err = (a_mine - a_ref).abs().max().item()
    assert err < 1e-4, f"warm-started network differs from safe_ffb_r0: {err}"
    print(f"[1/14] warm start: safe_ffb_r0 loads ({kind}); plain network == its TorchScript (max diff {err:.1e}); "
          f"its own left/right asymmetry: mean {asym.mean():.3f}, max {asym.max():.3f} action units (removed by the mirror average)  OK")
    return ac


def test_export(ac):
    obs = rand_obs(128, 2)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pol.pt"
        export_policy(ac, p)
        import shutil
        keep = Path(tempfile.mkdtemp()) / "pol.pt"
        shutil.copy(p, keep)
        TS_PATH[0] = str(keep)
        ts = torch.jit.load(str(p), map_location="cpu").eval()
        with torch.no_grad():
            a_ts = ts(frame_major_to_term_major(obs)).numpy()
            # first call of a fresh deployed policy: phase 0, gate = gate_next(0, cmd)
            cmd = obs.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 0:3]
            st = torch.cat([torch.stack([torch.zeros(len(obs)), SG.gate_next(torch, torch.zeros(len(obs)), cmd)], dim=1),
                            torch.zeros(len(obs), C.HW_DESC_DIM)], dim=1)
            mean = ac.mean_action(obs, st).numpy()
        dq = obs.reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 25:41].numpy() / C.JOINT_VEL_SCALE
        ref = np_limiter(mean, dq)
        err = np.abs(a_ts - ref).max()
        assert err < 1e-4, f"export != training policy + limiter: {err}"
        print(f"[2/14] export: TorchScript (term-major) == training mean (frame-major) + wheel limiter (max diff {err:.1e})  OK")
        return ts


def test_symmetry(ts):
    if not C.MIRROR_AVG:
        print("[3/14] symmetry: MIRROR_AVG off in this configuration (sprint network)  SKIPPED")
        return
    obs = rand_obs(128, 3)
    obs.reshape(128, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, :, 1:3] = 0.0     # no vy / wz: stepping gate 0 (its own mirror test is test 7)
    with torch.no_grad():
        a = ts(frame_major_to_term_major(obs))
        ts2 = torch.jit.load(TS_PATH[0], map_location="cpu").eval()           # fresh state for the mirrored batch
        b = ts2(frame_major_to_term_major(mirror_obs(obs)))
    err = (mirror_actions(a) - b).abs().max().item()
    assert err < 1e-4, f"deployed policy is not mirror symmetric: {err}"
    print(f"[3/14] symmetry: deploy(mirror(obs)) == mirror(deploy(obs)) (max diff {err:.1e})  OK")


def test_limiter():
    import jax.numpy as jp
    from env import MjxEnv
    rng = np.random.default_rng(4)
    for i in range(400):
        a = rng.normal(0, 4, 16).astype(np.float32)
        dq = rng.uniform(-20, 58, 16).astype(np.float32)
        hw = np.zeros(C.HW_DESC_DIM, np.float32)
        if i % 2:
            hw = np.concatenate([[1.0], rng.uniform(-1, 1, 5)]).astype(np.float32)
        got = np.asarray(MjxEnv._limit_action(jp.array(a), jp.array(dq), jp.array(hw)))
        assert np.abs(got - np_limiter(a, dq, hw)).max() < 1e-4, np.abs(got - np_limiter(a, dq, hw)).max()
    print("[4/14] limiter: env (JAX) == reference on 400 random cases, half with a known wheel curve  OK")


def test_push_torque():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(C.OFFICIAL_XML))
    d = mujoco.MjData(m)
    d.qpos[2] = C.NOMINAL_HEIGHT
    d.qpos[3:7] = [np.cos(0.2), 0.0, 0.0, np.sin(0.2)]                  # yawed body: tests the base-frame offset rotation too
    d.qpos[7:23] = C.DEFAULT_JOINT_POS
    mujoco.mj_forward(m, d)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    R = d.xmat[b].reshape(3, 3)
    F = np.array([30.0, 250.0, -60.0])
    off_b = C.HIP_SITES[2]                                              # rear-left hip site
    p = d.xipos[b] + R @ off_b
    q1 = np.zeros(m.nv)
    mujoco.mj_applyFT(m, d, F, np.zeros(3), p, b, q1)                   # force at the point
    d.xfrc_applied[b, :3] = F
    d.xfrc_applied[b, 3:6] = np.cross(R @ off_b, F)                     # what env.py applies
    q2 = np.zeros(m.nv)
    mujoco.mj_xfrcAccumulate(m, d, q2) if hasattr(mujoco, "mj_xfrcAccumulate") else mujoco.mj_applyFT(m, d, d.xfrc_applied[b, :3], d.xfrc_applied[b, 3:6], d.xipos[b], b, q2)
    err = np.abs(q1 - q2).max()
    assert err < 1e-6, f"push torque wrong: {err}"
    yaw_torque = np.cross(R @ off_b, F)[2]
    print(f"[5/14] push: [F, r x F] at the CoM == F at the hip point (generalised force diff {err:.1e}); "
          f"250 N sideways at a hip gives {yaw_torque:.0f} N m of yaw torque  OK")


def test_env(ac):
    from env import MjxEnv
    from train import write_deploy
    import yaml
    old = (C.PUSH_FIRST, C.PUSH_MODE_PROBS)
    C.PUSH_FIRST, C.PUSH_MODE_PROBS = (3, 6), (0.0, 0.0, 1.0)            # make pushes fire inside the short test
    env = MjxEnv(8, device="cpu", seed=0)                               # constants are read when JAX traces (first reset/step)
    obs, cobs, aux = env.reset()
    assert obs.shape == (8, C.OBS_DIM) and cobs.shape == (8, C.CRITIC_OBS_DIM), (obs.shape, cobs.shape)
    pushes = 0
    cmds = []
    rsum = {}
    for t in range(60):
        with torch.no_grad():
            act = ac.mean_action(obs.float(), aux["step_state"].float())
        obs, cobs, aux, rew, term, trunc, met = env.step(act)
        for x in (obs, cobs, rew):
            assert torch.isfinite(x).all(), f"non-finite at step {t}"
        for k, v in met.items():
            if k.startswith("r_"):
                assert torch.isfinite(v).all(), f"reward term {k} non-finite"
                rsum[k] = rsum.get(k, 0.0) + v.abs().mean().item()
        pushes += int(met["push_on"].sum().item())
        cmds.append(obs.reshape(8, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 0:3].clone())
        newest_cmd = obs.reshape(8, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 0:3]
        st = np.asarray(env.state.cmd)
        assert np.abs(newest_cmd.numpy() - st).max() < 1e-5, "observed command != env command"
    C.PUSH_FIRST, C.PUSH_MODE_PROBS = old
    assert pushes > 0, "no push fired"
    dc = torch.stack(cmds).diff(dim=0).abs().amax(dim=(1, 2)).max().item()
    with tempfile.TemporaryDirectory() as td:
        dp = yaml.safe_load(write_deploy(Path(td)).read_text())
        assert dp["twist_command"]["lin_vel_x"] == [C.VX_MIN, C.VX_MAX]
    top = sorted(rsum.items(), key=lambda kv: -kv[1])[:6]
    print(f"[6/14] environment: 60 CPU steps finite; {pushes} push-steps applied; largest command change per step {dc:.2f}; "
          f"deploy.yaml consistent; biggest |terms| {[(k[2:], round(v / 60, 4)) for k, v in top]}  OK")


def test_stepgait():
    import jax.numpy as jp
    rng = np.random.default_rng(5)
    n = 256
    ph, g = rng.random(n).astype(np.float32), rng.random(n).astype(np.float32)
    cmd = np.stack([rng.uniform(-0.5, 1.0, n), rng.uniform(-0.5, 0.5, n), rng.uniform(-1, 1, n)], 1).astype(np.float32)
    a_j = np.asarray(SG.step_ff(jp, jp.array(ph), jp.array(g), jp.array(cmd)))
    a_t = SG.step_ff(torch, torch.tensor(ph), torch.tensor(g), torch.tensor(cmd)).numpy()
    dp = torch.jit.load(TS_PATH[0], map_location="cpu")
    a_s = dp._step_ff(torch.tensor(ph), torch.tensor(g), torch.tensor(cmd)).numpy()
    assert np.abs(a_j - a_t).max() < 1e-4 and np.abs(a_t - a_s).max() < 1e-4, (np.abs(a_j - a_t).max(), np.abs(a_t - a_s).max())
    mcmd = cmd * np.array([1, -1, -1], np.float32)
    a_m = SG.step_ff(torch, torch.tensor((ph + 0.5) % 1.0), torch.tensor(g), torch.tensor(mcmd))
    err_m = (mirror_actions(torch.tensor(a_t)) - a_m).abs().max().item()
    assert err_m < 1e-4, f"stepping reference not mirror consistent: {err_m}"
    assert np.abs(SG.step_ff(torch, torch.tensor(ph), torch.zeros(n), torch.tensor(cmd)).numpy()).max() < 1e-5, "nonzero at gate 0"
    gs = [0.0]
    for _ in range(30):
        gs.append(float(SG.gate_next(torch, torch.tensor([gs[-1]]), torch.tensor([[0.0, 0.4, 0.0]]))[0]))
    assert max(np.diff(gs)) <= SG.DT / SG.RAMP + 1e-6 and abs(gs[-1] - 1.0) < 1e-6
    o = SG.leg_offsets(np, np.array(0.2), np.array(1.0), np.array([0.0, 0.0, 0.0]))     # FL at mid-swing (p = 0.2 = SWING / 2)
    q0 = SG.Q_DEF[0]
    import math
    t1, t2 = q0[0] + o["thigh_geom"][0], q0[1] + o["calf_geom"][0]
    z_new = -SG.L1 * math.cos(t1) - SG.L2 * math.cos(t1 + t2)
    lift = z_new - SG.HUB_DEF[0][1]
    assert abs(lift - SG.LIFT) < 1e-3, lift
    print(f"[7/14] stepping: JAX == torch == TorchScript (<1e-4); mirror(ff(p,g,c)) == ff(p+0.5,g,Mc) ({err_m:.1e}); zero at gate 0; "
          f"gate ramp {max(np.diff(gs)):.3f}/step; mid-swing lift {lift * 100:.1f} cm  OK")


def test_sequence(ac):
    """The stateful export must reproduce env phase/gate and training actions, step by step, on stepping commands."""
    from env import MjxEnv
    old = (C.MODE_PROBS, C.PUSH_MODE_PROBS, C.CMD_RESAMPLE_STEPS)
    C.MODE_PROBS = (0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0)              # turn in place / sidewalk only
    C.PUSH_MODE_PROBS = (1.0, 0.0, 0.0)
    C.CMD_RESAMPLE_STEPS = (30, 30)                                      # several command changes (steps and ramps)
    old_known = C.HW_KNOWN_PROB
    C.HW_KNOWN_PROB = 0.0                                                # the exported file below carries an unknown descriptor
    env = MjxEnv(4, device="cpu", seed=7)
    obs, _, aux = env.reset()
    C.MODE_PROBS, C.PUSH_MODE_PROBS, C.CMD_RESAMPLE_STEPS = old
    ts = torch.jit.load(TS_PATH[0], map_location="cpu").eval()
    worst_a = worst_s = 0.0
    alive = np.ones(4, bool)
    max_g = 0.0
    for t in range(80):
        st = aux["step_state"].float()
        with torch.no_grad():
            mean = ac.mean_action(obs.float(), st)
            a_ts = ts(frame_major_to_term_major(obs.float())).numpy()
        dq = obs.reshape(4, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 25:41].numpy() / C.JOINT_VEL_SCALE
        ref = np_limiter(mean.numpy(), dq)
        ph_ts, g_ts = ts.phase.numpy(), ts.gate.numpy()                  # after the call: phase advanced, gate = this step's
        if t > 0:
            worst_a = max(worst_a, np.abs(a_ts - ref)[alive].max() if alive.any() else 0.0)
            worst_s = max(worst_s, np.abs(g_ts - st[:, 1].numpy())[alive].max() if alive.any() else 0.0)
        max_g = max(max_g, float(st[:, 1].max()))
        obs, _, aux, rew, term, trunc, met = env.step(mean)
        alive &= ~(term.numpy().astype(bool) | trunc.numpy().astype(bool))
        nxt = aux["step_state"].float().numpy()
        if alive.any():
            d = np.abs(((nxt[:, 0] - ph_ts) + 0.5) % 1.0 - 0.5)[alive]
            worst_s = max(worst_s, d.max())
    assert alive.sum() >= 2, "too many resets for the test"
    assert max_g > 0.99, f"stepping never fully engaged ({max_g})"
    C.HW_KNOWN_PROB = old_known
    assert worst_a < 1e-3 and worst_s < 1e-5, (worst_a, worst_s)
    print(f"[8/14] sequence: exported policy == training policy + limiter over 80 steps of sidewalk/turn commands "
          f"(action diff {worst_a:.1e}, phase/gate diff {worst_s:.1e}, gate reached {max_g:.2f})  OK")


def test_motor_law():
    import jax.numpy as jp
    from env import motor_limits
    sys.path.insert(0, str(HERE.parent / "dyno"))
    from dyno import load_profile
    prof = load_profile("official")
    v = np.linspace(-90.0, 90.0, 3601)
    worst = 0.0
    for g in ("hip", "thigh", "knee", "wheel"):
        c = prof.group(g)
        lo_ref, hi_ref = c.limits(v)
        vc = c.no_load * (1.0 + c.cap / c.stall)
        r = np.clip(v, -vc, vc) / c.no_load
        hi, lo = (np.asarray(x) for x in motor_limits(jp.array(r), c.stall, c.cap, 1.0))
        worst = max(worst, np.abs(hi - hi_ref).max(), np.abs(lo - lo_ref).max())
        for gam in (0.8, 1.25):
            hi_g, lo_g = (np.asarray(x) for x in motor_limits(jp.array(r), c.stall, c.cap, gam))
            assert np.allclose(lo_g[v >= 0], lo_ref[v >= 0], atol=1e-4), "braking side must not depend on gamma"
            pos = v >= 0
            assert np.all(np.diff(hi_g[pos]) <= 1e-4), "drive capacity must fall with speed"
    assert worst < 1e-3, worst
    print(f"[9/14] motor law: gamma 1 == official DC law on 3601 speeds x 4 groups (max diff {worst:.1e}); braking independent "
          f"of gamma; drive monotone for gamma 0.8 / 1.25  OK")


def test_upgrade():
    import json
    import subprocess
    mk8 = HERE.parents[1] / "MK8_Stable"
    ck = sorted((mk8 / "logs" / "confirm").glob("*/model_last.pt"))
    if not ck:
        print("[10/14] upgrade: no MK8 checkpoint found under MK8_Stable/logs/confirm  SKIPPED")
        return
    ck = ck[-1]
    obs = rand_obs(32, 11)
    with tempfile.TemporaryDirectory() as td:
        np.save(Path(td) / "obs.npy", obs.numpy())
        code = (f"import sys, os; os.environ['JAX_PLATFORMS']='cpu'; sys.path.insert(0, {str(mk8 / 'mk8')!r}); import torch, numpy as np;"
                f"from model import ActorCritic, load_weights; ac = ActorCritic(); "
                f"load_weights(ac, torch.load({str(ck)!r}, map_location='cpu', weights_only=False)['model']);"
                f"o = torch.tensor(np.load({str(Path(td) / 'obs.npy')!r}));"
                f"np.save({str(Path(td) / 'ref.npy')!r}, ac.raw_action(o).detach().numpy())")
        subprocess.run([sys.executable, "-c", code], check=True, cwd=str(mk8 / "mk8"))
        ref = np.load(Path(td) / "ref.npy")
    ac = ActorCritic()
    kind = load_weights(ac, torch.load(ck, map_location="cpu", weights_only=False)["model"])
    assert kind == "mk8", kind
    with torch.no_grad():
        mine = ac.raw_action(obs, torch.zeros(len(obs), C.HW_DESC_DIM)).numpy()
    err = np.abs(mine - ref).max()
    assert err < 1e-5, err
    print(f"[10/14] upgrade: MK8 checkpoint {ck.parent.name}/{ck.name} ({kind}) in MK9 with an unknown descriptor == MK8's own "
          f"actions (max diff {err:.1e})  OK")


def test_governor(ac):
    obs = rand_obs(64, 12)
    f = obs.reshape(64, C.HISTORY_LEN, C.ONE_STEP_OBS)
    f[:, :, 0] = f[:, :, 0].clamp(C.VX_MIN, C.GOV_VX_CAP)
    lim = (C.GOV_A_LAT / f[:, :, 0].abs().clamp(min=0.5)).clamp(max=C.WZ_MAX)
    f[:, :, 2] = torch.maximum(torch.minimum(f[:, :, 2], lim), -lim)
    tm = frame_major_to_term_major(obs)
    with tempfile.TemporaryDirectory() as td:
        export_policy(ac, Path(td) / "a.pt")
        on = torch.jit.load(str(Path(td) / "a.pt")).eval()
        off = torch.jit.load(str(Path(td) / "a.pt")).eval()
        off.gov[2] = 0.0
        with torch.no_grad():
            d_in = (on(tm) - off(tm)).abs().max().item()
            big = obs.clone()
            big.reshape(64, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, :, 0] = 6.0
            on2 = torch.jit.load(str(Path(td) / "a.pt")).eval()
            capped = obs.clone()
            capped.reshape(64, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, :, 0] = C.GOV_VX_CAP
            capped.reshape(64, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, :, 2] = big.reshape(64, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, :, 2].clamp(
                -C.GOV_A_LAT / C.GOV_VX_CAP, C.GOV_A_LAT / C.GOV_VX_CAP)
            off2 = torch.jit.load(str(Path(td) / "a.pt")).eval()
            off2.gov[2] = 0.0
            d_out = (on2(frame_major_to_term_major(big)) - off2(frame_major_to_term_major(capped))).abs().max().item()
    assert d_in < 1e-6 and d_out < 1e-5, (d_in, d_out)
    print(f"[11/14] governor: no-op inside the trained ranges (diff {d_in:.1e}); a 6 m/s command acts exactly as the {C.GOV_VX_CAP} m/s cap "
          f"(diff {d_out:.1e})  OK")


def test_hardware(ac):
    import subprocess
    from env import MjxEnv
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "a.pt", Path(td) / "b.pt"
        export_policy(ac, src)
        subprocess.run([sys.executable, str(HERE / "set_hardware.py"), str(src), str(dst), "--profile", "derated", "--latency_ms", "20",
                        "--vx_cap", "2.5"], check=True, cwd=str(HERE), capture_output=True)
        a, b = torch.jit.load(str(src)), torch.jit.load(str(dst))
        assert float(b.hw[0]) == 1.0 and abs(float(b.hw[5]) - (20 - 30) / 30) < 1e-6 and abs(float(b.gov[0]) - 2.5) < 1e-6
        sa = {k: v for k, v in a.state_dict().items() if k not in ("hw", "gov")}
        sb = {k: v for k, v in b.state_dict().items() if k not in ("hw", "gov")}
        assert all(torch.equal(sa[k], sb[k]) for k in sa), "set_hardware changed network weights"
    env = MjxEnv(256, device="cpu", seed=3)
    _, cobs, aux = env.reset()
    st = aux["step_state"].numpy()
    known = st[:, 2] > 0.5
    lat = (np.asarray(env.state.lag) * C.POLICY_DT + np.asarray(env.state.sublag) * C.SIM_DT) * 1000.0
    err_lat = np.abs(st[known, 7] * 30.0 + 30.0 - lat[known]).max()
    assert 0.3 < known.mean() < 0.7 and np.all(st[~known, 2:] == 0.0) and err_lat < 30.0 * C.HW_DESC_NOISE + 1e-3, (known.mean(), err_lat)
    print(f"[12/14] hardware: set_hardware writes descriptor {np.round(b.hw.numpy(), 2).tolist()} + cap, weights untouched; env: "
          f"{known.mean():.0%} episodes know their hardware, descriptor latency within {err_lat:.1f} ms of the true one  OK")


def test_sprint_env(ac):
    from env import MjxEnv
    keys = ("MODE_PROBS", "SPRINT_VX", "SAME_SIDE_TERM", "RSI_PROB")
    old = {k: getattr(C, k) for k in keys}
    old_w = dict(C.REWARD_WEIGHTS)
    assert all(old_w[k] == 0.0 for k in ("sprint_speed", "ref_prior", "wheel_prespin", "td_skid", "stance_retract", "short_stance",
                                         "landing", "vert_accel", "hip_excess")), "base config must not use sprint terms"
    C.MODE_PROBS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    C.SPRINT_VX = (4.5, 5.5)
    C.SAME_SIDE_TERM = 0.20
    C.REWARD_WEIGHTS.update(sprint_speed=1.0, ref_prior=2.0, wheel_prespin=2.0, td_skid=-1.0, stance_retract=1.0, short_stance=-0.5,
                            landing=-0.05, vert_accel=-0.5, hip_excess=-20.0)
    C.RSI_PROB = 1.0
    env = MjxEnv(8, device="cpu", seed=5)
    obs, cobs, aux = env.reset()
    v0 = np.asarray(env.state.dx.qvel[:, 0])
    z0 = np.asarray(env.state.dx.qpos[:, 2])
    assert np.all(v0 > 3.0) and np.all((z0 > 0.30) & (z0 < 0.50)), (v0, z0)
    sums, pri = {}, []
    for t in range(40):
        with torch.no_grad():
            act = ac.mean_action(obs.float(), aux["step_state"].float())
        obs, cobs, aux, rew, term, trunc, met = env.step(act)
        assert torch.isfinite(rew).all() and torch.isfinite(obs).all(), f"non-finite at {t}"
        for k in ("r_ref_prior", "r_sprint_speed", "r_wheel_prespin", "r_stance_retract", "r_hip_excess", "r_landing", "r_short_stance"):
            sums[k] = sums.get(k, 0.0) + met[k].abs().mean().item()
        pri.append(met["prior_raw"])
        cmd = np.asarray(env.state.cmd)
        st = np.asarray(env.state.st_cnt)
        pc = np.asarray(env.state.prev_contact)
        assert np.all((st > 0) == (pc > 0.5)), "stance counter inconsistent with contact"
    for k, v in old.items():
        setattr(C, k, v)
    C.REWARD_WEIGHTS.clear()
    C.REWARD_WEIGHTS.update(old_w)
    pri = torch.stack(pri)
    assert sums["r_ref_prior"] > 0 and float(pri.min()) >= 0.0 and float(pri.max()) <= 1.0 + 1e-5, (sums, float(pri.min()), float(pri.max()))
    print(f"[13/14] sprint env: reference-state starts at {v0.min():.2f}-{v0.max():.2f} m/s, base z {z0.min():.3f}-{z0.max():.3f}; 40 CPU steps finite with sprint commands ({cmd.min():.1f}-{cmd.max():.1f} m/s by step 40); terms "
          f"{ {k[2:]: round(v / 40, 3) for k, v in sums.items()} }; prior in [{float(pri.min()):.2f}, {float(pri.max()):.2f}]; stance counter "
          f"consistent  OK")


def test_recovery(ac):
    import jax.numpy as jp
    from env import MjxEnv
    rng = np.random.default_rng(14)
    n = 512
    cmd = np.zeros((n, 3), np.float32)
    cmd[n // 2:] = rng.uniform(-1, 1, (n // 2, 3))                           # half standing, half moving
    qrel = (rng.normal(0, 0.12, (n, 16)) * C.LEG_MASK).astype(np.float32)
    gj = np.asarray(SG.gate_target(jp, jp.array(cmd), jp.array(qrel)))
    gt = SG.gate_target(torch, torch.tensor(cmd), torch.tensor(qrel)).numpy()
    old = C.RECOVERY_STEP
    C.RECOVERY_STEP = True
    with tempfile.TemporaryDirectory() as td:
        export_policy(ac, Path(td) / "r.pt")
        ts = torch.jit.load(str(Path(td) / "r.pt"))
        gs = ts._gate_next(torch.zeros(n), torch.tensor(cmd), torch.tensor(qrel)).numpy() / (SG.DT / SG.RAMP)
    gs = np.minimum(gs, 1.0)
    assert np.abs(gj - gt).max() < 1e-5 and np.abs(np.minimum(gt, 1.0) - gs).max() < 1e-4 or np.allclose(np.minimum(gt, SG.DT / SG.RAMP) / (SG.DT / SG.RAMP), gs, atol=1e-4)
    standing = np.all(np.abs(cmd) < SG.REC_CMD, axis=1)
    hip = np.abs(qrel[:, 0::4]).max(1)
    assert np.all(gt[standing & (hip > SG.REC_HIP[1])] >= 1.0 - 1e-6), "splayed standing robot must step"
    base = SG.gate_target(torch, torch.tensor(cmd)).numpy()
    assert np.allclose(gt[~standing], base[~standing]), "recovery must not act while moving"
    # stateful sequence with recovery on: stand + pushes
    keys = ("MODE_PROBS", "PUSH_MODE_PROBS", "PUSH_FIRST", "HW_KNOWN_PROB")
    old_c = {k: getattr(C, k) for k in keys}
    C.MODE_PROBS = (1.0,) + (0.0,) * 7
    C.PUSH_MODE_PROBS, C.PUSH_FIRST, C.HW_KNOWN_PROB = (0.0, 0.0, 1.0), (5, 10), 0.0
    env = MjxEnv(4, device="cpu", seed=21)
    obs, _, aux = env.reset()
    with tempfile.TemporaryDirectory() as td:
        export_policy(ac, Path(td) / "r.pt")
        ts = torch.jit.load(str(Path(td) / "r.pt")).eval()
        worst_a = worst_s = 0.0
        alive = np.ones(4, bool)
        max_g = 0.0
        for t in range(120):
            st = aux["step_state"].float()
            with torch.no_grad():
                mean = ac.mean_action(obs.float(), st)
                a_ts = ts(frame_major_to_term_major(obs.float())).numpy()
            dq = obs.reshape(4, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 25:41].numpy() / C.JOINT_VEL_SCALE
            ref = np_limiter(mean.numpy(), dq)
            if t > 0 and alive.any():
                worst_a = max(worst_a, np.abs(a_ts - ref)[alive].max())
                worst_s = max(worst_s, np.abs(ts.gate.numpy() - st[:, 1].numpy())[alive].max())
            max_g = max(max_g, float(st[:, 1].max()))
            obs, _, aux, rew, term, trunc, met = env.step(mean)
            alive &= ~(term.numpy().astype(bool) | trunc.numpy().astype(bool))
    for k, v in old_c.items():
        setattr(C, k, v)
    C.RECOVERY_STEP = old
    assert worst_a < 1e-3 and worst_s < 1e-5, (worst_a, worst_s)
    print(f"[14/14] recovery: gate JAX == torch == TorchScript on 512 cases; splayed standing robots step, moving ones unchanged; "
          f"stateful export == env over 120 stand+push steps (action diff {worst_a:.1e}, gate diff {worst_s:.1e}, max gate {max_g:.2f})  OK")


if __name__ == "__main__":
    ac = test_warm_start()
    ts = test_export(ac)
    test_symmetry(ts)
    test_limiter()
    test_push_torque()
    test_env(ac)
    test_stepgait()
    test_sequence(ac)
    test_motor_law()
    test_upgrade()
    test_governor(ac)
    test_hardware(ac)
    test_sprint_env(ac)
    test_recovery(ac)
    print("ALL SELFTESTS PASSED")
