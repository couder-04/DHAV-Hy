"""Run before every training run:  python selftest.py   -> must end with ALL SELFTESTS PASSED"""

import tempfile

import numpy as np
import torch

import constants as C
from mjx_model import build_mj_model
from model import ActorCritic, export_policy, frame_major_to_term_major


def test_model_build():
    m = build_mj_model()
    print(f"[1/6] official model builds: mass {m.body_mass.sum():.3f} kg, {m.ngeom} geoms  OK")


def test_terrain_lookup():
    """The env's JAX height lookup must agree with MuJoCo's own heightfield."""
    import jax.numpy as jp
    import mujoco
    import terrain as T
    from env import MjxEnv
    env = MjxEnv(8, device="cuda", seed=0)
    m = env.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(300):
        lv, ti = rng.integers(0, T.LEVELS), rng.integers(0, T.NTYPES)
        x = ti * T.TILE_X + rng.uniform(1, T.TILE_X - 1)
        y = lv * T.TILE_Y + rng.uniform(1, T.TILE_Y - 1)
        dist = mujoco.mj_ray(m, d, np.array([x, y, 2.0]), np.array([0, 0, -1.0]), None, 1, -1, np.zeros(1, dtype=np.int32))
        mine = float(env._height(env.mx, jp.float32(x), jp.float32(y)))
        errs.append(abs((2.0 - dist) - mine))
    p95 = float(np.percentile(errs, 95))
    assert p95 < 0.01, f"JAX terrain lookup disagrees with MuJoCo (p95 {p95:.4f} m)"
    print(f"[2/6] terrain: JAX height lookup matches MuJoCo (p95 error {p95 * 1000:.1f} mm, max {max(errs) * 1000:.0f} mm at step edges)  OK")


def test_export_parity():
    torch.manual_seed(0)
    ac = ActorCritic()
    obs = torch.randn(8, C.OBS_DIM)
    ref = ac.act_inference(obs)
    with tempfile.TemporaryDirectory() as d:
        export_policy(ac, f"{d}/p.pt")
        jit = torch.jit.load(f"{d}/p.pt")
        out = jit(frame_major_to_term_major(obs))
    err = (ref - out).abs().max().item()
    assert err < 1e-5, f"deploy policy != training policy (max err {err})"
    print(f"[3/6] exported term-major policy matches training policy (err {err:.1e})  OK")


def test_env():
    from env import MjxEnv
    n = 64
    env = MjxEnv(n, device="cuda", seed=1)
    obs, cobs, aux = env.reset()
    assert obs.shape == (n, C.OBS_DIM) and cobs.shape == (n, C.CRITIC_OBS_DIM)
    assert torch.allclose(aux["vel"], cobs[:, 60:63]), "aux targets not aligned with critic obs"
    pose = obs.reshape(n, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 57:60]
    assert torch.all(pose == 0), "pose command must be [0,0,0] (deviation from nominal)"
    zeros = torch.zeros(n, 16, device="cuda")
    falls = 0
    for _ in range(100):
        obs, cobs, aux, rew, term, trunc, met = env.step(zeros)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all() and torch.isfinite(cobs).all()
        assert torch.allclose(aux["vel"], cobs[:, 60:63])
        falls += int(term.sum())
    print(f"[4/6] env: shapes ok, finite, aux aligned; zero-action falls in 2 s: {falls}/{n}")
    assert falls <= n // 4, "robot falls with zero action: physics/model is broken"
    z = env.state.dx.qpos[:, 2]
    print(f"      standing base height mean {float(z.mean()):.3f} m  OK")

    # wheels forward -> robot moves forward
    env2 = MjxEnv(16, device="cuda", seed=2)
    env2.reset()
    a = torch.zeros(16, 16, device="cuda")
    a[:, C.WHEEL_IDX] = 2.0     # 10 rad/s target (gentle; open loop folds legs if harder)
    vx = []
    for _ in range(100):
        _, cobs, _, _, _, _, _ = env2.step(a)
        vx.append(cobs[:, 60].mean().item())
    assert np.mean(vx[-20:]) > 0.3, f"positive wheel action did not drive forward: {np.mean(vx[-20:])}"
    print(f"[5/6] positive wheel action drives forward (vx {np.mean(vx[-20:]):.2f} m/s)  OK")


def test_ppo_update():
    from env import MjxEnv
    from ppo import PPO, Rollout
    n = 64
    env = MjxEnv(n, device="cuda", seed=3)
    ac = ActorCritic().cuda()
    ppo = PPO(ac)
    ro = Rollout(n, torch.device("cuda"))
    obs, cobs, aux = env.reset()
    with torch.no_grad():
        for _ in range(C.NUM_STEPS):
            dist = ac.distribution(obs)
            act = dist.sample()
            v = ac.value(cobs)
            nobs, ncobs, naux, rew, term, trunc, _ = env.step(act)
            done = torch.clamp(term.float() + trunc.float(), max=1.0)
            ro.add(obs, cobs, aux, act, dist.log_prob(act).sum(-1), v,
                   rew.float() + C.GAMMA * v * trunc.float(), done, dist.mean, dist.stddev)
            obs, cobs, aux = nobs, ncobs, naux
        ro.compute_returns(ac.value(cobs))
    before = [p.detach().clone() for p in ac.estimator.parameters()]
    stats = ppo.update(ro)
    assert all(np.isfinite(v) for v in stats.values()), stats
    moved = any((p - b).abs().max() > 0 for p, b in zip(ac.estimator.parameters(), before))
    assert moved, "estimator did not train"
    print(f"[6/6] one PPO+estimator update finite: { {k: round(v, 4) for k, v in stats.items()} }  OK")


if __name__ == "__main__":
    test_model_build()
    test_terrain_lookup()
    test_export_parity()
    test_env()
    test_ppo_update()
    print("ALL SELFTESTS PASSED")
