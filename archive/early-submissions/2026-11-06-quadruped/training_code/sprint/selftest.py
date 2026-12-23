"""Run before any push:  python selftest.py   -> must end with ALL SELFTESTS PASSED  (CPU, about 3 minutes)"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("ROBOT_ROOT", str(HERE.parent))
import torch  # noqa: E402

import constants as C  # noqa: E402
import gait as G  # noqa: E402
from model import PERM, SIGN, ActorCritic, ParentPolicy, StrideFF, export_policy, frame_major_to_term_major, load_weights  # noqa: E402

PARENT = HERE.parent / "submission" / "final_weights.pt"


def test_gait():
    g = dict(C.GAIT)
    g.update(lead=0.1, dyn=0.8)
    saved = dict(C.GAIT)
    C.GAIT.update(lead=0.1, dyn=0.8)
    ff = StrideFF()
    flat = torch.zeros(1, 60)
    flat[0, 8] = -1.0
    rng = np.random.default_rng(0)
    for _ in range(200):
        phi, al = rng.random(), rng.random()
        t1, t2, _ = G.leg_targets(np, phi, al, g)
        out = ff(torch.tensor([[np.sin(2 * np.pi * phi), np.cos(2 * np.pi * phi)]], dtype=torch.float32), torch.tensor([al], dtype=torch.float32), torch.tensor([3.5]), flat)[0].numpy()
        q = np.array(C.DEFAULT_JOINT_POS)
        for i in range(4):
            assert abs(out[4 * i + 1] * 0.25 + q[4 * i + 1] - t1[i]) < 1e-2, ("thigh", i, phi, al)
            assert abs(out[4 * i + 2] * 0.25 + q[4 * i + 2] - t2[i]) < 1e-2, ("calf", i, phi, al)
    z = ff(torch.tensor([[0.3, 0.95]]), torch.zeros(1), torch.tensor([1.0]), flat)
    assert z.abs().max() == 0.0, "FF must be exactly zero at alpha = 0"
    # small alpha must be continuous with zero
    z = ff(torch.tensor([[0.3, 0.95]]), torch.tensor([1e-3]), torch.tensor([3.0]), flat)
    assert z.abs().max() < 0.05 + 3.0 * 1e-3 * 45.0 / 5.0, f"FF jumps as alpha leaves 0: {z.abs().max()}"
    # mirror: left <-> right is the same gait half a cycle later
    ph = torch.tensor([[0.6, 0.8]])
    # ... including the balance loop and yaw damping, on a tilted, turning robot
    fr = torch.zeros(1, 60)
    fr[0, 3:9] = torch.tensor([0.1, 0.05, 0.2, 0.08, 0.05, -0.99])
    frm = fr.clone()
    frm[0, 3:6] = fr[0, 3:6] * torch.tensor([-1.0, 1.0, -1.0])
    frm[0, 6:9] = fr[0, 6:9] * torch.tensor([1.0, -1.0, 1.0])
    a, b = ff(ph, torch.ones(1), torch.tensor([3.5]), fr), ff(-ph, torch.ones(1), torch.tensor([3.5]), frm)
    assert (a[:, PERM] * torch.tensor(SIGN) - b).abs().max() < 1e-4, f"gait is not mirror symmetric: {(a[:, PERM] * torch.tensor(SIGN) - b).abs().max()}"
    C.GAIT.clear()
    C.GAIT.update(saved)
    # the stride really sweeps at the planned speed: finite-difference the hub in stance
    S, f, u = G.stride_params(1.0, g)
    x0, _, _ = G.hub_path(np, np.array(0.1), S, u, f, g["D"], g["h"])
    x1, _, _ = G.hub_path(np, np.array(0.11), S, u, f, g["D"], g["h"])
    assert abs(-(x1 - x0) / (0.01 / f) - u) < 1e-6
    print(f"[1/6] gait: torch == numpy, zero at alpha 0, mirror symmetric, sweep u = {u:.2f} m/s  OK")


def test_phase_from_legs():
    g = dict(C.GAIT)
    psi = G.phase_offset(g)
    S, f, u = G.stride_params(1.0, g)
    errs = []
    n = 2000
    ph = np.arange(n) / n
    x = lambda p: G.hub_path(np, G.wrap01(np, p), S, u, f, g["D"], 0.0)[0]
    s = (x(ph) + x(ph + g["delta"])) - (x(ph + 0.5) + x(ph + 0.5 + g["delta"]))
    # first harmonic of s must peak at psi
    k = np.argmax(np.real(np.fft.ifft(np.where(np.arange(n) == 1, np.fft.fft(s), 0.0) + np.where(np.arange(n) == n - 1, np.fft.fft(s), 0.0))))
    err = abs(((ph[k] - psi) + 0.5) % 1.0 - 0.5)
    assert err < 0.01, (ph[k], psi)
    print(f"[2/6] phase offset psi = {psi:.3f} matches the fundamental of the leg signal  OK")


def test_parent_preserved():
    ck = torch.load(PARENT, map_location="cpu", weights_only=False)
    ac = ActorCritic()
    assert load_weights(ac, ck["model"]) == "parent"
    par = ParentPolicy(ck["model"])
    torch.manual_seed(0)
    obs = torch.randn(32, C.OBS_DIM) * 0.3
    f = obs.reshape(32, C.HISTORY_LEN, C.ONE_STEP_OBS).clone()
    f[:, :, 0] = 1.0            # command 1 m/s: alpha is 0, phase columns are zero
    obs = f.reshape(32, -1)
    ph = torch.tensor([[0.3, 0.95]]).expand(32, 2)
    err = (ac.mean_action(obs, ph) - par(obs)).abs().max().item()
    assert err < 1e-5, f"warm start changed the parent at low speed (err {err})"
    print(f"[3/6] warm start reproduces the parent exactly at low speed (err {err:.1e})  OK")


def test_export():
    ck = torch.load(PARENT, map_location="cpu", weights_only=False)
    ac = ActorCritic()
    load_weights(ac, ck["model"])
    obs = torch.randn(8, C.OBS_DIM) * 0.2
    f = obs.reshape(8, C.HISTORY_LEN, C.ONE_STEP_OBS).clone()
    f[:, :, 0] = 5.0
    f[:, :, 28] = 0.5           # wheels slow, so the limiter is not the thing being compared
    obs = f.reshape(8, -1)
    with tempfile.TemporaryDirectory() as d:
        export_policy(ac, f"{d}/p.pt")
        jit = torch.jit.load(f"{d}/p.pt")
        out = jit(frame_major_to_term_major(obs))
    assert out.shape == (8, 16) and torch.isfinite(out).all()
    # stateless: same input, same output, in any order
    out2 = jit(frame_major_to_term_major(obs.flip(0))).flip(0)
    assert (out - out2).abs().max() < 1e-5
    print("[4/6] TorchScript export: (B, 600) -> (B, 16), finite, stateless  OK")


def test_env():
    from env import MjxEnv
    from ppo import PPO, Rollout

    n = 16
    env = MjxEnv(n, device="cpu", seed=1)
    env.set_level(0.4)
    obs, cobs, aux = env.reset()
    assert obs.shape == (n, C.OBS_DIM) and cobs.shape == (n, C.CRITIC_OBS_DIM)
    ac = ActorCritic()
    load_weights(ac, torch.load(PARENT, map_location="cpu", weights_only=False)["model"])
    ppo = PPO(ac, parent=ParentPolicy(torch.load(PARENT, map_location="cpu", weights_only=False)["model"]))
    ro = Rollout(n, torch.device("cpu"))
    with torch.no_grad():
        for _ in range(C.NUM_STEPS):
            d = ac.distribution(obs, aux["phase"])
            a = d.sample()
            v = ac.value(cobs)
            nobs, ncobs, naux, rew, term, trunc, met = env.step(a)
            assert torch.isfinite(nobs).all() and torch.isfinite(rew).all() and torch.isfinite(ncobs).all()
            dn = torch.clamp(term.float() + trunc.float(), max=1.0)
            ro.add(obs, cobs, aux, aux["phase"], a, d.log_prob(a).sum(-1), v, rew.float() + C.GAMMA * v * trunc.float(), dn, d.mean, d.stddev)
            obs, cobs, aux = nobs, ncobs, naux
        ro.compute_returns(ac.value(cobs))
    print("[5/6] env: shapes ok, finite; dash fraction", round(float(met["sprint"].float().mean()), 2), " OK")
    stats = ppo.update(ro)
    assert all(np.isfinite(v) for v in stats.values()), stats
    print(f"[6/6] PPO + estimator update finite: phase loss {stats['est_phase']:.3f}, anchor {stats['anchor']:.3f}  OK")


def test_driver_and_distill():
    """The driver issues turn commands at speed without NaNs, and distillation against the policy's own export is ~0 (layout and mean match)."""
    from env import MjxEnv
    from ppo import PPO, Rollout

    old = (C.SPRINT_DRIVER_PROB, C.SPRINT_CMD_PROB, C.DISTILL_COEF, C.DRIVER_WANDER, C.DISTILL2_COEF, C.DISTILL_V_MAX, C.DISTILL_ACTUAL_MAX)
    C.SPRINT_DRIVER_PROB, C.SPRINT_CMD_PROB, C.DISTILL_COEF, C.DRIVER_WANDER, C.DISTILL2_COEF = 1.0, 1.0, 1.0, 2.0, 1.0
    C.DISTILL_V_MAX, C.DISTILL_ACTUAL_MAX = 100.0, 100.0      # whatever the command mix, some samples need a label
    try:
        n = 16
        env = MjxEnv(n, device="cpu", seed=3)
        env.set_level(0.4)
        obs, cobs, aux = env.reset()
        ac = ActorCritic()
        load_weights(ac, torch.load(PARENT, map_location="cpu", weights_only=False)["model"])
        with tempfile.TemporaryDirectory() as d:
            export_policy(ac, f"{d}/t.pt")
            tj = torch.jit.load(f"{d}/t.pt").eval()
        teacher = lambda o: tj(frame_major_to_term_major(o))   # noqa: E731
        ppo = PPO(ac, parent=None, teacher=teacher, teacher2=teacher)
        ro = Rollout(n, torch.device("cpu"))
        wz_seen = 0.0
        with torch.no_grad():
            for _ in range(C.NUM_STEPS):
                dd = ac.distribution(obs, aux["phase"])
                a = dd.sample()
                v = ac.value(cobs)
                nobs, ncobs, naux, rew, term, trunc, met = env.step(a)
                assert torch.isfinite(nobs).all() and torch.isfinite(rew).all()
                wz_seen = max(wz_seen, float(nobs.reshape(n, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, 2].abs().max()))
                dn = torch.clamp(term.float() + trunc.float(), max=1.0)
                ro.add(obs, cobs, aux, aux["phase"], a, dd.log_prob(a).sum(-1), v, rew.float() + C.GAMMA * v * trunc.float(), dn, dd.mean, dd.stddev)
                obs, cobs, naux_, = nobs, ncobs, naux
                aux = naux
            ro.compute_returns(ac.value(cobs))
        assert wz_seen > 0.02, f"the driver never commanded a turn (max |wz cmd| {wz_seen})"
        ppo.label_teacher(ro)
        assert float(ro.t1_ok.sum()) > 0, 'the teacher labelled no samples'
        stats = ppo.update(ro)
        assert all(np.isfinite(v) for v in stats.values()), stats
        # layout check: the teacher (own export, deploy layout via frame_major_to_term_major) must equal the student's mean action when the
        # export's wheel limiter is not active (wheels slow), at commands below DISTILL_V_MAX
        chk = torch.randn(16, C.OBS_DIM) * 0.2
        fc = chk.reshape(16, C.HISTORY_LEN, C.ONE_STEP_OBS).clone()
        fc[:, :, 0] = 2.0
        fc[:, :, 28] = 0.5
        chk = fc.reshape(16, -1)
        ac.eval()                                  # the export runs in eval mode
        with torch.no_grad():
            import torch.nn.functional as Fn
            from ppo import mirror_actions, mirror_obs
            # the deployed policy averages the network on the observation and on its mirror, each with its own estimated phase
            mchk = mirror_obs(chk)
            p1 = Fn.normalize(ac.estimator(chk)[2], dim=-1, eps=1e-4)
            p2 = Fn.normalize(ac.estimator(mchk)[2], dim=-1, eps=1e-4)
            mine = 0.5 * (ac.mean_action(chk, p1) + mirror_actions(ac.mean_action(mchk, p2)))
            with tempfile.TemporaryDirectory() as d2_:
                export_policy(ac, f"{d2_}/t2.pt")        # a fresh export: ppo.update above has already changed the weights
                tj2 = torch.jit.load(f"{d2_}/t2.pt").eval()
            theirs = tj2(frame_major_to_term_major(chk))
        err = float((mine - theirs).abs().max())
        assert err < 1e-3, f"teacher layout mismatch: max |student mean - teacher| = {err}"
        print(f"[7/7] driver turns at speed (max |wz cmd| {wz_seen:.2f}); teacher layout matches the student's mean (max err {err:.1e}); distill loss in rollout {stats['distill']:.3f}  OK")
    finally:
        C.SPRINT_DRIVER_PROB, C.SPRINT_CMD_PROB, C.DISTILL_COEF, C.DRIVER_WANDER, C.DISTILL2_COEF, C.DISTILL_V_MAX, C.DISTILL_ACTUAL_MAX = old


if __name__ == "__main__":
    test_gait()
    test_phase_from_legs()
    test_parent_preserved()
    test_export()
    test_env()
    test_driver_and_distill()
    print("ALL SELFTESTS PASSED")
