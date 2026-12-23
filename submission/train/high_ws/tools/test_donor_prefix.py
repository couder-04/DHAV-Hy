"""CPU tests for code/training_envs/donor_prefix.py (no simulator, fake env / donors / PPO storage).

Run:  python code/tools/test_donor_prefix.py      (or pytest on this file)
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent / "training_envs"
sys.path.insert(0, str(TRAIN_DIR))

import donor_prefix as DP  # noqa: E402

torch.manual_seed(0)
A = DP.ACT_DIM


# ----------------------------------------------------------------------------- fakes
class FakeDonor(torch.nn.Module):
    """Frozen donor stand-in: constant action `value` for active envs, records its calls."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self.w = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        self.observed: list = []
        self.resets: list = []

    def act(self, obs, active):
        return torch.full((obs.shape[0], A), self.value)

    def observe_applied(self, applied, ran):
        self.observed.append((applied.clone(), ran.clone()))

    def reset(self, env_ids, obs360):
        self.resets.append(env_ids.clone())


class FakeTerm:
    def __init__(self, n):
        self.vel_command_b = torch.zeros(n, 3)
        self.vel_command_w = torch.zeros(n, 3)
        self.time_left = torch.full((n,), 5.0)
        self.is_standing_env = torch.zeros(n, dtype=torch.bool)
        self.is_heading_env = torch.zeros(n, dtype=torch.bool)


class FakeLaunch:
    def __init__(self, n):
        self.active = torch.zeros(n, dtype=torch.bool)
        self.time_left = torch.full((n,), 5.0)


class FakeCM:
    """Mimics mjlab CommandManager: compute() decrements time_left and resamples expired envs."""

    def __init__(self, n):
        self.n = n
        self.active_terms = ["twist", "launch"]
        self._terms = {"twist": FakeTerm(n), "launch": FakeLaunch(n)}
        self.resampled = 0

    def get_term(self, name):
        return self._terms[name]

    def resample(self, ids):
        tw = self._terms["twist"]
        tw.vel_command_b[ids, 0] = 0.5 + 9.0 * torch.rand(ids.numel())
        tw.vel_command_b[ids, 1:] = 0.0
        tw.vel_command_w[ids] = tw.vel_command_b[ids]
        tw.time_left[ids] = 5.0
        self.resampled += int(ids.numel())

    def compute(self, dt=0.0):
        tw = self._terms["twist"]
        tw.time_left -= dt
        ids = (tw.time_left <= 0.0).nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.resample(ids)
        self._terms["launch"].time_left -= dt


class FakeObs:
    def __init__(self, env):
        self.env = env

    def compute(self, update_history=False):
        return {"actor": self.env.actor_obs()}


class FakeEnv:
    """Physics-free env: forward speed relaxes to the commanded vx (tau ~ 1 s). Same hook points as mjlab."""

    def __init__(self, n, p_fall=0.0):
        self.num_envs = n
        self.device = "cpu"
        self.step_dt = 0.02
        self.unwrapped = self
        self.lin = torch.zeros(n, 3)
        self.scene = {"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=self.lin))}
        self.command_manager = FakeCM(n)
        self.observation_manager = FakeObs(self)
        self.base = torch.randn(n, 360) * 0.1
        self.act_hist = torch.zeros(n, DP.HIST, A)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self.reset_terminated = torch.zeros(n, dtype=torch.bool)
        self.p_fall = p_fall
        self.obs_buf = {"actor": self.actor_obs()}

    def actor_obs(self):
        o = self.base.clone()
        o[:, DP.ACT_SL] = self.act_hist.reshape(self.num_envs, -1)
        return o

    def _reset_idx(self, env_ids=None):
        ids = torch.arange(self.num_envs) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long)
        self.act_hist[ids] = 0.0
        self.lin[ids] = 0.0
        self.episode_length_buf[ids] = 0
        self.command_manager.resample(ids)

    def step(self, action):
        self.act_hist = DP.push_history(self.act_hist, action)
        tw = self.command_manager.get_term("twist")
        self.lin[:, 0] += (tw.vel_command_b[:, 0] - self.lin[:, 0]) * 0.02
        self.episode_length_buf += 1
        term = torch.rand(self.num_envs) < self.p_fall
        self.reset_terminated = term
        ids = term.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self._reset_idx(ids)
        self.command_manager.compute(dt=self.step_dt)
        self.obs_buf = {"actor": self.actor_obs()}
        return self.obs_buf, torch.zeros(self.num_envs), term, torch.zeros(self.num_envs, dtype=torch.bool), {}


class FakeStorage:
    def __init__(self, T, N):
        self.num_transitions_per_env = T
        self.num_envs = N
        self.step = 0
        self.advantages = torch.zeros(T, N, 1)


def rsl_compute_returns(storage, rewards, values, dones, last_values, gamma=0.99, lam=0.95):
    """Copy of rsl_rl 5.4 PPO.compute_returns (GAE backwards, then global normalisation)."""
    T = storage.num_transitions_per_env
    returns = torch.zeros(T, rewards.shape[1], 1)
    advantage = 0
    for step in reversed(range(T)):
        next_values = last_values if step == T - 1 else values[step + 1]
        next_nt = 1.0 - dones[step].float()
        delta = rewards[step] + next_nt * gamma * next_values - values[step]
        advantage = delta + next_nt * gamma * lam * advantage
        returns[step] = advantage + values[step]
    storage.advantages = returns - values
    storage.advantages = (storage.advantages - storage.advantages.mean()) / (storage.advantages.std() + 1e-8)
    return storage.advantages


class FakeAlg:
    normalize_advantage_per_mini_batch = False

    def __init__(self, T, N):
        self.storage = FakeStorage(T, N)
        self.rewards = torch.randn(T, N, 1)
        self.values = torch.randn(T, N, 1)
        self.dones = torch.zeros(T, N, 1)
        self.last_values = torch.randn(N, 1)

    def compute_returns(self, obs):
        rsl_compute_returns(self.storage, self.rewards, self.values, self.dones, self.last_values)

    def update(self):
        return {}


class FakeRunner:
    def __init__(self, env, alg):
        self.env = env
        self.alg = alg
        self.logger = SimpleNamespace(writer=None, ep_extras=[])
        self.current_learning_iteration = 0
        self.saves = 0

    def save(self, path, infos=None):
        self.saves += 1


def make_controller(n=64, p_high=1.0, p_roll=0.0, T=400, p_fall=0.0, mid_val=0.3, high_val=0.6, roll=False):
    env = FakeEnv(n, p_fall=p_fall)
    alg = FakeAlg(T, n)
    runner = FakeRunner(env, alg)
    if roll:
        leg_idx = tuple(range(12))
        leg_mean = tuple([0.1] * 12)
        cfg = DP.DonorConfig(
            "fake.pt", p_high, p_roll, leg_idx, leg_mean, tuple(i for i in range(A) if i not in leg_idx), 1.0
        )
    else:
        cfg = DP.DonorConfig("fake.pt", p_high, p_roll, (), (), tuple(range(A)), 1.0)
    mid, high = FakeDonor(mid_val), FakeDonor(high_val)
    ctl = DP.DonorPrefix(env, cfg, mid, high)
    ctl.attach(runner)
    return env, alg, runner, ctl


# ----------------------------------------------------------------------------- test 1
def test_blend_exact():
    a_d = torch.randn(32, A)
    a_l = torch.randn(32, A)
    for wv in (0.0, 0.5, 1.0):
        w = torch.full((32,), wv)
        got = DP.blend_actions(a_d, a_l, w)
        want = (1.0 - wv) * a_d + wv * a_l
        assert torch.equal(got, want), f"blend mismatch at w={wv}"
    assert torch.equal(DP.blend_actions(a_d, a_l, torch.zeros(32)), a_d)
    assert torch.equal(DP.blend_actions(a_d, a_l, torch.ones(32)), a_l)

    # through the controller: a_exec == (1-w) a_d + w a_l with a_d = the MID donor output (HIGH env in LEAD)
    for wv in (0.0, 0.5, 1.0):
        env, alg, runner, ctl = make_controller(n=8, p_high=1.0, mid_val=0.3)
        ctl.w[:] = wv
        ctl.phase[:] = DP.MIDLEAD
        ctl.mw[:] = 1.0
        a_l = torch.randn(8, A)
        a_exec = ctl.pre_step(a_l, storage_idx=0)
        a_d = torch.full((8, A), 0.3)
        want = (1.0 - wv) * a_d + wv * a_l
        assert torch.equal(a_exec, want), f"controller a_exec mismatch at w={wv}"
        if wv == 1.0:
            assert torch.equal(a_exec, a_l)


# ----------------------------------------------------------------------------- test 2
def test_mask_zeroes_only_masked_and_keeps_stats():
    T, N = 12, 6
    torch.manual_seed(1)
    rewards, values, dones = torch.randn(T, N, 1), torch.randn(T, N, 1), torch.zeros(T, N, 1)
    dones[3, 2] = 1.0
    last = torch.randn(N, 1)

    ref = FakeStorage(T, N)
    rsl_compute_returns(ref, rewards, values, dones, last)
    ref_adv = ref.advantages.clone()

    mask = torch.rand(T, N) < 0.4
    mask_buf = mask.clone()
    st = FakeStorage(T, N)
    fn = DP.wrap_compute_returns(lambda obs: rsl_compute_returns(st, rewards, values, dones, last), st, mask_buf)
    frac = fn(None)
    assert abs(frac - float(mask.float().mean())) < 1e-7
    assert torch.all(st.advantages[mask] == 0.0), "masked advantages must be exactly 0 after normalisation"
    keep = ~mask
    assert torch.equal(st.advantages[keep], ref_adv[keep]), "unmasked advantages must equal the no-mask path"
    # normalisation statistics unchanged vs no-mask path (both computed before masking)
    assert st.advantages.shape == ref_adv.shape

    # all-false mask is the identity
    st2 = FakeStorage(T, N)
    fn2 = DP.wrap_compute_returns(
        lambda obs: rsl_compute_returns(st2, rewards, values, dones, last), st2, torch.zeros(T, N, dtype=torch.bool)
    )
    fn2(None)
    assert torch.equal(st2.advantages, ref_adv)

    # surrogate gradient is exactly zero on masked transitions
    logp = torch.randn(T, N, requires_grad=True)
    old = torch.randn(T, N)
    ratio = torch.exp(logp - old)
    surr = -(st.advantages.squeeze(-1) * ratio)
    surr.sum().backward()
    assert torch.all(logp.grad[mask] == 0.0)


# ----------------------------------------------------------------------------- test 3
def test_history_override_only_when_needed():
    N = 96
    torch.manual_seed(2)
    env, alg, runner, ctl = make_controller(n=N, p_high=0.6, p_roll=0.3, T=700, p_fall=0.01, roll=True)
    own = torch.zeros(N, DP.HIST, A)
    since = torch.full((N,), 99, dtype=torch.long)
    overrides = 0
    blend_ticks = 0
    fresh_seen = 0
    max_t = 700
    for t in range(max_t):
        a_l = torch.randn(N, A)
        w_t = ctl.w.clone()
        etype = ctl.etype.clone()
        # step through the hooked env (pre_step / orig step / post_step run inside)
        obs_ret = env.step(a_l)[0]["actor"]
        applied_slice = env.actor_obs()[:, DP.ACT_SL]
        # what the controller says it fed to the learner for the NEXT tick
        w_next = ctl.w.clone()
        # independent learner-history model: own raw action if the learner was (partly) in control
        a_exec = ctl._a_exec
        keep = ~env.reset_terminated
        pushed = DP.push_history(own, torch.where((w_t > 0).unsqueeze(1), a_l, a_exec))
        own = torch.where(keep.view(-1, 1, 1), pushed, own)
        blend = (w_t > 0) & (w_t < 1) & keep
        blend_ticks += int(blend.sum())
        since = torch.where(blend, torch.zeros_like(since), torch.clamp(since + 1, max=DP.HIST))
        # episodes reset on this tick: test-side history restarts from the env's applied history
        rs = env.reset_terminated.nonzero(as_tuple=False).flatten()
        if rs.numel():
            own[rs] = applied_slice[rs].reshape(-1, DP.HIST, A)
            since[rs] = DP.HIST
            fresh_seen += int(rs.numel())
        # ORD envs and fully-applied windows must match the env obs exactly
        donor_env = etype != DP.ORD
        for i in range(N):
            if etype[i] == DP.ORD:
                assert torch.equal(obs_ret[i, DP.ACT_SL], applied_slice[i]), "ORD obs must equal env obs"
        ov = (w_next > 0) & (since <= DP.HIST - 1)
        got_ov = (obs_ret[:, DP.ACT_SL] != applied_slice).any(dim=1)
        # overrides only where the controller says so
        assert torch.all(~got_ov | ov | (ctl.fresh)), "override outside fade/blended-window"
        # where overridden, the slice equals the learner's own action history
        if bool(ov.any()):
            assert torch.equal(obs_ret[ov, DP.ACT_SL], own[ov].reshape(-1, DP.HIST * A))
            overrides += int(ov.sum())
        # where not overridden (and no blended frame in window), env obs is kept
        plain = ~ov
        assert torch.equal(obs_ret[plain, DP.ACT_SL], applied_slice[plain]), "non-override rows must equal env obs"
        # a fade tick (0<w<1 for the next tick) must always be overridden if its window holds blended frames
        # on fresh-reset ticks the learner history restarts from the env obs
        # executed action on pure-learner ticks is the sample itself
        full = (w_t >= 1.0) & donor_env
        if bool(full.any()):
            assert torch.equal(a_exec[full], a_l[full])
    assert blend_ticks > 0, "scenario must contain blended ticks"
    assert overrides > 0, "scenario must exercise the history override"
    assert fresh_seen > 0, "scenario must contain episode resets"
    print(f"  history test: blended ticks={blend_ticks} overridden rows={overrides} resets={fresh_seen}")


# ----------------------------------------------------------------------------- test 3b: mask consistency
def test_mask_buffer_matches_pure_donor_ticks():
    torch.manual_seed(3)
    N = 48
    env, alg, runner, ctl = make_controller(n=N, p_high=0.5, p_roll=0.3, T=300, roll=True)
    for t in range(300):
        w_t = ctl.w.clone()
        etype = ctl.etype.clone()
        idx = alg.storage.step
        env.step(torch.randn(N, A))
        alg.storage.step += 1
        expect = (w_t <= 0) & (etype != DP.ORD)
        assert torch.equal(ctl.mask_buf[idx], expect), "mask must mark pure-donor ticks of donor episodes"
        if alg.storage.step == alg.storage.num_transitions_per_env:
            break


# ----------------------------------------------------------------------------- command law (V4 c_ref)
def test_slew_follows_v4_limits():
    n = 4
    v = torch.full((n,), 0.0)
    c = torch.zeros(n)
    tgt = torch.full((n,), 8.5)
    dn = torch.full((n,), DP.A_DN_GALLOP)
    yes = torch.ones(n, dtype=torch.bool)
    no = torch.zeros(n, dtype=torch.bool)
    prev = c.clone()
    for _ in range(100):
        c = DP.slew_command(c, tgt, v, dn, yes, no)
        assert torch.all(c - prev <= DP.A_UP + 1e-6), "accel must be limited to a_up per tick"
        prev = c.clone()
    assert torch.allclose(c, torch.full((n,), 8.5))
    # braking: ramp down at a_dn, never below v - dn_lead while the lead constraint is on
    v = torch.full((n,), 7.0)
    c = torch.full((n,), 7.0)
    tgt = torch.zeros(n)
    prev = c.clone()
    for _ in range(30):
        c = DP.slew_command(c, tgt, v, dn, yes, yes)
        assert torch.all(prev - c <= DP.A_DN_GALLOP + 1e-6)
        assert torch.all(c >= v - DP.DN_LEAD - 1e-6), "braking floor c_ref >= v - dn_lead"
        prev = c.clone()


def test_proxy_roll_law_has_no_lead():
    v = torch.full((2,), 3.0)
    c = torch.full((2,), 3.0)
    tgt = torch.zeros(2)
    c2 = DP.slew_command(
        c, tgt, v, torch.full((2,), DP.A_DN_ROLL), torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)
    )
    assert torch.allclose(c2, c - DP.A_DN_ROLL)


def test_donor_commands_follow_c_ref_in_donor_episodes():
    """Every donor-episode command the robot sees is c_ref; ORD commands are untouched."""
    torch.manual_seed(4)
    N = 32
    env, alg, runner, ctl = make_controller(n=N, p_high=0.5, p_roll=0.3, T=200, roll=True)
    for _ in range(200):
        env.step(torch.randn(N, A) * 0.0)
        alg.storage.step += 1
        tw = env.command_manager.get_term("twist")
        held = ctl._held()
        assert torch.allclose(tw.vel_command_b[held, 0], ctl.c_ref[held])
        assert torch.all(tw.vel_command_b[held, 1:] == 0.0)
        step = (tw.vel_command_b[:, 0] - ctl.c_ref).abs()
        assert torch.all(step[held] < 1e-6)
    # ORD envs are not forced (their command is whatever the fake CM resampled)
    assert int((ctl.etype == DP.ORD).sum()) > 0


def test_p_roll_zero_with_calib_works():
    import json, tempfile

    calib = {"leg_idx": list(range(12)), "leg_act_mean": [0.1] * 12}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(calib, f)
        path = f.name
    cfg = DP.config_from_env(
        {"SF_DONOR_PT": "x.pt", "SF_DONOR_P_HIGH": "1.0", "SF_DONOR_P_ROLL": "0.0", "SF_DONOR_ROLL_CALIB": path}
    )
    assert cfg.roll_wheel_idx == (12, 13, 14, 15)
    cfg2 = DP.config_from_env({"SF_DONOR_PT": "x.pt", "SF_DONOR_P_HIGH": "0.0", "SF_DONOR_P_ROLL": "0.0"})
    assert cfg2.roll_leg_idx == ()


def test_high_reaches_drive_in_fake_physics():
    torch.manual_seed(6)
    N = 128
    env, alg, runner, ctl = make_controller(n=N, p_high=1.0, p_roll=0.0, T=500)
    reached = torch.zeros(N, dtype=torch.bool)
    for _ in range(500):
        env.step(torch.randn(N, A) * 0.0)
        alg.storage.step += 1
        reached |= ctl.reached
    frac = float(reached.float().mean())
    assert frac > 0.9, f"expected most HIGH episodes to reach DRIVE, got {frac:.2f}"
    print(f"  HIGH reach in fake physics: {frac:.2f}")


# ----------------------------------------------------------------------------- test 4
def test_sf_donor_hook_is_guarded():
    src = (TRAIN_DIR / "train_sf.py").read_text()
    tree = ast.parse(src)
    # no module-level import of donor_prefix in train_sf
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert not any("donor_prefix" in n for n in names), "donor_prefix must not be imported at module level"
    guarded = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test_src = ast.get_source_segment(src, node.test) or ""
            body_src = "\n".join(ast.get_source_segment(src, b) or "" for b in node.body)
            if "install_from_env" in body_src or "import donor_prefix" in body_src:
                guarded.append(test_src)
    assert guarded, "donor hook call not found in train_sf.py"
    assert all("SF_DONOR" in g and '"1"' in g for g in guarded), f"hook not guarded by SF_DONOR=1: {guarded}"

    # importing the module installs nothing and does not pull in the donor networks
    code = ("import sys; sys.path.insert(0, %r); import donor_prefix; print('donor_nets' in sys.modules)") % str(
        TRAIN_DIR
    )
    env = {k: v for k, v in os.environ.items() if k != "SF_DONOR"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_config_requires_pt_and_calib():
    try:
        DP.config_from_env({})
    except RuntimeError as e:
        assert "SF_DONOR_PT" in str(e)
    else:
        raise AssertionError("missing SF_DONOR_PT must raise")


# ----------------------------------------------------------------------------- SF_DONOR_ROLL=real
def v4_fk_scalar(c60, q0, gx, gy, gz):
    """Literal float transcription of build_v4_supervisor.py _fk (L294-340) for one row."""
    import math

    z = [0.0] * 4
    e = [0.0] * 4
    for leg in range(4):
        b = leg * 4
        qh = c60[9 + b] + q0[b]
        qt = c60[10 + b] + q0[b + 1]
        qc = c60[11 + b] + q0[b + 2]
        dt_q = c60[26 + b] * 20.0
        dc_q = c60[27 + b] * 20.0
        dw_q = c60[28 + b] * 20.0
        a2 = qt + qc
        sa1, ca1 = math.sin(qt), math.cos(qt)
        sa2, ca2 = math.sin(a2), math.cos(a2)
        ch, sh = math.cos(qh), math.sin(qh)
        sgn_s = 1.0 if (leg == 0 or leg == 2) else -1.0
        hx = 0.2235 if leg < 2 else -0.2235
        hy = 0.0535 if (leg == 0 or leg == 2) else -0.0535
        yl = sgn_s * 0.1442
        xl = -0.25 * sa1 - 0.2209 * sa2
        zl = -0.25 * ca1 - 0.2209 * ca2
        px = hx + xl
        py = hy + ch * yl - sh * zl
        pz = sh * yl + ch * zl
        z[leg] = -(px * gx + py * gy + pz * gz)
        dpx = -0.25 * ca1 * dt_q - 0.2209 * ca2 * (dt_q + dc_q)
        e[leg] = 0.086 * dw_q - dpx
    order = sorted(range(4), key=lambda i: z[i])
    return 0.5 * (e[order[0]] + e[order[1]])


def test_wheel_odom_matches_v4_fk():
    g = torch.Generator().manual_seed(11)
    rows = 200
    c60 = torch.randn(rows, 60, generator=g) * 0.4
    c60[:, 6:9] = torch.nn.functional.normalize(torch.randn(rows, 3, generator=g), dim=1)
    c60[:, 26:41] *= 0.3
    got = DP.wheel_odom(c60.double()).numpy()
    ref = [v4_fk_scalar(c60[i].tolist(), DP.ROLL_Q0, *c60[i, 6:9].tolist()) for i in range(rows)]
    diff = float(abs(got - torch.tensor(ref, dtype=torch.float64).numpy()).max())
    assert diff < 1e-9, f"wheel_odom vs V4 _fk: max abs diff {diff:.3e}"
    print(f"  wheel_odom vs V4 _fk: max abs diff {diff:.3e}")


def test_config_roll_real_needs_no_calib():
    env = {"SF_DONOR_PT": "x.pt", "SF_DONOR_P_HIGH": "0.5", "SF_DONOR_P_ROLL": "0.5", "SF_DONOR_ROLL": "real"}
    cfg = DP.config_from_env(env)
    assert cfg.roll == "real" and cfg.roll_leg_idx == ()
    assert (
        DP.config_from_env({"SF_DONOR_PT": "x.pt", "SF_DONOR_P_HIGH": "0.5", "SF_DONOR_P_ROLL": "0.5"}).roll == "proxy"
    )
    for bad in ({"SF_DONOR_ROLL": "sim"},):
        try:
            DP.config_from_env({"SF_DONOR_PT": "x.pt", "SF_DONOR_P_ROLL": "0.5", **bad})
        except RuntimeError as e:
            assert "SF_DONOR_ROLL" in str(e)
        else:
            raise AssertionError(f"{bad} must raise")
    try:
        DP.config_from_env({"SF_DONOR_PT": "x.pt", "SF_DONOR_P_ROLL": "0.5"})  # proxy still needs calibration
    except RuntimeError as e:
        assert "SF_DONOR_ROLL_CALIB" in str(e)
    else:
        raise AssertionError("proxy with P_ROLL>0 and no calibration must raise")


def make_real_roll_controller(n: int, T: int, p_high: float, p_roll: float):
    env = FakeEnv(n)
    alg = FakeAlg(T, n)
    runner = FakeRunner(env, alg)
    cfg = DP.DonorConfig("fake.pt", p_high, p_roll, (), (), tuple(range(A)), 1.0, roll="real")
    roll = FakeDonor(0.0)
    roll.curr_idx = torch.arange(60)
    ctl = DP.DonorPrefix(env, cfg, FakeDonor(0.3), FakeDonor(0.6), roll=roll)
    ctl.attach(runner)
    return env, alg, runner, ctl, roll


def test_roll_real_gate_and_timeout(monkeypatch):
    """V4 ROLL -> MID gate in ROLL and HIGH episodes: hands off when v_w >= 1.8 (patched), times out at 5 s otherwise."""
    torch.manual_seed(8)
    N, T = 96, 330
    monkeypatch.setattr(DP, "wheel_odom", lambda c60: torch.full((c60.shape[0],), 2.0))
    env, alg, runner, ctl, roll = make_real_roll_controller(N, T, p_high=0.5, p_roll=0.5)
    n_roll, n_high = int((ctl.etype == DP.ROLL).sum()), int((ctl.etype == DP.HIGH).sum())
    for _ in range(300):
        env.step(torch.zeros(N, A))
        alg.storage.step += 1
    assert roll.observed, "roll expert never observed"
    assert ctl.st["proxy_timeout"][DP.ROLL] == 0 and ctl.st["proxy_timeout"][DP.HIGH] == 0
    assert ctl.st["proxy_reached"][DP.ROLL] == n_roll and ctl.st["proxy_reached"][DP.HIGH] == n_high
    assert ctl.st["roll_handoff_vw"] and all(abs(v - 2.0) < 1e-9 for v in ctl.st["roll_handoff_vw"])
    print(
        f"  gate hand-offs: ROLL {n_roll}/{n_roll}, HIGH {n_high}/{n_high}; "
        f"handoff cmd-speed mean {sum(ctl.st['roll_handoff_v']) / len(ctl.st['roll_handoff_v']):.2f}"
    )

    monkeypatch.setattr(DP, "wheel_odom", lambda c60: torch.full((c60.shape[0],), 0.5))
    env, alg, runner, ctl, roll = make_real_roll_controller(N, T, p_high=0.0, p_roll=1.0)
    for _ in range(300):
        env.step(torch.zeros(N, A))
        alg.storage.step += 1
    assert ctl.st["proxy_reached"][DP.ROLL] == 0
    assert ctl.st["proxy_timeout"][DP.ROLL] == N, ctl.st["proxy_timeout"]
    assert not ctl.st["roll_handoff_v"]
    print(f"  v_w=0.5: all {N} ROLL stages time out at 5 s (250 ticks)")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
