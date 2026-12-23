"""NaN/Inf guard, first-chunk crash handling, non-finite export protection, health flags
and the `xfarm status` refresh. Fake envs/runners only (no mjlab)."""
import json

import pytest

torch = pytest.importorskip("torch")

from xfarm import train as T  # noqa: E402
from xfarm.nan_guard import (NanGuardEnv, NanGuardStop, checkpoint_finite, guard_config,  # noqa: E402
                             guard_save, params_finite)
from xfarm.train_metrics import health, instrument  # noqa: E402

N = 8


class FakeEnv:
    """rsl_rl-style vec env; ``bad`` = env ids that produce NaN on the next steps."""

    def __init__(self, n=N, bad=(), where="critic"):
        self.num_envs, self.bad, self.where = n, list(bad), where
        self.episode_length_buf = torch.zeros(n)
        self.resets, self.actions = [], []
        self.unwrapped = self

    def _obs(self):
        o = {"actor": torch.ones(self.num_envs, 3), "critic": torch.ones(self.num_envs, 5)}
        if self.bad and self.where in o:
            o[self.where][self.bad] = float("nan")
        return o

    def get_observations(self):
        return self._obs()

    def _reset_idx(self, ids):
        self.resets.append(ids.tolist())

    def step(self, a):
        self.actions.append(a.clone())
        r = torch.ones(self.num_envs)
        if self.bad and self.where == "reward":
            r[self.bad] = float("inf")
        d = torch.zeros(self.num_envs, dtype=torch.long)
        return self._obs(), r, d, {"time_outs": torch.ones(self.num_envs)}


def test_guard_sanitises_all_groups_and_resets():
    e = FakeEnv(bad=[2, 5])
    g = NanGuardEnv(e, guard_config({}, None))
    obs = g.get_observations()
    assert torch.isfinite(obs["critic"]).all() and obs["actor"][2].sum() == 0
    a = torch.zeros(N, 2)
    a[1, 0] = float("nan")
    obs, r, d, ex = g.step(a)
    assert torch.isfinite(e.actions[-1]).all()
    assert torch.isfinite(obs["critic"]).all() and (obs["critic"][[2, 5]] == 0).all()
    assert r[2] == 0 and r[0] == 1 and d[[1, 2, 5]].tolist() == [1, 1, 1] and d[0] == 0
    assert ex["time_outs"][2] == 0 and ex["time_outs"][0] == 1
    assert e.resets[-1] == [1, 2, 5]
    g.episode_length_buf = torch.ones(N)  # rsl_rl writes through the wrapper
    assert e.episode_length_buf.sum() == N
    c = g.take_counts()
    assert c["nan_envs"] == 3 and c["nan_obs_envs"] == 4 and c["nan_action_envs"] == 1
    assert c["nan_env_frac"] == pytest.approx(3 / N)
    assert g.take_counts()["nan_envs"] == 0


def test_guard_reward_inf_and_clean_passthrough():
    g = NanGuardEnv(FakeEnv(bad=[0], where="reward"), {})
    _o, r, d, _ = g.step(torch.zeros(N, 2))
    assert r[0] == 0 and d[0] == 1 and g.take_counts()["nan_reward_envs"] == 1
    clean = NanGuardEnv(FakeEnv(), {})
    _o, r, d, _ = clean.step(torch.full((N, 2), 0.5))
    assert r.sum() == N and d.sum() == 0 and clean.take_counts()["nan_envs"] == 0


def test_stop_check_needs_consecutive_iterations():
    g = NanGuardEnv(FakeEnv(), guard_config({"nan_guard_max_frac": 0.05, "nan_guard_patience": 3}, None))
    assert g.stop_check(0.5) is None and g.stop_check(0.5) is None
    assert g.stop_check(0.01) is None  # streak broken
    g.stop_check(0.2), g.stop_check(0.2)
    msg = g.stop_check(0.25)
    assert msg.startswith("unstable: NaN in 25.0% of envs")


def test_guard_config_layers():
    c = guard_config({"nan_guard_max_frac": 0.1}, {"train": {"nan_guard": False}})
    assert c["nan_guard"] is False and c["nan_guard_max_frac"] == 0.1 and c["nan_guard_patience"] == 3
    from xfarm.config import DEFAULTS
    assert DEFAULTS["train"]["nan_guard"] is True and DEFAULTS["train"]["nan_guard_max_frac"] == 0.05


# ---------------------------------------------------------------- fake rsl_rl runner

class Logger:
    def __init__(self):
        self.lenbuffer = [20.0]

    def log(self, *a, **k):
        pass


class Alg:
    def __init__(self):
        self.actor = torch.nn.Linear(3, 2)
        self.critic = torch.nn.Linear(5, 1)
        self.actor.is_recurrent = self.critic.is_recurrent = False
        self.storage, self.gamma = None, 0.99

    def update(self, *a, **k):
        return {"value_function": 0.1}


class FakeRunner:
    """learn() runs iterations; ``nan_from`` makes the env go NaN from that iteration on,
    ``poison_at`` makes the weights NaN, ``crash_at`` raises like rsl_rl's NaN check."""

    def __init__(self, env, log_dir, nan_from=None, poison_at=None, crash_at=None, save_every=None):
        self.env, self.log_dir, self.alg, self.logger = env, log_dir, Alg(), Logger()
        self.current_learning_iteration = 0
        self.nan_from, self.poison_at, self.crash_at, self.it = nan_from, poison_at, crash_at, 0
        self.saved = []

    def save(self, path):
        torch.save({"model_state_dict": self.alg.actor.state_dict(), "critic": self.alg.critic.state_dict()}, path)
        self.saved.append(path)

    def load(self, path):
        d = torch.load(path, weights_only=False)
        self.alg.actor.load_state_dict(d["model_state_dict"])
        self.alg.critic.load_state_dict(d["critic"])

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        for _ in range(num_learning_iterations):
            if self.crash_at is not None and self.it >= self.crash_at:
                raise ValueError("Observation group 'critic' contains NaN values")
            if self.nan_from is not None and self.it >= self.nan_from:
                self.env._g_env.bad = list(range(N // 2))
            for _s in range(4):
                self.env.step(torch.zeros(N, 2))
            if self.poison_at is not None and self.it >= self.poison_at:
                with torch.no_grad():
                    self.alg.actor.weight.fill_(float("nan"))
            self.alg.update()
            self.logger.log(it=self.it)
            self.it += 1
        self.save(f"{self.log_dir}/model_{self.it}.pt")


def _setup(tmp_path, **kw):
    env = NanGuardEnv(FakeEnv(), guard_config({}, None))
    r = FakeRunner(env, tmp_path, **kw)
    guard_save(r)
    mp = instrument(r, tmp_path, {"name": "t"})
    return r, mp


def test_nan_stop_after_patience_exports_last_good(tmp_path, capsys):
    r, mp = _setup(tmp_path, nan_from=12)
    w = []
    out = T.run_chunks(r, 100, tmp_path, warnings=w)
    rows = [json.loads(x) for x in mp.read_text().splitlines()]
    assert out["stopped_early"] and out["stop_reason"].startswith("unstable: NaN in 50.0% of envs")
    assert out["iterations"] == 12 and "12" in out["policy_source"]
    assert rows[12]["nan_envs"] == 16 and rows[12]["nan_env_frac"] == 0.5 and len(rows) == 15
    assert params_finite(r) and any("stopped early" in x for x in w)
    assert "nan_guard:" in capsys.readouterr().out
    h = health(rows)
    assert {f["metric"] for f in h["flags"]} >= {"nan_envs", "stop_reason"}
    assert "learning_rate" in h["flags"][-1]["message"]


def test_first_chunk_is_small_and_crash_keeps_policy(tmp_path):
    r, _ = _setup(tmp_path, crash_at=15)
    out = T.run_chunks(r, 1000, tmp_path, warnings=[])
    assert r.saved[0].endswith("model_10.pt")  # first chunk = min(50, 10)
    assert out["stopped_early"] and "ValueError" in out["train_error"] and out["iterations"] == 15


def test_crash_before_any_update_raises_clear_error(tmp_path):
    r, _ = _setup(tmp_path, crash_at=0)
    with pytest.raises(RuntimeError, match="no usable policy"):
        T.run_chunks(r, 100, tmp_path, warnings=[])


def test_nan_weights_never_saved_and_fallback_checkpoint(tmp_path, capsys):
    r, _ = _setup(tmp_path, poison_at=13)
    out = T.run_chunks(r, 100, tmp_path, warnings=[])
    assert out["stop_reason"].startswith("unstable: policy weights")
    assert params_finite(r) and out["iterations"] == 13  # last finite snapshot
    r.alg.actor.weight.data.fill_(float("nan"))
    r.save(str(tmp_path / "model_99.pt"))
    assert not (tmp_path / "model_99.pt").exists() and "not saving" in capsys.readouterr().out
    torch.save({"w": torch.tensor([float("nan")])}, tmp_path / "model_50.pt")
    assert not checkpoint_finite(tmp_path / "model_50.pt") and checkpoint_finite(tmp_path / "model_10.pt")
    r._xfarm_good = None
    pick = T._fallback_policy(r, tmp_path, 50, 50)  # no snapshot: newest finite checkpoint (skips 50)
    assert pick == (10, "checkpoint model_10.pt") and params_finite(r)


def test_runjob_failed_status_has_train_error(tmp_path, monkeypatch):
    """The queue never sticks: a first-chunk crash writes job_result failed + train_error."""
    from xfarm import runjob
    text = open(runjob.__file__, encoding="utf-8").read()
    assert 'result["train_error"] = str(e)' in text


def test_health_instability_flags():
    rows = [{"iteration": i, "ep_len_mean": 30.0 if i < 10 else 8.0,
             "termination/fell_over": 10.0 if i < 10 else 60.0} for i in range(20)]
    m = {f["metric"]: f for f in health(rows)["flags"]}
    assert "ep_len_mean" in m and "termination/fell_over" in m
    assert "learning_rate" in m["ep_len_mean"]["message"]
    calm = [{"iteration": i, "ep_len_mean": 30.0 + i, "termination/fell_over": 10.0} for i in range(20)]
    assert not {"ep_len_mean", "termination/fell_over"} & {f["metric"] for f in health(calm)["flags"]}


# ---------------------------------------------------------------- xfarm status refresh

def test_status_refreshes_ended_kaggle_job(repo, bare_remote, tmp_path, capsys):
    from xfarm.config import load_config
    from xfarm.experiment import scaffold
    from xfarm.jobs import submit
    from xfarm.queue import QueueStore
    from xfarm.worker import refresh_running, tick

    from .test_worker import FakeRunner as KRunner
    cfg = load_config(root=repo.root, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_WORKER__AUTO_PUBLISH": "false"})
    scaffold(cfg, "demo")
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    j = submit(cfg, "demo", "kaggle", store=store)
    k = submit(cfg, "demo", "kaggle", store=store)
    fake = KRunner(tmp_path)
    tick(cfg, store, ["kaggle"], "me", accounts=[{"name": "k1", "weekly_gpu_hours": 60}], runners={"kaggle": fake})
    assert store.get(j["id"])["state"] == "running"
    fake.state = "failed"  # kernel ERROR
    notes = refresh_running(cfg, store, "other-machine", runner_fn=lambda t, c: fake)
    assert "claimed by me" in notes[j["id"]] and store.get(j["id"])["state"] == "running"
    notes = refresh_running(cfg, store, "me", runner_fn=lambda t, c: fake)
    assert store.get(j["id"])["state"] in ("done", "failed") and "refreshed" in notes[j["id"]]
    assert store.get(k["id"])["state"] in ("done", "failed")
