"""xfarm 0.3.1: suite v1.2.1 pins, vx_max 5.0, standing history init (training, deploy, runner)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cb = pytest.importorskip("mjlab.utils.buffers")


def test_versions_and_pins():
    import xfarm
    from xfarm.config import DEFAULTS
    assert xfarm.__version__ == "2.0.0"
    assert DEFAULTS["envsuite"]["tag"] == "v1.2.2" and DEFAULTS["envsuite"]["suite_version"] == "v1.2.2"
    root = Path(__file__).resolve().parents[1]
    pp = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "2.0.0"' in pp and 'tag = "v1.2.2"' in pp
    import yaml
    for f in ("xfarm/templates/config.yaml", "experiments/baseline/config.yaml"):
        c = yaml.safe_load((root / f).read_text(encoding="utf-8"))
        assert c["curriculum"]["speed"]["x_max"] == 5.0, f
        assert c["obs"]["history_init"] == "standing", f


def test_history_init_mode_and_validation():
    from xfarm.experiment import history_init_mode
    assert history_init_mode(None) == "standing" and history_init_mode({"obs": {}}) == "standing"
    assert history_init_mode({"obs": {"history_init": "current"}}) == "current"
    with pytest.raises(ValueError):
        history_init_mode({"obs": {"history_init": "deploy"}})


def test_command_limit_fallback_is_5():
    from xfarm.export import command_limits
    lim, src = command_limits(None, None, {})
    assert lim == {"vx_max": 5.0, "vy_max": 0.5, "wz_max": 1.0} and src == "suite default"


def _om(n_envs=3, H=6):
    terms = {"command": SimpleNamespace(func=None, clip=None, scale=None),
             "projected_gravity": SimpleNamespace(func=None, clip=(-100.0, 100.0), scale=torch.tensor(1.0)),
             "joint_vel": SimpleNamespace(func=None, clip=None, scale=torch.tensor(0.05))}
    bufs = {k: cb.CircularBuffer(H, n_envs, "cpu") for k in terms}
    om = SimpleNamespace(_group_obs_term_history_buffer={"actor": bufs},
                         _group_obs_term_names={"actor": list(terms)},
                         _group_obs_term_cfgs={"actor": list(terms.values())})
    return SimpleNamespace(observation_manager=om), bufs


def _push(bufs, val):
    n = bufs["command"].batch_size
    bufs["command"].append(torch.full((n, 3), val))
    bufs["projected_gravity"].append(torch.tensor([[0.1, 0.0, -0.9]] * n))
    bufs["joint_vel"].append(torch.full((n, 4), val))


def test_standing_fill_in_mjlab_buffers():
    from xfarm.history_init import install_history_init
    env, bufs = _om()
    assert install_history_init(SimpleNamespace(unwrapped=env), "standing") == 3
    assert install_history_init(env, "standing") == 3          # idempotent (already patched)
    _push(bufs, 1.0)                                            # first ever push (buffer not allocated)
    b = bufs["command"].buffer
    assert b.shape == (3, 6, 3) and torch.all(b[:, :5] == 0) and torch.all(b[:, 5] == 1)
    g = bufs["projected_gravity"].buffer
    assert torch.allclose(g[:, :5], torch.tensor([0.0, 0.0, -1.0])) and torch.allclose(g[:, 5], torch.tensor([0.1, 0, -0.9]))
    assert torch.all(bufs["joint_vel"].buffer[:, :5] == 0)
    _push(bufs, 2.0)
    assert torch.all(bufs["command"].buffer[:, 4] == 1) and torch.all(bufs["command"].buffer[:, 5] == 2)
    for buf in bufs.values():                                   # env 1 resets
        buf.reset(torch.tensor([1]))
    _push(bufs, 3.0)
    c = bufs["command"].buffer
    assert torch.all(c[1, :5] == 0) and torch.all(c[1, 5] == 3)                      # reset row: standing
    assert torch.all(c[0, 3] == 1) and torch.all(c[0, 4] == 2) and torch.all(c[0, 5] == 3)  # others untouched
    g = bufs["projected_gravity"].buffer
    assert torch.allclose(g[1, :5], torch.tensor([0.0, 0.0, -1.0]))
    assert torch.allclose(g[0, :3], torch.tensor([0.0, 0.0, -1.0]))           # env 0: still its start fill
    # lagged reads still work: lag 1 on the reset row is a standing frame
    assert torch.all(bufs["command"][1][1] == 0)


def test_zeros_and_current_modes():
    from xfarm.history_init import install_history_init
    env, bufs = _om()
    install_history_init(env, "zeros")
    _push(bufs, 1.0)
    assert torch.all(bufs["projected_gravity"].buffer[:, :5] == 0)
    env, bufs = _om()
    assert install_history_init(env, "current") == 0
    _push(bufs, 1.0)
    assert torch.all(bufs["command"].buffer == 1)                # mjlab backfill unchanged
    with pytest.raises(ValueError):
        install_history_init(env, "deploy")


def _runner_mod():
    p = Path(__file__).resolve().parents[1] / "xfarm" / "templates" / "export_runner.py"
    spec = importlib.util.spec_from_file_location("xfarm_export_runner", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("mode", ["standing", "current", "zeros"])
def test_export_runner_history(mode):
    m = _runner_mod()
    r = object.__new__(m.Runner)
    r.H, r.history_init = 3, mode
    r.terms = [{"name": n, "func": n, "dim": m.DIMS[n], "scale": s, "clip": (-100.0, 100.0), "params": {}}
               for n, s in (("generated_commands", 1.0), ("projected_gravity", 1.0), ("joint_vel_rel", 0.05))]
    r.default = np.zeros(16, dtype=np.float32)
    r.wheel = np.zeros(16, dtype=bool)
    r.pose_cmd = np.zeros(3, dtype=np.float32)
    r.a_idx = np.arange(16)
    r.reset()
    obs = r.observation([1.0, 0, 0], np.zeros(3), [0.1, 0, -0.9], np.zeros(16), np.ones(16))[0]
    cmd, grav = obs[:9].reshape(3, 3), obs[9:18].reshape(3, 3)
    assert np.allclose(cmd[-1], [1, 0, 0]) and np.allclose(grav[-1], [0.1, 0, -0.9])
    if mode == "standing":
        assert np.allclose(cmd[:2], 0) and np.allclose(grav[:2], [0, 0, -1])
    elif mode == "current":
        assert np.allclose(cmd[:2], [1, 0, 0]) and np.allclose(grav[:2], [0.1, 0, -0.9])
    else:
        assert np.allclose(cmd[:2], 0) and np.allclose(grav[:2], 0)
