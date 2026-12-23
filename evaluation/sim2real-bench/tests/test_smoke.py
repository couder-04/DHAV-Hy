"""Smoke tests: the suite is frozen and every env loads and steps.

Needs the robot assets (see README). Run: ``pytest -q``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from envsuite import (ENV_IDS, ENV_IDS_V1, ENV_IDS_V1_1, ENV_IDS_V1_2, ENV_IDS_V1_2_1, ENV_IDS_V1_2_2,
                      UNSCORED_ENV_IDS)
from envsuite.scenarios import get_env, suite_manifest

PKG = Path(__file__).resolve().parents[1] / "envsuite"
FROZEN = json.loads((PKG / "manifest_v1.json").read_text(encoding="utf-8"))
FROZEN_V11 = json.loads((PKG / "manifest_v1_1.json").read_text(encoding="utf-8"))
FROZEN_V12 = json.loads((PKG / "manifest_v1_2.json").read_text(encoding="utf-8"))
FROZEN_V121 = json.loads((PKG / "manifest_v1_2_1.json").read_text(encoding="utf-8"))
FROZEN_V122 = json.loads((PKG / "manifest_v1_2_2.json").read_text(encoding="utf-8"))
FROZEN_V123 = json.loads((PKG / "manifest_v1_2_3.json").read_text(encoding="utf-8"))


def test_ids():
    assert tuple(FROZEN["envs"]) == ENV_IDS_V1 and len(ENV_IDS_V1) == 10
    assert tuple(FROZEN_V11["envs"]) == ENV_IDS_V1_1 and len(ENV_IDS_V1_1) == 16
    assert tuple(FROZEN_V12["envs"]) == ENV_IDS_V1_2 and len(ENV_IDS_V1_2) == 21
    assert tuple(FROZEN_V121["envs"]) == ENV_IDS_V1_2_1 == ENV_IDS_V1_2 + UNSCORED_ENV_IDS
    assert tuple(FROZEN_V122["envs"]) == ENV_IDS_V1_2_2 == ENV_IDS_V1_2_1
    assert ENV_IDS == ENV_IDS_V1_1 + ENV_IDS_V1_2 + UNSCORED_ENV_IDS


def test_manifest_frozen():
    """Any change to terrain/scenario definitions must bump the suite version."""
    assert suite_manifest("v1") == FROZEN
    assert suite_manifest("v1.1") == FROZEN_V11
    assert suite_manifest("v1.2") == FROZEN_V12
    assert suite_manifest("v1.2.1") == FROZEN_V121
    assert suite_manifest("v1.2.2") == FROZEN_V122
    assert suite_manifest("v1.2.3") == FROZEN_V123
    assert suite_manifest() == FROZEN_V123
    # v1.2.3 reruns the v1.2.2 environments unchanged; only the plant differs
    assert FROZEN_V123["envs"] == FROZEN_V122["envs"]
    assert FROZEN_V123["physics"] == {**FROZEN_V122["physics"], "plant": "p50"}
    assert FROZEN_V123["suite_digest"] != FROZEN_V122["suite_digest"]
    # v1.2.2 reruns the v1.2.1 environments unchanged; only the physics rules differ
    assert FROZEN_V122["envs"] == FROZEN_V121["envs"]
    assert FROZEN_V122["physics"] == {**FROZEN_V121["physics"], "wheel_no_load_from_deploy": True}
    assert FROZEN_V122["suite_digest"] != FROZEN_V121["suite_digest"]
    # v1.2.1 reruns the v1.2 environments unchanged and adds the unscored ones
    assert {k: v for k, v in FROZEN_V121["envs"].items() if k not in UNSCORED_ENV_IDS} == FROZEN_V12["envs"]
    assert FROZEN_V121["suite_digest"] != FROZEN_V12["suite_digest"]
    # v1 envs keep their v1 digests inside v1.1
    for k in ENV_IDS_V1:
        assert FROZEN_V11["envs"][k] == FROZEN["envs"][k]


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_terrain_deterministic(env_id):
    a, b = get_env(env_id).terrain, get_env.__wrapped__(env_id).terrain
    assert a.digest() == b.digest()


def _cfg():
    from envsuite.config import load_config
    try:
        return load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_env_compiles_and_steps(env_id):
    import mujoco

    from envsuite.contract import Contract
    from envsuite.policy import ZeroPolicy
    from envsuite.scenarios import Segment, Trial
    from envsuite.sim import build_model, run_trial

    cfg = _cfg()
    env = get_env(env_id)
    trial = env.trials[0]
    m = build_model(cfg, env, trial.payload, offscreen=(320, 180))
    assert isinstance(m, mujoco.MjModel)
    short = Trial(trial.name, [Segment(1.0, 0.0, 0.0, 0.0, settle=0.5, label="stand")],
                  pushes=[], payload=trial.payload)
    log = run_trial(m, env, short, ZeroPolicy(Contract()), Contract())
    a = log.arrays()
    assert len(a["t"]) == 50
    assert log.termination in ("timeout", "completed")
    assert np.all(np.isfinite(a["pos"]))
    assert a["height_above_ground"][-1] > 0.3


def test_metrics_zero_policy(tmp_path):
    from envsuite.policy import load_policy
    from envsuite.run import evaluate_env
    cfg = _cfg()
    doc = evaluate_env("payload_shift", load_policy("zero"), cfg, tmp_path, video=False,
                       vid_cfg=dict(cfg.video), seed=0, quiet=True, suite="v1.1")
    assert (tmp_path / "metrics.json").is_file()
    m = doc["metrics"]
    assert m["trials"] == 6 and m["falls"] == 0
    for k in ("rmse_vx", "rmse_vy", "rmse_yaw_rate", "joint_limit_violation_steps", "episode_length_s"):
        assert k in m
