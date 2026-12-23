"""Suite v1.2.1: v1.2 scenarios with vx_max 5.0, dash speed reference 5.0 and
the standing history init."""

from dataclasses import replace

import numpy as np
import pytest
import yaml

import envsuite
from envsuite.api import DASH_REF_SPEED, dash_score
from envsuite.contract import OBS_DIMS, Contract, ObsBuilder, obs_spec
from envsuite.run import effective_contract
from envsuite.suites import (DEFAULT_VX_MAX, HISTORY_INIT_CHOICES, LEGACY_VX_MAX, CommandLimits,
                             get_profile, history_init_choice, resolve_command_limits)


def test_profile_defaults():
    p, old = get_profile("v1.2.1"), get_profile("v1.2")
    assert envsuite.SUITE_VERSION == "v1.2.2" and get_profile("v1.2.1") is p
    for alias in ("1.2.1", "v1_2_1", "V1.2.1"):
        assert envsuite.normalise_suite(alias) == "v1.2.1"
    assert envsuite.normalise_suite("1.2") == "v1.2"
    assert p.env_ids == old.env_ids + envsuite.UNSCORED_ENV_IDS and p.v12_rules and old.v12_rules
    assert not get_profile("v1.1").v12_rules
    assert DEFAULT_VX_MAX == 5.0 and LEGACY_VX_MAX == 3.0
    assert p.default_vx_max == 5.0 and p.dash_ref_speed == p.default_vx_max
    assert p.history_init_default == "standing"
    for s in ("v1", "v1.1", "v1.2"):
        q = get_profile(s)
        assert q.default_vx_max == 3.0 and q.dash_ref_speed == 3.5
        assert "default_vx_max" not in q.physics_dict() and "dash_ref_speed" not in q.physics_dict()
    phys = p.physics_dict()
    assert phys["default_vx_max"] == 5.0 and phys["dash_ref_speed"] == 5.0
    assert phys["history_init_default"] == "standing"
    # everything else equals v1.2
    rest = {k: v for k, v in phys.items() if k not in ("default_vx_max", "dash_ref_speed",
                                                      "history_init_default")}
    assert rest == {k: v for k, v in old.physics_dict().items() if k != "history_init_default"}


def test_command_limits_per_suite():
    assert CommandLimits().vx_max == 5.0
    assert get_profile("v1.2.1").command_limits().scale().tolist() == [5.0, 0.5, 1.0]
    assert get_profile("v1.2").command_limits().scale().tolist() == [3.0, 0.5, 1.0]
    lim = resolve_command_limits(profile=get_profile("v1.2.1"))
    assert lim.vx_max == 5.0 and lim.source == "suite default"
    # deploy.yaml / config.yaml still win over the suite default
    assert resolve_command_limits(deploy={"commands": {"vx_max": 3.0}}, profile=get_profile("v1.2.1")).vx_max == 3.0
    assert resolve_command_limits(config={"commands": {"vx_max": 4.0}}, profile=get_profile("v1.2.1")).vx_max == 4.0


def _dash_m(avg):
    return {"dash": {"crossed": True, "avg_speed_mps": avg, "rmse_vy": 0.0, "rmse_yaw_rate": 0.0,
                     "yaw_drift_deg": 0.0, "lateral_offset_m": 0.0, "stopped": False},
            "falls": 0, "trials": 1}


def test_dash_speed_reference():
    assert DASH_REF_SPEED == 3.5
    # speed weight 0.6, quality 1 (weight 0.25), no stop
    assert dash_score(_dash_m(3.5)) == pytest.approx(100 * (0.6 + 0.25))
    assert dash_score(_dash_m(3.5), 5.0) == pytest.approx(100 * (0.6 * 0.7 + 0.25))
    assert dash_score(_dash_m(5.0), 5.0) == pytest.approx(100 * (0.6 + 0.25))
    assert dash_score(_dash_m(6.0), 5.0) == pytest.approx(100 * (0.6 + 0.25))   # capped at 1
    # ordering of speeds kept, saturation moves from 3.5 to 5.0
    assert dash_score(_dash_m(4.0)) == dash_score(_dash_m(3.6))
    assert dash_score(_dash_m(3.6), 5.0) < dash_score(_dash_m(4.0), 5.0) < dash_score(_dash_m(4.5), 5.0)


ARGS = (np.array([1.0, 0, 0]), np.array([0.4, 0, 0]), np.array([0.1, 0, -0.99]), np.full(16, 0.2),
        np.full(16, 2.0), np.full(16, 0.3), np.zeros(3))


def _frames(obs, c):
    h, out, off = c.history_size, {}, 0
    for n in c.obs_order:
        d = OBS_DIMS[n]
        out[n] = obs[off:off + d * h].reshape(h, d)
        off += d * h
    return out


def test_standing_history():
    assert "standing" in HISTORY_INIT_CHOICES
    assert history_init_choice(None, get_profile()) == "standing"
    assert history_init_choice(None, get_profile("v1.2")) == "current"
    c = replace(Contract(), standing_fill=True, backfill_first_frame=False)
    b = ObsBuilder(c)
    f = _frames(b.push(*ARGS), c)
    h = c.history_size
    for n, arr in f.items():
        old = arr[:-1]
        if n == "projected_gravity":
            assert np.allclose(old, [0, 0, -1])
        else:
            assert np.allclose(old, 0.0), n
    assert np.allclose(f["velocity_commands"][-1], [1, 0, 0])
    assert np.allclose(f["base_ang_vel"][-1], [0.1, 0, 0])          # x 0.25
    assert np.allclose(f["joint_vel_rel"][-1], 0.1)                  # x 0.05
    assert np.allclose(f["projected_gravity"][-1], [0.1, 0, -0.99], atol=1e-6)
    # second push shifts: still H-2 standing frames, then the two real ones
    f2 = _frames(b.push(*ARGS), c)
    assert np.allclose(f2["velocity_commands"][:h - 2], 0) and np.allclose(f2["velocity_commands"][-2:, 0], 1)
    b.reset()
    f3 = _frames(b.push(*ARGS), c)
    assert np.allclose(f3["velocity_commands"][:-1], 0)
    # standing takes precedence over the backfill flag
    c2 = replace(Contract(), standing_fill=True, backfill_first_frame=True)
    assert np.allclose(_frames(ObsBuilder(c2).push(*ARGS), c2)["velocity_commands"][:-1], 0)


def test_effective_contract_standing():
    c = Contract()
    c2, hi = effective_contract(c, get_profile("v1.2.1"), None)
    assert hi == "standing" and c2.standing_fill and not c2.backfill_first_frame
    c3, hi = effective_contract(c2, get_profile("v1.2.1"), "current")
    assert hi == "current" and c3.backfill_first_frame and not c3.standing_fill
    c4, hi = effective_contract(c, get_profile("v1.2"), None)
    assert hi == "current" and not c4.standing_fill
    assert obs_spec(c2)["standing_fill"] is True


def test_deploy_yaml_history_init(tmp_path):
    p = tmp_path / "deploy.yaml"
    p.write_text(yaml.safe_dump({"history_init": "standing", "history_backfill_first_frame": True}), encoding="utf-8")
    c = Contract.from_deploy_yaml(p)
    assert c.standing_fill and not c.backfill_first_frame
    p.write_text(yaml.safe_dump({"history_init": "zeros"}), encoding="utf-8")
    c = Contract.from_deploy_yaml(p)
    assert not c.standing_fill and not c.backfill_first_frame
    p.write_text(yaml.safe_dump({"history_backfill_first_frame": False}), encoding="utf-8")
    c = Contract.from_deploy_yaml(p)
    assert not c.standing_fill and not c.backfill_first_frame
    p.write_text(yaml.safe_dump({"history_init": "bogus"}), encoding="utf-8")
    with pytest.raises(ValueError):
        Contract.from_deploy_yaml(p)
    # "deploy" mode honours the deploy.yaml's standing request
    p.write_text(yaml.safe_dump({"history_init": "standing"}), encoding="utf-8")
    c, hi = effective_contract(Contract.from_deploy_yaml(p), get_profile("v1.2.1"), "deploy")
    assert hi == "deploy" and c.standing_fill


def _cfg():
    from envsuite.config import load_config
    try:
        return load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")


def test_zero_policy_v121_run(tmp_path):
    _cfg()
    res = envsuite.evaluate("zero", scenarios=["stress_kp"], out_dir=tmp_path, video=False,
                            episodes=1, workers=1, plots="none", suite="v1.2.1")
    assert res["suite_version"] == "v1.2.1" and res["envsuite_version"] == envsuite.__version__
    assert res["manifest_sha256"] == envsuite.api.manifest_sha256("v1.2.1")
    assert res["suite_config"]["history_init"] == "standing"
    assert res["suite_config"]["command_limits"]["vx_max"] == 5.0
    assert "selection" in res and res["seeds"] == [0]


def test_schedule_driver_suite_lookup():
    from envsuite.mjlab_adapter import _suite_for
    assert _suite_for("dash_standing", None).version == "v1.2.2"
    assert _suite_for("dash_standing", None).command_limits().vx_max == 5.0
    assert _suite_for("dash_standing", "v1.2").command_limits().vx_max == 3.0
    # an env only in an older suite keeps that suite's defaults
    assert _suite_for("dash_100m", None).version == "v1.1"
    assert _suite_for("dash_100m", None).command_limits().vx_max == 3.0


# ---------------------------------------------------------------- unscored stress scenarios

from envsuite import ENV_IDS_V1_2, ENV_IDS_V1_2_1, UNSCORED_ENV_IDS  # noqa: E402
from envsuite.scenarios import get_env, suite_manifest  # noqa: E402
from envsuite.scenarios_v12 import (DROP_LIP_X, PASS_PATH_M, STAIR_RUN, STAIR_START_X,  # noqa: E402
                                    UNSCORED_STRESS)
from envsuite.selection import UNSCORED_COLUMNS, flat_row, selection, unscored_stress  # noqa: E402


def test_unscored_ids_and_manifest():
    assert UNSCORED_ENV_IDS == ("stress_stairs", "stress_drop")
    assert ENV_IDS_V1_2_1 == ENV_IDS_V1_2 + UNSCORED_ENV_IDS
    assert envsuite.list_scenarios("v1.2") == list(ENV_IDS_V1_2)          # v1.2 frozen
    m, m12 = suite_manifest("v1.2.1"), suite_manifest("v1.2")
    assert set(m["envs"]) == set(ENV_IDS_V1_2_1) and not set(UNSCORED_ENV_IDS) & set(m12["envs"])
    for k in ENV_IDS_V1_2:
        assert m["envs"][k] == m12["envs"][k]


@pytest.mark.parametrize("env_id", UNSCORED_ENV_IDS)
def test_unscored_specs(env_id):
    e = get_env(env_id)
    axis = env_id.split("_", 1)[1]
    assert e.group == "stress_unscored" and e.since == "v1.2.1"
    assert [t.meta["value"] for t in e.trials] == [v for v, _ in UNSCORED_STRESS[axis][2]]
    assert all(t.meta["unscored"] and t.meta["pass_path_m"] == PASS_PATH_M[axis] for t in e.trials)
    assert e.trials[0].meta["nominal"] and e.trials[0].meta["value"] == 0.0
    assert all(s.vx <= 2.0 + 1e-9 for t in e.trials for s in t.schedule)


def test_stairs_geometry():
    e = get_env("stress_stairs")
    for t in e.trials:
        rise, ter = t.meta["value"], t.terrain
        assert ter.height_at(0.0, 0.0) == pytest.approx(0.0)
        assert ter.height_at(STAIR_START_X + 0.5 * STAIR_RUN, 0.0) == pytest.approx(rise)
        assert ter.height_at(STAIR_START_X + 10.5 * STAIR_RUN, 0.0) == pytest.approx(11 * rise)


def test_drop_geometry():
    e = get_env("stress_drop")
    for t in e.trials:
        h, ter = t.meta["value"], t.terrain
        assert ter.height_at(0.0, 0.0) == pytest.approx(0.0)
        assert ter.height_at(DROP_LIP_X - 0.1, 0.0) == pytest.approx(0.0)
        assert ter.height_at(DROP_LIP_X + 0.5, 0.0) == pytest.approx(-h)
    hs = [t.meta["value"] for t in e.trials]
    assert 2.0 in hs and max(hs) == 2.0
    ins = {t.meta["value"]: t.meta["inside_training_range"] for t in e.trials}
    assert ins[0.05] and ins[0.10] and ins[2.0] is False


def _pt(trial, meta, surv=1, vx=1.0, path=5.0):
    return {"trial": trial, "meta": meta, "cmd": [vx, 0.0, 0.0], "survival": surv, "mean_vx_mps": vx,
            "rmse_vx": 0.2, "cot": 0.5, "path_length_m": path, "peak_tilt_deg": 5.0}


def _unscored_points():
    out = {}
    for env in UNSCORED_ENV_IDS:
        e = get_env(env)
        seeds = [[_pt(t.name, t.meta, surv=0 if t.meta["value"] >= 0.1 else 1,
                      path=0.3 if t.meta["value"] >= 0.1 else 12.0) for t in e.trials]]
        out[env] = seeds
    return out


def test_unscored_never_enter_selection():
    e = get_env("stress_kt")
    scored = {"stress_kt": [[_pt(t.name, t.meta) for t in e.trials]]}
    lim = {"vx_max": 5.0, "vy_max": 1.0, "wz_max": 1.5}
    a = selection(scored, lim, {}, {"stress_kt": 1.0})
    both = {**scored, **_unscored_points()}
    b = selection(both, lim, {}, {"stress_kt": 1.0, "stress_stairs": 99.0, "stress_drop": 99.0})
    ub = b.pop("unscored_stress")
    a.pop("unscored_stress", None)
    assert a == b                      # identical selection: gate, speeds, subscores, simple_sum ...
    assert set(ub) == set(UNSCORED_ENV_IDS)
    st = ub["stress_stairs"]
    assert st["pass"] is False and st["falls"] == 1 and st["max_value_passed"] == 0.08
    assert st["points"]["stairs_p0_00"]["pass"]
    row = flat_row({"selection": b | {"unscored_stress": ub}, "scenarios": {}, "aggregate": {}})
    for env in UNSCORED_ENV_IDS:
        assert f"s_{env}" not in row
        for f in UNSCORED_COLUMNS:
            assert f"{env}_{f}" in row


def test_unscored_pass_needs_progress():
    """Standing still survives but does not pass."""
    e = get_env("stress_drop")
    pts = {"stress_drop": [[_pt(t.name, t.meta, path=0.05) for t in e.trials]]}
    u = unscored_stress(pts)["stress_drop"]
    assert u["falls"] == 0 and u["pass"] is False and u["max_value_passed"] is None
    pts = {"stress_drop": [[_pt(t.name, t.meta, path=DROP_LIP_X + 2.0) for t in e.trials]]}
    assert unscored_stress(pts)["stress_drop"]["pass"] is True
