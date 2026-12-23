"""Hardware-readiness benchmark: helpers, range overrides, and a tiny end-to-end run."""
import json
from pathlib import Path

import numpy as np
import pytest

from envsuite import factors as F
from envsuite import real_bench as rb
from envsuite.config import AssetsNotFoundError, load_config


def test_halton_is_in_unit_cube_and_reproducible():
    a, b = rb.halton(32, 5, seed=1), rb.halton(32, 5, seed=1)
    assert np.array_equal(a, b)
    assert a.shape == (32, 5) and a.min() >= 0 and a.max() < 1
    assert abs(a.mean() - 0.5) < 0.05           # evenly spread
    assert not np.array_equal(a, rb.halton(32, 5, seed=2))


def test_halton_supports_more_factors_than_a_fixed_prime_list():
    pts = rb.halton(8, 60, seed=0)                       # 60 dimensions, far more than any fixed table
    assert pts.shape == (8, 60) and pts.min() >= 0 and pts.max() < 1
    assert rb.halton(4, len(F.modelled()), seed=0).shape == (4, len(F.modelled()))


def test_margin_counts_consecutive_passing_levels():
    lv = lambda rates: [{"level": i, "value": float(i + 1), "success_rate": r} for i, r in enumerate(rates)]
    assert rb.margin(lv([1, 1, 0.5, 1]))["passed_levels"] == 2     # a later pass does not count
    assert rb.margin(lv([0.2, 1, 1, 1]))["max_value"] is None
    m = rb.margin(lv([1, 1, 1, 1]))
    assert m["beyond_range"] and m["max_value"] == 4.0


def test_wilson_interval():
    lo, hi = rb.wilson(8, 10)
    assert 0.4 < lo < 0.8 < hi <= 1.0
    assert rb.wilson(0, 0) == (0.0, 1.0)


def test_point_to_case_maps_unit_cube_to_levels():
    facs = [f for f in F.modelled() if f.name in ("supply_voltage", "air_drag")]
    st0, rz0 = rb.point_to_case(facs, [0.0, 0.0], 2)
    assert st0.voltage == 1.0 and rz0.drag_coeff == 0.0           # u=0 -> nominal
    st1, rz1 = rb.point_to_case(facs, [1.0, 1.0], 2)
    assert st1.voltage == pytest.approx(0.75) and rz1.drag_coeff == pytest.approx(1.0)  # level index 2


def test_range_override_file(tmp_path):
    p = tmp_path / "r.yaml"
    p.write_text("cmd_delay_leg:\n  levels: [0.001, 0.002]\n  source: measured\n")
    f = next(x for x in F.load_factors(p) if x.name == "cmd_delay_leg")
    assert f.levels == (0.001, 0.002) and f.source == "measured"
    (tmp_path / "bad.yaml").write_text("not_a_factor:\n  levels: [1]\n")
    with pytest.raises(ValueError):
        F.load_factors(tmp_path / "bad.yaml")
    assert F.load_factors(Path(__file__).parent.parent / "ranges.example.yaml")


def test_gates():
    sw = {"nominal_rate": 1.0, "factors": {"a": {"margin": {"passed_levels": 1}},
                                           "b": {"margin": {"passed_levels": 4}}}}
    g = rb.evaluate_gates({"sweep": sw})
    assert g["margin"]["weak_factors"] == ["a"] and not g["overall"]
    sw["factors"]["a"]["margin"]["passed_levels"] = 2
    assert rb.evaluate_gates({"sweep": sw})["overall"]


def test_end_to_end_zero_policy_is_not_ready(tmp_path):
    try:
        load_config()
    except AssetsNotFoundError:
        pytest.skip("robot assets not configured")
    doc = rb.run_benchmark("zero", tmp_path, scenarios=("flat_cruise",), factor_names=["air_drag"],
                           n_combined=2, n_adversarial=4, quiet=True)
    assert (tmp_path / "report.html").is_file() and (tmp_path / "bench.json").is_file()
    assert doc["gates"]["overall"] is False            # a policy that never moves must not pass
    assert doc["gates"]["baseline"]["value"] == 0.0
    assert json.loads((tmp_path / "bench.json").read_text())["parity"]["finite"]


# ----------------------------------------------------------------------
# scenarios: every original environment, presets, stress composition
# ----------------------------------------------------------------------
from envsuite import ENV_IDS  # noqa: E402
from envsuite import bench_scenarios as bs  # noqa: E402
from envsuite.scenarios import Stress, get_env  # noqa: E402


def test_compose_stress_keeps_environment_stress():
    env = Stress(voltage=0.8, cmd_delay_leg_s=0.02)
    fac = Stress(voltage=0.5, kt=0.9, cmd_delay_leg_s=0.01)
    out = rb.compose_stress(env, fac)
    assert out.voltage == pytest.approx(0.4)                  # both set: multiplied
    assert out.cmd_delay_leg_s == pytest.approx(0.03)         # both set: delays add
    assert out.kt == pytest.approx(0.9)                       # only the factor sets it
    assert rb.compose_stress(env, Stress(kp_scale=0.7)).voltage == 0.8      # factor leaves it: env kept
    assert rb.compose_stress(None, fac) is fac and rb.compose_stress(env, None) is env


def test_presets_and_sampling():
    keys, notes = bs.expand_scenarios("default")
    assert keys == list(bs.SCENARIOS_DEFAULT) and not notes
    assert set(bs.SCENARIOS_QUICK) < set(bs.SCENARIOS_DEFAULT) < set(bs.SCENARIOS_CORE) < set(bs.SCENARIOS_FULL)
    keys, notes = bs.expand_scenarios(["cmd_sweep_flat"], max_trials=3)
    assert len(keys) == 3 and notes["cmd_sweep_flat"] == "sampled 3 of 41 trials"
    assert keys[0].endswith(get_env("cmd_sweep_flat").trials[0].name) and keys[-1].endswith(get_env("cmd_sweep_flat").trials[-1].name)
    assert len(bs.expand_scenarios(["cmd_sweep_flat"], max_trials=0)[0]) == 41          # all trials
    assert bs.expand_scenarios(["rough_10cm"])[0] == ["rough_10cm"]                      # single trial: plain id
    one = f"terrain_sweep_uneven:{get_env('terrain_sweep_uneven').trials[2].name}"
    assert bs.expand_scenarios([one])[0] == [one]


def test_dash_only_when_asked():
    assert not any(k.startswith("dash") for k in bs.expand_scenarios("full")[0])
    assert any(k.startswith("dash") for k in bs.expand_scenarios("full", include_dash=True)[0])
    assert "dash_standing" in bs.expand_scenarios(["dash_standing"])[0]                   # named explicitly: kept


def test_unknown_scenario_errors_helpfully():
    with pytest.raises(ValueError, match="preset"):
        bs.expand_scenarios(["nope"])
    with pytest.raises(ValueError, match="no trial"):
        bs.expand_scenarios(["rough_10cm:zzz"])


def test_commands_are_converted_to_absolute_units():
    lim = bs.default_limits()
    env, trial = bs.build_scenario("turn_at_speed:" + get_env("turn_at_speed").trials[0].name, lim, mrs=3.0)
    raw = get_env("turn_at_speed").trials[0]
    assert env.command_mode == "mrs"
    assert any(abs(a.vx - 3.0 * b.vx) < 1e-9 and b.vx != 0 for a, b in zip(trial.schedule, raw.schedule))
    rc = [e for e in ENV_IDS if get_env(e).command_mode == "rc"]
    if rc:
        env, trial = bs.build_scenario(rc[0], lim)
        raw = get_env(rc[0]).trials[0]
        assert any(abs(a.vx - lim.vx_max * b.vx) < 1e-9 and b.vx != 0 for a, b in zip(trial.schedule, raw.schedule))


def test_every_original_environment_resolves():
    keys = []
    for e in ENV_IDS:
        ks, _ = bs.expand_scenarios([e], max_trials=3)
        keys += ks
    assert len(ENV_IDS) >= 30 and len(keys) >= len(ENV_IDS)
    for k in keys:
        env, trial = bs.build_scenario(k)
        assert trial.duration > 0 and env.id


def test_scenarios_module_only_uses_the_upstream_suite():
    """bench_scenarios may import only the frozen suite modules, nothing else in the package."""
    import re
    imported = set(re.findall(r"^from \.(\w*) import", Path(bs.__file__).read_text(), flags=re.M))
    assert imported <= {"", "scenarios", "suites", "terrain"}, imported


def test_dry_run_needs_no_robot_and_runs_nothing():
    out = rb.run_benchmark("zero", "unused_dir", scenarios="default", dry_run=True, quiet=True, workers=4)
    p = out["plan"]
    assert p["scenarios"] == list(bs.SCENARIOS_DEFAULT) and p["total_cases"] > 0 and p["est_wall_min"] > 0
    assert not Path("unused_dir").exists()


def _short(trial, seconds=0.4):
    from dataclasses import replace
    return replace(trial, schedule=[replace(s, duration=min(s.duration, seconds), settle=0.0) for s in trial.schedule],
                   pushes=[], payload_attach_s=None)


@pytest.mark.parametrize("key", ["rough_10cm", "stress_voltage:@first", "turn_at_speed:@first", "terrain_sweep_uneven:@first",
                                 "payload_shift:@first", "dash_standing", "@rc"])
def test_short_run_on_every_kind_of_environment(key):
    """A few simulated seconds on each kind of environment, with a factor stress and a realism effect on top."""
    try:
        cfg = load_config()
    except AssetsNotFoundError:
        pytest.skip("robot assets not configured")
    from envsuite.contract import Contract
    from envsuite.policy import ZeroPolicy
    from envsuite.realism import Realism
    from envsuite.scenarios import trial_terrain
    from envsuite.sim import build_model, run_trial
    from envsuite.suites import get_profile
    if key == "@rc":
        rc = [e for e in ENV_IDS if get_env(e).command_mode == "rc"]
        if not rc:
            pytest.skip("no rc-mode environment in this registry")
        key = rc[0]
    if key.endswith(":@first"):
        env_id = key.split(":")[0]
        key = f"{env_id}:{get_env(env_id).trials[0].name}" if len(get_env(env_id).trials) > 1 else env_id
    env, trial = bs.build_scenario(key, bs.default_limits(), mrs=3.0)
    trial = _short(trial)
    stress = rb.compose_stress(trial.stress, Stress(cmd_delay_leg_s=0.01))
    from dataclasses import replace
    trial = replace(trial, stress=stress)
    prof = get_profile(None)
    m = build_model(cfg, env, trial.payload, offscreen=(64, 48), profile=prof, terrain=trial_terrain(env, trial))
    log = run_trial(m, env, trial, ZeroPolicy(Contract()), Contract(), profile=prof, rng_seed=1,
                    realism=Realism(cmd_jitter_s=0.005, drag_coeff=0.5))
    assert np.all(np.isfinite(log.arrays()["pos"])) and len(log.t) > 0


def test_history_start_and_layout_checks_exist_and_are_gated():
    assert callable(rb.history_start_check) and callable(rb.layout_check)
    assert rb.HISTORY_FILLS == ("current", "standing", "zeros")
    doc = {"sweep": {"nominal_rate": 1.0, "factors": {}, "nominal_scenario_ok": {}},
           "history_start": {"fills": {"current": {"pass": True}, "zeros": {"pass": False}}, "pass": False},
           "layout": {"layout_sensitive": True, "declared_in_deploy": None, "pass": False}}
    g = rb.evaluate_gates(doc)
    assert g["history_start"]["pass"] is False and g["history_layout"]["pass"] is False and g["overall"] is False
