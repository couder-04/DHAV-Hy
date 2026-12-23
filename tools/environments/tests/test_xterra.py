"""xTerra farm scenarios (``scenarios_xterra``): hard_stop_flat and cross_slope_5deg.

They are builtins that belong to no frozen suite; farm_real and farm_speed reference them.
Same shape as tests/test_farms.py: digests pinned, farms load, farm_base untouched.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from envsuite import ENV_IDS, ENV_IDS_V1_2_2, ENV_IDS_XTERRA, suite_env_ids
from envsuite import farms as F
from envsuite.scenarios import get_env, is_builtin
from envsuite.terrain import cross_slope_hfield

MANIFEST = json.loads((Path(F.__file__).parent / "manifest_v1_2_2.json").read_text())
DIGESTS = {"hard_stop_flat": "441255469b634414", "cross_slope_5deg": "7e8e69c94d10f38f"}


def test_xterra_ids_are_builtins_after_every_suite_scenario():
    assert ENV_IDS_XTERRA == ("hard_stop_flat", "cross_slope_5deg")
    assert ENV_IDS[-len(ENV_IDS_XTERRA):] == ENV_IDS_XTERRA
    for name in ENV_IDS_XTERRA:
        assert is_builtin(name) and get_env(name).id == name and get_env(name).since == "farm"
        assert all(name not in suite_env_ids(s) for s in ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2"))


@pytest.mark.parametrize("name", ENV_IDS_XTERRA)
def test_digest_is_stable(name):
    assert get_env(name).digest() == DIGESTS[name]
    assert get_env.__wrapped__(name).digest() == DIGESTS[name]


@pytest.mark.parametrize("name", ENV_IDS_XTERRA)
def test_in_farm_real_and_farm_speed_but_not_farm_base(name):
    real, speed, base = F.load_farm("farm_real"), F.load_farm("farm_speed"), F.load_farm("farm_base")
    assert real.digests[name] == speed.digests[name] == DIGESTS[name]
    assert name not in base.envs and set(base.envs) == set(ENV_IDS_V1_2_2)


def test_hard_stop_is_one_flat_trial_that_steps_to_zero_from_3_mps():
    env = get_env("hard_stop_flat")
    assert env.command_mode == "absolute" and env.score_kind == "default" and env.dash is None
    assert env.course_end is None and not env.terrain.boxes and not env.terrain.hfields
    (trial,) = env.trials
    labels = [s.label for s in trial.schedule]
    assert labels == ["stand", "ramp 1.5", "cruise 3", "stop"]
    assert [s.duration for s in trial.schedule] == [1.0, 2.0, 4.0, 4.0] and trial.duration == 11.0
    cruise, stop = trial.schedule[2], trial.schedule[3]
    assert cruise.vx == 3.0 and (stop.vx, stop.vy, stop.wz) == (0.0, 0.0, 0.0)
    assert stop.settle == 0.0, "the stop is scored from the command step itself"
    assert not trial.pushes and trial.payload is None


def test_cross_slope_hfield_is_flat_at_the_start_tilted_5_deg_later_and_never_below_zero():
    hf = cross_slope_hfield(-2.0, 40.0, 3.0, 5.0)
    assert hf.heights.min() >= 0.0
    lift = 3.0 * math.tan(math.radians(5.0))
    # start pad: level across y, at the lift height
    assert hf.sample(0.0, -2.5) == pytest.approx(lift, abs=1e-9) == hf.sample(0.0, 2.5)
    # centre line never rises or falls
    assert all(hf.sample(x, 0.0) == pytest.approx(lift, abs=1e-9) for x in (-1.0, 1.0, 2.0, 10.0, 39.0))
    # full tilt: +y side high, low edge on the ground
    assert hf.sample(20.0, 2.0) - hf.sample(20.0, -2.0) == pytest.approx(4.0 * math.tan(math.radians(5.0)), abs=1e-9)
    assert hf.sample(20.0, -3.0) == pytest.approx(0.0, abs=1e-9)
    # seed-free determinism
    a, b = cross_slope_hfield(-2.0, 40.0, 3.0, 5.0), cross_slope_hfield(-2.0, 40.0, 3.0, 5.0)
    assert np.array_equal(a.heights, b.heights)
    assert cross_slope_hfield(-2.0, 40.0, 3.0, -5.0).sample(20.0, 3.0) == pytest.approx(0.0, abs=1e-9)


def test_cross_slope_scenario_cruises_2_mps_to_a_40_m_finish():
    env = get_env("cross_slope_5deg")
    assert env.course_end == 40.0 and env.half_width == 2.5 and env.command_mode == "absolute"
    assert env.trials[0].schedule[-1].vx == 2.0 and env.terrain.height_at(0.0, 0.0) == pytest.approx(3.0 * math.tan(math.radians(5.0)))


def test_the_four_reused_scenarios_in_farm_real_are_the_frozen_v1_1_ones():
    real = F.load_farm("farm_real")
    v11 = json.loads((Path(F.__file__).parent / "manifest_v1_1.json").read_text())["envs"]
    for name in ("steps_10cm", "low_friction", "lateral_shuffle", "stand_push_250n"):
        assert real.digests[name] == v11[name]
    assert real.envs["lateral_shuffle"].command_mode == "rc"
    assert real.envs["stand_push_250n"].score_kind == "stand" and len(real.envs["stand_push_250n"].trials[0].pushes) == 4
    assert all(s.vx == 0 for s in real.envs["stand_push_250n"].trials[0].schedule)
    assert real.digests["composite_60s"] == MANIFEST["envs"]["composite_60s"]


def test_a_farm_may_run_a_builtin_that_its_suite_does_not_list():
    from envsuite.run import env_allowed
    from envsuite.suites import get_profile
    v122 = get_profile("v1.2.2")
    for name in ("steps_10cm", "low_friction", "lateral_shuffle", "stand_push_250n", "hard_stop_flat", "cross_slope_5deg"):
        assert name not in v122.env_ids and env_allowed(name, v122), name      # farm_real references them
    assert env_allowed("stress_push", v122) and env_allowed("course_flat", v122)
    assert not env_allowed("flat_speed_sweep", v122)                           # v1 only, no farm has it
