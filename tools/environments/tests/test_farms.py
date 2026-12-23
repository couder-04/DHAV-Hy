"""Farms: folders of environments that load into the same specs the suite already runs."""
import json
from pathlib import Path

import pytest

from envsuite import ENV_IDS_V1_2_2, ENV_IDS_XTERRA
from envsuite import farms as F
from envsuite.scenarios import get_env, resolve_trial
from envsuite.sim import driver_yaw_rate

MANIFEST = json.loads((Path(F.__file__).parent / "manifest_v1_2_2.json").read_text())
MANIFEST_V11 = json.loads((Path(F.__file__).parent / "manifest_v1_1.json").read_text())
COURSES = ("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")


def test_the_three_farms_exist():
    assert F.list_farms() == ["farm_base", "farm_real", "farm_speed"]


def test_farm_base_is_exactly_v1_2_2():
    farm = F.load_farm("farm_base")
    assert set(farm.envs) == set(ENV_IDS_V1_2_2) and farm.release == 1 and farm.suite == "v1.2.2"
    assert farm.digests == MANIFEST["envs"]


def test_farm_speed_is_all_of_farm_base_plus_the_five_courses_and_the_xterra_scenarios():
    speed, base = F.load_farm("farm_speed"), F.load_farm("farm_base")
    assert set(speed.envs) == set(base.envs) | set(COURSES) | set(ENV_IDS_XTERRA)
    assert {k: speed.digests[k] for k in base.digests} == base.digests


def test_courses_run_at_full_stick_for_100_m_and_are_scored_as_dashes():
    speed = F.load_farm("farm_speed")
    for name in COURSES:
        env = speed.envs[name]
        assert env.command_mode == "rc" and env.score_kind == "dash" and env.dash.distance == 100.0
        assert env.trials[0].schedule[1].vx == 1.0


def test_bumps_cover_the_full_100_m_at_the_right_height():
    speed = F.load_farm("farm_speed")
    for name, height in (("course_bumps_5cm", 0.05), ("course_bumps_10cm", 0.10)):
        hf = speed.envs[name].terrain.hfields[0]
        assert hf.x0 <= 1.0 and hf.x1 >= 100.0
        assert hf.heights.max() == pytest.approx(height, abs=0.006) and hf.friction is not None


def test_each_course_has_its_own_ground():
    speed = F.load_farm("farm_speed")
    digests = {speed.envs[n].digest() for n in COURSES}
    assert len(digests) == len(COURSES)


def test_all_five_courses_have_the_simulated_driver_and_farm_base_has_none():
    speed, base = F.load_farm("farm_speed"), F.load_farm("farm_base")
    assert all(speed.envs[n].extra.get("driver") for n in COURSES)
    assert not any(e.extra.get("driver") for e in base.envs.values())


def test_driver_steers_back_to_the_centre_within_the_stick_limit():
    assert driver_yaw_rate(0.0, 0.0, 0.5) == 0.0
    assert driver_yaw_rate(1.0, 0.0, 1.0) < 0           # left of centre: turn right
    assert driver_yaw_rate(-1.0, 0.0, 1.0) > 0
    assert driver_yaw_rate(0.0, 0.2, 1.0) < 0           # heading left: turn right
    assert driver_yaw_rate(100.0, 3.0, 0.5) == pytest.approx(-0.5) or abs(driver_yaw_rate(100.0, 3.0, 0.5)) == 0.5
    assert abs(driver_yaw_rate(-2.0, -1.0, 0.25)) <= 0.25


def test_yaw_limit_reaches_a_driven_trial_only():
    speed = F.load_farm("farm_speed").envs["course_flat"]
    assert resolve_trial(speed, speed.trials[0], (3.5, 0.5, 0.7)).meta["wz_max"] == 0.7
    plain = get_env("dash_100m")
    assert "wz_max" not in resolve_trial(plain, plain.trials[0], (3.5, 0.5, 0.7)).meta


def test_grass_and_marble_keep_their_surfaces():
    speed = F.load_farm("farm_speed")
    assert speed.envs["course_grass"].terrain.plane_friction == 0.6
    assert speed.envs["course_marble"].terrain.plane_friction == 0.4


def test_new_names_are_found_by_get_env_so_worker_processes_can_run_them():
    assert get_env("course_flat").id == "course_flat"
    assert get_env("dash_standing").digest() == MANIFEST["envs"]["dash_standing"]
    with pytest.raises(KeyError):
        get_env("no_such_env")


def test_a_bad_field_names_the_file_and_field(tmp_path):
    env_dir = tmp_path / "farm_x" / "environments" / "e1"
    env_dir.mkdir(parents=True)
    (tmp_path / "farm_x" / "farm.yaml").write_text("name: farm_x\nsuite: v1.2.2\nrelease: 1\nscoring: s.md\n")
    (env_dir / "env.yaml").write_text("course: {bumpz_m: 0.05}\n")
    with pytest.raises(ValueError, match=r"e1.*env.yaml.*bumpz_m"):
        F.load_farm("farm_x", root=tmp_path)


def test_an_env_with_no_known_form_is_refused(tmp_path):
    env_dir = tmp_path / "farm_x" / "environments" / "e1"
    env_dir.mkdir(parents=True)
    (tmp_path / "farm_x" / "farm.yaml").write_text("name: farm_x\nsuite: v1.2.2\nrelease: 1\nscoring: s.md\n")
    (env_dir / "env.yaml").write_text("colour: red\n")
    with pytest.raises(ValueError, match="uses"):
        F.load_farm("farm_x", root=tmp_path)


def test_unknown_farm_lists_the_real_ones():
    with pytest.raises(ValueError, match="farm_base"):
        F.load_farm("farm_moon")


def test_farm_real_reuses_existing_scenarios_and_adds_no_new_physics():
    real = F.load_farm("farm_real")
    assert len(real.envs) == 24
    for name in ("stress_voltage", "stress_cmd_delay", "stress_payload_mass", "course_grass", "course_marble",
                 "steps_10cm", "low_friction", "lateral_shuffle", "stand_push_250n", "hard_stop_flat", "cross_slope_5deg"):
        assert name in real.envs
    # every environment is a copy, digest for digest, of one in the other farms or of a frozen v1 / v1.1
    # suite scenario, so no parameter was written for farm_real
    base, speed = F.load_farm("farm_base"), F.load_farm("farm_speed")
    for name, digest in real.digests.items():
        other = base.digests.get(name) or speed.digests.get(name) or MANIFEST_V11["envs"].get(name)
        assert other is not None, f"{name} is in neither farm_base, farm_speed nor suite v1.1"
        assert other == digest, f"{name} differs from the scenario it reuses"
