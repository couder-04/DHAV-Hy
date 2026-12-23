import numpy as np
import pytest

pytest.importorskip("mujoco")

from surfaces import SURFACES, apply_surface, ground_geom_ids, wheel_geom_ids  # noqa: E402

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 .1" friction="1.0 .005 .0001" priority="2"/>
    <body name="trunk" pos="0 0 .4">
      <freejoint/>
      <geom name="trunk_box" type="box" size=".2 .1 .05"/>
      <body name="wheel_fl" pos=".2 .1 0">
        <joint name="jfl" type="hinge" axis="0 1 0"/>
        <geom name="wheel_fl_geom" type="sphere" size=".08" friction="1.0 .005 .01"/>
      </body>
      <body name="wheel_fr" pos=".2 -.1 0">
        <joint name="jfr" type="hinge" axis="0 1 0"/>
        <geom name="wheel_fr_geom" type="sphere" size=".08" friction="1.0 .005 .01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _model():
    import mujoco
    return mujoco.MjModel.from_xml_string(XML)


def test_finds_the_wheels_and_the_ground():
    import mujoco
    m = _model()
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in wheel_geom_ids(m)}
    assert names == {"wheel_fl_geom", "wheel_fr_geom"}
    assert {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ground_geom_ids(m)} == {"floor"}


def test_none_leaves_the_model_untouched():
    m = _model()
    before = m.geom_friction.copy(), m.geom_solref.copy()
    assert apply_surface(m, "none") == {"surface": "none"}
    np.testing.assert_array_equal(m.geom_friction, before[0])
    np.testing.assert_array_equal(m.geom_solref, before[1])


@pytest.mark.parametrize("name", list(SURFACES))
def test_each_eval_day_surface_lands_in_its_own_band(name):
    m = _model()
    info = apply_surface(m, name, seed=0)
    S = SURFACES[name]
    assert S["mu"][0] <= info["mu"] <= S["mu"][1]
    assert S["roll"][0] <= info["rolling"] <= S["roll"][1]
    assert S["solref_tc"][0] <= info["solref_tc"] <= S["solref_tc"][1]
    w = wheel_geom_ids(m)
    g = ground_geom_ids(m)
    lo, hi = S["mu"]
    spread = 1.0 + 4.0 * S["patch_std"]
    for i in w + g:
        assert lo / spread <= m.geom_friction[i, 0] <= hi * spread
        assert m.geom_solref[i, 0] == pytest.approx(info["solref_tc"], abs=1e-5)
    for i in w:
        assert m.geom_friction[i, 2] <= S["roll"][1] * spread
    assert info["ground_geoms"] == 1 and info["wheel_geoms"] == 2


def test_marble_is_slick_and_hard_while_grass_grips_and_rolls_badly():
    mm, gm = _model(), _model()
    marble = apply_surface(mm, "wet_marble", seed=1)
    grass = apply_surface(gm, "grass", seed=1)
    assert marble["mu"] < grass["mu"]                     # wet marble is the slippery case
    assert marble["rolling"] < grass["rolling"]           # grass eats several times the rolling drag
    assert marble["solref_tc"] < grass["solref_tc"]       # marble is a hard contact, turf deflects


def test_grip_is_patchy_across_the_course_so_one_side_pulls():
    m = _model()
    info = apply_surface(m, "damp_grass", seed=2)
    fl, fr = wheel_geom_ids(m)
    assert m.geom_friction[fl, 0] != m.geom_friction[fr, 0]
    assert info["wheel_mu_spread"] > 0.0


def test_absolute_values_so_the_s2r_profile_scales_compose_on_top():
    m = _model()
    info = apply_surface(m, "marble", seed=0)
    g = ground_geom_ids(m)[0]
    for geom in ground_geom_ids(m) + wheel_geom_ids(m):   # second call must not stack
        m.geom_friction[geom, 0] *= 1.10                  # pretend s2r friction_scale ran
    again = apply_surface(m, "marble", seed=0)
    assert again["mu"] == info["mu"]
    assert m.geom_friction[g, 0] == pytest.approx(info["mu"], rel=1e-6, abs=4 * SURFACES["marble"]["patch_std"])
