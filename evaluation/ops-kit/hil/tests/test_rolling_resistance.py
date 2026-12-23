"""Rolling resistance is modelled once, and grass is a surface someone asked for.

The rig has two ways to slow the wheels down and they used to stack:

  1. dhav1w.xml gives every wheel collision geom condim 6 with friction="0.8 0.02 0.01". MuJoCo's third
     coefficient is rolling friction in metres (a torque limit per unit normal force), so the dimensionless
     equivalent is 0.01 / 0.086 = 0.116 - the evaluator's own grass CRR. sim2real_bench/s2r.py says as much
     and scales it per episode with rolling_scale.
  2. organizer_parity.apply_crr adds tau = -crr.R.N.tanh(w) per wheel, defaulting to the same 0.116.

Coasting down measures what the robot actually feels, so these tests measure rather than assert on constants.
Run the table directly with `python tests/test_rolling_resistance.py`.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

import organizer_parity as P  # noqa: E402
import surfaces  # noqa: E402

WHEEL_R = P.WHEEL_RADIUS
SAND_CRR = 0.20                 # soft sand starts about here; mown grass must sit well below it

XML = """
<mujoco>
  <option timestep="0.0005" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="200 20 .1" friction="1.0 .005 .0001"/>
    <body name="trunk" pos="0 0 {r}">
      <freejoint/>
      <geom name="trunk_box" type="box" size=".25 .15 .05" mass="25" contype="0" conaffinity="0"/>
      {wheels}
    </body>
  </worldbody>
</mujoco>
"""

_WHEEL = """
      <body name="{n}_wheel" pos="{x} {y} 0">
        <joint name="{n}_wheel_joint" type="hinge" axis="0 1 0" damping="0" armature="0.01"/>
        <geom name="{n}_wheel_collision" type="cylinder" size="0.086 0.027" quat="0.707107 0.707107 0 0"
              mass="1.0" priority="1" condim="6" friction="0.8 0.02 {roll}"/>
      </body>
"""


def _model(roll: float = 0.01):
    """A four-wheeled chassis carrying the robot's own wheel geoms. `roll` is what dhav1w.xml ships."""
    import mujoco
    wheels = "".join(_WHEEL.format(n=n, x=x, y=y, roll=roll) for n, x, y in
                     (("FL", 0.25, 0.15), ("FR", 0.25, -0.15), ("RL", -0.25, 0.15), ("RR", -0.25, -0.15)))
    return mujoco.MjModel.from_xml_string(XML.format(r=WHEEL_R, wheels=wheels))


def _wheel_dofadr(m) -> list[int]:
    import mujoco
    return [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_wheel_joint")])
            for n in ("FL", "FR", "RL", "RR")]


def coast_down(m, crr_extra: float = 0.0, v0: float = 2.5, secs: float = 30.0) -> float:
    """Launch at v0 and glide. Returns the effective CRR = -(dv/dt) / g over the 2.0 -> 1.0 m/s band."""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dofs = _wheel_dofadr(m)
    d.qvel[0] = v0
    for adr in dofs:
        d.qvel[adr] = v0 / WHEEL_R
    g = abs(float(m.opt.gravity[2]))
    dt = float(m.opt.timestep)
    t_hi = t_lo = None
    for i in range(int(secs / dt)):
        d.qfrc_applied[:] = 0.0
        if crr_extra > 0.0:
            P.apply_crr(m, d, mujoco, dofs, crr_extra, wheel_radius=WHEEL_R)
        mujoco.mj_step(m, d)
        v = float(d.qvel[0])
        if t_hi is None and v <= 2.0:
            t_hi = i * dt
        if t_hi is not None and v <= 1.0:
            t_lo = i * dt
            break
    if t_hi is None or t_lo is None:
        return 0.0                              # never slowed inside `secs`: no measurable rolling drag
    return 1.0 / (t_lo - t_hi) / g


# ------------------------------------------------------------------ the model already carries the evaluator CRR
def test_the_wheels_the_organisers_ship_already_roll_at_the_evaluator_crr():
    assert P.crr_from_model(_model()) == pytest.approx(P.CRR_EVAL, abs=0.002)
    assert P.crr_from_model(_model(roll=0.0)) == 0.0


def test_a_higher_priority_ground_geom_is_what_the_wheel_actually_rolls_on():
    """MuJoCo gives every contact parameter to the higher geom_priority; the bench's priority-2 ground wins."""
    m = _model()
    ground = surfaces.ground_geom_ids(m)[0]
    m.geom_priority[ground] = 2
    m.geom_friction[ground, 2] = 0.004
    assert P.crr_from_model(m) == pytest.approx(0.004 / WHEEL_R, abs=0.002)


def test_asking_for_the_evaluator_crr_adds_nothing_the_wheels_already_have():
    m = _model()
    budget = P.crr_budget(m, P.CRR_EVAL)
    assert budget["added"] == 0.0
    assert budget["total"] == pytest.approx(P.CRR_EVAL, abs=0.002)
    plain = coast_down(m)
    assert coast_down(m, budget["added"]) == pytest.approx(plain, rel=0.02)


def test_the_old_double_count_really_was_a_double_count():
    """Kept as the regression's own evidence: adding the full 0.116 on top doubles the measured drag."""
    m = _model()
    assert coast_down(m, P.CRR_EVAL) == pytest.approx(2.0 * coast_down(m), rel=0.05)


def test_a_model_with_no_rolling_friction_still_gets_the_whole_crr():
    bare = _model(roll=0.0)
    budget = P.crr_budget(bare, P.CRR_EVAL)
    assert budget["added"] == pytest.approx(P.CRR_EVAL)
    assert coast_down(bare, budget["added"]) == pytest.approx(coast_down(_model()), rel=0.10)


def test_asking_for_more_than_the_wheels_have_tops_up_to_what_was_asked():
    m = _model()
    budget = P.crr_budget(m, 0.232)
    assert budget["added"] == pytest.approx(0.232 - P.CRR_EVAL, abs=0.003)
    assert coast_down(m, budget["added"]) == pytest.approx(2.0 * coast_down(m), rel=0.05)


# ------------------------------------------------------------------------------------------------- grass
def test_grass_rolls_inside_the_organisers_own_crr_range():
    lo, hi = surfaces.SURFACES["grass"]["roll"]
    assert (lo / WHEEL_R, hi / WHEEL_R) == pytest.approx(P.CRR_RANGE, abs=0.002)


def test_grass_drags_like_grass_and_not_like_soft_sand():
    m = _model()
    info = surfaces.apply_surface(m, "grass", seed=0)
    measured = coast_down(m)
    assert measured < SAND_CRR, f"grass coasts down at {measured:.3f} (roll {info['rolling']}): that is sand"
    assert measured > coast_down(_apply(_model(), "marble")), "grass must still cost more than marble"


def test_damp_grass_is_the_worse_of_the_two_without_leaving_the_plausible_band():
    assert surfaces.SURFACES["damp_grass"]["roll"] > surfaces.SURFACES["grass"]["roll"]
    assert coast_down(_apply(_model(), "damp_grass", seed=2)) < SAND_CRR


def _apply(m, name, seed=0):
    surfaces.apply_surface(m, name, seed=seed)
    return m


# ------------------------------------------------------------------------- no profile turns a surface on by itself
def test_a_profile_never_puts_the_robot_on_grass_by_itself():
    for profile in ("organiser", "standard", "hard", "off"):
        assert surfaces.requested(None, profile=profile) == ("none", False)
        assert surfaces.requested("none", profile=profile) == ("none", False)


def test_organiser_grass_is_still_there_for_whoever_asks_for_it():
    assert surfaces.requested("organiser") == ("organiser", True)
    assert surfaces.requested("grass") == ("grass", False)
    assert surfaces.requested("wet_marble") == ("wet_marble", False)


def test_organiser_grass_lanes_still_land_on_flat_field_and_dash():
    m = _model()
    info = surfaces.apply_organiser_grass(m, seed=0)
    assert info["surface"] == "grass" and info["lanes_y"] == list(surfaces.ORGANISER_GRASS_Y)
    assert info["rolling"] / WHEEL_R <= P.CRR_RANGE[1] + 0.002


if __name__ == "__main__":
    rows = {"bare wheels (roll 0)": coast_down(_model(roll=0.0)),
            "dhav1w wheels (roll 0.01)": coast_down(_model()),
            "+ old unconditional crr 0.116": coast_down(_model(), P.CRR_EVAL),
            "+ crr budget 0.116": coast_down(_model(), P.crr_budget(_model(), P.CRR_EVAL)["added"])}
    for name in ("marble", "wet_marble", "grass", "damp_grass"):
        rows[name] = coast_down(_apply(_model(), name))
    for k, v in rows.items():
        print(f"{k:32s} effective Crr {v:.4f}")
