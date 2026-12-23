import math

import mujoco
import numpy as np
import pytest

import organizer_parity as OP
import s2r_hil
import surfaces
import world_events as WE

BOX = """<mujoco><worldbody><geom name="floor" type="plane" size="5 5 .1"/><body name="base" pos="0 0 .5"><freejoint/>
<geom type="box" size=".2 .1 .05" mass="20"/><body name="drive_payload"><geom name="drive_payload_geom" type="box"
size=".10 .08 .05" mass="{m}"/></body></body><body name="wheel_fl" pos="1 0 .1"><geom name="wheel_fl" type="sphere"
size=".1"/></body></worldbody></mujoco>"""


def test_apply_payload_matches_mujoco_box_inertia():
    m = mujoco.MjModel.from_xml_string(BOX.format(m=0.001))
    ref = mujoco.MjModel.from_xml_string(BOX.format(m=10.0))
    info = WE.apply_payload(m, 10.0, (3.0, -2.0, 14.0))
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drive_payload")
    assert np.allclose(m.body_pos[b], [0.03, -0.02, 0.14]) and m.body_mass[b] == pytest.approx(10.0)
    assert np.allclose(m.body_inertia[b], ref.body_inertia[b], rtol=1e-6)
    assert info == {"kg": 10.0, "com_cm": [3.0, -2.0, 14.0]}


def test_payload_choice_order():
    draw = {"com_xy_cm": (4.0, -3.0), "com_z_cm": 14.0, "on": True}
    case_pl = [8.0, 0.0, 0.0, 14.0]
    # organiser draw when no case / no factor
    assert WE.payload_for_episode({}, draw, organiser_payload=True, case_payload=None) == (10.0, (4.0, -3.0, 14.0))
    assert WE.payload_for_episode({}, draw, organiser_payload=False, case_payload=None) is None
    # --with payload=… overrides case
    assert WE.payload_for_episode({"payload": [5, 1, 2, 10]}, draw, True, case_payload=case_pl) == (5.0, (1.0, 2.0, 10.0))
    # --without payload → events["payload"]=None clears draws ONLY; case payload stays
    assert WE.payload_for_episode({"payload": None}, draw, True, case_payload=case_pl) == (8.0, (0.0, 0.0, 14.0))
    # --without with no case → none
    assert WE.payload_for_episode({"payload": None}, draw, True, case_payload=None) is None


def test_pushes_choice_order():
    assert WE.pushes_for_episode({"push": None}, 3, 10.0, organiser=True, case_pushes=[]) == []
    p = WE.pushes_for_episode({"push": [180.0, 0.2]}, 3, 10.0, organiser=False, case_pushes=[])
    assert len(p) == 1 and abs(p[0][1][1]) == 180.0 and p[0][2] == 0.2 and 1.0 <= p[0][0] <= 8.0
    case = [(2.0, [0.0, 250.0, 0.0], 0.1)]
    # --without push keeps case pushes
    assert WE.pushes_for_episode({"push": None}, 3, 10.0, organiser=True, case_pushes=case) == case


def test_slope_heading_rotates_gravity():
    def g(**kw):
        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        OP.apply_slope_gravity(m, 10.0, **kw)
        return m.opt.gravity.copy()
    g0, gpi, ghalf = g(), g(heading_rad=math.pi), g(heading_rad=math.pi / 2)
    assert g0[0] < 0 and gpi[0] == pytest.approx(-g0[0]) and gpi[2] == pytest.approx(g0[2])
    assert ghalf[0] == pytest.approx(0.0, abs=1e-12) and ghalf[1] == pytest.approx(g0[0])


def test_mu_surface_sets_wheel_and_ground():
    m = mujoco.MjModel.from_xml_string(BOX.format(m=1.0))
    info = surfaces.apply_surface(m, "mu:0.3")
    assert info == {"surface": "mu:0.3", "mu": 0.3}
    for name in ("floor", "wheel_fl"):
        assert m.geom_friction[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name), 0] == pytest.approx(0.3)


def test_torque_dwell_longest_run_and_group():
    r = np.zeros((50, 16))
    r[10:18, 5] = 0.9
    r[30:33, 3] = 0.95
    names = ["fl_hip", "fl_thigh", "fl_calf", "fl_wheel"] * 4
    assert WE.torque_dwell(r, 0.02, names) == {"longest_s": 0.16, "joint": "fl_thigh", "group": "thigh",
                                              "frac": 0.8, "fail": True}


def test_world_argv_passes_noclip_and_track_flags():
    a = s2r_hil.world_argv("p.pt", {"track": 14, "secs": 10, "cmd": "0:3,0,0", "noclip": True}, 11.0, "organiser", 0, "")
    assert "--test-noclip" in a and "--extra-tracks" in a and "--terra" not in a
    b = s2r_hil.world_argv("p.pt", {"track": 27, "secs": 10, "cmd": "0:3,0"}, 11.0, "organiser", 0, "")
    assert "--terra" in b and "--test-noclip" not in b


def test_torque_fraction_is_over_the_larger_limit():
    """gate_score.py's rule. A wheel coasting at its no-load speed has ~0 N.m left on the driving side and the
    full 14 N.m on the braking side: 0.2 N.m there is 1.4 % of the motor, not 100 %."""
    tau = np.array([0.2, 14.0, -30.0, 0.0])
    lo = np.array([-14.0, -14.0, -38.0, 0.0])
    hi = np.array([0.2, 14.0, 38.0, 0.0])
    assert WE.torque_fraction(tau, lo, hi) == pytest.approx([0.2 / 14.0, 1.0, 30.0 / 38.0, 0.0])


def test_slope_grip_floor_raises_only_what_no_robot_can_stand_on():
    """25 deg needs mu >= 1.3 x tan(25 deg) = 0.606 (official hardware_filter); a patch below it is raised."""
    m = mujoco.MjModel.from_xml_string(BOX.format(m=1.0))
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    wheel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wheel_fl")
    m.geom_friction[floor, 0], m.geom_friction[wheel, 0] = 0.45, 0.9
    info = surfaces.slope_grip_floor(m, 25.0)
    need = 1.3 * math.tan(math.radians(25.0))
    assert info == {"mu_floor": round(need, 4), "raised": 1, "lowest_mu": 0.45}
    assert m.geom_friction[floor, 0] == pytest.approx(need) and m.geom_friction[wheel, 0] == pytest.approx(0.9)
    assert surfaces.slope_grip_floor(m, 0.0)["raised"] == 0          # flat ground is left alone
    assert surfaces.slope_grip_floor(m, -25.0)["raised"] == 0        # already at the floor; downhill is the same
