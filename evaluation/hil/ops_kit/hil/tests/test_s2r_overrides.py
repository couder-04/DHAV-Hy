import mujoco
import numpy as np
import pytest
from types import SimpleNamespace

import s2r

XML = """<mujoco><option timestep="0.0005"/><worldbody><geom type="plane" size="5 5 .1"/>
<body name="base" pos="0 0 .3"><freejoint/><geom type="box" size=".2 .1 .05" mass="10"/>
<body name="leg"><joint name="j0" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -.2" size=".02"/>
<body name="wheel" pos="0 0 -.2"><joint name="j1" type="hinge" axis="0 1 0"/><geom type="cylinder" size=".05 .02"/>
</body></body></body></worldbody><actuator><motor joint="j0"/><motor joint="j1"/></actuator></mujoco>"""
IDX = SimpleNamespace(base_id=1, dof_idx=[6, 7], act_idx=[0, 1])
RT = SimpleNamespace(kp=[20.0, 0.0], kd=[1.0, 0.5], per_joint_kind=["position", "velocity"])


def _episode(profile, seed=0, **ov):
    m = mujoco.MjModel.from_xml_string(XML)
    s = s2r.S2R(profile, seed)
    s.overrides = dict(ov)
    s.begin_episode(m, IDX, RT, 0.0, 0.0005, 40)
    return s, m


def test_override_replaces_one_value_and_keeps_the_rest():
    a, _ = _episode("organiser", 3)
    b, _ = _episode("organiser", 3, obs_delay_ms=7.5)
    assert b.P["obs_delay_ms"] == 7.5
    for k in a.P:
        if k == "obs_delay_ms":
            continue
        av, bv = a.P[k], b.P[k]
        if isinstance(av, str) or isinstance(bv, str):
            assert av == bv, k
            continue
        assert np.allclose(np.asarray(av, float), np.asarray(bv, float)), k


def test_leg_and_wheel_rows_hit_their_own_joints():
    s, m = _episode("organiser", 1, leg_damping=0.3, wheel_friction=0.05)
    assert s.P["extra_damping"][0] == pytest.approx(0.3)
    assert s.P["extra_friction"][1] == pytest.approx(0.05)


def test_unknown_key_is_an_error():
    with pytest.raises(KeyError, match="no such parameter"):
        _episode("organiser", 0, not_a_key=1.0)


def test_neutral_profile_has_no_sim_delays():
    s, _ = _episode("neutral", 0)
    for k in ("act_delay_ms", "act_jitter_ms", "obs_delay_ms", "obs_jitter_ms", "obs_dropout", "loop_jitter_ms"):
        assert float(np.max(np.asarray(s.P[k], float))) == 0.0, k
    assert "neutral" in s2r.PROFILES
