"""mjlab adapter: terrain compiles through mjlab's TerrainGenerator and matches
the reference terrain. Skipped when mjlab is not installed."""

import numpy as np
import pytest

pytest.importorskip("mjlab")

import mujoco  # noqa: E402

from envsuite import ENV_IDS  # noqa: E402
from envsuite import mjlab_adapter as ma  # noqa: E402
from envsuite.scenarios import get_env  # noqa: E402


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_adapter_terrain_matches(env_id):
    spec, gen = ma.compile_terrain_spec(env_id)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    env = get_env(env_id)
    o = gen.terrain_origins[0, 0]
    gid = np.zeros(1, np.int32)
    # small offset: mj_ray can slip through a height field exactly on a vertex
    # of a flat top (seen on the 25 deg plateau); that's a ray artefact, not terrain
    for x in np.linspace(0.0, (env.course_end or 10.0) - 1.0, 40) + 0.0123:
        for y in (0.0123, 0.37, -1.13):
            dist = mujoco.mj_ray(m, d, np.array([o[0] + x, o[1] + y, 5.0]), np.array([0, 0, -1.0]),
                                 None, 1, -1, gid)
            assert abs((5.0 - dist) - env.terrain.height_at(x, y)) < 5e-3


def test_adapter_friction_priority():
    for suite, pr in (("v1", 1), ("v1.1", 2), (None, 2)):
        spec, _ = ma.compile_terrain_spec("dash_100m_marble", suite)
        m = spec.compile()
        pri = {int(m.geom_priority[i]) for i in range(m.ngeom) if abs(m.geom_friction[i, 0] - 0.4) < 1e-9}
        assert pri == {pr}


def test_schedule_driver_rc_scaling():
    from envsuite.scenarios import resolve_trial
    from envsuite.suites import CommandLimits
    env = get_env("dash_100m")
    tr = resolve_trial(env, env.trials[0], CommandLimits(vx_max=2.0).scale())
    assert max(s.vx for s in tr.schedule) == 2.0
