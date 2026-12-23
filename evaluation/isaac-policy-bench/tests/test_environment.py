"""Real-life environment models (core/environment.py): terrain, surface field, air drag, mud, battery, thermal, and the wiring into
the episode loop and both backends. Everything here runs on the laptop (MuJoCo / usd-core); nothing needs Isaac Sim."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core import environment as E  # noqa: E402

FIELD = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
ENV_YAML = ROOT / "configs/environment.yaml"


def cfg(preset=None, **sets):
    return E.load_config(ENV_YAML, preset, sets)


def make(preset=None, **sets):
    return E.Environment(cfg(preset, **sets), FIELD)


# ----------------------------------------------------------------------------------------------- config
def test_everything_is_off_by_default_and_presets_turn_things_on():
    base = make()
    assert not base.any_enabled
    dry, wet = make("amateur_pitch_dry"), make("amateur_pitch_wet")
    assert dry.terrain is not None and dry.surface is not None and dry.air is not None and dry.mud is None
    assert wet.mud is None and wet.battery is not None and wet.thermal is not None


def test_bad_preset_or_key_is_an_error():
    with pytest.raises(KeyError):
        cfg("no_such_preset")
    with pytest.raises(KeyError):
        cfg(None, **{"air.nonsense": 1})
    with pytest.raises(KeyError):
        cfg(None, **{"nonsense.enabled": True})


def test_every_number_in_environment_yaml_parses_as_a_number():
    # PyYAML reads 4.0e6 (no sign in the exponent) as a string: a silent trap found while writing this
    def walk(node, path=""):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "presets":
                    continue
                walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif isinstance(node, str):
            raise AssertionError(f"{path} is a string: {node!r}")
    walk(yaml.safe_load(ENV_YAML.read_text()))


# ----------------------------------------------------------------------------------------------- terrain
def test_terrain_is_deterministic_and_seed_dependent():
    a, b = make("amateur_pitch_dry").terrain, make("amateur_pitch_dry").terrain
    c = E.Terrain(cfg("amateur_pitch_dry")["terrain"], make().extent, seed=99)
    assert np.array_equal(a.z, b.z) and not np.array_equal(a.z, c.z)


def test_terrain_is_uneven_but_a_football_pitch_not_a_mountain():
    T = make("amateur_pitch_dry").terrain
    assert 0.010 < np.std(T.z) < 0.040                     # centimetres, not decimetres
    assert T.z.max() - T.z.min() < 0.30
    dev = T.straightedge_deviation_m(3.0, "x", n=400)      # FIFA evenness test: 3 m straightedge
    assert 0.004 < np.median(dev) < 0.025                  # typical deviation about 1 cm
    assert np.percentile(dev, 95) > 0.010                  # and a worse-than-'excellent' tail (FIFA: >10 mm loses points)
    slope = np.degrees(np.arctan(np.hypot(T.dzdx, T.dzdy)))
    assert slope.max() < 12.0                              # no walls the wheels cannot climb


def test_terrain_lookup_matches_the_grid_and_normals_point_up():
    T = make("amateur_pitch_dry").terrain
    g = T.grid
    for j, i in ((10, 20), (100, 300), (g.ny - 1, g.nx - 1), (0, 0)):
        assert abs(float(T.height(g.xs[i], g.ys[j])) - T.z[j, i]) < 1e-9
    n = T.normal(np.array([-30.0, 0.0, 12.5]), np.array([5.0, 0.0, -20.0]))
    assert np.all(n[:, 2] > 0.95) and np.allclose(np.linalg.norm(n, axis=-1), 1.0)
    # a point between nodes is between its neighbours (bilinear)
    x, y = g.xs[50] + 0.5 * g.res, g.ys[60] + 0.5 * g.res
    h = float(T.height(x, y))
    nb = T.z[60:62, 50:52]
    assert nb.min() - 1e-9 <= h <= nb.max() + 1e-9


def test_terrain_off_means_flat():
    env = make()
    assert env.ground_z(10.0, 3.0) == 0.0 and np.allclose(env.ground_normal(1, 1), [0, 0, 1])


# ----------------------------------------------------------------------------------------------- surface
def test_friction_varies_continuously_and_stays_in_bounds():
    S = make("amateur_pitch_dry").surface
    xs = np.linspace(-50, 50, 400)
    mu = np.array([S.material_at(x, 0.0).static_friction for x in xs])
    c = cfg("amateur_pitch_dry")["surface"]
    assert mu.min() >= c["mu_min"] and mu.max() <= c["mu_max"]
    assert 0.03 < mu.std() < 0.15 and abs(mu.mean() - c["mu_dry"]) < 0.08
    assert np.abs(np.diff(mu)).max() < 0.06                # smooth: no jumps between 0.25 m neighbours
    assert S.material_at(0, 0).static_friction != S.material_at(30, 20).static_friction


def test_moisture_lowers_friction_and_raises_rolling_resistance_and_softness():
    dry = make("amateur_pitch_dry", **{"surface.mu_noise_rel": 0.0}).surface.material_at(0, 0)
    wet = make("amateur_pitch_dry", **{"surface.mu_noise_rel": 0.0, "surface.weather_moisture": 0.8}).surface.material_at(0, 0)
    assert wet.static_friction < dry.static_friction
    assert wet.rolling_resistance_m > dry.rolling_resistance_m
    assert wet.compliant_stiffness < dry.compliant_stiffness
    assert wet.sinkage_max_m > dry.sinkage_max_m


def test_fixed_mud_patch_is_mud_where_placed_and_only_there():
    env = make("amateur_pitch_wet", **{"mud.enabled": True, "surface.mud_patches.fixed": [[-14.0, 0.0, 3.5, 1.0]]})
    on = env.material_at(-14.0, 0.0)
    off = env.material_at(-2.0, 0.0)
    assert on.static_friction < 0.3 and on.viscous_drag > 10 and on.suction > 10 and on.compliant_stiffness < 3000
    assert off.viscous_drag == 0.0 and off.suction == 0.0 and off.static_friction > 0.4


def test_soil_damping_is_physical():
    m = make("amateur_pitch_dry").surface.material_at(0, 0)
    ratio = m.compliant_damping / (2.0 * math.sqrt(m.compliant_stiffness * 22.914 / 4.0))
    assert abs(ratio - 0.3) < 1e-6


# ----------------------------------------------------------------------------------------------- air
def test_air_drag_law():
    a = E.Air(cfg(None, **{"air.enabled": True})["air"])
    a.mean[:] = 0.0
    a.gust[:] = 0.0
    c = 0.5 * 1.225 * 1.05 * cfg()["air"]["frontal_area_m2"]
    f = a.force([6.0, 0.0, 0.0])
    assert np.allclose(f, [-c * 36.0, 0, 0], rtol=1e-6)
    assert np.allclose(a.force([12.0, 0, 0]), 4 * f, rtol=1e-6)               # quadratic
    assert np.allclose(a.force([0.0, 0, 0]), 0.0)
    a.mean[:] = [6.0, 0.0, 0.0]                                                 # moving with the wind: no drag
    assert np.allclose(a.force([6.0, 0, 0]), 0.0)
    a.mean[:] = [-3.0, 0.0, 0.0]                                                # headwind adds drag while running +x
    assert a.force([6.0, 0, 0])[0] < f[0]


def test_wind_gusts_have_the_configured_statistics_and_are_reproducible():
    a = E.Air(cfg(None, **{"air.enabled": True})["air"])
    a.reset(5)
    g = []
    for _ in range(20000):
        a.step(0.02)
        g.append(a.gust[0])
    assert abs(np.std(g) - 1.0) < 0.2
    b = E.Air(cfg(None, **{"air.enabled": True})["air"])
    b.reset(5)
    b.step(0.02)
    a.reset(5)
    a.step(0.02)
    assert np.allclose(a.wind, b.wind)
    a.reset(6)
    assert not np.allclose(a.mean, b.mean)


def test_frontal_area_estimate_is_in_a_sensible_range():
    c = yaml.safe_load(ENV_YAML.read_text())["air"]["frontal_area_m2"]
    assert 0.03 < c < 0.3     # body 0.20 x 0.11 m plus wheels and legs, at most 0.45 m wide x 0.45 m high


# ----------------------------------------------------------------------------------------------- slip friction
def test_slip_friction_curve():
    assert E.slip_friction_scale(0.0, 0.85, 0.15) == 1.0
    assert abs(E.slip_friction_scale(5.0, 0.85, 0.15) - 0.85) < 1e-6
    assert E.slip_friction_scale(0.1, 0.85, 0.15) > E.slip_friction_scale(0.4, 0.85, 0.15)
    assert abs(E.slip_ratio(10.0, 0.086, 0.86)) < 1e-9                             # rolling without slip
    assert E.slip_ratio(20.0, 0.086, 0.86) > 0.4                                # spinning
    assert abs(E.slip_ratio(0.0, 0.086, 0.0)) == 0.0


# ----------------------------------------------------------------------------------------------- mud
def test_mud_is_picked_up_in_mud_carried_out_and_thrown_off_with_spin():
    m = E.MudLoad(cfg()["mud"])
    for _ in range(500):                                                        # 10 s at 3 m/s in full mud
        m.step(0.02, [3.0] * 4, [35.0] * 4, [1.0] * 4)
    assert 0.05 < m.kg[0] <= 0.25
    carried = m.kg.copy()
    for _ in range(50):                                                         # roll slowly out on dry ground
        m.step(0.02, [0.1] * 4, [1.0] * 4, [0.0] * 4)
    assert m.kg[0] > 0.9 * carried[0]                                           # still carrying it
    for _ in range(500):                                                        # then spin on dry ground
        m.step(0.02, [3.0] * 4, [35.0] * 4, [0.0] * 4)
    assert m.kg[0] < 0.2 * carried[0]
    clean = E.MudLoad(cfg()["mud"])
    clean.step(1.0, [5.0] * 4, [40.0] * 4, [0.0] * 4)
    assert clean.kg.max() == 0.0


# ----------------------------------------------------------------------------------------------- battery and thermal
def test_battery_sags_under_load_and_with_discharge():
    b = E.Battery(cfg()["battery"])
    s0 = b.scale()
    b.step(0.02, 0.0, 0.0)
    idle = b.scale()
    b.step(0.02, 1500.0, 50.0)
    loaded = b.scale()
    assert loaded < idle <= s0 + 1e-9
    for _ in range(100000):                                                     # drain it
        b.step(0.02, 800.0, 20.0)
    assert b.scale() < idle and b.soc < 0.9


def test_motors_heat_and_derate():
    t = E.Thermal(cfg()["thermal"], 16)
    assert np.allclose(t.scale(), 1.0)
    loss = np.zeros(16)
    loss[2] = 40.0 * 20.0                                                       # 20 Nm on one joint: 16 W copper at c=0.04, scaled up to heat it
    for _ in range(int(900 / 0.02)):
        t.step(0.02, loss * 0.2)
    assert t.T[2] > 100.0 and t.scale()[2] < 1.0 and t.scale()[3] == 1.0 and t.scale().min() >= 0.5 - 1e-9


# ----------------------------------------------------------------------------------------------- MuJoCo backend + episode
@pytest.fixture(scope="module")
def sim_parts():
    from core import actuator, obs, scenarios
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    c = obs.Contract(robot)
    j = robot["joints"]
    lim = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"])
    return robot, run, c, lim, scenarios


def _backend(c, terrain=None):
    from core.mujoco_backend import MujocoBackend
    return MujocoBackend(str(ROOT / "assets/xmls/scene_flat.xml"), c.names, dt=0.001, default_pos=c.default, init_z=0.45,
                         contact="training", terrain=terrain)


def _episode(sim_parts, env, profile="ideal", cmd=2.0, seconds=4.0):
    pytest.importorskip("mujoco")
    from core import episode
    from core.policy import TorchPolicy
    robot, run, c, lim, scenarios = sim_parts
    if not (ROOT / run["policy"]["path"]).exists():
        pytest.skip("policy file not present")
    pol = TorchPolicy(str(ROOT / run["policy"]["path"]), "cpu")
    ep = {"scenario": "t", "label": "t", "vars": {}, "material": "baseline", "overrides": {}, "slope_deg": 0.0, "dash": False,
          "ground_models": {k: False for k in run["ground_models"]},
          "timeline": scenarios.compile_schedule([{"stand": 3.0}, {"cmd": [cmd, 0, 0], "dur": seconds}])}
    be = _backend(c, None if env is None else env.terrain)
    return episode.run_episode(be, pol, c, lim, ep, profile, 0, run, FIELD, env=env)


def test_mujoco_height_field_is_the_terrain(sim_parts):
    mujoco = pytest.importorskip("mujoco")
    env = make("amateur_pitch_dry")
    be = _backend(sim_parts[2], env.terrain)
    mujoco.mj_forward(be.m, be.d)
    rng = np.random.default_rng(1)
    for _ in range(30):
        x, y = rng.uniform(-55, 55), rng.uniform(-38, 38)
        d = mujoco.mj_ray(be.m, be.d, np.array([x, y, 5.0]), np.array([0, 0, -1.0]), None, 1, -1, np.zeros(1, dtype=np.int32))
        assert d > 0 and abs((5.0 - d) - float(env.terrain.height(x, y))) < 0.003


def test_disabled_environment_changes_nothing(sim_parts):
    pytest.importorskip("mujoco")
    base = _episode(sim_parts, None, "nominal", 2.0, 3.0)
    off = _episode(sim_parts, make(), "nominal", 2.0, 3.0)
    for k in base["log"]:
        if k == "compute_ms":
            continue
        assert np.array_equal(base["log"][k], off["log"][k]), k
    assert base["metrics"]["fell"] == off["metrics"]["fell"]


def test_robot_stands_and_walks_on_the_uneven_dry_pitch(sim_parts):
    pytest.importorskip("mujoco")
    r = _episode(sim_parts, make("amateur_pitch_dry"), "ideal", 2.0, 4.0)
    assert not r["metrics"]["fell"] and r["metrics"]["peak_vx"] > 1.0
    assert "environment" in r["metrics"] and r["metrics"]["environment"]["mu_wheel_min"] < r["metrics"]["environment"]["mu_wheel_mean"] + 1e-9
    log = r["log"]
    assert "env_ground_z" in log and np.std(log["env_ground_z"]) >= 0.0
    base_h = float(np.median(log["height"] - log["env_ground_z"]))
    assert 0.30 < base_h < 0.50                                                 # standing height above the local ground


def test_air_drag_slows_a_free_runner_in_the_backend(sim_parts):
    mujoco = pytest.importorskip("mujoco")
    robot, run, c, lim, scenarios = sim_parts
    be = _backend(c)
    be.reset((0.0, 0.0), 0.0, 0.6, 0.6, 0.0, 0.0, np.zeros(3))
    be.d.qvel[0] = 5.0
    be.d.qpos[2] = 3.0                                                          # in the air: only drag acts on the base's x velocity
    for _ in range(100):
        be.apply_wheel_wrench(np.zeros((4, 3)), np.zeros((4, 3)))
        be.apply_base_force(np.array([-40.0, 0.0, 0.0]))
        mujoco.mj_step(be.m, be.d)
    assert be.d.qvel[0] < 5.0 - 40.0 / be.mass * 0.1 * 0.9


# ----------------------------------------------------------------------------------------------- USD terrain
def test_terrain_usd_is_a_gap_free_collider_that_matches_the_terrain(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from core import field_usd
    env = make("amateur_pitch_wet")
    out = tmp_path / "f.usd"
    rep = field_usd.build_field(FIELD, out, texture_dir=tmp_path / "tex", use_mdl=False, env=env)
    st = Usd.Stage.Open(str(out))
    T = env.terrain
    assert rep["terrain"]["tiles"] > 50 and rep["terrain"]["tile_m"] <= 10.0 + 1e-9
    colliders = [p for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert colliders and all(str(p.GetPath()).startswith("/World/Field/Physics/Terrain") for p in colliders)
    assert not any(str(p.GetPath()).startswith("/World/Field/Physics/Ground") and p.HasAPI(UsdPhysics.CollisionAPI) for p in st.Traverse())
    field_usd.assert_visual_only(st)
    n_tri, seen = 0, {}
    for p in colliders:
        pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
        n_tri += len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get())
        assert np.allclose(pts[:, 2], T.height(pts[:, 0], pts[:, 1]), atol=1e-5)           # every vertex is ON the terrain
        for q in pts:
            seen.setdefault((round(q[0], 3), round(q[1], 3)), []).append(q[2])
    assert (T.grid.nx - 1) * (T.grid.ny - 1) * 2 == n_tri                                    # exact triangulation of the grid: no holes, no overlaps
    assert all(np.ptp(v) < 1e-5 for v in seen.values())                                      # shared tile edges agree exactly
    # PhysX segfaulted on collider meshes with per-face material subsets (found on the instance): colliders must have none,
    # the visible dry / wet / mud faces live on a separate visual copy with identical geometry
    assert not any(UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(p)) for p in colliders)
    vis = [p for p in st.Traverse() if str(p.GetPath()).startswith("/World/Field/Visual/Terrain/tile_") and p.IsA(UsdGeom.Mesh)]
    assert len(vis) == len(colliders) and not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in vis)
    names = {sub.GetPrim().GetName() for p in vis for sub in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(p))}
    assert "wet" in names                                                                    # the dew-wet preset has damper grass patches on the lane
    for pc in colliders[:5]:
        pv = st.GetPrimAtPath(str(pc.GetPath()).replace("/Physics/Terrain/", "/Visual/Terrain/"))
        assert np.allclose(np.array(UsdGeom.Mesh(pc).GetPointsAttr().Get()), np.array(UsdGeom.Mesh(pv).GetPointsAttr().Get()))
    # markings follow the ground: the dash lane's vertices sit just above the terrain
    lane = st.GetPrimAtPath("/World/Field/Visual/DashTrack/lane_0")
    lp = np.array(UsdGeom.Mesh(lane).GetPointsAttr().Get())
    d = lp[:, 2] - T.height(lp[:, 0], lp[:, 1])
    assert d.min() > 0.0 and d.max() < 0.02


def test_flat_field_is_unchanged_when_there_is_no_terrain(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    from core import field_usd
    field_usd.build_field(FIELD, tmp_path / "f.usd", texture_dir=tmp_path / "tex", use_mdl=False, env=make())
    st = Usd.Stage.Open(str(tmp_path / "f.usd"))
    cols = [str(p.GetPath()) for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert cols and all(c.startswith("/World/Field/Physics/Ground/rect_") for c in cols)


def test_mud_viscous_drag_is_capped_at_a_fraction_of_the_wheel_load():
    from core import ground
    v = np.array([9.0, 0.0, 0.0])
    assert np.linalg.norm(ground.viscous_drag_force(20.0, v)) == pytest.approx(180.0)                 # the old, absurd value
    f = ground.viscous_drag_force(20.0, v, 0.3 * 56.0)
    assert np.linalg.norm(f) == pytest.approx(0.3 * 56.0) and f[0] < 0 and f[1] == 0                   # same direction, capped
    assert np.allclose(ground.viscous_drag_force(20.0, [0.2, 0, 0], 16.8), [-4.0, 0, 0])                # slow: unchanged
    assert np.allclose(ground.viscous_drag_force(20.0, v, 0.0), 0.0)                                   # airborne wheel (load 0): no drag
    assert cfg()["mud"]["viscous_max_load_fraction"] <= 0.5


def test_mujoco_wheel_velocity_is_the_wheels_own_not_relative_to_the_robot_com(sim_parts):
    mujoco = pytest.importorskip("mujoco")
    c = sim_parts[2]
    be = _backend(c)
    be.reset((0.0, 0.0), 0.0, 0.6, 0.6, 0.0, 0.0, np.zeros(3))
    for _ in range(300):
        be.d.ctrl[:] = 0
        mujoco.mj_step(be.m, be.d)
    be.d.qvel[0] = 3.0
    be.d.qvel[be.vadr[3]] = 60.0                       # spin a wheel fast: the old reading picked up spin x lever arm
    mujoco.mj_forward(be.m, be.d)
    s0 = be.state()
    p0 = s0["wheel_pos"][0].copy()
    mujoco.mj_step(be.m, be.d)
    fd = (be.state()["wheel_pos"][0] - p0) / be.m.opt.timestep
    assert np.allclose(s0["wheel_vel"][0], fd, atol=0.25), (s0["wheel_vel"][0], fd)


# ----------------------------------------------------------------------------------------------- recording rule (post-roll)
def _dash_episode(sim_parts, profile, post):
    pytest.importorskip("mujoco")
    from core import episode
    from core.policy import TorchPolicy
    robot, run, c, lim, scenarios = sim_parts
    if not (ROOT / run["policy"]["path"]).exists():
        pytest.skip("policy file not present")
    ep = dict(scenarios.expand(run, FIELD, {"dash_100m"})[0], material="grass_dry")
    be = _backend(c)
    return episode.run_episode(be, TorchPolicy(str(ROOT / run["policy"]["path"]), "cpu"), c, lim, ep, profile, 0, run, FIELD, post_roll=post)


def test_recording_keeps_going_5_s_after_a_fall_and_the_metrics_are_unchanged(sim_parts):
    base = _dash_episode(sim_parts, "nominal", None)
    rec = _dash_episode(sim_parts, "nominal", lambda: True)
    assert base["metrics"]["fell"] and rec["metrics"]["fell"]
    assert 4.9 < rec["metrics"]["post_roll_s"] < 5.2 and rec["metrics"]["post_roll_reason"] == "after_fall"
    for k, v in base["metrics"].items():                              # frozen at the fall, as if it had not been recorded
        if k == "compute_ms":
            continue
        assert rec["metrics"][k] == v, k
    assert len(rec["log"]["t"]) > len(base["log"]["t"]) + 200


def test_recording_continues_after_the_finish_line_until_the_robot_is_at_rest(sim_parts):
    base = _dash_episode(sim_parts, "ideal", None)
    rec = _dash_episode(sim_parts, "ideal", lambda: True)
    m = rec["metrics"]
    assert m["finished_course"] and m["post_roll_reason"] == "stopped" and not m["fell_after_finish"]
    for k, v in base["metrics"].items():
        if k == "compute_ms":
            continue
        assert m[k] == v, k                                           # dash time etc. are those at the line
    L = rec["log"]
    i = int(L["post_start_idx"])
    assert np.hypot(*L["v_body"][-1, :2]) < 0.3 and np.hypot(*L["v_body"][i - 1, :2]) > 3.0   # was fast at the line, at rest at the end
    x_end_ground = FIELD["geometry"]["length_m"] / 2 + FIELD["geometry"]["margin_m"]
    assert L["x"][-1] < x_end_ground - 1.0                            # it stopped ON the ground, with room to spare


def test_ground_after_the_finish_line_is_long_enough_to_brake():
    dtk, g = FIELD["dash_track"], FIELD["geometry"]
    finish = dtk["x_start_m"] + dtk["length_m"]
    assert g["length_m"] / 2 + g["margin_m"] - finish >= 30.0         # the policy needs about 16 m from 8.6 m/s; the user wants no run-out limit


def test_goals_have_no_net_panel(tmp_path):
    """The net was a solid box that Isaac's renderer drew as an opaque wall (user: 'there is some wall after the 100 m dash')."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    from core import field_usd
    field_usd.build_field(FIELD, tmp_path / "f.usd", texture_dir=tmp_path / "tex", use_mdl=False, env=make())
    st = Usd.Stage.Open(str(tmp_path / "f.usd"))
    goals = [p for p in st.Traverse() if str(p.GetPath()).startswith("/World/Field/Visual/Goals/")]
    assert goals and not any(p.GetName().endswith("_net") for p in goals)
    for p in goals:                                                    # nothing in the goal is bigger than a thin bar or post in two directions
        if p.IsA(UsdGeom.Cube):
            sc = [abs(v) for v in UsdGeom.Xformable(p).GetLocalTransformation().ExtractRotationMatrix().GetRow(0)]
            m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            dims = sorted(np.array([np.linalg.norm(m.GetRow3(i)) for i in range(3)]))
            assert dims[1] < 0.2, (p.GetPath(), dims)                 # the two smaller dimensions of every bar are thin: no panels


def test_metrics_carry_drawn_parameters_and_fall_report(sim_parts):
    """Every episode records the drawn hardware values; a fall adds where/when it happened and the environment there."""
    env = make("amateur_pitch_wet")
    r = _episode(sim_parts, env, profile="one:strength=0.1", cmd=2.0, seconds=6.0)["metrics"]
    assert r["perturbation"]["strength_min_max"] == [0.1, 0.1] and r["perturbation"]["obs_delay_ms"] == 0.0
    assert r["fell"], "10 % motor strength should make the robot fall"
    fr = r["fall_report"]
    for k in ("t_s", "x_m", "y_m", "tilt_deg", "command_vx_vy_wz", "ground", "surface_at_fall", "wheel_mu_now", "mud_on_wheels_kg", "wind_mps_xyz"):
        assert k in fr, k
    assert 0.0 < fr["surface_at_fall"]["mu"] <= 1.0 and len(fr["wheel_mu_now"]) == 4
    ok = _episode(sim_parts, env, profile="ideal", cmd=1.0, seconds=2.0)["metrics"]
    assert "fall_report" not in ok or not ok["fell"]


def test_deformable_soil_rutting_and_reset():
    env = make("amateur_pitch_wet")
    assert env.soil is not None
    base_z = float(env.ground_z(0.0, 0.0))
    mat = env.material_at(0.0, 0.0)
    z_rut, dz_fresh = env.soil.step(0.2, [(0.0, 0.0)], [60.0], [mat], 0.054, 0.06)
    assert z_rut[0] > 0.0 and dz_fresh[0] > 0.0
    assert float(env.ground_z(0.0, 0.0)) < base_z
    env.reset(0)
    assert float(env.ground_z(0.0, 0.0)) == pytest.approx(base_z)


def test_indoor_marble_preset_is_flat_rigid_still_air():
    env = make("indoor_marble")
    assert env.terrain is None and env.soil is None and env.mud is None
    assert env.surface is not None and env.air is not None and env.slip is not None
    assert env.battery is not None and env.thermal is not None
    assert not env.ground_models()["compliant_contact"] and not env.ground_models()["sinkage"]
    assert np.allclose(env.air.wind, 0.0)
    mat = env.material_at(0.0, 0.0)
    assert mat.rolling_resistance_m == pytest.approx(0.0005)
    assert 0.50 < mat.static_friction < 0.85
