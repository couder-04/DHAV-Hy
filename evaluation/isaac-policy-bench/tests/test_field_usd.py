from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import field_usd  # noqa: E402

FIELD = yaml.safe_load((ROOT / "configs/field.yaml").read_text())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("field")
    cfg = {**FIELD, "zones": {**FIELD["zones"], "fixed": [{"rect": [-10, -5, 10, 5], "material": "mud"}]}}
    rep = field_usd.build_field(cfg, d / "usd" / "field.usd", texture_dir=d / "tex", use_mdl=False)
    return rep, Usd.Stage.Open(str(d / "usd" / "field.usd"))


def test_stage_basics(built):
    rep, st = built
    assert UsdGeom.GetStageUpAxis(st) == "Z" and UsdGeom.GetStageMetersPerUnit(st) == 1.0
    scene = st.GetPrimAtPath("/World/PhysicsScene")
    assert scene.IsValid() and st.GetPrimAtPath("/World/Lights/Sun").IsValid()
    assert scene.GetAttribute("physxScene:solverType").Get() == "TGS"
    assert scene.GetAttribute("physxScene:enableCCD").Get() is False


def test_dash_track_is_exactly_100_m_and_marked(built):
    rep, st = built
    assert rep["dash"]["length_m"] == pytest.approx(100.0)
    assert rep["dash"]["finish_x"] - rep["dash"]["start_x"] == pytest.approx(100.0)
    for name in ("lane_0", "lane_1", "start_line", "finish_0_0", "arch_banner"):
        assert st.GetPrimAtPath(f"/World/Field/Visual/DashTrack/{name}").IsValid(), name
    # the two lane lines span the full 100 m
    c = UsdGeom.Cube(st.GetPrimAtPath("/World/Field/Visual/DashTrack/lane_0"))
    ops = {op.GetOpName(): op.Get() for op in UsdGeom.Xformable(c.GetPrim()).GetOrderedXformOps()}
    assert ops["xformOp:scale"][0] == pytest.approx(100.0) and ops["xformOp:translate"][0] == pytest.approx(0.0)


def test_visual_prims_have_no_physics(built):
    _, st = built
    n_visual = 0
    for p in st.Traverse():
        if str(p.GetPath()).startswith("/World/Field/Visual"):
            n_visual += 1
            assert not p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI) and not p.HasAPI(UsdPhysics.MassAPI)
    assert n_visual > 100
    field_usd.assert_visual_only(st)


def test_colliders_tile_the_field_and_bind_materials(built):
    rep, st = built
    area, mats = 0.0, set()
    for p in st.GetPrimAtPath("/World/Field/Physics/Ground").GetChildren():
        assert p.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdGeom.Imageable(p).GetPurposeAttr().Get() == "guide"             # invisible
        sx, sy, sz = [op.Get() for op in UsdGeom.Xformable(p).GetOrderedXformOps() if op.GetOpName() == "xformOp:scale"][0]
        area += sx * sy
        top = [op.Get() for op in UsdGeom.Xformable(p).GetOrderedXformOps() if op.GetOpName() == "xformOp:translate"][0][2] + sz / 2
        assert top == pytest.approx(0.0)                                          # every collider top is flush at z = 0
        b = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
        mats.add(b.GetPath().name)
    ext = rep["field_extent_m"]
    assert area == pytest.approx((ext[1] - ext[0]) * (ext[3] - ext[2]))
    assert {"phys_base", "phys_mud"} <= mats


def test_physics_materials_carry_friction_and_rolling_metadata(built):
    _, st = built
    base = st.GetPrimAtPath("/World/Field/Looks/phys_base")
    api = UsdPhysics.MaterialAPI(base)
    assert api.GetStaticFrictionAttr().Get() == pytest.approx(0.6)
    mud = st.GetPrimAtPath("/World/Field/Looks/phys_mud")
    assert UsdPhysics.MaterialAPI(mud).GetStaticFrictionAttr().Get() == pytest.approx(0.25)
    assert mud.GetAttribute("isaac_eval:rolling_resistance_m").Get() == pytest.approx(0.0172)
    assert base.GetAttribute("physxMaterial:compliantContactStiffness").Get() == 0.0        # rigid until switched on


def test_pitch_markings_present(built):
    _, st = built
    for n in ("boundary_0", "boundary_4", "centre_circle_0", "centre_spot", "L_penalty_spot", "R_goal_0"):
        assert st.GetPrimAtPath(f"/World/Field/Visual/Lines/{n}").IsValid(), n


def test_instanced_blades_are_visual_only(tmp_path):
    cfg = {**FIELD, "visual": {**FIELD["visual"], "grass": {**FIELD["visual"]["grass"], "blades": {"enabled": True, "radius_m": 1.0,
                                                                                                    "density_per_m2": 100, "height_m": 0.04}}}}
    rep = field_usd.build_field(cfg, tmp_path / "usd" / "f.usd", texture_dir=tmp_path / "tex", use_mdl=False)
    st = Usd.Stage.Open(str(tmp_path / "usd" / "f.usd"))
    inst = UsdGeom.PointInstancer(st.GetPrimAtPath("/World/Field/Visual/GrassBlades"))
    assert rep["blades"] == 314 and len(inst.GetPositionsAttr().Get()) == 314
    for p in Usd.PrimRange(inst.GetPrim()):
        assert not p.HasAPI(UsdPhysics.CollisionAPI)


def test_ground_colliders_are_tiles_not_one_huge_box():
    """Regression: one 121 x 84 m ground box let the wheels tunnel through it in PhysX. Tiles must exactly cover the zone rects."""
    from core import field_usd
    rects = [(-60.5, -42.0, 60.5, 42.0, 0), (-10.0, -2.0, 10.0, 2.0, 1)]
    tiles = field_usd.tile_rects(rects, field_usd.MAX_COLLIDER_M)
    assert all(x1 - x0 <= field_usd.MAX_COLLIDER_M + 1e-9 and y1 - y0 <= field_usd.MAX_COLLIDER_M + 1e-9 for x0, y0, x1, y1, _ in tiles)
    for mi, (X0, Y0, X1, Y1, _) in enumerate(rects):
        area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, m in tiles if m == mi)
        assert abs(area - (X1 - X0) * (Y1 - Y0)) < 1e-6
    assert len(tiles) > 1
