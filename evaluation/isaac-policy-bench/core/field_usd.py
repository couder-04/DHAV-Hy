"""Authors the football field as a USD stage (needs `pxr`: Isaac Sim's own, or the `usd-core` pip package).

No Isaac Sim application is required, so this runs and is tested on the laptop. PhysX-specific attributes are written
as plain attributes with the names of the PhysX schema (`physxMaterial:*`); their names are marked VERIFY ON INSTANCE.

Layout of the authored stage:
    /World/PhysicsScene
    /World/Field                       (xform; run_policy.py tilts it for slope scenarios)
        /Physics/Ground/rect_N         invisible box colliders, tiled from the zone map, each bound to a physics material
        /Looks/phys_<material>         physics materials (static/dynamic friction, restitution, compliant contact)
        /Looks/phys_base               the material of the whole-field background; run_policy.py rewrites it per episode
        /Visual/...                    grass, lines, dash track, goals, stands. NO colliders, NO rigid bodies
    /World/Lights/{Sun,Dome}
Visual prims never take part in physics: build_field() asserts that nothing under /Visual has a physics API.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from . import ground

GROUND_THICKNESS = 1.0
# A single 121 x 84 m scaled box as the ground let the wheels tunnel through it in PhysX (robot sank 0.3 m and 'fell through the ground',
# found on the instance; the same policy stays up on the stock ground plane or on boxes of 4 m and 20 m). Ground colliders are tiles of
# at most this size, same material, same top surface at z = 0.
MAX_COLLIDER_M = 20.0
LINE_Z = 0.003
WHITE, BLACK, ORANGE = (0.95, 0.95, 0.95), (0.03, 0.03, 0.03), (1.0, 0.45, 0.05)


# ----------------------------------------------------------------------
# small authoring helpers
# ----------------------------------------------------------------------
def _xf(prim, translate=None, scale=None, rotate_z_deg=None):
    x = UsdGeom.Xformable(prim)
    if translate is not None:
        x.AddTranslateOp().Set(Gf.Vec3d(*translate))
    if rotate_z_deg:
        x.AddRotateZOp().Set(float(rotate_z_deg))
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*scale))


def tile_rects(rects, max_m):
    """Split every (x0, y0, x1, y1, material) rectangle into pieces no larger than max_m on a side (exactly covering it)."""
    out = []
    for x0, y0, x1, y1, mi in rects:
        nx, ny = max(1, math.ceil((x1 - x0) / max_m - 1e-9)), max(1, math.ceil((y1 - y0) / max_m - 1e-9))
        xs = [x0 + (x1 - x0) * i / nx for i in range(nx + 1)]
        ys = [y0 + (y1 - y0) * j / ny for j in range(ny + 1)]
        out += [(xs[i], ys[j], xs[i + 1], ys[j + 1], mi) for i in range(nx) for j in range(ny)]
    return out


def box(stage, path, center, size, color=None):
    """Axis-aligned box (UsdGeom.Cube scaled). Visual unless the caller adds a collision API."""
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    _xf(c.GetPrim(), center, size)
    if color is not None:
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return c.GetPrim()


_DRAPE = {"terrain": None}          # set by build_field while authoring on uneven ground: markings follow the surface


def _mesh_from_grid(stage, path, X, Y, Z, color=None):
    """Triangle mesh over a (ny, nx) point grid (visual only)."""
    ny, nx = X.shape
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in zip(X.ravel(), Y.ravel(), Z.ravel())]))
    idx = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            idx += [a, b, c, a, c, d]
    m.CreateFaceVertexCountsAttr([3] * (len(idx) // 3))
    m.CreateFaceVertexIndicesAttr(idx)
    m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * (nx * ny)))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if color is not None:
        m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return m.GetPrim()


def flat_rect(stage, path, x0, y0, x1, y1, color, z=LINE_Z, t=0.002):
    if _DRAPE["terrain"] is not None:
        T = _DRAPE["terrain"]
        nx, ny = max(1, math.ceil(abs(x1 - x0) / 0.25)), max(1, math.ceil(abs(y1 - y0) / 0.25))
        X, Y = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1))
        return _mesh_from_grid(stage, path, X, Y, T.height(X, Y) + z + 0.001, color)
    return box(stage, path, ((x0 + x1) / 2, (y0 + y1) / 2, z), (abs(x1 - x0), abs(y1 - y0), t), color)


def line(stage, path, p0, p1, width, color):
    """Marking line from p0 to p1 (x, y), as a thin rotated box."""
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    if _DRAPE["terrain"] is not None:
        T = _DRAPE["terrain"]
        n = max(1, math.ceil(L / 0.25))
        t = np.linspace(0.0, 1.0, n + 1)
        cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        nx_, ny_ = -(y1 - y0) / max(L, 1e-9), (x1 - x0) / max(L, 1e-9)
        X = np.stack([cx - nx_ * width / 2, cx + nx_ * width / 2])
        Y = np.stack([cy - ny_ * width / 2, cy + ny_ * width / 2])
        return _mesh_from_grid(stage, path, X, Y, T.height(X, Y) + LINE_Z + 0.001, color)
    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr(1.0)
    prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    _xf(prim.GetPrim(), ((x0 + x1) / 2, (y0 + y1) / 2, LINE_Z), (L, width, 0.002), math.degrees(math.atan2(y1 - y0, x1 - x0)))
    return prim.GetPrim()


def arc(stage, path, cx, cy, r, a0, a1, width, color, n=36):
    pts = [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    for i in range(n):
        line(stage, f"{path}_{i}", pts[i], pts[i + 1], width, color)


def terrain_tiles(stage, root: str, terrain, surface, phys_material, vis_materials: dict, st_tile_m: float, tile_cells: int = 40,
                  visual_root: str = "/World/Field/Visual/Terrain") -> dict:
    """The uneven ground as triangle-mesh tiles of tile_cells x tile_cells grid cells (default 10 m), sharing edge vertices exactly.

    TWO meshes per tile with identical geometry:
      * the COLLIDER under `root` (static triangle mesh, ONE physics material, invisible), and
      * a VISUAL copy under `visual_root` (no physics) whose faces are coloured dry / wet / mud from the surface field via GeomSubsets.
    They are separate because PhysX segfaulted (libomni.physx.plugin.so, found on the instance) as soon as a wheel touched a
    collider mesh that carried per-face material subsets. Friction and softness vary through the wheel materials instead."""
    g = terrain.grid
    UsdGeom.Scope.Define(stage, root)
    UsdGeom.Scope.Define(stage, visual_root)
    n_tiles, n_tris = 0, 0
    ixs = list(range(0, g.nx - 1, tile_cells)) + [g.nx - 1]
    iys = list(range(0, g.ny - 1, tile_cells)) + [g.ny - 1]
    for a_ in range(len(ixs) - 1):
        for b_ in range(len(iys) - 1):
            i0, i1, j0, j1 = ixs[a_], ixs[a_ + 1], iys[b_], iys[b_ + 1]
            X, Y = np.meshgrid(g.xs[i0:i1 + 1], g.ys[j0:j1 + 1])
            Z = terrain.z[j0:j1 + 1, i0:i1 + 1]
            ny, nx = X.shape
            pts = Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in zip(X.ravel(), Y.ravel(), Z.ravel())])
            idx, cls = [], []
            for j in range(ny - 1):
                for i in range(nx - 1):
                    v00, v10, v11, v01 = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
                    idx += [v00, v10, v11, v00, v11, v01]
                    if surface is not None:
                        w, mud, _ = surface.sample(float(X[j, i] + X[j, i + 1]) / 2, float(Y[j, i] + Y[j + 1, i]) / 2)
                        c = 2 if mud > 0.5 else (1 if w > 0.5 else 0)
                    else:
                        c = 0
                    cls += [c, c]
            counts = [3] * (len(idx) // 3)
            # ---- collider: plain mesh, one physics material, not drawn
            col = UsdGeom.Mesh.Define(stage, f"{root}/tile_{a_}_{b_}")
            col.CreatePointsAttr(pts)
            col.CreateFaceVertexCountsAttr(counts)
            col.CreateFaceVertexIndicesAttr(idx)
            UsdGeom.Imageable(col.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(col.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("none")        # exact static triangle mesh
            UsdShade.MaterialBindingAPI.Apply(col.GetPrim()).Bind(phys_material, UsdShade.Tokens.weakerThanDescendants, "physics")
            # ---- visual copy: smooth normals, texture coordinates, dry / wet / mud faces
            vis = UsdGeom.Mesh.Define(stage, f"{visual_root}/tile_{a_}_{b_}")
            vis.CreatePointsAttr(pts)
            vis.CreateFaceVertexCountsAttr(counts)
            vis.CreateFaceVertexIndicesAttr(idx)
            nrm = terrain.normal(X.ravel(), Y.ravel())
            vis.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n_)) for n_ in nrm]))
            vis.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            st = UsdGeom.PrimvarsAPI(vis).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray([Gf.Vec2f(float(x) / st_tile_m, float(y) / st_tile_m) for x, y in zip(X.ravel(), Y.ravel())]))
            UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(vis_materials[0])
            cls_a = np.asarray(cls)
            if cls_a.max() > 0:
                UsdGeom.Subset.SetFamilyType(vis, "materialBind", UsdGeom.Tokens.partition)
                for c, nm in ((0, "dry"), (1, "wet"), (2, "mud")):
                    face_ids = np.nonzero(cls_a == c)[0]
                    if len(face_ids):
                        sub = UsdGeom.Subset.CreateGeomSubset(vis, nm, UsdGeom.Tokens.face, Vt.IntArray([int(f) for f in face_ids]), "materialBind")
                        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(vis_materials[c])
            n_tiles += 1
            n_tris += len(idx) // 3
    return {"tiles": n_tiles, "triangles": n_tris, "tile_m": tile_cells * g.res, "grid": [g.nx, g.ny], "res_m": g.res}


def physx_attr(prim, name, value, vtype):
    """Author a PhysX schema attribute by name (works without PhysxSchema; names VERIFY ON INSTANCE)."""
    prim.CreateAttribute(name, vtype, custom=False).Set(value)


def make_physics_material(stage, path, mat: ground.Material, compliant: bool = True):
    m = UsdShade.Material.Define(stage, path)
    prim = m.GetPrim()
    api = UsdPhysics.MaterialAPI.Apply(prim)
    api.CreateStaticFrictionAttr(float(mat.static_friction))
    api.CreateDynamicFrictionAttr(float(mat.dyn))
    api.CreateRestitutionAttr(float(mat.restitution))
    prim.AddAppliedSchema("PhysxMaterialAPI")                                        # VERIFY ON INSTANCE
    physx_attr(prim, "physxMaterial:frictionCombineMode", "multiply", Sdf.ValueTypeNames.Token)        # VERIFY ON INSTANCE
    physx_attr(prim, "physxMaterial:restitutionCombineMode", "min", Sdf.ValueTypeNames.Token)          # VERIFY ON INSTANCE
    # compliant contact stays at 0 (rigid) until run_policy.py switches it on from run.yaml ground_models
    physx_attr(prim, "physxMaterial:compliantContactStiffness", 0.0, Sdf.ValueTypeNames.Float)         # VERIFY ON INSTANCE
    physx_attr(prim, "physxMaterial:compliantContactDamping", 0.0, Sdf.ValueTypeNames.Float)           # VERIFY ON INSTANCE
    prim.CreateAttribute("isaac_eval:material", Sdf.ValueTypeNames.String).Set(mat.name)
    prim.CreateAttribute("isaac_eval:compliant_stiffness", Sdf.ValueTypeNames.Float).Set(float(mat.compliant_stiffness))
    prim.CreateAttribute("isaac_eval:compliant_damping", Sdf.ValueTypeNames.Float).Set(float(mat.compliant_damping))
    prim.CreateAttribute("isaac_eval:rolling_resistance_m", Sdf.ValueTypeNames.Float).Set(float(mat.rolling_resistance_m))
    return m


# ----------------------------------------------------------------------
# textures (procedural PBR-ish grass; used when no NVIDIA MDL grass is found)
# ----------------------------------------------------------------------
def make_grass_textures(out_dir: Path, variant: str, stripe_m: float, size: int = 2048, seed: int = 0) -> dict:
    """Tileable albedo + normal map of a 2*stripe_m x 2*stripe_m metre tile: two mowing-stripe shades along x, blade
    noise on top. Wet variant: darker and smoother. Returns file paths."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dry, wet = ((0.26, 0.45, 0.14), (0.20, 0.38, 0.12)), ((0.13, 0.30, 0.10), (0.10, 0.26, 0.09))
    a, b = (wet if variant == "wet" else dry)
    u = np.linspace(0, 1, size, endpoint=False)
    stripe = (u[None, :] >= 0.5).astype(np.float32) * np.ones((size, 1), np.float32)       # stripes vary along x (u)
    base = np.where(stripe[..., None] > 0, np.array(b), np.array(a)).astype(np.float32)
    fine = rng.normal(0, 1, (size, size)).astype(np.float32)
    # blade-scale noise: blur by box filter via cumulative sums, then add two octaves
    def blur(x, k):
        c = np.cumsum(np.pad(x, ((k, k), (k, k)), mode="wrap"), 0)
        c = np.cumsum(c, 1)
        return (c[2 * k:, 2 * k:] - c[:-2 * k, 2 * k:] - c[2 * k:, :-2 * k] + c[:-2 * k, :-2 * k])[:size, :size] / (4 * k * k)
    n = 0.6 * fine + 0.8 * blur(fine, 2) + 1.2 * blur(fine, 8)
    n = (n - n.mean()) / (n.std() + 1e-6)
    albedo = np.clip(base * (1.0 + 0.12 * n[..., None]), 0, 1)
    gy, gx = np.gradient(n)
    normal = np.stack([-gx * 0.6, -gy * 0.6, np.ones_like(n)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    paths = {"albedo": out_dir / f"grass_{variant}_albedo.png", "normal": out_dir / f"grass_{variant}_normal.png"}
    Image.fromarray((albedo * 255).astype(np.uint8)).save(paths["albedo"])
    Image.fromarray(((normal * 0.5 + 0.5) * 255).astype(np.uint8)).save(paths["normal"])
    return {k: str(v) for k, v in paths.items()}


def make_marble_textures(out_dir: Path, size: int = 1024, seed: int = 0) -> dict:
    """Tileable polished white-ivory marble tile albedo + grout-bevel normal map (2x2 tiles per UV unit)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    u = np.linspace(0, 1, size, endpoint=False)
    uu, vv = np.meshgrid(u, u)
    # Multi-octave smooth periodic noise via trigonometric modes for seamless veins
    n = np.zeros((size, size), dtype=np.float32)
    for freq, amp in ((1, 0.55), (2, 0.30), (4, 0.18), (8, 0.10)):
        for _ in range(3):
            kx = rng.choice([-freq, freq])
            ky = rng.choice([-freq, freq])
            ph = rng.uniform(0, 2 * math.pi)
            n += amp * np.sin(2 * math.pi * (kx * uu + ky * vv) + ph)
    n = (n - n.mean()) / (n.std() + 1e-6)
    vein = np.exp(-np.abs(np.sin(2 * math.pi * (1.0 * uu + 1.0 * vv) + 1.3 * n)) / 0.12)
    vein2 = np.exp(-np.abs(np.sin(2 * math.pi * (2.0 * uu - 1.0 * vv) + 1.8 * n)) / 0.08)
    # 2x2 tile grid with subtle per-tile tone variation and crisp grout seams
    tx = (uu * 2.0).astype(int) % 2
    ty = (vv * 2.0).astype(int) % 2
    tile_tint = np.where((tx ^ ty) == 0, 1.0, 0.97)[..., None]
    base = np.array([0.91, 0.90, 0.87], dtype=np.float32) * tile_tint
    vein_col = np.array([0.58, 0.60, 0.63], dtype=np.float32)
    w = np.clip(0.42 * vein + 0.25 * vein2, 0.0, 0.65)[..., None]
    albedo = base * (1.0 - w) + vein_col * w
    fx, fy = (uu * 2.0) % 1.0, (vv * 2.0) % 1.0
    grout = (fx < 0.012) | (fx > 0.988) | (fy < 0.012) | (fy > 0.988)
    albedo = np.where(grout[..., None], np.array([0.55, 0.55, 0.56], dtype=np.float32), albedo)
    albedo = np.clip(albedo, 0.0, 1.0)
    h = np.where(grout, -0.35, 0.0).astype(np.float32)
    gy, gx = np.gradient(h)
    normal = np.stack([-gx * 0.4, -gy * 0.4, np.ones_like(h)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    paths = {"albedo": out_dir / "marble_albedo.png", "normal": out_dir / "marble_normal.png"}
    Image.fromarray((albedo * 255).astype(np.uint8)).save(paths["albedo"])
    Image.fromarray(((normal * 0.5 + 0.5) * 255).astype(np.uint8)).save(paths["normal"])
    return {k: str(v) for k, v in paths.items()}


def find_mdl_grass() -> str | None:
    """Look for an NVIDIA-provided grass MDL inside the Isaac Sim container. None if not found (VERIFY ON INSTANCE)."""
    for root in ("/isaac-sim", "/root/.local/share/ov", "/opt/nvidia"):
        hits = glob.glob(f"{root}/**/*[Gg]rass*.mdl", recursive=True)
        if hits:
            return sorted(hits)[0]
    return None


def find_hdri() -> str | None:
    for root in ("/isaac-sim", "/root/.local/share/ov"):
        for pat in ("*.hdr", "*.exr"):
            hits = [h for h in glob.glob(f"{root}/**/{pat}", recursive=True) if "sky" in h.lower() or "hdri" in h.lower()]
            if hits:
                return sorted(hits)[0]
    return None


def preview_material(stage, path, albedo_png=None, normal_png=None, color=(0.3, 0.5, 0.2), roughness=0.9, uv_scale=1.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    st = UsdShade.Shader.Define(stage, f"{path}/st")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    def tex(name, file, srgb):
        t = UsdShade.Shader.Define(stage, f"{path}/{name}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if srgb else "raw")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        return t
    if albedo_png:
        t = tex("albedo", albedo_png, True)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    if normal_png:
        t = tex("normal", normal_png, False)
        sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(t.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def mdl_material(stage, path, mdl_file, sub_identifier):
    """Material from an MDL file (VERIFY ON INSTANCE: output name and sub-identifier)."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.SetSourceAsset(Sdf.AssetPath(mdl_file), "mdl")
    sh.SetSourceAssetSubIdentifier(sub_identifier, "mdl")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def add_blades(stage, path: str, centre_xy, radius_m: float, density_per_m2: float, height_m: float, seed: int = 0) -> int:
    """Optional instanced grass blades (UsdGeom.PointInstancer of one thin cone), scattered in a disc around
    `centre_xy`. VISUAL ONLY: no collision API. Static (they do not bend); meant for close-up recordings near the start.
    Returns the number of instances."""
    rng = np.random.default_rng(seed)
    n = int(density_per_m2 * math.pi * radius_m ** 2)
    r = radius_m * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * math.pi
    pos = np.stack([centre_xy[0] + r * np.cos(a), centre_xy[1] + r * np.sin(a), np.full(n, height_m / 2)], 1)
    inst = UsdGeom.PointInstancer.Define(stage, path)
    proto_root = f"{path}/Prototypes"
    UsdGeom.Scope.Define(stage, proto_root)
    blade = UsdGeom.Cone.Define(stage, f"{proto_root}/blade")
    blade.CreateRadiusAttr(0.004)
    blade.CreateHeightAttr(height_m)
    blade.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.42, 0.12)])
    inst.CreatePrototypesRel().SetTargets([blade.GetPath()])
    inst.CreateProtoIndicesAttr(Vt.IntArray([0] * n))
    inst.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pos]))
    inst.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(*s) for s in np.stack([np.ones(n), np.ones(n), rng.uniform(0.7, 1.3, n)], 1)]))
    return n


# ----------------------------------------------------------------------
# the field
# ----------------------------------------------------------------------
def build_field(field_cfg: dict, out_path: str | Path, seed: int = 0, texture_dir: Path | None = None,
                use_mdl: bool = True, env=None) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    g, dtk, vis = field_cfg["geometry"], field_cfg["dash_track"], field_cfg["visual"]
    L, W, M, lw = g["length_m"], g["width_m"], g["margin_m"], g["line_width_m"]
    report: dict = {}

    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    sp = scene.GetPrim()
    sp.AddAppliedSchema("PhysxSceneAPI")                                              # VERIFY ON INSTANCE
    # Realistic non-ideal PhysX solver settings (not tuned to match MuJoCo)
    physx_attr(sp, "physxScene:solverType", "TGS", Sdf.ValueTypeNames.Token)         # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:enableCCD", False, Sdf.ValueTypeNames.Bool)           # VERIFY ON INSTANCE (1 kHz dt avoids tunneling without triangle-mesh CCD overhead)
    physx_attr(sp, "physxScene:enableStabilization", True, Sdf.ValueTypeNames.Bool)  # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:bounceThreshold", 0.2, Sdf.ValueTypeNames.Float)      # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:frictionOffsetThreshold", 0.04, Sdf.ValueTypeNames.Float)   # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:minPositionIterationCount", 4, Sdf.ValueTypeNames.Int)      # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:maxPositionIterationCount", 8, Sdf.ValueTypeNames.Int)      # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:minVelocityIterationCount", 2, Sdf.ValueTypeNames.Int)      # VERIFY ON INSTANCE
    physx_attr(sp, "physxScene:maxVelocityIterationCount", 4, Sdf.ValueTypeNames.Int)      # VERIFY ON INSTANCE
    UsdGeom.Xform.Define(stage, "/World/Field")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))

    # ---------------- physics: zone map -> box colliders
    zmap = ground.build_zone_map(field_cfg, "baseline", seed=seed)
    UsdGeom.Scope.Define(stage, "/World/Field/Looks")
    mats = {}
    for i, mat in enumerate(zmap.materials):
        make_physics_material(stage, f"/World/Field/Looks/phys_{mat.name}", mat)
    base_idx = zmap.mat_index["baseline"]
    make_physics_material(stage, "/World/Field/Looks/phys_base", zmap.materials[base_idx])
    UsdGeom.Scope.Define(stage, "/World/Field/Physics")
    UsdGeom.Scope.Define(stage, "/World/Field/Physics/Ground")
    terrain = None if env is None else env.terrain
    rects = [] if terrain is not None else tile_rects(zmap.rects(), MAX_COLLIDER_M)    # uneven ground: the terrain tiles are the colliders
    for n, (x0, y0, x1, y1, mi) in enumerate(rects):
        prim = box(stage, f"/World/Field/Physics/Ground/rect_{n}", ((x0 + x1) / 2, (y0 + y1) / 2, -GROUND_THICKNESS / 2),
                   (x1 - x0, y1 - y0, GROUND_THICKNESS))
        UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)             # invisible: the grass quad is what you see
        UsdPhysics.CollisionAPI.Apply(prim)
        target = "/World/Field/Looks/phys_base" if mi == base_idx else f"/World/Field/Looks/phys_{zmap.materials[mi].name}"
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath(target)),
                                                     UsdShade.Tokens.weakerThanDescendants, "physics")
    report["collider_rects"] = len(rects)
    report["zone_grid"] = list(zmap.grid.shape)
    report["field_extent_m"] = [-(L / 2 + M), L / 2 + M, -(W / 2 + M), W / 2 + M]

    # ---------------- visual: grass (or polished marble for indoor_marble)
    UsdGeom.Scope.Define(stage, "/World/Field/Visual")
    tex_dir = Path(texture_dir) if texture_dir else out_path.parent.parent / "textures"
    is_marble = bool(env is not None and env.terrain is None and env.surface is not None and not env.surface.cfg.get("soft_ground", True))
    variant = vis["grass"]["variant"]
    ext = report["field_extent_m"]
    pad = 40.0
    X0, X1, Y0, Y1 = ext[0] - pad, ext[1] + pad, ext[2] - pad, ext[3] + pad
    grass = UsdGeom.Mesh.Define(stage, "/World/Field/Visual/Grass")
    gz0 = -0.09 if terrain is not None else 0.0         # with terrain the flat quad is only the skirt beyond the pitch, kept below it
    grass.CreatePointsAttr([(X0, Y0, gz0), (X1, Y0, gz0), (X1, Y1, gz0), (X0, Y1, gz0)])
    grass.CreateFaceVertexCountsAttr([4])
    grass.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    grass.CreateNormalsAttr([(0, 0, 1)] * 4)
    tile = 2.0 if is_marble else (2 * vis["grass"]["stripe_width_m"] if vis["grass"]["mowing_stripes"] else 10.0)
    st = UsdGeom.PrimvarsAPI(grass).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray([Gf.Vec2f((x - X0) / tile, (y - Y0) / tile) for x, y in ((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1))]))
    if is_marble:
        tp = make_marble_textures(tex_dir, seed=seed)
        gm = preview_material(stage, "/World/Field/Looks/marble", tp["albedo"], tp["normal"], roughness=0.08)
        report["grass_material"] = "procedural marble (UsdPreviewSurface + generated albedo/normal)"
    else:
        mdl = find_mdl_grass() if (use_mdl and vis["grass"]["material"] == "auto") else None
        if vis["grass"]["material"] not in ("auto", "procedural"):
            mdl = vis["grass"]["material"]
        if mdl:
            gm = mdl_material(stage, "/World/Field/Looks/grass", mdl, Path(mdl).stem)
            report["grass_material"] = f"mdl:{mdl}"
        else:
            tp = make_grass_textures(tex_dir, variant, vis["grass"]["stripe_width_m"] if vis["grass"]["mowing_stripes"] else 5.0)
            gm = preview_material(stage, "/World/Field/Looks/grass", tp["albedo"], tp["normal"],
                                  roughness=0.55 if variant == "wet" else 0.9)
            report["grass_material"] = "procedural (UsdPreviewSurface + generated albedo/normal)"
    UsdShade.MaterialBindingAPI.Apply(grass.GetPrim()).Bind(gm)
    if terrain is not None:
        wet_tex = make_grass_textures(tex_dir, "wet", vis["grass"]["stripe_width_m"] if vis["grass"]["mowing_stripes"] else 5.0, seed=1)
        wm = preview_material(stage, "/World/Field/Looks/grass_wet", wet_tex["albedo"], wet_tex["normal"], roughness=0.35)
        mm = preview_material(stage, "/World/Field/Looks/mud", None, None, color=(0.29, 0.20, 0.12), roughness=0.3)
        report["terrain"] = terrain_tiles(stage, "/World/Field/Physics/Terrain", terrain, env.surface,
                                          UsdShade.Material(stage.GetPrimAtPath("/World/Field/Looks/phys_base")), {0: gm, 1: wm, 2: mm}, tile)
        report["terrain"]["height_range_m"] = [float(terrain.z.min()), float(terrain.z.max())]
        _DRAPE["terrain"] = terrain

    # ---------------- visual: pitch markings (skipped on indoor_marble)
    UsdGeom.Scope.Define(stage, "/World/Field/Visual/Lines")
    P = "/World/Field/Visual/Lines"
    hl, hw = L / 2, W / 2
    if not is_marble:
        for k, (p0, p1) in enumerate((((-hl, -hw), (hl, -hw)), ((-hl, hw), (hl, hw)), ((-hl, -hw), (-hl, hw)),
                                      ((hl, -hw), (hl, hw)), ((0, -hw), (0, hw)))):
            line(stage, f"{P}/boundary_{k}", p0, p1, lw, WHITE)
        arc(stage, f"{P}/centre_circle", 0, 0, g["centre_circle_radius_m"], 0, 360, lw, WHITE, n=72)
        flat_rect(stage, f"{P}/centre_spot", -0.15, -0.15, 0.15, 0.15, WHITE)
        for s, sign in (("L", -1), ("R", 1)):
            pd, pw = g["penalty_area_m"]
            gd, gw = g["goal_area_m"]
            xg = sign * hl
            for tag, d, w in (("pen", pd, pw), ("goal", gd, gw)):
                xin = xg - sign * d
                for k, (p0, p1) in enumerate((((xin, -w / 2), (xin, w / 2)), ((xg, -w / 2), (xin, -w / 2)), ((xg, w / 2), (xin, w / 2)))):
                    line(stage, f"{P}/{s}_{tag}_{k}", p0, p1, lw, WHITE)
            sx = xg - sign * g["penalty_spot_m"]
            flat_rect(stage, f"{P}/{s}_penalty_spot", sx - 0.1, -0.1, sx + 0.1, 0.1, WHITE)
            a0 = 127 if sign == -1 else 53 + 0   # penalty arc outside the box, centred on the spot (approximate angles)
            arc(stage, f"{P}/{s}_penalty_arc", sx, 0, g["centre_circle_radius_m"], -53 if sign == -1 else 127, 53 if sign == -1 else 233, lw, WHITE, n=18)
        for cx, cy, a0, a1 in ((-hl, -hw, 0, 90), (-hl, hw, -90, 0), (hl, -hw, 90, 180), (hl, hw, 180, 270)):
            arc(stage, f"{P}/corner_{int(cx > 0)}{int(cy > 0)}", cx, cy, g["corner_arc_radius_m"], a0, a1, lw, WHITE, n=8)

    # ---------------- visual: 100 m dash track
    if dtk["enabled"]:
        T = "/World/Field/Visual/DashTrack"
        UsdGeom.Scope.Define(stage, T)
        lane_col = (0.15, 0.17, 0.20) if is_marble else WHITE
        xs, xf_, yc, lane = dtk["x_start_m"], dtk["x_start_m"] + dtk["length_m"], dtk["y_center_m"], dtk["lane_width_m"]
        tw = dtk["line_width_m"]
        for k, y in enumerate((yc - lane / 2, yc + lane / 2)):
            flat_rect(stage, f"{T}/lane_{k}", xs, y - tw / 2, xf_, y + tw / 2, lane_col, z=LINE_Z + 0.001)
        sw = dtk["start_line_width_m"]
        flat_rect(stage, f"{T}/start_line", xs - sw / 2, yc - lane / 2, xs + sw / 2, yc + lane / 2, lane_col, z=LINE_Z + 0.002)
        fw = dtk["finish_line_width_m"]
        n_sq = max(int(round(lane / (fw / 2))), 2)
        for i in range(n_sq):                                          # two-row chequered finish line
            for r in range(2):
                col = BLACK if (i + r) % 2 == 0 else WHITE
                y0 = yc - lane / 2 + i * lane / n_sq
                flat_rect(stage, f"{T}/finish_{i}_{r}", xf_ - fw / 2 + r * fw / 2, y0, xf_ - fw / 2 + (r + 1) * fw / 2,
                          y0 + lane / n_sq, col, z=LINE_Z + 0.002)
        step = dtk["markers_every_m"]
        k = 1
        while k * step < dtk["length_m"]:
            for side in (-1, 1):
                y = yc + side * (lane / 2 + 0.45)
                flat_rect(stage, f"{T}/tick_{k}_{'m' if side < 0 else 'p'}", xs + k * step - 0.05, y - 0.25, xs + k * step + 0.05, y + 0.25, ORANGE)
            k += 1
        if dtk["finish_arch"]:
            for side in (-1, 1):
                y = yc + side * (lane / 2 + 1.0)
                post = UsdGeom.Cylinder.Define(stage, f"{T}/arch_post_{'m' if side < 0 else 'p'}")
                post.CreateRadiusAttr(0.07); post.CreateHeightAttr(3.0)
                post.CreateDisplayColorAttr([Gf.Vec3f(0.9, 0.1, 0.1)])
                _xf(post.GetPrim(), (xf_, y, 1.5))
            box(stage, f"{T}/arch_banner", (xf_, yc, 3.0), (0.25, lane + 2.2, 0.6), (0.95, 0.95, 0.95))
        report["dash"] = {"start_x": xs, "finish_x": xf_, "length_m": xf_ - xs, "lane_y": [yc - lane / 2, yc + lane / 2]}

    bl = vis["grass"]["blades"]
    if bl["enabled"] and not is_marble:
        spawn_x = dtk["x_start_m"] - dtk["spawn_back_m"] if dtk["enabled"] else 0.0
        report["blades"] = add_blades(stage, "/World/Field/Visual/GrassBlades", (spawn_x + 3.0, dtk["y_center_m"]),
                                      bl["radius_m"], bl["density_per_m2"], bl["height_m"], seed)

    # ---------------- visual: goals, boards, stands (or indoor hall walls for indoor_marble)
    if is_marble:
        S = "/World/Field/Visual/IndoorHall"
        UsdGeom.Scope.Define(stage, S)
        ex = ext
        wh = 6.0
        for name, (cx, cy, sx, sy) in {
            "north": (0, ex[3] + 0.25, ex[1] - ex[0], 0.5),
            "south": (0, ex[2] - 0.25, ex[1] - ex[0], 0.5),
            "east": (ex[1] + 0.25, 0, 0.5, ex[3] - ex[2]),
            "west": (ex[0] - 0.25, 0, 0.5, ex[3] - ex[2]),
        }.items():
            box(stage, f"{S}/wall_{name}", (cx, cy, wh / 2), (sx, sy, wh), (0.78, 0.80, 0.82))
    else:
        UsdGeom.Scope.Define(stage, "/World/Field/Visual/Goals")
        for s, sign in (("L", -1), ("R", 1)):
            x = sign * hl
            for side in (-1, 1):
                post = UsdGeom.Cylinder.Define(stage, f"/World/Field/Visual/Goals/{s}_post_{'m' if side < 0 else 'p'}")
                post.CreateRadiusAttr(0.06); post.CreateHeightAttr(g["goal_height_m"])
                post.CreateDisplayColorAttr([Gf.Vec3f(*WHITE)])
                _xf(post.GetPrim(), (x, side * g["goal_width_m"] / 2, g["goal_height_m"] / 2))
            box(stage, f"/World/Field/Visual/Goals/{s}_bar", (x, 0, g["goal_height_m"]), (0.12, g["goal_width_m"], 0.12), WHITE)
            gd, gw, gh = g["goal_depth_m"], g["goal_width_m"], g["goal_height_m"]
            for side in (-1, 1):
                rp = UsdGeom.Cylinder.Define(stage, f"/World/Field/Visual/Goals/{s}_rear_post_{'m' if side < 0 else 'p'}")
                rp.CreateRadiusAttr(0.03); rp.CreateHeightAttr(gh)
                rp.CreateDisplayColorAttr([Gf.Vec3f(*WHITE)])
                _xf(rp.GetPrim(), (x + sign * gd, side * gw / 2, gh / 2))
                box(stage, f"/World/Field/Visual/Goals/{s}_top_rail_{'m' if side < 0 else 'p'}", (x + sign * gd / 2, side * gw / 2, gh), (gd, 0.05, 0.05), WHITE)
            box(stage, f"/World/Field/Visual/Goals/{s}_rear_bar", (x + sign * gd, 0, gh), (0.05, gw, 0.05), WHITE)
        st_cfg = vis["stadium"]
        if st_cfg["enabled"]:
            S = "/World/Field/Visual/Stadium"
            UsdGeom.Scope.Define(stage, S)
            ex = ext
            h, d = st_cfg["stands_height_m"], st_cfg["stands_depth_m"]
            for name, (cx, cy, sx, sy) in {"north": (0, ex[3] + d / 2 + 2, ex[1] - ex[0], d), "south": (0, ex[2] - d / 2 - 2, ex[1] - ex[0], d),
                                           "east": (ex[1] + d / 2 + 2, 0, d, ex[3] - ex[2]), "west": (ex[0] - d / 2 - 2, 0, d, ex[3] - ex[2])}.items():
                for tier in range(4):
                    box(stage, f"{S}/{name}_tier_{tier}", (cx, cy, h * (tier + 0.5) / 4 / 2 * 1.0 + 0.0),
                        (sx - tier * (d / 5 if name in ("north", "south") else 0), sy - tier * (d / 5 if name in ("east", "west") else 0), h * (tier + 1) / 4),
                        (0.35 + 0.05 * tier, 0.37, 0.45))
            if st_cfg["boards"]:
                for k, (cx, cy, sx, sy) in enumerate(((0, ex[3] - 0.5, ex[1] - ex[0], 0.1), (0, ex[2] + 0.5, ex[1] - ex[0], 0.1),
                                                     (ex[0] + 0.5, 0, 0.1, ex[3] - ex[2]), (ex[1] - 0.5, 0, 0.1, ex[3] - ex[2]))):
                    box(stage, f"{S}/board_{k}", (cx, cy, 0.45), (sx, sy, 0.9), (0.08, 0.2, 0.55))

    # ---------------- lights
    UsdGeom.Scope.Define(stage, "/World/Lights")
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(float(vis["sky"]["sun_intensity"]))
    sun.CreateAngleAttr(1.5 if vis["sky"]["soft_shadows"] else 0.1)                  # angular size -> soft shadow edges
    el, az = math.radians(vis["sky"]["sun_elevation_deg"]), math.radians(vis["sky"]["sun_azimuth_deg"])
    _xf(sun.GetPrim())
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(90 - math.degrees(el), 0, math.degrees(az) - 90))
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    hdri = find_hdri() if vis["sky"]["hdri"] == "auto" else (vis["sky"]["hdri"] or None)
    dome.CreateIntensityAttr(1000.0)
    if hdri:
        dome.CreateTextureFileAttr(hdri)
        report["hdri"] = hdri
    else:
        dome.CreateColorAttr(Gf.Vec3f(0.55, 0.7, 0.95))
        report["hdri"] = "none found: constant sky colour (VERIFY ON INSTANCE which HDRIs the container ships)"

    assert_visual_only(stage)
    stage.GetRootLayer().Save()
    _DRAPE["terrain"] = None
    report["prims"] = sum(1 for _ in stage.Traverse())
    report["out"] = str(out_path)
    return report


def assert_visual_only(stage) -> None:
    """Nothing under /Visual may take part in physics (no collision, rigid body, mass or articulation API)."""
    for p in stage.Traverse():
        if str(p.GetPath()).startswith("/World/Field/Visual"):
            bad = [a for a in p.GetAppliedSchemas() if a.startswith(("PhysicsCollisionAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI",
                                                                    "PhysxCollisionAPI", "PhysicsArticulationRootAPI"))]
            if bad:
                raise AssertionError(f"visual prim {p.GetPath()} has physics API {bad}")
