"""Scene generation for DHAV-1W MuJoCo sim2sim / evaluation.

The robot model (``xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml``) is a
*robot-only* MJCF — no ground plane, skybox or scene lighting. Terrain lives in
wrapper **scene** files that ``<include>`` the robot and add the ground
(``scene_*.xml`` next to the robot, the MuJoCo Menagerie convention).

Kinds built here:

* **flat**   — a single infinite ground plane (the velocity-tracking battery).
* **drop**   — a flat deck ending in a vertical cliff of configurable height,
  landing floor at z=0: the landing probe
  (``eval_policy_dhav1w.py --terrain drop``).
* **stairs** — a flat start platform then an ascending staircase of configurable
  step **height** (the knob the eval harness sweeps), run, width and count. Each
  step is a solid box from the ground up to its tread, so the wheels get a real
  riser to climb.
* **uneven** — a flat plane studded with half-buried spheres (see below).

Scenes MUST sit next to the robot XML: MuJoCo resolves ``meshdir`` /
``texturedir`` relative to the *main* model file (the scene), not the included
one. The robot declares ``meshdir="../meshes/"``, so only a scene in the same
``xmls/`` directory resolves meshes. Hence every generated scene is written
into ``xmls/``.

CLI::

    # (re)generate the two static scenes
    python scripts/_scene_builder.py flat
    python scripts/_scene_builder.py stairs --step-height 0.08

    # mint a stair scene at a specific height (height in metres)
    python scripts/_scene_builder.py stairs --step-height 0.12 --n-steps 10

    # ... or at a specific height AND pitch (tread follows from the two)
    python scripts/_scene_builder.py stairs --step-height 0.35 --stair-angle 30

    # mint a 1.5 m drop scene
    python scripts/_scene_builder.py drop --drop-height 1.5
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

# Robots the scenes can wrap. Scenes are emitted alongside the robot XML so its
# ``meshdir="../meshes/"`` keeps resolving (see module docstring). ``dhav1w`` is
# the wheeled robot (default), ``dhav1`` the legged one.
_ASSETS_ROOT = Path(__file__).resolve().parent.parent / "xterra_loco" / "mjlab" / "assets"
ROBOTS = {
    "dhav1w": (_ASSETS_ROOT / "dhav1w" / "xmls", "dhav1w.xml"),
    "dhav1": (_ASSETS_ROOT / "dhav1" / "xmls", "dhav1.xml"),
}
ROBOT_XML_DIR, ROBOT_XML_NAME = ROBOTS["dhav1w"]


def register_robot(key: str, xml_path) -> str:
    """Register an out-of-tree robot MJCF under ``key`` and return the key.

    Lets a caller wrap a robot file outside this repo's assets with the same
    generated scenes. Scenes are still emitted NEXT TO the robot file (meshdir
    resolves against the main/scene file), so that directory must be writable.
    """
    p = Path(xml_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"robot xml not found: {p}")
    ROBOTS[key] = (p.parent, p.name)
    return key


# Shared scene preamble: skybox, checker groundplane material, stair material.
_SCENE_ASSETS = """\
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="stair" rgba="0.45 0.45 0.5 1"/>
  </asset>
"""

_SCENE_VISUAL = """\
  <statistic center="0 0 0.2" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
"""

_SCENE_LIGHT = '    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>\n'

# An infinite checker ground plane. ``contype``/``conaffinity`` 1 so the wheel
# collision geoms (also 1) hit it.
_FLOOR_GEOM = (
    '    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane"'
    ' contype="1" conaffinity="1"/>\n'
)


def _scene_header(model_name: str, robot: str = "dhav1w") -> str:
    return (
        f'<mujoco model="{model_name}">\n'
        f'  <include file="{ROBOTS[robot][1]}"/>\n'
        f'{_SCENE_VISUAL}'
        f'{_SCENE_ASSETS}'
    )


def build_flat_scene(robot: str = "dhav1w") -> str:
    """MJCF string for a flat infinite-ground scene."""
    return (
        _scene_header(f"{robot}_flat", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


STAIR_RUN = 0.20     # default tread depth [m]; a 35 cm rise over it is 60.3 deg


def stair_run_for_angle(step_height: float, angle_deg: float) -> float:
    """Tread depth that puts a staircase of this riser at this pitch.

    Riser, tread and pitch are over-determined: fix any two and the third
    follows. Lets a caller specify a staircase by angle rather than by tread.
    """
    if not 0.0 < angle_deg < 90.0:
        raise ValueError(f"stair pitch must be in (0, 90) deg, got {angle_deg}")
    return step_height / math.tan(math.radians(angle_deg))


def build_stairs_scene(
    step_height: float = 0.08,
    step_run: float = STAIR_RUN,
    width: float = 2.0,
    n_steps: int = 64,
    start_x: float = 1.0,
    landing_depth: float = 1.0,
    robot: str = "dhav1w",
) -> str:
    """MJCF string for a forward-ascending staircase scene.

    The robot spawns at the origin on flat ground facing a staircase rising in
    +x. Each step ``k`` (1-indexed) is a solid box spanning the full width whose
    **top surface** sits at ``k * step_height``, so a wheel meets a genuine
    vertical face of height ``step_height`` at each step edge.

    Parameters
    ----------
    step_height : per-step rise [m] — the difficulty knob the harness sweeps.
    step_run    : tread depth in the travel (+x) direction [m].
    width       : stair width in y [m] (centred on y=0).
    n_steps     : number of steps.
    start_x     : x of the first riser [m] (length of the flat run-up).
    landing_depth : depth of the flat landing on top of the staircase [m].
    """
    if step_height <= 0:
        raise ValueError(f"step_height must be > 0, got {step_height}")

    hw = width / 2.0
    boxes = []
    for k in range(1, n_steps + 1):
        top = k * step_height          # tread height of this step
        half_z = top / 2.0             # box from z=0 up to z=top
        cx = start_x + (k - 0.5) * step_run
        half_x = step_run / 2.0
        boxes.append(
            f'    <geom name="stair_{k}" type="box" material="stair" contype="1" conaffinity="1"\n'
            f'          size="{half_x:.4f} {hw:.4f} {half_z:.4f}" pos="{cx:.4f} 0 {half_z:.4f}"/>'
        )
    # Flat landing on top so the robot has somewhere to finish.
    top_z = n_steps * step_height
    landing_cx = start_x + n_steps * step_run + landing_depth / 2.0
    boxes.append(
        f'    <geom name="stair_landing" type="box" material="stair" contype="1" conaffinity="1"\n'
        f'          size="{landing_depth/2.0:.4f} {hw:.4f} {top_z/2.0:.4f}"'
        f' pos="{landing_cx:.4f} 0 {top_z/2.0:.4f}"/>'
    )
    stairs_block = "\n".join(boxes)

    return (
        _scene_header(f"{robot}_stairs_{int(round(step_height*100))}cm", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + stairs_block
        + "\n  </worldbody>\n"
        + "</mujoco>\n"
    )


def stairs_scene_name(step_height: float, step_run: float = STAIR_RUN) -> str:
    """Canonical filename for a stair scene (e.g. h08 = 8 cm at the default run).

    A non-default tread appends the pitch it produces: ``h35a30`` is a 35 cm
    riser at 30 deg. Without it, two staircases sharing a riser but not a grade
    would overwrite each other's scene file.
    """
    stem = f"scene_stairs_h{int(round(step_height*100)):02d}"
    if abs(step_run - STAIR_RUN) > 1e-9:
        deg = math.degrees(math.atan2(step_height, step_run))
        stem += f"a{deg:g}".replace(".", "p")
    return f"{stem}.xml"


# --------------------------------------------------------------------------- #
# Uneven (random rough) terrain — a flat plane studded with half-buried spheres.
# --------------------------------------------------------------------------- #
def build_uneven_scene(
    noise_height: float = 0.06,
    half_extent: float = 8.0,
    spacing: float = 0.55,
    sphere_radius: float = 0.28,
    flat_radius: float = 0.8,
    seed: int = 0,
    robot: str = "dhav1w",
    **_ignored,
) -> str:
    """MJCF string for a wheel-friendly random-rough terrain (the 'uneven' terrain).

    A flat ground plane studded with **half-buried smooth spheres**. Each sphere
    of radius ``sphere_radius`` sits on a jittered grid (``spacing``) over a
    ``2*half_extent`` square, buried so only a random fraction of
    ``noise_height`` pokes above z=0 (mirroring the training ``random_rough``
    sub-terrain). A central disk (``flat_radius``) is left clear for the spawn.

    Spheres, not a heightfield: wheel(cylinder)-vs-heightfield contact jitters
    across the triangulation even on flat patches, injecting proprioceptive
    noise that destabilises the HIM estimator. Sphere-vs-cylinder contact has no
    facet edges, so the bumps test the policy instead of a contact artefact.

    Parameters
    ----------
    noise_height : peak bump height above the ground [m] (training used 0.01–0.07).
    half_extent  : half side-length of the bump field [m].
    spacing      : nominal grid spacing between bumps [m] (they are jittered).
    sphere_radius: base sphere radius [m] (jittered ±; larger = gentler caps).
    flat_radius  : radius of the clear spawn patch [m].
    seed         : RNG seed (deterministic terrain).
    """
    rng = np.random.default_rng(seed)
    n = int(half_extent / spacing)
    bumps = []
    k = 0
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x = i * spacing + float(rng.uniform(-0.35, 0.35)) * spacing
            y = j * spacing + float(rng.uniform(-0.35, 0.35)) * spacing
            if x * x + y * y < flat_radius * flat_radius:
                continue
            h = float(rng.uniform(0.35, 1.0)) * noise_height   # this bump's rise
            r = sphere_radius * float(rng.uniform(0.8, 1.4))
            bumps.append(
                f'    <geom name="bump_{k}" type="sphere" size="{r:.3f}"'
                f' pos="{x:.3f} {y:.3f} {h - r:.4f}" material="stair"'
                f' contype="1" conaffinity="1"/>'
            )
            k += 1
    return (
        _scene_header(f"{robot}_uneven_{int(round(noise_height*100))}cm", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + "\n".join(bumps) + "\n"
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def uneven_scene_name(noise_height: float) -> str:
    return f"scene_uneven_h{int(round(noise_height*100)):02d}.xml"


# --------------------------------------------------------------------------- #
# Drop — a flat deck ending in a vertical cliff (the landing probe).
# --------------------------------------------------------------------------- #
DROP_HEIGHT = 2.0    # default cliff height [m] — the landing probe's drop
DROP_RUN_UP = 3.0    # default x of the lip [m] — flat run-up ahead of the spawn


def build_drop_scene(
    drop_height: float = DROP_HEIGHT,
    run_up: float = DROP_RUN_UP,
    deck_back: float = 6.0,
    width: float = 8.0,
    robot: str = "dhav1w",
    **_ignored,
) -> str:
    """MJCF string for a sudden-drop scene (the landing probe).

    The robot spawns on a flat upper deck whose TOP surface sits ``drop_height``
    above the landing floor, drives forward, and falls off a vertical lip at
    ``x = run_up`` onto the world ground plane at z = 0, so the rollout grades
    the landing, not the approach. The deck is a solid box from the floor up to
    its top surface, so the lip is a genuine vertical face of ``drop_height``.

    SPAWN NOTE: the deck top is at ``z = drop_height``, so the caller must spawn
    the robot at ``drop_height + nominal stance``; the stance height alone
    buries it in the deck. ``eval_policy_dhav1w.py`` adds that offset.

    Parameters
    ----------
    drop_height : cliff height [m] — the difficulty knob the harness sweeps.
    run_up      : x of the lip [m], i.e. how far the robot drives before it falls.
    deck_back   : how far the deck extends behind the spawn (-x) [m].
    width       : deck width in y [m] (centred on y=0).
    """
    if drop_height <= 0:
        raise ValueError(f"drop_height must be > 0, got {drop_height}")
    if run_up <= 0:
        raise ValueError(f"run_up must be > 0, got {run_up}")

    hw = width / 2.0
    x0, x1 = -abs(deck_back), run_up
    cx = (x0 + x1) / 2.0
    half_x = (x1 - x0) / 2.0
    half_z = drop_height / 2.0
    deck = (
        f'    <geom name="drop_deck" type="box" material="stair" contype="1" conaffinity="1"\n'
        f'          size="{half_x:.4f} {hw:.4f} {half_z:.4f}" pos="{cx:.4f} 0 {half_z:.4f}"/>\n'
    )
    return (
        _scene_header(f"{robot}_drop_{int(round(drop_height*100))}cm", robot)
        + "  <worldbody>\n"
        + _SCENE_LIGHT
        + _FLOOR_GEOM
        + deck
        + "  </worldbody>\n"
        + "</mujoco>\n"
    )


def drop_scene_name(drop_height: float) -> str:
    """Canonical filename for a drop scene (h200 = a 2.00 m cliff)."""
    return f"scene_drop_h{int(round(drop_height*100)):03d}.xml"


def write_scene(content: str, name: str, out_dir: Path | None = None,
                robot: str = "dhav1w") -> Path:
    """Write a scene MJCF into the robot's ``xmls/`` (default) and return its path."""
    out_dir = Path(out_dir) if out_dir is not None else ROBOTS[robot][0]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(content)
    return path


def resolve_scene(token: str, robot: str = "dhav1w") -> Path:
    """Resolve a ``--scenes`` token to a scene MJCF path, generating if needed.

    Accepted tokens:
      * ``flat``                  -> scene_flat.xml (generated if missing)
      * ``stairs``                -> scene_stairs.xml, default 8 cm
      * ``stairs:0.10`` / ``stairs:10`` -> scene_stairs_h10.xml at that height
        (cm if the value is >= 1, else metres)
      * ``stairs:0.35:30``        -> scene_stairs_h35a30.xml: that riser at a
        30 deg pitch, i.e. the tread the angle implies instead of the default
      * ``drop``                  -> scene_drop.xml, the default 2 m cliff
      * ``drop:1.5``              -> scene_drop_h150.xml — the value is ALWAYS
        metres here, never cm (see the branch below)
      * any path ending in ``.xml`` -> used verbatim
    """
    if token.endswith(".xml"):
        p = Path(token)
        if not p.exists():
            raise FileNotFoundError(f"scene xml not found: {token}")
        return p

    if token == "flat":
        return write_scene(build_flat_scene(robot=robot), "scene_flat.xml", robot=robot)

    if token == "stairs" or token.startswith("stairs:"):
        step_run = STAIR_RUN
        if ":" in token:
            parts = token.split(":")[1:]
            val = float(parts[0])
            step_h = val / 100.0 if val >= 1.0 else val
            if len(parts) > 1:
                step_run = stair_run_for_angle(step_h, float(parts[1]))
            if len(parts) > 2:
                raise ValueError(
                    f"scene token {token!r}: expected stairs:<height>[:<angle>]")
        else:
            step_h = 0.08
        # The bare default keeps its plain filename; everything else is named
        # for its geometry so two grades cannot share one file.
        name = ("scene_stairs.xml"
                if abs(step_h - 0.08) < 1e-9 and abs(step_run - STAIR_RUN) < 1e-9
                else stairs_scene_name(step_h, step_run))
        return write_scene(
            build_stairs_scene(step_height=step_h, step_run=step_run,
                               robot=robot),
            name, robot=robot)

    if token == "uneven" or token.startswith("uneven:"):
        if ":" in token:
            val = float(token.split(":", 1)[1])
            h = val / 100.0 if val >= 1.0 else val
        else:
            h = 0.06
        name = "scene_uneven.xml" if abs(h - 0.06) < 1e-9 else uneven_scene_name(h)
        return write_scene(build_uneven_scene(noise_height=h, robot=robot),
                           name, robot=robot)

    if token == "drop" or token.startswith("drop:"):
        # Height is ALWAYS metres here, unlike stairs/uneven: the ">= 1 means
        # cm" heuristic those use would read 'drop:2' as a 2 cm kerb.
        h = float(token.split(":", 1)[1]) if ":" in token else DROP_HEIGHT
        name = "scene_drop.xml" if abs(h - DROP_HEIGHT) < 1e-9 else drop_scene_name(h)
        return write_scene(build_drop_scene(drop_height=h, robot=robot),
                           name, robot=robot)

    raise ValueError(
        f"unrecognised scene token {token!r}; expected 'flat', 'uneven', 'stairs', "
        "'drop', 'stairs:<height>[:<angle>]', 'uneven:<height>', "
        "'drop:<height_m>', or a "
        "path to a .xml"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate DHAV-1 / DHAV-1W MuJoCo scene files.")
    ap.add_argument("--robot", choices=sorted(ROBOTS), default="dhav1w",
                    help="Robot XML the scene wraps (scenes are written next to it).")
    sub = ap.add_subparsers(dest="kind", required=True)

    p_flat = sub.add_parser("flat", help="flat ground scene")
    p_flat.add_argument("--name", default="scene_flat.xml")

    p_stairs = sub.add_parser("stairs", help="ascending staircase scene")
    p_stairs.add_argument("--step-height", type=float, default=0.08, help="per-step rise [m]")
    # STAIR_RUN, not 0.30: must match the default resolve_scene uses, or the two
    # entry points write different geometry under one scene_stairs_h<cm>.xml.
    p_stairs.add_argument("--step-run", type=float, default=STAIR_RUN,
                          help="tread depth [m]")
    p_stairs.add_argument("--stair-angle", type=float, default=None,
                          help="pitch [deg]; sets the tread from the riser and "
                               "overrides --step-run")
    p_stairs.add_argument("--width", type=float, default=2.0, help="stair width [m]")
    p_stairs.add_argument("--n-steps", type=int, default=64)
    p_stairs.add_argument("--start-x", type=float, default=1.0, help="run-up length [m]")
    p_stairs.add_argument(
        "--name", default=None,
        help="output filename (default scene_stairs.xml for 8 cm, else scene_stairs_h<cm>.xml)",
    )

    p_uneven = sub.add_parser("uneven", help="random rough scene (half-buried spheres)")
    p_uneven.add_argument("--noise-height", type=float, default=0.06, help="peak bump height [m]")
    p_uneven.add_argument("--half-extent", type=float, default=8.0, help="half field side [m]")
    p_uneven.add_argument("--seed", type=int, default=0)
    p_uneven.add_argument("--name", default=None)

    p_drop = sub.add_parser("drop", help="sudden-drop scene (deck ending in a cliff)")
    p_drop.add_argument("--drop-height", type=float, default=DROP_HEIGHT, help="cliff height [m]")
    p_drop.add_argument("--run-up", type=float, default=DROP_RUN_UP, help="x of the lip [m]")
    p_drop.add_argument("--width", type=float, default=8.0, help="deck width [m]")
    p_drop.add_argument(
        "--name", default=None,
        help="output filename (default scene_drop.xml for 2 m, else scene_drop_h<cm>.xml)",
    )
    args = ap.parse_args()

    if args.kind == "flat":
        path = write_scene(build_flat_scene(robot=args.robot), args.name, robot=args.robot)
    elif args.kind == "stairs":
        step_run = (args.step_run if args.stair_angle is None
                    else stair_run_for_angle(args.step_height,
                                             args.stair_angle))
        content = build_stairs_scene(
            step_height=args.step_height, step_run=step_run,
            width=args.width, n_steps=args.n_steps, start_x=args.start_x,
            robot=args.robot,
        )
        name = args.name or (
            "scene_stairs.xml"
            if abs(args.step_height - 0.08) < 1e-9
            and abs(step_run - STAIR_RUN) < 1e-9
            else stairs_scene_name(args.step_height, step_run)
        )
        path = write_scene(content, name, robot=args.robot)
    elif args.kind == "drop":
        content = build_drop_scene(
            drop_height=args.drop_height, run_up=args.run_up, width=args.width,
            robot=args.robot,
        )
        name = args.name or (
            "scene_drop.xml" if abs(args.drop_height - DROP_HEIGHT) < 1e-9
            else drop_scene_name(args.drop_height)
        )
        path = write_scene(content, name, robot=args.robot)
    else:  # uneven
        content = build_uneven_scene(
            noise_height=args.noise_height, half_extent=args.half_extent, seed=args.seed,
            robot=args.robot,
        )
        name = args.name or (
            "scene_uneven.xml" if abs(args.noise_height - 0.06) < 1e-9
            else uneven_scene_name(args.noise_height)
        )
        path = write_scene(content, name, robot=args.robot)
    print(f"[scene] wrote {path}")


if __name__ == "__main__":
    main()
