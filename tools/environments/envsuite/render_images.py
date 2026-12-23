"""Render the README images: ``docs/images/<env_id>.png`` (one still per env).

    python -m envsuite.render_images [--out docs/images] [--env all]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .render import ensure_gl_backend

ensure_gl_backend()

import mujoco  # noqa: E402

from . import ENV_IDS, SUITES  # noqa: E402
from .config import SUITE_ROOT, load_config  # noqa: E402
from .contract import Contract  # noqa: E402
from .render import render_still  # noqa: E402
from .scenarios import get_env  # noqa: E402
from .sim import Robot, build_model  # noqa: E402
from .suites import get_profile  # noqa: E402

VIEWS = {  # lookat x-offset, distance, azimuth, elevation
    "flat_speed_sweep": (1.0, 4.5, 135, -18),
    "flat_tracking": (0.0, 4.0, 120, -25),
    "rough_5cm": (2.0, 5.5, 150, -22),
    "rough_10cm": (2.0, 5.5, 150, -22),
    "steps_10cm": (2.0, 6.5, 125, -18),
    "slopes_15deg": (3.0, 9.0, 100, -10),
    "push_recovery": (0.0, 4.0, 60, -20),
    "payload_shift": (0.0, 2.6, 135, -30),
    "low_friction": (2.0, 8.0, 150, -25),
    "mixed_course": (3.0, 10.0, 120, -18),
    # suite v1.1
    "dash_100m": (4.0, 7.0, 150, -15),
    "dash_100m_grass": (3.0, 5.5, 150, -20),
    "dash_100m_marble": (4.0, 7.0, 150, -15),
    "stand_push_250n": (0.0, 3.2, 60, -20),
    "slopes_25deg": (3.0, 9.0, 100, -10),
    "lateral_shuffle": (0.0, 3.5, 120, -25),
    # xTerra farm scenarios
    "hard_stop_flat": (1.0, 4.5, 120, -22),
    "cross_slope_5deg": (3.0, 4.5, 150, -16),
}


def render_env(env_id: str, out_dir: Path, cfg) -> Path:
    env = get_env(env_id)
    c = Contract()
    payload = env.trials[0].payload
    # farm-only envs (since="farm") have no suite of their own: render under the latest rules
    profile = get_profile(env.since if env.since in SUITES else None)
    m = build_model(cfg, env, payload, offscreen=(800, 450), profile=profile)
    d = mujoco.MjData(m)
    rb = Robot(m, c)
    x = env.image_x
    z = env.terrain.height_at(x, 0.0)
    d.qpos[rb.free_q:rb.free_q + 3] = [x, 0.0, z + c.init_pos_z]
    d.qpos[rb.free_q + 3:rb.free_q + 7] = [1, 0, 0, 0]
    d.qpos[rb.qadr] = c.default_joint_pos
    mujoco.mj_forward(m, d)
    dx, dist, az, el = VIEWS.get(env_id, (1.0, 5.0, 140, -20))
    lx = x + dx
    look = [lx, 0.0, env.terrain.height_at(lx, 0.0) + 0.25]
    return render_still(m, d, look, out_dir / f"{env_id}.png", distance=dist, azimuth=az,
                        elevation=el, caption=f"{env_id}: {env.title}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m envsuite.render_images")
    ap.add_argument("--out", default=str(SUITE_ROOT / "docs" / "images"))
    ap.add_argument("--env", default="all")
    ap.add_argument("--assets-dir", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.assets_dir)
    ids = list(ENV_IDS) if a.env == "all" else a.env.split(",")
    for e in ids:
        p = render_env(e, Path(a.out), cfg)
        print(f"{p}  {p.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
