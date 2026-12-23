"""Offscreen rendering: chase-camera mp4 and still images.

Set MUJOCO_GL before importing mujoco when there is no display:
``egl`` (GPU / Mesa EGL) or ``osmesa`` (software) on Linux. macOS and
Windows use their native GL with no setting. ``ensure_gl_backend`` picks a
default on headless Linux.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def _have_lib(*names: str) -> bool:
    import ctypes.util
    return any(ctypes.util.find_library(n) for n in names)


_VALID_GL = {"linux": ("egl", "osmesa", "glfw", "glx"),
             "darwin": ("glfw", "cgl"),
             "win32": ("glfw", "wgl")}


def _platform() -> str:
    p = sys.platform
    return "linux" if p.startswith("linux") else "win32" if p.startswith(("win", "cygwin")) else p


def ensure_gl_backend():
    """Pick a MuJoCo GL backend before ``mujoco`` is imported.

    Linux without a display: ``egl`` if libEGL is found, else ``osmesa`` if
    libOSMesa is found. macOS / Windows / Linux desktops: native default.
    An explicit ``MUJOCO_GL`` is respected when it is valid on this OS; one
    that is not (e.g. ``egl`` copied from a Linux box to macOS/Windows) is
    dropped with a warning so MuJoCo uses the native default (cgl / wgl).
    """
    plat = _platform()
    gl = os.environ.get("MUJOCO_GL")
    valid = _VALID_GL.get(plat)
    if gl and valid and gl.lower() not in valid:
        import warnings
        warnings.warn(f"MUJOCO_GL={gl!r} is not supported on {plat}; using the native default "
                      f"(valid: {', '.join(valid)})", RuntimeWarning, stacklevel=2)
        os.environ.pop("MUJOCO_GL", None)
        if os.environ.get("PYOPENGL_PLATFORM") in ("egl", "osmesa"):
            os.environ.pop("PYOPENGL_PLATFORM", None)
    if plat == "linux" and "MUJOCO_GL" not in os.environ \
            and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        if _have_lib("EGL"):
            os.environ["MUJOCO_GL"] = "egl"
        elif _have_lib("OSMesa"):
            os.environ["MUJOCO_GL"] = "osmesa"
        else:
            os.environ["MUJOCO_GL"] = "egl"  # best effort; rendering may fail -> use --no-video
    if os.environ.get("MUJOCO_GL") in ("egl", "osmesa"):
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])


def probe_rendering(width: int = 64, height: int = 48) -> tuple[bool, str]:
    """Try to render one frame offscreen. Returns (ok, message)."""
    ensure_gl_backend()
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_string(
            "<mujoco><visual><global offwidth='64' offheight='48'/></visual>"
            "<worldbody><light pos='0 0 2'/><geom type='plane' size='1 1 .1'/></worldbody></mujoco>")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, height, width)
        r.update_scene(d)
        img = r.render()
        r.close()
        ok = img.shape == (height, width, 3)
        return ok, f"backend={os.environ.get('MUJOCO_GL', 'default')}"
    except Exception as e:  # noqa: BLE001
        return False, (f"backend={os.environ.get('MUJOCO_GL', 'default')}: {type(e).__name__}: {e}. "
                       "On headless Linux install EGL or OSMesa (MUJOCO_GL=egl|osmesa), "
                       "or run without video (--no-video).")


def _hud(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame)
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    dr.text((6, 3), text, fill=(255, 255, 255))
    return np.asarray(img)


class VideoWriter:
    """Chase-camera video at ``fps``; frames are sampled from policy steps."""

    def __init__(self, path: Path, width=640, height=360, fps=25, distance=3.2,
                 azimuth=145.0, elevation=-18.0):
        import imageio.v2 as imageio
        import mujoco
        self.mujoco = mujoco
        self.path = Path(path)
        self.w, self.h, self.fps = int(width), int(height), int(fps)
        self.writer = imageio.get_writer(str(self.path), fps=self.fps, codec="libx264",
                                         quality=None, ffmpeg_params=["-crf", "28", "-preset", "veryfast"],
                                         pixelformat="yuv420p", macro_block_size=8)
        self.renderer = None
        self.model = None
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.next_t = 0.0
        self.lookat = None
        self.frames = 0

    def maybe_frame(self, m, d, base_id, step, policy_dt, hud: str = ""):
        if d.time + 1e-9 < self.next_t:
            return
        self.next_t += 1.0 / self.fps
        if self.renderer is None or self.model is not m:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = self.mujoco.Renderer(m, self.h, self.w)
            self.model = m
            self.lookat = None
        p = d.xpos[base_id].copy()
        self.lookat = p if self.lookat is None else 0.8 * self.lookat + 0.2 * p
        self.cam.lookat[:] = self.lookat
        self.renderer.update_scene(d, camera=self.cam)
        frame = self.renderer.render()
        if hud:
            frame = _hud(frame, hud)
        self.writer.append_data(frame)
        self.frames += 1

    def new_trial(self):
        self.next_t = 0.0
        self.lookat = None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.writer.close()


def render_still(m, d, lookat, path: Path, width=800, height=450, distance=6.0,
                 azimuth=140.0, elevation=-22.0, max_kb=300, caption: str = ""):
    """Render one frame and save an optimised PNG (palette-quantised if large)."""
    import mujoco
    from PIL import Image
    r = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    r.update_scene(d, camera=cam)
    img = Image.fromarray(r.render())
    r.close()
    if caption:
        from PIL import ImageDraw
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, height - 22, width, height], fill=(0, 0, 0))
        dr.text((8, height - 17), caption, fill=(255, 255, 255))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    colors = 256
    while path.stat().st_size > max_kb * 1024 and colors >= 32:
        img.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
        colors //= 2
    return path
