"""On-demand recording: trigger parsing, a tiny localhost HTTP trigger, chase-camera maths, and the mp4 writer.

Pure Python except `VideoWriter`, which only shells out to ffmpeg. The Isaac-side capture (render product, annotator)
lives in scripts/run_policy.py and is marked VERIFY ON INSTANCE.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

CAMERAS = ("chase", "side", "top", "dbg_front", "dbg_right", "dbg_left", "dbg_high", "dbg_close")


def parse_flag_text(text: str, default_seconds: float, default_camera: str) -> tuple[float, str]:
    """Flag file content: empty, "10", "chase", or "10 side" (seconds and/or camera, any order)."""
    sec, cam = float(default_seconds), default_camera
    for tok in text.split():
        if tok in CAMERAS:
            cam = tok
        else:
            try:
                sec = float(tok)
            except ValueError:
                pass
    return max(0.5, min(sec, 120.0)), cam


def poll_flag(flag_path: str | Path, default_seconds: float, default_camera: str):
    """If the flag file exists: read it, delete it, and return (seconds, camera); else None."""
    p = Path(flag_path)
    if not p.exists():
        return None
    try:
        text = p.read_text()
    except OSError:
        text = ""
    try:
        p.unlink()
    except OSError:
        pass
    return parse_flag_text(text, default_seconds, default_camera)


def start_http_trigger(flag_path: str | Path, port: int, host: str = "127.0.0.1") -> HTTPServer:
    """GET /record?seconds=10&camera=chase writes the flag file. Bound to localhost only: reach it through an SSH
    tunnel (`ssh -L 8765:127.0.0.1:8765 ...`). No authentication, hence never bind to a public address."""
    flag = Path(flag_path)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path != "/record":
                self.send_response(404); self.end_headers(); return
            q = parse_qs(u.query)
            parts = [q.get("seconds", [""])[0], q.get("camera", [""])[0]]
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.write_text(" ".join(x for x in parts if x))
            self.send_response(200); self.end_headers(); self.wfile.write(b"recording requested\n")

        def log_message(self, *a):  # silence
            pass

    srv = HTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def look_at_matrix(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 camera-to-world matrix (USD/OpenGL camera: looks down -Z, +Y up) at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return m


def camera_pose(cfg: dict, name: str, base_pos, base_yaw: float):
    """Eye and target for a configured camera, offsets expressed in the robot's heading frame (yaw only)."""
    c, s = np.cos(base_yaw), np.sin(base_yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cam = cfg["cameras"][name]
    bp = np.asarray(base_pos, dtype=np.float64)
    return bp + R @ np.asarray(cam["offset"]), bp + R @ np.asarray(cam["look_at_offset"])


def yaw_from_quat_wxyz(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class VideoWriter:
    """Pipes RGBA/RGB frames to ffmpeg (libx264, yuv420p). Falls back to PNG frames if ffmpeg is missing."""

    def __init__(self, out_path: str | Path, size: tuple[int, int], fps: int, in_fps: int | None = None):
        self.out = Path(out_path)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.size, self.fps = size, fps
        in_fps = in_fps or fps            # frames arrive at in_fps (e.g. 50 Hz policy rate); the file is resampled to fps in real time
        self.n = 0
        exe = shutil.which("ffmpeg")
        if exe is None:
            try:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:  # noqa: BLE001
                exe = None
        self.proc = None
        self.frames_dir = None
        if exe:
            self.proc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                          "-s", f"{size[0]}x{size[1]}", "-r", str(in_fps), "-i", "-", "-vf", f"fps={fps}", "-c:v", "libx264",
                                          "-pix_fmt", "yuv420p", "-crf", "20", str(self.out)], stdin=subprocess.PIPE)
        else:
            self.frames_dir = self.out.with_suffix("")
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    def write(self, frame: np.ndarray):
        f = np.asarray(frame)
        if f.shape[-1] == 4:
            f = f[..., :3]
        f = np.ascontiguousarray(f.astype(np.uint8))
        assert f.shape[:2] == (self.size[1], self.size[0]), (f.shape, self.size)
        if self.proc:
            self.proc.stdin.write(f.tobytes())
        else:
            from PIL import Image
            Image.fromarray(f).save(self.frames_dir / f"frame_{self.n:05d}.png")
        self.n += 1

    def close(self) -> str:
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
            return str(self.out)
        return f"{self.frames_dir} (ffmpeg not found: encode with ffmpeg -framerate {self.fps} -i frame_%05d.png out.mp4)"
