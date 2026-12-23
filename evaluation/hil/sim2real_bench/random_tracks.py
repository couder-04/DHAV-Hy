"""10 unseen procedural random tracks (rand 01 .. rand 10) for gait-switching generalization & GUI driving.

Each track is 110-140 m long and combines:
  - Random non-uniform rough terrain up to 10 cm (multi-scale noise + random mounds/ruts, NOT a fixed pattern)
  - Smooth sprint corridors (24-38 m) in smooth->rough->smooth->rough->smooth and other random orders
  - Random ramps (8-15 deg up / platform / down) on half the tracks
  - Random surface friction (0.45-1.00)

Imported by both `drive_world_s2r.py` / `drive_gui_s2r.py` (tracks 15..24) and the headless
10-track gait-efficiency evaluator.
"""
from __future__ import annotations

import numpy as np

BASE_SEED = 20261202
N_RAND_TRACKS = 10
import track_list as _TL
BASE_Y = _TL.RAND_Y0
Y_STEP = _TL.RAND_DY


def _random_nonuniform_rough(
    rng: np.random.Generator,
    length: float,
    width: float,
    h_max: float,
    ramp: float = 0.5,
) -> np.ndarray:
    """Sharp, unsmoothed multi-scale random rough heightfield in [0, h_max] (up to 10 cm), zero at x-edges.

    Uses independent high-frequency cells (0.20-0.28 m, matching/exceeding track 2's rough bumps)
    modulated by a random spatial envelope + random discrete rocks/ruts so it is NOT a regular pattern.
    """
    cell = float(rng.uniform(0.20, 0.28))
    nx = max(12, int(round(length / cell)) + 1)
    ny = max(8, int(round(width / cell)) + 1)
    xs = np.linspace(0.0, length, nx)

    # Sharp unsmoothed per-cell random bumps (dominant high-frequency roughness)
    H_sharp = rng.uniform(0.0, 1.0, (ny, nx))
    # Random spatial envelope (0.45..1.0) so roughness varies randomly along the patch
    env_pts = rng.uniform(0.45, 1.0, max(5, int(round(length / 2.5)) + 1))
    env = np.interp(xs, np.linspace(0.0, length, len(env_pts)), env_pts)[None, :]
    # Random discrete rocks / potholes (+25% spikes on ~12% of cells)
    rocks = (rng.random((ny, nx)) < 0.12).astype(np.float64) * rng.uniform(0.5, 1.0, (ny, nx))
    H = H_sharp * env + 0.35 * rocks
    if H.max() > 1e-6:
        H = H / H.max() * h_max

    # Smooth ramp-in and ramp-out at x=0 and x=length
    edge = np.clip(np.minimum(xs, length - xs) / max(ramp, 0.1), 0.0, 1.0)[None, :]
    return np.maximum(0.0, H * edge)


def _ramp_pieces(x0: float, y: float, half_w: float, deg: float, slope_len: float, plat_len: float):
    th = np.radians(deg)
    Lh = slope_len * np.cos(th)
    h = slope_len * np.sin(th)
    d = 0.05
    pieces = []
    # Up slab
    pieces.append((x0 + Lh / 2 + d * np.sin(th), y, h / 2 - d * np.cos(th), slope_len / 2, half_w, d, -th, 0.0))
    x1 = x0 + Lh
    x2 = x1 + plat_len
    # Platform
    pieces.append(((x1 + x2) / 2, y, h / 2, (x2 - x1) / 2, half_w, h / 2, 0.0, 0.0))
    # Down slab
    pieces.append((x2 + Lh / 2 - d * np.sin(th), y, h / 2 - d * np.cos(th), slope_len / 2, half_w, d, th, 0.0))
    return pieces, x2 + Lh


# Curated-random layout archetypes sampled with rng so all 10 tracks are truly distinct and unseen
_LAYOUTS = [
    ["smooth", "rough", "smooth", "rough", "smooth"],        # rand 01: classic S-R-S-R-S
    ["rough", "smooth", "rough", "smooth"],                  # rand 02: starts rough -> smooth sprint -> rough -> smooth
    ["smooth", "ramp", "smooth", "rough", "smooth"],         # rand 03: sprint -> ramp -> sprint -> rough -> sprint
    ["smooth", "rough", "ramp", "smooth"],                   # rand 04: sprint -> heavy rough -> ramp -> sprint
    ["rough", "smooth", "ramp", "rough", "smooth"],          # rand 05: rough -> sprint -> ramp -> rough -> sprint
    ["smooth", "rough", "smooth", "ramp", "smooth"],         # rand 06: S-R-S-Ramp-S
    ["smooth", "rough", "rough", "smooth"],                  # rand 07: sprint -> two-stage variable rough -> sprint
    ["rough", "ramp", "smooth", "rough", "smooth"],          # rand 08: rough -> ramp -> sprint -> rough -> sprint
    ["smooth", "rough", "smooth", "rough", "smooth"],        # rand 09: S-R-S-R-S (different heights/frictions/lengths)
    ["smooth", "ramp", "rough", "smooth"],                   # rand 10: sprint -> ramp -> heavy rough -> sprint
]


def build_random_track(idx: int, y: float | None = None, half_w: float = 2.0):
    """Build procedural random track `idx` in 0..9.

    Returns:
      (hfields, boxes_oriented, rects, finish_x, segments, summary_str)
      - hfields: [(x0, x1, y0, y1, H, mu), ...]
      - boxes_oriented: [(cx, cy, cz, hx, hy, hz, pitch, roll, mu), ...]
      - rects: [(x0, x1, y0, y1, mu), ...]
      - finish_x: float
      - segments: [(x0, x1, kind, meta_dict), ...]
    """
    if y is None:
        y = BASE_Y + Y_STEP * idx
    rng = np.random.default_rng(BASE_SEED + idx * 97 + 13)
    layout = _LAYOUTS[idx % len(_LAYOUTS)]

    hfields = []
    boxes_oriented = []
    rects = []
    segments = []
    desc_parts = []

    x = 2.0  # 2 m flat launch pad at start line
    for kind in layout:
        if kind == "smooth":
            L = float(rng.uniform(26.0, 36.0))
            mu = float(rng.uniform(0.65, 1.00))
            rects.append((x, x + L, y - half_w, y + half_w, mu))
            segments.append((x, x + L, "smooth", {"mu": round(mu, 2)}))
            desc_parts.append(f"S({L:.0f}m)")
            x += L
        elif kind == "rough":
            L = float(rng.uniform(14.0, 24.0))
            h_cm = float(rng.uniform(4.5, 10.0))  # 4.5 cm to 10.0 cm random rough!
            mu = float(rng.uniform(0.50, 0.90))
            H = _random_nonuniform_rough(rng, L, 2.0 * half_w, h_cm * 0.01, ramp=0.8)
            hfields.append((x, x + L, y - half_w, y + half_w, H, mu))
            rects.append((x, x + L, y - half_w, y + half_w, mu))
            segments.append((x, x + L, "rough", {"h_cm": round(h_cm, 1), "mu": round(mu, 2)}))
            desc_parts.append(f"R({h_cm:.1f}cm,{L:.0f}m)")
            x += L
        elif kind == "ramp":
            deg = float(rng.uniform(9.0, 14.5))
            slope_len = float(rng.uniform(7.0, 10.0))
            plat_len = float(rng.uniform(3.0, 5.0))
            mu = float(rng.uniform(0.75, 0.90))
            pieces, x_end = _ramp_pieces(x, y, half_w, deg, slope_len, plat_len)
            for cx, cy, cz, hx, hy, hz, pitch, roll in pieces:
                boxes_oriented.append((cx, cy, cz, hx, hy, hz, pitch, roll, mu))
            rects.append((x, x_end, y - half_w, y + half_w, mu))
            segments.append((x, x_end, "ramp", {"deg": round(deg, 1), "mu": round(mu, 2)}))
            desc_parts.append(f"Ramp({deg:.0f}d)")
            x = x_end + 1.0  # 1 m flat transition after ramp

    finish_x = x + 2.0
    rects.append((0.0, 2.0, y - half_w, y + half_w, 0.9))
    rects.append((x, finish_x, y - half_w, y + half_w, 0.9))
    summary = " -> ".join(desc_parts)
    return hfields, boxes_oriented, rects, finish_x, segments, summary


def get_gui_track_list():
    """Return [(name, description), ...] for drive_gui_s2r.py."""
    out = []
    for i in range(N_RAND_TRACKS):
        _, _, _, fx, _, summary = build_random_track(i)
        out.append((f"rand {i + 1:02d}", f"{fx:.0f}m: {summary}"))
    return out


def get_world_track_entries():
    """Return [(name, y), ...] for drive_world_s2r.py TRACKS."""
    return [(f"rand {i + 1:02d}", BASE_Y + Y_STEP * i) for i in range(N_RAND_TRACKS)]
