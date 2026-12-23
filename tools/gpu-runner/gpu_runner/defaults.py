"""Turn measured training runs into safe default bot and iteration counts."""

from pathlib import Path

import yaml

MIB_PER_GIB = 1024
DEFAULTS_FILE = Path(__file__).resolve().parent.parent / "templates" / "defaults.yaml"


def load_defaults(path=DEFAULTS_FILE) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def auto_bots(free_gib: float, margin_gib: float, defaults: dict) -> int:
    """Bots for `bots: auto` on a GPU with this much free memory. 0 means it doesn't have room."""
    mem, lim = defaults["memory"], defaults["bots"]
    bots = safe_bots(mem["base_gib"], mem["per_bot_mib"], free_gib, margin_gib) or 0
    if bots < lim["min"]:
        return 0
    return min(bots, lim["max"])


def bots_memory_gib(bots: int, defaults: dict) -> float:
    mem = defaults["memory"]
    return mem["base_gib"] + bots * mem["per_bot_mib"] / MIB_PER_GIB


def fit_vram(points: list[tuple[int, float]]) -> tuple[float, float]:
    """Straight line through (bots, GiB) points. Returns (base GiB, MiB per bot)."""
    xs = [float(x) for x, _ in points]
    if len(set(xs)) < 2:
        raise ValueError("need measurements at two or more different bot counts")
    ys = [float(y) for _, y in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    slope = max(slope, 0.0)     # noise must not suggest that more bots use less memory
    return my - slope * mx, slope * MIB_PER_GIB


def predict_gib(points: list[tuple[int, float]], bots: int, worst_mib_per_bot: float = 6.0) -> float:
    """Expected memory at `bots`. With one measurement, assume the worst per-bot cost seen so it stays safe."""
    if len({x for x, _ in points}) >= 2:
        base, per = fit_vram(points)
        return base + bots * per / MIB_PER_GIB
    bots0, gib0 = points[-1]
    return gib0 + (bots - bots0) * worst_mib_per_bot / MIB_PER_GIB


def safe_bots(base_gib: float, per_bot_mib: float, vram_gib: float, margin_gib: float) -> int | None:
    """Most bots that fit, rounded down to a power of two. None when bots do not limit memory."""
    if per_bot_mib <= 0:
        return None
    room = (vram_gib - margin_gib - base_gib) * MIB_PER_GIB / per_bot_mib
    if room < 1:
        return 0
    bots = 1
    while bots * 2 <= room:
        bots *= 2
    return bots


def safe_iterations(s_per_iter: float, max_hours: float | None, buffer: float = 3.0) -> int | None:
    """Iterations that finish well inside a server's time limit. None when it has no limit."""
    if not max_hours:
        return None
    return int(max_hours * 3600 / buffer / s_per_iter)
