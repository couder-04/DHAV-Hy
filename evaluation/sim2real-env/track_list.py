"""Track list of the merged drive world. Indices never move: the extra tracks (sim2real_env ramps and random
tracks) and the terra soft grounds are appended after the 13 std-2 tracks."""
from __future__ import annotations

BASE = [("flat", 0.0), ("slippery", 10.0), ("rough", 20.0), ("field course", 30.0), ("obstacles", 40.0),
        ("temple", 50.0), ("drag strip", 60.0), ("hills", 70.0), ("pitch", 80.0), ("marble hall", 90.0),
        ("washboard", 100.0), ("slalom", 110.0), ("gusts", 130.0)]
N_RAND, RAND_Y0, RAND_DY = 10, 170.0, 10.0
# Names must match sim2real_env/random_tracks.py ("rand 01".."rand 10"), not "random 00".."random 09".
EXTRA = [("ramp 15", 150.0), ("ramp 25", 160.0)] + [
    (f"rand {i + 1:02d}", RAND_Y0 + RAND_DY * i) for i in range(N_RAND)
]
TERRA = [("soft turf", 280.0), ("wet grass", 290.0), ("dry sand", 300.0), ("mud", 310.0), ("mixed soft", 320.0)]


def tracks(extra: bool = False, terra: bool = False) -> list[tuple[str, float]]:
    return BASE + (EXTRA if (extra or terra) else []) + (TERRA if terra else [])


def index(name: str) -> int:
    return [n for n, _ in tracks(True, True)].index(name)


def needs(k: int) -> tuple[bool, bool]:
    return (k >= len(BASE), k >= len(BASE) + len(EXTRA))
