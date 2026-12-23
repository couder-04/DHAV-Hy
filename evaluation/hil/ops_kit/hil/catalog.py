"""HIL case catalog — stage ladder membership + full Case.load for every backend.

Part A owns membership (which case ids run). Part B owns physical factors.
Raw drive catalogs sum to 260; the cleaned ladder is 250 after dropping
10 gate duplicates that already exist under std/. Official (ob-*) is a third
backend and is not in everything / ladder.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # xTerra/
HIL = Path(__file__).resolve().parent
OPS = HIL.parent

# --- Dedup: keep std/, drop these gate/ copies from every stage ---
GATE_DUPES_DROPPED: tuple[str, ...] = (
    "push_5",
    "hip_push_5",
    "roll_flat_2",
    "roll_rough_2",
    "rough_6",
    "rough_full",
    "slip_6",
    "slip_full",
    "spin",
    "turn_5",
)

GATE_ONLY: tuple[str, ...] = (
    "brake_full",
    "hands_off_5",
    "hands_off_7",
    "hands_off_9",
    "hip_push_6",
    "peak_full",
    "push_2",
    "roll_flat_1",
    "roll_flat_3",
    "roll_rough_1",
    "roll_rough_3",
    "turn_2",
    "turn_8",
)

STAGE1_SMOKE: tuple[str, ...] = (
    "std/hold_5",
    "std/dash100",
    "std/dash100_steer",
    "std/regear_7",
    "std/hold_7",
    "std/push_5",
    "std/slip_6",
    "std/rough_6",
)

STAGE2_CORE: tuple[str, ...] = (
    "std/pitch_full",
    "std/rough_full",
    "std/slip_full",
    "std/roll_flat_2",
    "std/roll_rough_2",
    "std/turn_5",
    "std/spin",
    "std/hip_push_5",
    "std/obstacles_15",
    "std/temple_1",
    "std/temple_2",
    "std/temple_24",
    "std/temple_3",
    "std/ramp25_stand",
    "std/ramp25_hold",
)

BAT_SKIP_STD: frozenset[str] = frozenset(
    {"push_5", "rough_6", "slip_6", "temple_1", "temple_2", "temple_3"}
)

TERRA_NAMES: tuple[str, ...] = (
    "terra/soft_turf",
    "terra/wet_grass",
    "terra/dry_sand",
    "terra/mud",
    "terra/mixed_soft",
)

TERRA_TRACKS: dict[str, int] = {
    "terra/soft_turf": 25,
    "terra/wet_grass": 26,
    "terra/dry_sand": 27,
    "terra/mud": 28,
    "terra/mixed_soft": 29,
}

G6_GROUND_TRACK: dict[str, int] = {
    "flat": 0,
    "rough": 2,
    "ramp15_up": 13,
    "ramp25_up": 14,
    "small_bumps": 10,
    "soft_ground": 25,
}

G6_PRESET_PROFILE: dict[str, str] = {
    "ideal": "neutral",
    "realistic": "realistic",
}

STAGE_BATCH: dict[str, int] = {
    "stage1_smoke": 1,
    "stage2_core": 2,
    "stage3_command": 3,
    "stage4_plant": 4,
    "stage5_tracks": 4,
    "stage6_gate6": 5,
    "stage7_organiser": 5,
}

STAGE_TRACK_FLAGS: dict[str, tuple[bool, bool]] = {
    "stage1_smoke": (False, False),
    "stage2_core": (False, False),
    "stage3_command": (False, False),
    "stage4_plant": (False, False),
    "stage5_tracks": (True, True),
    "stage6_gate6": (True, True),
    "stage7_organiser": (False, False),
}


@dataclass
class Case:
    id: str
    catalog: str
    backend: str = "drive"
    spec: dict[str, Any] = field(default_factory=dict)
    scorer: str = ""
    source: str = ""
    exact: bool = True
    note: str = ""
    pin: dict[str, Any] = field(default_factory=dict)


def _load(path: Path, name: str):
    """Load a source module by path under a unique name; restore sys.path after."""
    path = path.resolve()
    parent = str(path.parent)
    added = False
    if parent not in sys.path:
        sys.path.insert(0, parent)
        added = True
    unique = f"_hil_cat_{name}"
    spec = importlib.util.spec_from_file_location(unique, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(unique)
    sys.modules[unique] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if prev is None:
            sys.modules.pop(unique, None)
        else:
            sys.modules[unique] = prev
        if added:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass
    return mod


def ramp_cmd(vx: float, ramp_s: float = 1.5, step: float = 0.25) -> str:
    """Linear ramp 0 → vx over ramp_s, semicolon schedule for the drive world."""
    parts: list[str] = []
    t = 0.0
    while t < ramp_s - 1e-9:
        v = vx * (t / ramp_s)
        parts.append(f"{t:.2f}:{v:.3f},0")
        t += step
    parts.append(f"{ramp_s:.2f}:{float(vx):.3f},0")
    return ";".join(parts)


def _g6_case_ids() -> list[str]:
    """Mirror gate6_s2r_launch.build_all_cases ids without importing accel."""
    out: list[str] = []
    for preset in ("ideal", "realistic"):
        for cmd_vx in (4, 6, 9, 11):
            out.append(f"g6/L_{preset}_flat_cmd{cmd_vx}")
    ground_cmds = [
        ("flat", [(5, 101), (9, 202)]),
        ("rough", [(4, 101), (8, 202)]),
        ("ramp15_up", [(4, 101), (8, 202)]),
        ("ramp25_up", [(3, 101), (6, 202)]),
        ("soft_ground", [(5, 101), (9, 202)]),
        ("small_bumps", [(5, 101), (9, 202)]),
    ]
    for s2r_prof in ("hard", "delay_x"):
        for ground, pairs in ground_cmds:
            for cmd_vx, seed in pairs:
                out.append(f"g6/S_{s2r_prof}_{ground}_cmd{cmd_vx}_s{seed}")
    return out


def _rob_case_ids() -> list[str]:
    """Stable ids for sweep_robustness._scenarios rows (36)."""
    ids: list[str] = []
    for cmd in (1.0,):
        for kg in (0, 5, 10, 15, 20):
            ids.append(f"rob/payload_cmd{cmd:g}_kg{kg}")
    for cmd in (1.5,):
        for kg in (10, 15, 20):
            ids.append(f"rob/payload_cmd{cmd:g}_kg{kg}")
    for x, y in (
        (0, 0),
        (-0.07, 0),
        (0.07, 0),
        (0, -0.07),
        (0, 0.07),
        (0.07, 0.07),
        (-0.07, -0.07),
    ):
        ids.append(f"rob/com_kg10_x{x:+.2f}_y{y:+.2f}")
    for mu in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        ids.append(f"rob/friction_mu{mu:g}_cmd1")
    for mu in (0.2, 0.6, 1.0):
        ids.append(f"rob/friction_mu{mu:g}_cmd1.5")
    for f in (50, 100, 150, 200, 250, 300):
        ids.append(f"rob/push_f{f}_cmd1")
    for f in (150, 250):
        ids.append(f"rob/push_f{f}_cmd1.5")
    for dur in (0.05, 0.1, 0.2):
        ids.append(f"rob/push_dur{dur:g}_f250")
    return ids


def _env_ev_and_diag() -> tuple[list[str], list[str]]:
    env = _load(ROOT / "sim2real_env" / "bench_std.py", "env_bench_std")
    cases = env.cases(11.0, 4.0)
    ev = sorted(f"env/{n}" for n in cases if str(n).startswith("ev_"))
    diag = [f"env/{n}" for n in ("hold_5_t0", "hold_5_nosteer") if n in cases]
    return ev, diag


def _bat_ids() -> list[str]:
    bat = _load(ROOT / "dark" / "sf28_full" / "bench" / "battery.py", "battery")
    return sorted(f"bat/{n}" for n in bat.CASES if n not in BAT_SKIP_STD)


def _om_ids() -> list[str]:
    om = _load(ROOT / "ops_kit" / "bench" / "cases.py", "om_cases")
    return [f"om/{c['name']}" for c in om.build()]


def _rand_ids() -> list[str]:
    return [f"env/rand_{i:02d}" for i in range(1, 11)]


def stage_membership() -> dict[str, list[str]]:
    """Exact case-id lists for stage1..stage7 (pairwise disjoint, sum 250)."""
    ev, diag = _env_ev_and_diag()
    gate_only = [f"gate/{n}" for n in GATE_ONLY]
    stage3 = list(ev) + list(diag) + gate_only
    stage4 = _bat_ids() + _rob_case_ids()
    stage5 = _rand_ids() + list(TERRA_NAMES)
    stage6 = _g6_case_ids()
    stage7 = _om_ids()
    return {
        "stage1_smoke": list(STAGE1_SMOKE),
        "stage2_core": list(STAGE2_CORE),
        "stage3_command": stage3,
        "stage4_plant": stage4,
        "stage5_tracks": stage5,
        "stage6_gate6": stage6,
        "stage7_organiser": stage7,
    }


def _bench_s2r():
    """Load sim2real_bench/s2r.py even if sim2real_env/s2r is already in sys.modules."""
    path = ROOT / "sim2real_bench" / "s2r.py"
    return _load(path, "bench_s2r")


def _act_delay_mean(profile: str) -> float | None:
    """Mean act_delay_ms for a profile when max > 0; else None (exact OK)."""
    s2r = _bench_s2r()
    r = s2r.RANGES.get(profile)
    if not r:
        return None
    key = "act_delay" if "act_delay" in r else ("act_delay_ms" if "act_delay_ms" in r else None)
    if key is None:
        return None
    lo_hi = r[key]
    if isinstance(lo_hi, (list, tuple)):
        mx = float(lo_hi[1])
        mean = float(sum(lo_hi) / len(lo_hi))
    else:
        mx = float(lo_hi)
        mean = mx
    if mx <= 0:
        return None
    return mean


def _translate_om(raw: dict[str, Any], vmax: float) -> tuple[dict[str, Any], bool, str]:
    """ops_kit/bench case → drive-world spec. Returns (spec, exact, note)."""
    scene = str(raw.get("scene") or "flat")
    cmd = list(raw["cmd"])
    raw_vx = cmd[0]
    vx = float(vmax) if raw_vx in ("full", "FULL") else float(raw_vx)
    vy, wz = float(cmd[1]), float(cmd[2])
    secs = float(raw.get("duration", 12.0))
    spec: dict[str, Any] = {
        "secs": secs,
        "cmd": f"0:{vx:g},{vy:g},{wz:g}" if (vy or wz) else f"0:{vx:g},0",
        "steer": False,
        "kind": "run",
        "v": vx,
    }
    exact = True
    note = ""
    if scene == "flat" or scene.startswith("flat"):
        spec["track"] = 6
    elif scene == "ramp" or scene.startswith("ramp"):
        spec["track"] = 6
        deg = float(raw.get("ramp_deg") or 0.0)
        spec["ramp_deg"] = deg
        # spawn_yaw → slope_heading = -spawn_yaw (π = downhill)
        sy = float(raw.get("spawn_yaw") or 0.0)
        spec["slope_heading"] = -sy
        exact = False
        note = "infinite virtual slope instead of the 120 m ramp mesh"
    elif scene.startswith("uneven:"):
        h = float(scene.split(":", 1)[1])
        spec["track"] = 2
        exact = abs(h - 0.05) < 1e-9
        if not exact:
            note = f"uneven:{h} mapped to rough track (only h=0.05 is exact)"
    elif scene.startswith("stairs:"):
        spec["track"] = 4
        exact = False
        note = "obstacle course has other features besides stairs"
    else:
        spec["track"] = 6
        exact = False
        note = f"unknown scene {scene!r} → track 6"

    if raw.get("friction") is not None:
        spec["surface"] = f"mu:{float(raw['friction']):g}"
    if raw.get("payload"):
        kg, x, y, z = raw["payload"]
        spec["payload"] = [float(kg), float(x) * 100.0, float(y) * 100.0, float(z) * 100.0]
    if raw.get("push"):
        F, dx, dy, t, dur = raw["push"]
        spec["pushes"] = [(float(t), [float(F) * float(dx), float(F) * float(dy), 0.0], float(dur))]
    return spec, exact, note


def _load_s2r_hil():
    if str(HIL) not in sys.path:
        sys.path.insert(0, str(HIL))
    if str(ROOT / "sim2real_bench") not in sys.path:
        sys.path.insert(0, str(ROOT / "sim2real_bench"))
    import s2r_hil  # noqa: WPS433
    return s2r_hil


def load(vmax: float, wzmax: float) -> dict[str, Case]:
    """Build the full Case map for every catalog (drive + envsuite + official)."""
    out: dict[str, Case] = {}
    s2r_hil = _load_s2r_hil()
    std_cases, _ = s2r_hil.hil_cases(vmax, wzmax)

    # --- std ---
    for name, spec in std_cases.items():
        cid = f"std/{name}"
        out[cid] = Case(
            id=cid,
            catalog="std",
            backend="drive",
            spec=dict(spec),
            scorer="bench_std",
            source="sim2real_bench/bench_std.py+s2r_hil.HIL_EXTRA",
            exact=True,
        )

    # --- gate ---
    gate = _load(ROOT / "sim2real_bench" / "gate_s2r.py", "gate_s2r")
    for name, spec in gate.cases(vmax, wzmax).items():
        cid = f"gate/{name}"
        out[cid] = Case(
            id=cid,
            catalog="gate",
            backend="drive",
            spec=dict(spec),
            scorer="gate_s2r",
            source="sim2real_bench/gate_s2r.py",
            exact=True,
        )

    # --- env (evsweep + diag + rand) ---
    env = _load(ROOT / "sim2real_env" / "bench_std.py", "env_bench_std")
    env_cases = env.cases(vmax, wzmax)
    for name, spec in env_cases.items():
        if not (str(name).startswith("ev_") or name in ("hold_5_t0", "hold_5_nosteer")):
            continue
        cid = f"env/{name}"
        sp = dict(spec)
        if str(name).startswith("ev_"):
            sp["noclip"] = True
        out[cid] = Case(
            id=cid,
            catalog="env",
            backend="drive",
            spec=sp,
            scorer="bench_std",
            source="sim2real_env/bench_std.py",
            exact=True,
        )
    # rand_01..rand_10
    rt = _load(ROOT / "sim2real_env" / "random_tracks.py", "random_tracks")
    for n in range(1, 11):
        finish_x = float(rt.build_random_track(n - 1)[3])
        secs = int(math.ceil(1 + 1.4 * finish_x / 2.0))
        cid = f"env/rand_{n:02d}"
        out[cid] = Case(
            id=cid,
            catalog="env",
            backend="drive",
            spec={
                "track": 14 + n,
                "cmd": "1:2,0",
                "steer": True,
                "kind": "course",
                "v": 2,
                "secs": secs,
            },
            scorer="bench_std",
            source="catalog.rand",
            exact=False,
            note="new case, no prior baseline",
        )

    # --- bat ---
    bat = _load(ROOT / "dark" / "sf28_full" / "bench" / "battery.py", "battery")
    for name, row in bat.CASES.items():
        if name in BAT_SKIP_STD:
            continue
        track, secs, cmd, ev, steer, kind = row
        cid = f"bat/{name}"
        out[cid] = Case(
            id=cid,
            catalog="bat",
            backend="drive",
            spec={"track": track, "secs": secs, "cmd": cmd, "ev": ev, "steer": steer, "kind": kind},
            scorer="battery",
            source="dark/sf28_full/bench/battery.py",
            exact=True,
        )

    # --- om ---
    om = _load(ROOT / "ops_kit" / "bench" / "cases.py", "om_cases")
    for raw in om.build():
        spec, exact, note = _translate_om(raw, vmax)
        cid = f"om/{raw['name']}"
        out[cid] = Case(
            id=cid,
            catalog="om",
            backend="drive",
            spec=spec,
            scorer="om",
            source="ops_kit/bench/cases.py",
            exact=exact,
            note=note,
        )

    # --- rob ---
    for scenario, kw, cmd_vx, push, dur in _rob_rows():
        if scenario == "payload":
            kg = int(kw["payload_kg"])
            cid = f"rob/payload_cmd{float(cmd_vx):g}_kg{kg}"
            spec: dict[str, Any] = {
                "track": 0,
                "secs": 6.0,
                "cmd": f"0:{float(cmd_vx):g},0",
                "steer": True,
                "kind": "run",
                "payload": [float(kg), 0.0, 0.0, 10.0],
            }
        elif scenario == "com_offset":
            x, y = float(kw["com_x"]), float(kw["com_y"])
            cid = f"rob/com_kg10_x{x:+.2f}_y{y:+.2f}"
            spec = {
                "track": 0,
                "secs": 6.0,
                "cmd": f"0:{float(cmd_vx):g},0",
                "steer": True,
                "kind": "run",
                "payload": [10.0, x * 100.0, y * 100.0, 10.0],
            }
        elif scenario == "friction":
            mu = float(kw["friction"])
            cid = f"rob/friction_mu{mu:g}_cmd{float(cmd_vx):g}"
            spec = {
                "track": 0,
                "secs": 6.0,
                "cmd": f"0:{float(cmd_vx):g},0",
                "steer": True,
                "kind": "run",
                "surface": f"mu:{mu:g}",
            }
        elif scenario == "push_force":
            f = int(push[1])
            cid = f"rob/push_f{f}_cmd{float(cmd_vx):g}"
            spec = {
                "track": 0,
                "secs": 6.0,
                "cmd": f"0:{float(cmd_vx):g},0",
                "steer": True,
                "kind": "run",
                "pushes": [(2.0, [0.0, float(f), 0.0], float(dur))],
            }
        else:  # push_duration
            cid = f"rob/push_dur{float(dur):g}_f250"
            spec = {
                "track": 0,
                "secs": 6.0,
                "cmd": f"0:{float(cmd_vx):g},0",
                "steer": True,
                "kind": "run",
                "pushes": [(2.0, [0.0, 250.0, 0.0], float(dur))],
            }
        out[cid] = Case(
            id=cid,
            catalog="rob",
            backend="drive",
            spec=spec,
            scorer="om",
            source="sim2real-policy/scripts/sweep_robustness.py",
            exact=True,
        )

    # --- g6 ---
    for item in _g6_rows():
        cid = f"g6/{item['case_id']}"
        ground = item["ground"]
        track = G6_GROUND_TRACK[ground]
        if item["group"] == "L":
            profile = G6_PRESET_PROFILE[item["preset"]]
            seed = int(item.get("seed", 0))
            cmd = f"0:{float(item['cmd_vx']):g},0"
            note = f"gate6 L preset {item['preset']} → profile {profile}"
        else:
            profile = str(item["s2r"])
            seed = int(item["seed"])
            cmd = ramp_cmd(float(item["cmd_vx"]))
            note = f"gate6 S ground {ground} → track {track}"
        pin = {"profile": profile, "seed": seed}
        sp = {
            "track": track,
            "secs": float(item["duration_s"]),
            "cmd": cmd,
            "steer": True,
            "kind": "run",
            "v": float(item["cmd_vx"]),
        }
        delay_mean = _act_delay_mean(profile)
        exact = delay_mean is None
        if delay_mean is not None:
            sp["model_fixed_delay_ms"] = float(delay_mean)
            note = (note + "; " if note else "") + (
                f"pin.profile {profile} act_delay mean {delay_mean:.2f} ms → MODEL fixed delay"
            )
        out[cid] = Case(
            id=cid,
            catalog="g6",
            backend="drive",
            spec=sp,
            scorer="gate_s2r",
            source="dark/gear_composite/scripts/eval/gate6_s2r_launch.py",
            exact=exact,
            note=note,
            pin=pin,
        )

    # --- terra ---
    for cid, track in TERRA_TRACKS.items():
        out[cid] = Case(
            id=cid,
            catalog="terra",
            backend="drive",
            spec={"track": track, "secs": 12.0, "cmd": "1:2,0", "steer": True, "kind": "run", "v": 2},
            scorer="bench_std",
            source="hybrid_gait_broken_lego_bricks/.../drive_world_s2r.py",
            exact=True,
        )

    # --- es (envsuite) ---
    try:
        if str(HIL) not in sys.path:
            sys.path.insert(0, str(HIL))
        from envworld import EnvWorld  # noqa: WPS433

        for name in EnvWorld.scenarios():
            cid = f"es/{name}"
            out[cid] = Case(
                id=cid,
                catalog="es",
                backend="envsuite",
                spec={"scenario": name},
                scorer="envsuite",
                source="sim2real-bench/envsuite",
                exact=True,
            )
    except Exception as exc:  # pragma: no cover — envsuite optional at import
        sys.stderr.write(f"[catalog] envsuite scenarios skipped: {exc}\n")

    # --- ob (official) ---
    if str(OPS) not in sys.path:
        sys.path.insert(0, str(OPS))
    if str(HIL) not in sys.path:
        sys.path.insert(0, str(HIL))
    from official_bench_package.scenarios import build_edge_scenarios  # noqa: WPS433
    from official_bench_package.hardware_filter import check as hw_check  # noqa: WPS433
    import official_hil as OH  # noqa: WPS433

    edges = build_edge_scenarios("/p.pt", "/d.yaml", float(vmax), include_uneven=True)
    quick = build_edge_scenarios("/p.pt", "/d.yaml", float(vmax), include_uneven=True, quick=True)
    rig_edges = OH.drop_b1_keep_pi_nominal(edges)
    rig_quick = OH.drop_b1_keep_pi_nominal(quick)

    def _add_ob(job: dict[str, Any]) -> None:
        tag = str(job["tag"])
        cid = f"ob/{tag}"
        sp = dict(job)
        note = str(job.get("note") or "")
        if tag == "pi_nominal":
            note = note or (
                "nominal schedule; delay is the real Pi (B1 delay sweep is Mac-only)"
            )
        out[cid] = Case(
            id=cid,
            catalog="ob",
            backend="official",
            spec=sp,
            scorer="official",
            source="ops_kit/official_bench_package",
            exact=True,
            note=note,
        )

    for j in rig_edges:
        _add_ob(j)
    # quick-only tags already in edges; ensure all quick tags exist
    for j in rig_quick:
        if f"ob/{j['tag']}" not in out:
            _add_ob(j)

    # Stash builder metadata for suites (ob-random is not a fixed catalog list).
    load._ob_meta = {  # type: ignore[attr-defined]
        "edges_tags": [j["tag"] for j in rig_edges],
        "quick_tags": [j["tag"] for j in rig_quick],
        "realistic_tags": [
            j["tag"]
            for j in rig_edges
            if j["tag"] == "pi_nominal"
            or (not str(j["tag"]).startswith("B1_") and hw_check(j)[0])
        ],
        "n_random": 60,
        "seed": 2026,
    }
    # Prefer sim2real_bench/s2r for callers (env bench_std may have shadowed it).
    bench = str(ROOT / "sim2real_bench")
    if bench in sys.path:
        sys.path.remove(bench)
    sys.path.insert(0, bench)
    sys.modules.pop("s2r", None)
    try:
        import s2r as _s2r_bench  # noqa: F401,WPS433
        sys.modules["s2r"] = _s2r_bench
    except Exception:
        pass
    return out


def _rob_rows():
    """Inline copy of sweep_robustness._scenarios (avoid heavy imports)."""
    rows = []
    for cmd in (1.0,):
        for kg in (0, 5, 10, 15, 20):
            rows.append(("payload", dict(payload_kg=kg), cmd, None, 0.0))
    for cmd in (1.5,):
        for kg in (10, 15, 20):
            rows.append(("payload", dict(payload_kg=kg), cmd, None, 0.0))
    for x, y in (
        (0, 0),
        (-0.07, 0),
        (0.07, 0),
        (0, -0.07),
        (0, 0.07),
        (0.07, 0.07),
        (-0.07, -0.07),
    ):
        rows.append(("com_offset", dict(payload_kg=10, com_x=x, com_y=y), 1.0, None, 0.0))
    for mu in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        rows.append(("friction", dict(friction=mu), 1.0, None, 0.0))
    for mu in (0.2, 0.6, 1.0):
        rows.append(("friction", dict(friction=mu), 1.5, None, 0.0))
    for f in (50, 100, 150, 200, 250, 300):
        rows.append(("push_force", dict(), 1.0, (0.0, float(f), 0.0), 0.1))
    for f in (150, 250):
        rows.append(("push_force", dict(), 1.5, (0.0, float(f), 0.0), 0.1))
    for dur in (0.05, 0.1, 0.2):
        rows.append(("push_duration", dict(), 1.0, (0.0, 250.0, 0.0), float(dur)))
    return rows


def _g6_rows() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for preset in ("ideal", "realistic"):
        for cmd_vx in (4.0, 6.0, 9.0, 11.0):
            cases.append({
                "group": "L",
                "case_id": f"L_{preset}_flat_cmd{int(cmd_vx)}",
                "s2r": "off",
                "seed": 0,
                "preset": preset,
                "ground": "flat",
                "cmd_vx": cmd_vx,
                "duration_s": 6.0,
            })
    ground_cmds = [
        ("flat", [(5.0, 101), (9.0, 202)]),
        ("rough", [(4.0, 101), (8.0, 202)]),
        ("ramp15_up", [(4.0, 101), (8.0, 202)]),
        ("ramp25_up", [(3.0, 101), (6.0, 202)]),
        ("soft_ground", [(5.0, 101), (9.0, 202)]),
        ("small_bumps", [(5.0, 101), (9.0, 202)]),
    ]
    for s2r_prof in ("hard", "delay_x"):
        for ground, pairs in ground_cmds:
            for cmd_vx, seed in pairs:
                cases.append({
                    "group": "S",
                    "case_id": f"S_{s2r_prof}_{ground}_cmd{int(cmd_vx)}_s{seed}",
                    "s2r": s2r_prof,
                    "seed": seed,
                    "preset": "organiser",
                    "ground": ground,
                    "cmd_vx": cmd_vx,
                    "duration_s": 10.0,
                })
    return cases


def _suites_from_membership(m: dict[str, list[str]]) -> dict[str, list[str]]:
    S: dict[str, list[str]] = {k: list(v) for k, v in m.items()}
    ladder: list[str] = []
    for k in (
        "stage1_smoke",
        "stage2_core",
        "stage3_command",
        "stage4_plant",
        "stage5_tracks",
        "stage6_gate6",
        "stage7_organiser",
    ):
        ladder.extend(S[k])
    S["ladder"] = ladder
    S["quick"] = [
        "std/dash100",
        "std/dash100_steer",
        "std/hold_5",
        "std/regear_7",
    ]
    S["full"] = list(STAGE1_SMOKE) + list(STAGE2_CORE)
    S["bat"] = list(m["stage4_plant"])[:27]
    S["rob"] = list(m["stage4_plant"])[27:]
    S["rand"] = list(m["stage5_tracks"])[:10]
    S["terra"] = list(m["stage5_tracks"])[10:]
    S["g6"] = list(m["stage6_gate6"])
    S["g6-L"] = [c for c in S["g6"] if "/L_" in c]
    S["g6-S"] = [c for c in S["g6"] if "/S_" in c]
    S["om-all"] = list(m["stage7_organiser"])
    S["evsweep"] = [c for c in m["stage3_command"] if c.startswith("env/ev_")]
    S["diag"] = [c for c in m["stage3_command"] if c in ("env/hold_5_t0", "env/hold_5_nosteer")]
    S["gate-only"] = [c for c in m["stage3_command"] if c.startswith("gate/")]
    return S


def _suites_from_cases(cases: dict[str, Case]) -> dict[str, list[str]]:
    """Named suites from a loaded Case map (includes everything + official)."""
    S = _suites_from_membership(stage_membership())

    drive = [c.id for c in cases.values() if c.backend == "drive"]
    S["everything"] = sorted(drive)

    # std-2 suites from s2r_hil
    s2r_hil = _load_s2r_hil()
    hil_S, _ = s2r_hil.hil_suites()
    for name, names in hil_S.items():
        S[name] = [f"std/{n}" for n in names]

    S["full"] = list(STAGE1_SMOKE) + list(STAGE2_CORE)
    S["gate"] = sorted(c.id for c in cases.values() if c.catalog == "gate")
    S["bat"] = sorted(c.id for c in cases.values() if c.catalog == "bat")
    S["rob"] = sorted(c.id for c in cases.values() if c.catalog == "rob")
    S["g6"] = sorted(c.id for c in cases.values() if c.catalog == "g6")
    S["g6-L"] = [c for c in S["g6"] if "/L_" in c]
    S["g6-S"] = [c for c in S["g6"] if "/S_" in c]
    S["terra"] = list(TERRA_NAMES)
    S["evsweep"] = sorted(
        c.id for c in cases.values() if c.catalog == "env" and c.id.split("/", 1)[1].startswith("ev_")
    )
    S["diag"] = [c for c in ("env/hold_5_t0", "env/hold_5_nosteer") if c in cases]
    S["rand"] = [f"env/rand_{i:02d}" for i in range(1, 11)]

    # om presets
    om = _load(ROOT / "ops_kit" / "bench" / "cases.py", "om_cases")
    built = om.build()
    for preset, suite_name in (
        ("quick", "om-quick"),
        ("organiser", "om-organiser"),
        ("ps", "om-ps"),
        ("dash", "om-dash"),
        ("all", "om-all"),
    ):
        S[suite_name] = [f"om/{c['name']}" for c in om.select(built, preset)]

    S["es"] = sorted(c.id for c in cases.values() if c.catalog == "es")

    meta = getattr(load, "_ob_meta", None) or {}
    edges_tags = list(meta.get("edges_tags") or [c.spec["tag"] for c in cases.values() if c.catalog == "ob"])
    quick_tags = list(meta.get("quick_tags") or [])
    realistic_tags = list(meta.get("realistic_tags") or [])
    S["ob-edges"] = [f"ob/{t}" for t in edges_tags]
    S["ob-quick"] = [f"ob/{t}" for t in quick_tags]
    S["ob-realistic"] = [f"ob/{t}" for t in realistic_tags]
    S["ob-stress"] = [c for c in S["ob-edges"] if c not in set(S["ob-realistic"])]
    S["ob-random"] = []
    S["ob-all"] = list(S["ob-edges"])
    return S


def suites(cases_or_membership: dict | None = None) -> dict[str, list[str]]:
    """Named suites for list/bench. Stages + ladder + legacy + official when cases given."""
    if cases_or_membership is None:
        return _suites_from_membership(stage_membership())
    sample = next(iter(cases_or_membership.values()))
    if isinstance(sample, Case):
        return _suites_from_cases(cases_or_membership)  # type: ignore[arg-type]
    if isinstance(sample, list):
        return _suites_from_membership(cases_or_membership)  # type: ignore[arg-type]
    return _suites_from_membership(stage_membership())


def track_flags(suite: str) -> tuple[bool, bool]:
    """Return (extra_tracks, terra) for a stage suite."""
    if suite not in STAGE_TRACK_FLAGS:
        raise KeyError(f"unknown stage suite {suite!r}; expected one of {list(STAGE_TRACK_FLAGS)}")
    return STAGE_TRACK_FLAGS[suite]


def batch_for_stage(suite: str) -> int:
    if suite not in STAGE_BATCH:
        raise KeyError(f"unknown stage suite {suite!r}")
    return STAGE_BATCH[suite]


def official_min_1() -> dict[str, Any]:
    """Independent official append — not part of stage7_organiser or Batch 5."""
    return {
        "scenario": "official pi_nominal",
        "case_id": "ob/pi_nominal",
        "batch": None,
        "randomize": None,
        "overlays": None,
        "require_ob": 1,
        "ob_pick": "pi_nominal",
    }


def assert_ladder_invariants(membership: dict[str, list[str]] | None = None) -> None:
    m = membership if membership is not None else stage_membership()
    expected = {
        "stage1_smoke": 8,
        "stage2_core": 15,
        "stage3_command": 39,
        "stage4_plant": 63,
        "stage5_tracks": 15,
        "stage6_gate6": 32,
        "stage7_organiser": 78,
    }
    for k, n in expected.items():
        if len(m[k]) != n:
            raise AssertionError(f"{k}: expected {n} cases, got {len(m[k])}")
    seen: set[str] = set()
    for k, ids in m.items():
        for cid in ids:
            if cid in seen:
                raise AssertionError(f"duplicate case id {cid!r} across stages (seen again in {k})")
            seen.add(cid)
    if len(seen) != 250:
        raise AssertionError(f"ladder union expected 250, got {len(seen)}")
    for name in GATE_DUPES_DROPPED:
        if f"gate/{name}" in seen:
            raise AssertionError(f"dropped gate dupe still in ladder: gate/{name}")
        if f"std/{name}" not in seen:
            raise AssertionError(f"expected std/{name} retained in ladder")


def list_stages(file=sys.stdout) -> None:
    m = stage_membership()
    assert_ladder_invariants(m)
    print("Part A seven-stage ladder (cleaned 250)", file=file)
    print(f"{'suite':<22} {'N':>4}  batch  extra_tracks  terra", file=file)
    total = 0
    for suite in (
        "stage1_smoke",
        "stage2_core",
        "stage3_command",
        "stage4_plant",
        "stage5_tracks",
        "stage6_gate6",
        "stage7_organiser",
    ):
        n = len(m[suite])
        total += n
        et, terra = track_flags(suite)
        print(
            f"{suite:<22} {n:>4}  B{batch_for_stage(suite)}     "
            f"{'yes' if et else 'no':<12}  {'yes' if terra else 'no'}",
            file=file,
        )
    print(f"{'ladder':<22} {total:>4}", file=file)
    ob = official_min_1()
    print(
        f"official_min_1            1  none  overlays={ob['overlays']!r}  "
        f"pick={ob['ob_pick']}",
        file=file,
    )
    print(f"standard ladder jobs (1 seed × 10 sets): {total * 10} + 1 official = {total * 10 + 1}", file=file)
    print(f"GATE_DUPES_DROPPED ({len(GATE_DUPES_DROPPED)}): {', '.join(GATE_DUPES_DROPPED)}", file=file)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HIL Part A catalog / stage suites")
    p.add_argument("cmd", nargs="?", default="list", choices=["list", "check"])
    a = p.parse_args(argv)
    if a.cmd == "list":
        list_stages()
        return 0
    assert_ladder_invariants()
    print("ok: ladder invariants hold (250 disjoint stage cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
