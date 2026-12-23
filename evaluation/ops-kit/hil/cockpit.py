"""Live HIL cockpit: merged-track world, Mac Xbox, lock-step Pi brain, F7 presets."""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

import numpy as np

import wire
from mac_pad import MacPad
from session_log import SessionLog, load_session

HERE = Path(__file__).resolve().parent
XT = HERE.parents[1]
BENCH = XT / "sim2real_bench"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import track_list  # noqa: E402


def track_names(extra: bool = False, terra: bool = False) -> list[str]:
    """Merged drive-world track names (std-2 → extras → terra)."""
    return [n for n, _ in track_list.tracks(extra=extra, terra=terra)]


def track_ys(extra: bool = False, terra: bool = False) -> list[float]:
    return [y for _, y in track_list.tracks(extra=extra, terra=terra)]


# Default module-level names (13 std tracks); session may widen via LINK.extra_tracks / terra.
TRACK_NAMES = tuple(track_names(False, False))


def names_for_link(LINK) -> list[str]:
    extra = bool(getattr(LINK, "extra_tracks", False))
    terra = bool(getattr(LINK, "terra", False))
    return track_names(extra=extra, terra=terra)


def ys_for_link(LINK) -> list[float]:
    extra = bool(getattr(LINK, "extra_tracks", False))
    terra = bool(getattr(LINK, "terra", False))
    return track_ys(extra=extra, terra=terra)


def _live_flags() -> frozenset[str]:
    """The flags a preset change can still reach once the world is running.

    The sensor stack is rebuilt at the restart, so the sensing flags take effect. The ground, the actuator
    envelopes and the delay model were poured when the world was built; only a new session changes those.
    """
    import realism
    return frozenset(realism.HW_KEYS) | {"imu_cutoff_hz"}


def session_plan(a) -> dict:
    """The factor plan for a cockpit session's starting preset.

    `hil.py cockpit` builds no job, and `s2r_hil.py cockpit` has no --job to pass, so cmd_run's job branch —
    the only place that reads a plan's `flag` bucket — never ran for a cockpit session. Encoder bias, AHRS,
    vibration and CAN skew therefore sat at the --realism preset default for the whole session whatever the
    factor set asked for, and the cockpit silently tested a rig the bench does not run.
    """
    import hil_factors as HF
    fs = HF.resolve("drive",
                    getattr(a, "profile", "organiser") or "organiser",
                    getattr(a, "realism", "off") or "off",
                    with_=list(getattr(a, "with_", None) or []),
                    without=list(getattr(a, "without", None) or []))
    plan = HF.plan_for(fs)
    plan["digest"] = fs.digest()
    return plan


def apply_flag_plan(plan, args=None, LINK=None) -> dict:
    """Push a plan's `flag` bucket where the rig reads it; report what could not be applied.

    With `args` (session start, before realism.resolve fills the gaps) every flag lands on the namespace
    cmd_run reads. With `LINK` (F7, world already built) only the sensing flags can still take effect,
    through the hardware kwargs the rollout rebuilds its sensor stack from.
    """
    flags = sorted(((plan or {}).get("flag") or {}).items())
    applied, deferred = [], []
    if args is not None:
        for dest, v in flags:
            setattr(args, dest, v)
            applied.append(dest)
        return {"applied": applied, "deferred": deferred}
    live = _live_flags()
    hw = dict(getattr(LINK, "hw_kw", None) or {})
    for dest, v in flags:
        if dest not in live:
            deferred.append(dest)
        elif dest == "imu_cutoff_hz":
            LINK.imu_cutoff_hz = v
            applied.append(dest)
        else:
            hw[dest] = v
            applied.append(dest)
    if applied:
        LINK.hw_kw = hw
        LINK.hw_rebuild = True              # hil_rollout rebuilds its sensor stack at this restart
    return {"applied": applied, "deferred": deferred}


def next_preset(LINK) -> str | None:
    """Advance --cycle list; take effect at next B restart / Y/X teleport (F7)."""
    cycle = list(getattr(LINK, "cycle", None) or [])
    if not cycle:
        return None
    i = int(getattr(LINK, "cycle_i", 0) or 0)
    nxt = cycle[(i + 1) % len(cycle)]
    LINK.cycle_i = (i + 1) % len(cycle)
    LINK.pending_preset = nxt
    st = getattr(LINK, "stats", None)
    if st is not None:
        st.setdefault("hud_warnings", [])
        msg = f"F7 -> {nxt} (at next restart)"
        st["hud_warnings"] = [msg] + [w for w in st["hud_warnings"] if not str(w).startswith("F7 ->")]
    return nxt


def apply_preset_at_restart(LINK, s2r=None, model=None, idx=None, rt=None, data=None, sim_dt=None, decimation=None):
    """Apply LINK.pending_preset: re-resolve factors, set profile/overrides/events, begin_episode."""
    preset = getattr(LINK, "pending_preset", None)
    if not preset:
        return False
    LINK.pending_preset = None
    LINK.profile = preset
    session_with = list(getattr(LINK, "session_with", None) or [])
    session_without = list(getattr(LINK, "session_without", None) or [])
    realism = getattr(LINK, "realism", "off") or "off"
    try:
        import hil_factors as HF
        fs = HF.resolve("drive", preset, realism, with_=session_with, without=session_without)
        plan = HF.plan_for(fs)
        LINK.s2r_overrides = dict(plan.get("s2r") or {})
        LINK.rz_fields = dict(plan.get("rz") or {})
        LINK.events = dict(plan.get("event") or {})
        LINK.factor_digest = fs.digest()
        LINK.active_preset = preset
        flags = apply_flag_plan(plan, LINK=LINK)
        st = getattr(LINK, "stats", None)
        if st is not None:
            st["active_preset"] = preset
            st["factor_digest"] = LINK.factor_digest
            st.setdefault("hud_warnings", [])
            note = f"preset {preset}"
            if flags["applied"]:
                note += f" (sensing rebuilt: {', '.join(flags['applied'])})"
            if flags["deferred"]:
                # naming them beats the old blanket "MODEL/flags from session start": these are the knobs a
                # driver would otherwise believe the F7 preset had just changed under them
                note += f"; needs a new session: {', '.join(flags['deferred'])}"
            st["hud_warnings"] = [note] + [w for w in st["hud_warnings"] if not str(w).startswith("preset ")]
    except Exception as e:  # noqa: BLE001
        st = getattr(LINK, "stats", None)
        if st is not None:
            st.setdefault("hud_warnings", [])
            st["hud_warnings"] = [f"preset apply failed: {e}"] + list(st["hud_warnings"])

    if s2r is not None and model is not None and idx is not None and rt is not None and data is not None:
        ov = getattr(LINK, "s2r_overrides", None) or {}
        if ov:
            s2r.overrides = dict(ov)
        if sim_dt is None:
            sim_dt = model.opt.timestep
        if decimation is None:
            decimation = max(1, int(round(rt.policy_dt / sim_dt)))
        s2r.begin_episode(model, idx, rt, data.time, sim_dt, decimation)
    return True


def organiser_events(seed: int, secs: float, push_n: float = 250.0, push_s: float = 0.1) -> tuple[list, dict]:
    """Random push + payload CoM draw for one episode. Defaults match the organiser 250 N × 0.1 s."""
    rng = np.random.default_rng([int(seed), 90210])
    t_push = float(rng.uniform(1.0, max(2.0, float(secs) - 2.0)))
    side = int(rng.choice([-1, 1]))
    pushes = [(t_push, [0.0, side * float(push_n), 0.0], float(push_s))]
    payload = {
        "com_xy_cm": (float(rng.uniform(-7, 7)), float(rng.uniform(-7, 7))),
        "com_z_cm": 14.0,
        "on": bool(rng.random() < 0.5),
    }
    return pushes, payload


def cmd_cockpit(a, s2r_hil):
    """s2r_hil.main / hil.py cockpit dispatch."""
    pol = os.path.abspath(a.policy)
    a.profile = getattr(a, "profile", None) or "organiser"
    a.view = True
    a.clock = "sim"
    a.delay_from = getattr(a, "delay_from", None) or "pi"
    a.overrun = getattr(a, "overrun", None) or "late"
    a.case = getattr(a, "case", None) or "hold_5"
    a.secs = getattr(a, "secs", None) or 0
    a.stick = False
    a.cmd_source = "radio"
    a.seed = int(getattr(a, "seed", 0) or 0)
    a.log = getattr(a, "log", "") or ""
    a.timing = getattr(a, "timing", "") or ""
    a.csv = getattr(a, "csv", "auto")
    a.cam = getattr(a, "cam", "chase")
    a.sensor_noise = getattr(a, "sensor_noise", "s2r")

    vmax, wzmax = s2r_hil.limits(pol)
    pad = MacPad(getattr(a, "js", "auto"), vx_max=vmax, wz_max=wzmax)
    use_pi_stick = not pad.path
    if use_pi_stick:
        print("[cockpit] no Mac joystick (/dev/input/js*); using USB stick on the Pi for cmd vel",
              flush=True)
        a.stick = True
        a.cmd_source = "stick"
    else:
        a.stick = False
        a.cmd_source = "radio"

    LINK = s2r_hil.LINK
    LINK.pad = pad
    LINK.extra_tracks = bool(getattr(a, "extra_tracks", False))
    LINK.terra = bool(getattr(a, "terra", False))
    names = names_for_link(LINK)
    # Optional starting track
    track_arg = getattr(a, "track", None)
    if track_arg is not None and str(track_arg) != "":
        try:
            LINK.track = int(track_arg)
        except (TypeError, ValueError):
            try:
                LINK.track = names.index(str(track_arg))
            except ValueError:
                LINK.track = 0
    else:
        LINK.track = int(getattr(LINK, "track", 0) or 0) % max(1, len(names))

    cycle = getattr(a, "cycle", None)
    if isinstance(cycle, str):
        cycle = [p.strip() for p in cycle.split(",") if p.strip()]
    LINK.cycle = list(cycle or [a.profile])
    LINK.cycle_i = 0
    if a.profile in LINK.cycle:
        LINK.cycle_i = LINK.cycle.index(a.profile)
    LINK.pending_preset = None
    LINK.active_preset = a.profile
    LINK.session_with = list(getattr(a, "with_", None) or getattr(a, "with", None) or [])
    LINK.session_without = list(getattr(a, "without", None) or [])
    # A cockpit session has no job, so cmd_run's job branch never read the factor plan's flags. Arm them here,
    # before cmd_run calls realism.resolve, or the eval sensing stack is absent for the whole session.
    a.with_ = LINK.session_with
    a.without = LINK.session_without
    try:
        plan = session_plan(a)
    except Exception as e:  # noqa: BLE001 — a bad --with must stop the session, not quietly do nothing
        raise SystemExit(f"[cockpit] cannot resolve the session's factors: {e}") from None
    armed = apply_flag_plan(plan, args=a)
    a.session_plan = plan                   # cmd_run takes the s2r / rz / event buckets from here
    LINK.factor_digest = plan["digest"]
    pinned = armed["applied"] + sorted(k for b in ("s2r", "rz", "event") for k in (plan.get(b) or {}))
    if pinned:
        print(f"[cockpit] factors {plan['digest']}: {', '.join(pinned)}", flush=True)

    out_dir = Path(getattr(a, "session_dir", "") or
                   (s2r_hil.XT / "ops_kit" / "runs" / "hil_cockpit" / time.strftime("%Y%m%d_%H%M%S")))
    for k, v in (("stick", a.stick), ("cmd_source", a.cmd_source), ("view", True), ("clock", "sim"),
                 ("profile", a.profile), ("case", a.case), ("secs", a.secs), ("seed", a.seed),
                 ("overrun", a.overrun), ("delay_from", a.delay_from)):
        setattr(a, k, v)

    def _pad_cmd(sim_t, pos, yaw):
        vx, vy, wz = pad.cmd()
        n = len(names_for_link(LINK))
        if pad.edge("Y"):
            LINK.track = (int(getattr(LINK, "track", 0)) + 1) % n
            LINK.stats["hud_warnings"] = [f"teleport -> {names_for_link(LINK)[LINK.track]}"]
            LINK.stats["teleport"] = LINK.track
        elif pad.edge("X"):
            LINK.track = (int(getattr(LINK, "track", 0)) - 1) % n
            LINK.stats["hud_warnings"] = [f"teleport -> {names_for_link(LINK)[LINK.track]}"]
            LINK.stats["teleport"] = LINK.track
        elif pad.edge("B"):
            LINK.stats["hud_warnings"] = [f"restart {names_for_link(LINK)[LINK.track % n]}"]
            LINK.stats["teleport"] = LINK.track
        return vx, vy, wz

    LINK.cockpit_cmd_fn = _pad_cmd
    LINK.allow_inject_delay = bool(getattr(a, "allow_inject_delay", False))
    LINK.session = SessionLog(out_dir, {"policy": pol, "profile": a.profile, "overrun": a.overrun,
                                        "mode": "cockpit", "pi": a.pi,
                                        "cmd_source": a.cmd_source,
                                        "extra_tracks": LINK.extra_tracks,
                                        "terra": LINK.terra,
                                        "cycle": LINK.cycle,
                                        "allow_inject_delay": LINK.allow_inject_delay})
    print(f"[cockpit] session log: {out_dir}", flush=True)
    print(f"[cockpit] tracks={len(names)} extra={LINK.extra_tracks} terra={LINK.terra} "
          f"cycle={LINK.cycle}  F7=next preset", flush=True)
    if use_pi_stick:
        print("[cockpit] Pi Xbox: stick=cmd vel, Y=next track, X=prev, B=restart lane", flush=True)
    else:
        print("[cockpit] Mac Xbox: stick=cmd vel, Y=next track, X=prev, B=restart lane; sim-clock lock-step",
              flush=True)
    print("[cockpit] Link lost: HUD waits forever (viewer stays alive); Esc quits", flush=True)
    try:
        # Prefer job path when hil.py built one
        if getattr(a, "job", None):
            a.case = None  # job owns the case
        rc = s2r_hil.cmd_run(a)
        if LINK.session is not None and LINK.stats is not None:
            LINK.session.meta["max_temp_c"] = LINK.stats.get("max_temp_c")
            LINK.session.meta["inject_delay_ms"] = LINK.stats.get("inject_delay_ms", 0.0)
            LINK.session.meta["inject_every"] = LINK.stats.get("inject_every", 0)
            LINK.session.meta["abort_reason"] = LINK.stats.get("abort_reason")
            LINK.session.meta["rig_fault"] = LINK.stats.get("rig_fault")
            LINK.session.meta["active_preset"] = getattr(LINK, "active_preset", a.profile)
        return rc
    finally:
        pad.close()
        if LINK.session is not None:
            LINK.session.close()
            LINK.session = None
        LINK.cockpit_cmd_fn = None


def cmd_replay(a, s2r_hil):
    sess = load_session(a.session)
    print(f"[replay] {sess['root']}: {len(sess['ticks'])} ticks, profile={sess['meta'].get('profile')}",
          flush=True)
    if not sess["ticks"]:
        return 0
    vx = [float(r["body_vx"] or 0) for r in sess["ticks"] if r.get("body_vx") != ""]
    if vx:
        print(f"[replay] body vx mean={sum(vx)/len(vx):.2f} max={max(vx):.2f} over {len(vx)} samples", flush=True)
    for ev in sess["events"][:20]:
        print(f"[replay] event {ev.get('kind')}: {ev}", flush=True)
    if len(sess["events"]) > 20:
        print(f"[replay] … {len(sess['events']) - 20} more events", flush=True)
    return 0


def numeric_delay_only_check(traj_a, traj_b, delay_align_s: float = 0.0,
                             rmse_vx: float = 0.35, rmse_tilt_deg: float = 8.0) -> dict:
    """Compare two same-seed trajectories; pass if they differ only within delay-aligned RMSE budgets."""
    n = min(len(traj_a), len(traj_b))
    if n < 10:
        return {"pass": False, "reason": "too few samples", "n": n}
    a, b = traj_a[:n], traj_b[:n]
    vx_a = np.array([r["vx"] for r in a], float)
    vx_b = np.array([r["vx"] for r in b], float)
    roll_a = np.array([r["roll"] for r in a], float)
    roll_b = np.array([r["roll"] for r in b], float)
    pitch_a = np.array([r["pitch"] for r in a], float)
    pitch_b = np.array([r["pitch"] for r in b], float)
    e_vx = float(np.sqrt(np.mean((vx_a - vx_b) ** 2)))
    e_r = float(np.degrees(np.sqrt(np.mean((roll_a - roll_b) ** 2))))
    e_p = float(np.degrees(np.sqrt(np.mean((pitch_a - pitch_b) ** 2))))
    ok = e_vx <= rmse_vx and e_r <= rmse_tilt_deg and e_p <= rmse_tilt_deg
    return {"pass": ok, "rmse_vx": round(e_vx, 4), "rmse_roll_deg": round(e_r, 3),
            "rmse_pitch_deg": round(e_p, 3), "n": n, "delay_align_s": delay_align_s}
