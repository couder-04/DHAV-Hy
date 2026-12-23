"""Before a run: will it fit, how long will it take, and which server should take it."""
from dataclasses import dataclass

from .defaults import auto_bots, load_defaults

GIB_PER_MIB = 1 / 1024
AUTO = "auto"


def vram_need(card, prior_peak=None):
    """GiB one GPU must have free. A measured peak from an earlier run beats a guess.
    None for `bots: auto`, where each GPU's free memory decides the bot count."""
    if card.get("bots") == AUTO:
        return None
    if card.get("vram_per_bot_mib") is not None and card.get("bots"):
        return float(card.get("vram_base_gib") or 0) + card["bots"] * float(card["vram_per_bot_mib"]) * GIB_PER_MIB
    if prior_peak:
        # With no bot count the job's size may have changed, so a peak can raise the person's figure but not lower it.
        if card.get("bots") or card.get("est_vram_gib") is None:
            return float(prior_peak)
        return max(float(prior_peak), float(card["est_vram_gib"]))
    if card.get("est_vram_gib") is not None:
        return float(card["est_vram_gib"])
    return None


def max_bots(card, free_gib, margin):
    """The most bots that fit in free_gib, rounded down to a power of two. None without a per-bot figure."""
    per = card.get("vram_per_bot_mib")
    if not per:
        return None
    room = (free_gib - margin - float(card.get("vram_base_gib") or 0)) / (float(per) * GIB_PER_MIB)
    if room < 1:
        return 0
    n = 1
    while n * 2 <= room:
        n *= 2
    return n


@dataclass
class Row:
    server: str
    slot: str | None
    free_gib: float | None
    hours: float | None
    ok: bool
    why: str = ""
    runnable: bool = True
    bots: int | None = None


def rows(card, slots_by_server, servers, need, defaults=None):
    """One row per server: its best slot, or the reason nothing there fits."""
    out = []
    auto = card.get("bots") == AUTO
    defaults = defaults or (load_defaults() if auto else None)
    cpu_job = card.get("gpus", 1) == 0
    cores = int(card.get("cpus") or 8)
    est = float(card.get("est_hours") or 0)
    gpus = int(card.get("gpus", 1) or 1)
    for name, srv in servers.items():
        if srv.get("kind") == "estimate" and card.get("gpus", 1) == 0:
            continue
        if srv.get("kind") == "estimate":
            speed = float(srv.get("speed", 0.2))
            h = est / speed if speed else None
            limit = float(srv.get("max_hours", 1))
            short = h is not None and h <= limit
            out.append(Row(name, None, srv.get("vram_gib"), round(h, 2) if h is not None else None, False,
                           "smoke checks only, through xfarm" if short else f"over {limit:g} h, avoid", runnable=False))
            continue
        slots = slots_by_server.get(name)
        if isinstance(slots, Exception) or slots is None:
            limited = type(slots).__name__ == "AtJobLimit"
            out.append(Row(name, None, None, None, False, str(slots) if limited else f"unreachable: {slots}"))
            continue
        margin = float(srv.get("margin_gib", 2))
        if cpu_job:
            top = slots[0] if slots else None
            ok = bool(top) and top.units >= cores
            out.append(Row(name, "cpu" if ok else None, None, round(est / float(top.speed), 2) if top else None, ok,
                           "" if ok else f"needs {cores} free CPU cores, has {top.units if top else 0}"))
            continue
        if gpus >= 2 and srv.get("kind") == "direct":
            out.append(Row(name, None, None, None, False, "gives one GPU per job; a job that reserves both GPUs of a node needs Rudra"))
            continue
        if gpus >= 2 and srv.get("kind") == "slurm" and not card.get("gpu_mode"):
            out.append(Row(name, None, None, None, False,
                           "reserving both GPUs of a node means both must be used: set gpu_mode: parallel or pair"))
            continue
        fitting = [s for s in slots if s.units >= (gpus if srv.get("kind") == "slurm" else 1)
                   and (auto_bots(s.free_gib, margin, defaults) > 0 if auto
                        else need is None or s.free_gib - margin >= need)]
        if not fitting:
            top = max((s.free_gib for s in slots), default=0)
            if auto:
                why = f"not enough free VRAM for {defaults['bots']['min']} bots; best free is {top:.1f} GiB"
            elif need is not None:
                why = f"needs {need:.1f} GiB + {margin:g} margin, best free is {top:.1f}"
            else:
                why = "no free GPU"
            out.append(Row(name, None, top, round(est / float(srv["speed"]), 2), False, why))
            continue
        best = max(fitting, key=lambda s: (s.speed, s.idle, s.free_gib))
        h = est / best.speed if best.speed else None
        limit = srv.get("max_hours")
        if limit and h and h * 3 > float(limit):
            out.append(Row(name, best.slot, best.free_gib, round(h, 2), False, f"over the {limit} h limit with a safe buffer"))
            continue
        out.append(Row(name, best.slot, best.free_gib, round(h, 2) if h is not None else None, True,
                       bots=auto_bots(best.free_gib, margin, defaults) if auto else None))
    return out


def requested_row(card, table):
    """The row for the server the card asks for, or None when it says `auto`. The bridge never moves such a job elsewhere."""
    wanted = card.get("server")
    if wanted in (None, "", "auto"):
        return None
    return next((r for r in table if r.server == wanted), Row(wanted, None, None, None, False, "not a server this system knows"))


def recommend(table):
    usable = [r for r in table if r.ok and r.runnable]
    return min(usable, key=lambda r: r.hours or 0) if usable else None


def explain_refusal(card, table, need):
    """What the user should change, for a job nothing can take."""
    lines = [f"Nothing can take this job right now (it needs {need:.1f} GiB per GPU)." if need is not None
             else "Nothing can take this job right now."]
    for r in table:
        if r.runnable:
            lines.append(f"  {r.server}: {r.why}")
    best = max((r.free_gib for r in table if r.runnable and r.free_gib), default=0)
    bots = max_bots(card, best, 2) if card.get("bots") != AUTO else None
    if card.get("gpus") == 0:
        lines.append("Change it: lower cpus if the job can use fewer cores, or wait for cores to free up.")
    elif bots:
        lines.append(f"Change it: at most {bots} bots fit in the largest free space ({best:.1f} GiB). Set `bots: {bots}`.")
    elif card.get("vram_per_bot_mib"):
        lines.append("Change it: no bot count fits at the moment; wait or reduce the base memory.")
    else:
        lines.append("Change it: lower est_vram_gib if that is safe, or wait for a GPU.")
    return "\n".join(lines)
