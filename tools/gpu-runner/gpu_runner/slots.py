"""What is free right now on each server, in one shape, whichever way the server reports it."""
import re
from dataclasses import asdict, dataclass

GPU_QUERY = ("nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu "
             "--format=csv,noheader,nounits")
PREFER_RESERVED = 1.001      # a tie-breaker, not a real speed difference
BAD_STATES = ("DRAIN", "DOWN", "MAINT", "RESERVED", "NOT_RESPONDING", "FAIL")


@dataclass
class Slot:
    server: str
    slot: str               # GPU index, MIG size or node name
    gpu: str
    total_gib: float
    free_gib: float         # VRAM a new job could use on one unit
    units: int = 1          # how many such units are free
    util: float | None = None
    speed: float = 1.0      # against one idle A100
    idle: bool = False      # nothing else on the node

    def row(self):
        return asdict(self)


def _num(text):
    try:
        return float(text)
    except ValueError:
        return None


def parse_nvidia(out, server):
    slots = []
    speed = float(server.get("speed", 1.0))
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5 or _num(p[0]) is None:
            continue
        util = _num(p[4])
        # A busy GPU is shared, so a job gets only part of it. A rough factor, not a measurement.
        share = 1 - 0.6 * (util or 0) / 100
        slots.append(Slot(server["name"], p[0], p[1], round(float(p[2]) / 1024, 1), round(float(p[3]) / 1024, 1),
                          util=util, speed=round(speed * share, 2), idle=(util or 0) < 5))
    return slots


def parse_gres(text):
    out = {}
    for part in re.sub(r"\([^)]*\)", "", text or "").split(","):
        bits = part.strip().split(":")
        if len(bits) >= 2 and bits[-1].isdigit():
            out[":".join(bits[:-1])] = int(bits[-1])
    return out


def parse_nodes(out):
    """`scontrol -o -d show node` -> one dict per node."""
    nodes = []
    for line in out.splitlines():
        kv = dict(re.findall(r"\b(NodeName|State|Partitions|Gres|GresUsed|CPUAlloc|CPUTot|AllocMem|ReservationName)=(\S*)", line))
        if kv.get("NodeName"):
            nodes.append(kv)
    return nodes


def slurm_slots(out, server):
    slices = server.get("slices") or {}
    partition = server.get("partition")
    found = {}
    for n in parse_nodes(out):
        if partition and partition not in (n.get("Partitions") or "").split(","):
            continue
        state = (n.get("State") or "").upper()
        reservation, held = server.get("reservation"), n.get("ReservationName")
        if held:
            if not reservation or held != reservation:
                continue                           # another group's reservation: off limits
            state = state.replace("RESERVED", "")  # the team's own: usable, though Slurm marks it RESERVED
        if any(b in state for b in BAD_STATES):
            continue
        total, used = parse_gres(n.get("Gres")), parse_gres(n.get("GresUsed"))
        idle = int(n.get("CPUAlloc") or 0) == 0
        for kind, count in total.items():
            free = count - used.get(kind, 0)
            if free <= 0:
                continue
            if kind.startswith("mig:"):
                size = kind.split(":")[1]
                s = slices.get(size) or {}
                key = kind
                slot = Slot(server["name"], kind, server.get("gpu", "GPU"), float(s.get("vram_gib", 0)),
                            float(s.get("vram_gib", 0)), free, speed=float(s.get("speed", server["speed"])), idle=idle)
            elif kind == "gpu" and not slices:
                if str(server.get("mem")) == "0" and int(n.get("AllocMem") or 0) > 0:
                    continue        # our jobs ask for all of a node's memory, so a node where any is taken cannot start one,
                                    # even if a GPU on it looks free (someone's --mem=0 job fills the node)
                key = n["NodeName"]
                v = float(server.get("vram_gib", 0))
                bonus = PREFER_RESERVED if held and held == reservation else 1.0     # the team's own nodes first: they stay free for us
                slot = Slot(server["name"], n["NodeName"], server.get("gpu", "GPU"), v, v, free,
                            speed=float(server["speed"]) * bonus, idle=idle)
            else:
                continue
            if key in found and kind.startswith("mig:"):
                found[key].units += free
            else:
                found[key] = slot
    # Fully idle nodes first, so a job starts on them and not next to someone else.
    return sorted(found.values(), key=lambda s: (not s.idle, -s.units, s.slot))


NODES_CMD = ('echo "ME=$USER"; scontrol -o -d show node "$(sinfo -h -p {part} -o %N | paste -sd,)"; echo "@@@"; '
             'squeue -h -p {part} -t RUNNING -o "%N|%u|%i|%j"')
DOWN_WORDS = ("DOWN", "DRAIN", "NOT_RESPONDING", "FAIL", "MAINT", "POWER")


def slurm_nodes(out, server):
    """Every node of a Slurm partition, one row each: what it is doing and whether a job of ours could start on it.
    Names of other people's jobs, users and reservations are left out, because this table is published."""
    head, _, tail = out.partition("@@@")
    me = next((line.split("=", 1)[1].strip() for line in head.splitlines() if line.startswith("ME=")), "")
    running = {}
    for line in tail.splitlines():
        bits = line.strip().split("|")
        if len(bits) == 4:
            running.setdefault(bits[0], []).append(bits)
    reservation, ours = server.get("reservation"), set(server.get("reservation_nodes") or [])
    partition, rows = server.get("partition"), []
    for n in parse_nodes(head):
        if partition and partition not in (n.get("Partitions") or "").split(","):
            continue
        name, state, held = n["NodeName"], (n.get("State") or "").upper(), n.get("ReservationName")
        total, used = sum(parse_gres(n.get("Gres")).values()), sum(parse_gres(n.get("GresUsed")).values())
        jobs, usable = running.get(name, []), False
        mine = [j for j in jobs if j[1] == me]
        if any(w in state for w in DOWN_WORDS):
            status, note = "down", "down or drained"
        elif held and held != reservation:
            status, note = "reserved", "another group's reservation"
        elif jobs and len(mine) == len(jobs):
            status, note = "ours, busy", "; ".join(f"job {j[2]} {j[3]}" for j in mine)
            if 0 < used < total:      # Rudra gives a job all of the node's memory, so the other GPU cannot go to another job
                note += f"; {used} of {total} GPUs reserved, the other is idle and cannot be given to another Slurm job here"
        elif jobs:
            status, note = "other user", "another user's job (a --mem=0 job fills the node)" if int(n.get("AllocMem") or 0) else "another user's job"
        elif total - used <= 0:
            status, note = "busy", "all GPUs in use"
        elif str(server.get("mem")) == "0" and int(n.get("AllocMem") or 0) > 0:
            status, note = "memory full", "memory is allocated, so a job that wants all of it cannot start"
        else:
            status, note, usable = "free", "a job of ours can start here", True
        if name in ours or (held and held == reservation):
            note = ("team reservation " + (reservation or "")).strip() + ("; " + note if note else "")
        rows.append({"node": name, "status": status, "gpus": f"{total - used}/{total}", "usable": usable, "ours": name in ours, "note": note})
    return sorted(rows, key=lambda r: r["node"])


def discover_nodes(server, transport):
    """The node table for a per-node Slurm GPU server (not for MIG-sliced ones)."""
    rc, out, err = transport.sh(NODES_CMD.format(part=server.get("partition") or "gpu"))
    if rc != 0:
        raise RuntimeError(err.strip() or "scontrol failed")
    return slurm_nodes(out, server)


def parse_mig_table(out):
    """[(used MiB, total MiB)] per MIG slice, from the plain `nvidia-smi` table."""
    return [(int(u), int(t)) for u, t in
            re.findall(r"^\|\s+\d+\s+\d+\s+\d+\s+\d+\s+\|\s+(\d+)MiB\s*/\s*(\d+)MiB", out, re.M)]


def apply_real_memory(slots, table, server):
    """SLURM can call a slice free while a program started outside SLURM is using it. SLURM does not say
    which slice of a size a job will get, so assume the fullest one of that size."""
    sizes = {name: float(s.get("vram_gib", 0)) for name, s in (server.get("slices") or {}).items()}
    for slot in slots:
        size = sizes.get(slot.slot.split(":")[-1])
        if size is None:
            continue
        free = [(t - u) / 1024 for u, t in table if abs(t / 1024 - size) < 0.2 * size]
        if free:
            slot.free_gib = round(min(free), 1)
            slot.idle = slot.free_gib > 0.9 * slot.total_gib
    return slots


class AtJobLimit(RuntimeError):
    """The server is fine, but this account may not submit more jobs right now."""


def check_job_limit(server, transport):
    limit = server.get("max_jobs")
    if not limit:
        return
    rc, out, _ = transport.sh('squeue -h -u "$USER" | wc -l')
    if rc == 0 and out.strip().isdigit() and int(out) >= int(limit):
        raise AtJobLimit(f"account has {int(out)} of {limit} allowed jobs; waiting for one to end")


def discover_cpu(server, transport):
    """Free CPU cores on one server, as a single slot."""
    check_job_limit(server, transport)
    if server["kind"] == "direct":
        rc, out, err = transport.sh("nproc; cut -d' ' -f1 /proc/loadavg")
        if rc != 0:
            raise RuntimeError(err.strip() or "could not read CPU load")
        total, load = out.split()[:2]
        free = max(0, int(total) - int(float(load)))
    else:
        part = server.get("cpu_partition") or server.get("partition") or "gpu"
        rc, out, err = transport.sh(f"sinfo -h -p {part} -o '%C' | head -1")
        if rc != 0 or "/" not in out:
            raise RuntimeError(err.strip() or "could not read free CPUs")
        free = int(out.strip().split("/")[1])
    return [Slot(server["name"], "cpu", "CPU", 0.0, 0.0, free, idle=free > 0, speed=float(server.get("cpu_speed", 1.0)))]


def discover(server, transport):
    """Slots on one server. Raises on a connection problem; the caller reports it."""
    check_job_limit(server, transport)
    if server["kind"] == "direct":
        rc, out, err = transport.sh(GPU_QUERY)
        if rc != 0:
            raise RuntimeError(err.strip() or "nvidia-smi failed")
        return parse_nvidia(out, server)
    part = server.get("partition") or "gpu"
    rc, out, err = transport.sh(f'scontrol -o -d show node "$(sinfo -h -p {part} -o %N | paste -sd,)"')
    if rc != 0:
        raise RuntimeError(err.strip() or "scontrol failed")
    slots = slurm_slots(out, server)
    if server.get("slices"):
        rc, table, _ = transport.sh("nvidia-smi")
        if rc == 0:
            apply_real_memory(slots, parse_mig_table(table), server)
    return slots


def parse_lfs_quota(out):
    """GiB left in a Lustre quota, from `lfs quota -q -u USER PATH`. None if it cannot be read."""
    p = out.split()
    try:
        used, limit = float(p[1].rstrip("*")), float(p[3])
    except (IndexError, ValueError):
        return None
    return round((limit - used) / 1024 ** 2, 1) if limit > 0 else None


def disk_free_gib(server, transport):
    if server.get("quota_path"):    # on a huge shared disk, what counts is this account's quota
        rc, out, _ = transport.sh(f'lfs quota -q -u "$USER" {server["quota_path"]}')
        left = parse_lfs_quota(out) if rc == 0 else None
        if left is not None:
            return left
    rc, out, _ = transport.sh(f'mkdir -p "$HOME/{server["root"]}" && df -BG --output=avail "$HOME/{server["root"]}" | tail -1')
    return float(out.strip().rstrip("G")) if rc == 0 and out.strip().rstrip("G").isdigit() else None
