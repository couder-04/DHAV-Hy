"""The real adapter of every graph ID (REAL) and the graph-ID list; NotWired stand-ins."""

from collections.abc import Callable
from typing import Any

from deep.jobs.graph.data_tasks import d1, dp, draw, res_
from deep.jobs.graph.gates import aud, gate, gate2, gate3, gate4, l78b, r_, top_arms
from deep.jobs.graph.gpu_runs import e1, k1, k2, k3, k4, k5, s1a, s1r
from deep.jobs.graph.packing import pk, pk0
from deep.jobs.graph.preflight import c1s, g0, p0, pre_b0, pre_frz, pre_sp, pre_stg, tel
from deep.jobs.graph.scoring import sc
from deep.jobs.graph.task_model import NotWired, Task
from deep.jobs.scheduling.call import Call


def not_wired(what: str) -> Callable[[Call, Task], dict[str, Any]]:
    """Return an adapter that raises NotWired(what): the task fails in its own scope."""

    def fn(call: Call, task: Task) -> dict[str, Any]:
        raise NotWired(what)

    fn.__name__ = "not_wired"
    return fn


REAL = {
    "B0": pre_b0,
    "SP": pre_sp,
    "FRZ": pre_frz,
    "STG": pre_stg,
    "P0": p0,
    "TEL": tel,
    "C1S": c1s,
    "C1A": not_wired("C1A per-arm causality / reset / NaN / count through the production loader"),
    "G0": g0,
    "DP": dp,
    "DRAW": draw,
    "D1": d1,
    "N1": not_wired("N1 per-wheel sim fixtures (collect.py)"),
    "XC": not_wired("XC stress collect (collect.py)"),
    "XV": not_wired("XV stress-set checks"),
    "WNULL": not_wired("WNULL null calibration of the frozen win rule"),
    "L8E": not_wired("L8E export + latency proxy"),
    "PK0": pk0,
    "RES": res_,
    "GATE1": gate,
    "C2": not_wired("C2 baselines on the packed view"),
    "S1R": s1r,
    "S1A": s1a,
    "K1": k1,
    "K2": k2,
    "K3": k3,
    "PK": pk,
    "AUD": aud,
    "GATE2": gate2,
    "K4": k4,
    "K5": k5,
    "GATE3": gate3,
    "E1": e1,
    "EX": e1,
    "SC": sc,
    "N4": not_wired("N4 motor leak check on paired-cap worlds"),
    "GATE4": gate4,
    "L6": e1,
    "SC6": sc,
    "L7": not_wired("L7 stress inference per cell"),
    "GAIT": e1,
    "L8": not_wired("L8 export parity / N11"),
    "L78B": l78b,
    "R": r_,
    "P6": lambda call, t: {"ok": True, "top_arms": top_arms(call.ctx)},
}
GRAPH_IDS = [
    "B0",
    "SP",
    "FRZ",
    "STG",
    "P0",
    "TEL",
    "C1S",
    "C1A",
    "G0",
    "DP",
    "DRAW",
    "N1",
    "XC",
    "XV",
    "WNULL",
    "L8E",
    "PK0",
    "D1",
    "RES",
    "GATE1",
    "C2",
    "S1R",
    "S1A",
    "K1",
    "K2",
    "K3",
    "PK",
    "AUD",
    "GATE2",
    "K4",
    "K5",
    "GATE3",
    "E1",
    "EX",
    "SC",
    "N4",
    "GATE4",
    "L6",
    "SC6",
    "L7",
    "GAIT",
    "L8",
    "L78B",
    "R",
]
