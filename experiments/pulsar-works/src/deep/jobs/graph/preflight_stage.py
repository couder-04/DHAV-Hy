"""Graph stage 1: PRE outputs, node and code checks, data checks, GATE1 and C2.

The task table is kept as rows (ID, key, resource, scope, rule, then options), so Black is off
inside it.
"""

from deep.jobs.graph.builder import GraphBuilder
from deep.jobs.graph.task_model import key


def add_preflight_tasks(builder: GraphBuilder) -> None:
    """B0, SP, FRZ, STG (made before submission), then P0, TEL, C1S and C1A per arm."""
    # fmt: off
    builder.add(
        "B0", "B0", "pre", "ALL", "tests + reviews + synthetic dry run passed (record)",
        real_data=False,
    )
    builder.add("SP", "SP", "pre", "ALL", "split.json loads, hash matches, test as hashes only")
    builder.add(
        "FRZ", "FRZ", "pre", "ALL",
        "theory cards, rules.json, score spec, contract match their frozen SHA-256",
        real_data=False,
    )
    builder.add(
        "STG", "STG", "pre", "ALL", "every staged file matches the garuda SHA-256",
        needs=["SP"], cpus="spare",
    )
    builder.add(
        "P0", "P0", "cpu", "ALL",
        "env versions; GPUs; cores and RAM; hashes match; no test id readable; trap set",
        needs=["B0", "FRZ", "STG"],
    )
    builder.add(
        "TEL", "TEL", "cpu", "NONE", "samples every 5 s", needs=["P0"], real_data=False, cpus=0
    )
    builder.add(
        "C1S", "C1S", "cpu", "ALL",
        "shared unit + mutation tests, comparator fixtures, seal test, static N6",
        needs=["P0"], real_data=False,
    )
    for arm in builder.arms:
        builder.add(
            "C1A", key("C1A", arm), "cpu", "ARM",
            "prefix outputs change <= 1e-6; reset; NaN backward; params 5 %",
            needs=["P0"], arm=arm, real_data=False,
        )
    # fmt: on


def add_data_check_tasks(builder: GraphBuilder) -> None:
    """G0 per card, DP, DRAW, N1, XC, XV, WNULL, L8E per arm, PK0, D1, RES per card, GATE1, C2."""
    # fmt: off
    for gpu in builder.gpus:
        builder.add(
            "G0", key("G0", gpu), "gpu", "DEVICE",
            "kernels run; scan equals loop (scan fail -> FALLBACK loop)",
            needs=["P0"], gpu=gpu, weight=0.25, real_data=False, cost=5.0,
        )
    builder.add(
        "DP", "DP", "cpu", "ALL", "train+val packed (or verified); manifest; test sealed apart",
        needs=["P0"], cpus=4,
    )
    builder.add(
        "DRAW", "DRAW", "cpu", "ALL",
        "L2.1 VALID; N2 >= 95 % usable per cell; N3 no cross-split copies",
        needs=["P0"], cpus=2,
    )
    builder.add(
        "N1", "N1", "sim", "HEAD", "per-wheel error <= 0.02 m/s, right wheel id", needs=["P0"],
        params={"heads": [f"slip_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]},
    )
    builder.add(
        "XC", "XC", "sim", "HEAD",
        "episodes per cell as in the recipe (stress sets, N4 paired worlds)",
        needs=["P0"], cpus="spare",
    )
    builder.add(
        "XV", "XV", "cpu", "HEAD", "manifest, NaN scan, labels vs world table, counts per cell",
        needs=["XC"],
    )
    builder.add(
        "WNULL", "WNULL", "cpu", "NONE",
        "false winners <= 6.5 % over 1,000 null fixtures (gates GATE4 only)",
        needs=["C1S"], real_data=False, cpus=4,
    )
    for arm in builder.arms:
        builder.add(
            "L8E", key("L8E", arm), "cpu", "NONE",
            "export runs; exact determinism; latency written",
            needs=[key("C1A", arm)], arm=arm, real_data=False,
        )
    builder.add(
        "PK0", "PK0", "gpu", "FALLBACK",
        "first packing number on synthetic shapes (fail: 1 run per GPU)",
        needs=[key("G0", gpu) for gpu in builder.gpus] + [key("C1A", arm) for arm in builder.arms],
        real_data=False, exclusive=True, cost=60.0,
    )
    builder.add(
        "D1", "D1", "cpu", "ALL", "L2.2-L2.7; clocks 1 ms; tags at full rate; push counts",
        needs=["DP", "C1S"], cpus=2,
    )
    for gpu in builder.gpus:
        builder.add(
            "RES", key("RES", gpu), "gpu", "DEVICE",
            "mapped hashes match; views listed with sizes, inside budget",
            needs=["DP", key("G0", gpu)], gpu=gpu, weight=0.25, cost=30.0,
        )
    builder.add(
        "GATE1", "GATE1", "none", "ALL", "ALL-scope checks pass; masks.json written",
        needs=["C1S", "D1", "DRAW"], after=["N1"], cpus=0,
    )
    builder.add(
        "C2", "C2", "cpu", "NONE",
        "priors (driver x age x alive), kinematic, ridge stride 4, hand store; numbers "
        "written; held-out driver uses the age-only prior",
        needs=["GATE1"], cpus=4,
    )
    # fmt: on
