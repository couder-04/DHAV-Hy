"""Settings of the S2 round 2 node job (brief_s2_round2.md sections B, B2, B3)."""

from dataclasses import dataclass, field
from pathlib import Path

SPEED_FLOOR_SHARE = 0.70  # a packed run keeps >= 70 % of its alone speed (B, B3)
RAM_CEILING_SHARE = 0.85  # default: node RAM stays under 85 % (B3); job option --ram-ceiling
GPU_MEMORY_CEILING_SHARE = 0.90  # packing stops before 90 % of a GPU's memory
FILL_STOP_BEFORE_END_S = 3600.0  # no new fill item in the last hour (B3)
SMOKE_BASES = ("tcn_store", "tcn", "lru", "attn_full")  # attn_full = K5 on 60 s sequences
MAIN_UPDATES = 69_660  # 3x the screen's 23,220 (D31)


@dataclass(frozen=True)
class SmokeSettings:
    """Short stitched runs that measure speed and memory per base, alone and packed."""

    updates: int = 300
    log_every: int = 50
    max_runs_per_gpu: int = 8
    packing_rule: str = "throughput"  # or "speed_floor" (brief B: >= 70 % of alone speed)
    probe_counts: tuple[int, ...] = ()  # runs per GPU to measure; () = 1, 2, ... max_runs_per_gpu
    is_redo: bool = False  # measure again although an earlier submission finished the smoke stage


@dataclass(frozen=True)
class CollectionSettings:
    """Round 3 collection on the spare cores; off when `command_prefix` is empty."""

    command_prefix: tuple[str, ...] = ()
    out_dir: Path | None = None
    episodes_per_batch: int = 399  # a multiple of matched-worlds K = 3
    max_failed_batches: int = 5  # consecutive failures stop the collection (no busy loop)
    target_episodes: int = 0  # 0 = until the main training ends
    first_seed: int = 300_000
    niceness: int = 10
    ram_ceiling_share: float = RAM_CEILING_SHARE  # pause above, resume 5 points below
    batch_prefix: str = "s2_round3_batch"  # batch folder names; round 4 uses its own


@dataclass(frozen=True)
class FillSettings:
    """Which B3 fill items may start (the user may strike any before the job)."""

    items: tuple[str, ...] = ("extra_seeds", "other_arms", "lru_6x", "long_run_stress")


@dataclass(frozen=True)
class JobSettings:
    """Everything the round 2 job reads; built once from the command line."""

    pack: Path
    split: Path
    out: Path
    devices: tuple[str, ...]
    cpu_count: int
    walltime_end_s: float  # epoch seconds when the scheduler kills the job
    python: str
    reference_dir: Path | None = None  # design CSVs for the full-data reference match
    collect_root: Path | None = None  # s2_collect_* folders for the data tables
    threads_per_run: int = 2
    report_workers: int = 2
    smoke: SmokeSettings = SmokeSettings()
    collection: CollectionSettings = CollectionSettings()
    fill: FillSettings = FillSettings()
    is_dry: bool = False
    smoke_only: bool = False
    run_names: tuple[str, ...] = field(default_factory=tuple)  # empty = every main run
    config_overrides: dict = field(default_factory=dict)  # dry runs: tiny nets and budgets
