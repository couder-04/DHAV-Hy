"""The B3 fill queue: extra work that starts only on room left after every main run is placed.

Items, in the brief's order (each switchable off): 1 seeds 3 and 4 for switches without a clear
three-seed win (and their bases), 2 tok / lru_wide / mtgru base stitched x 3 seeds, 3 lru base at 6x
updates, 4 the 60 s long-run stress check on every finished checkpoint. Item 5 (CPU report per run)
is the per-run report the job runs anyway. Fill runs are named and marked "fill".
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.jobs.round2.gpu_pool import RunTask
from deep.jobs.round2.settings import MAIN_UPDATES

EXTRA_SEEDS = (3, 4)
OTHER_ARMS = ("tok", "lru_wide", "mtgru")
LRU_LONG_UPDATES = 6 * 23_220  # 139,320 (B3 item 3)
ITEM_ORDER = ("extra_seeds", "other_arms", "lru_6x", "long_run_stress")


def stitched_config(name: str, arch: str, seed: int, updates: int) -> dict[str, Any]:
    """Return a round 2 style config: the screen's settings, stitched, `updates` updates."""
    return {
        "name": name,
        "arch": arch,
        "train": {"seed": seed, "updates": updates, "stitch": {"enabled": True}},
    }


@dataclass
class FillPlanner:
    """Builds fill tasks as their inputs appear; never repeats one."""

    items: tuple[str, ...]
    runs_dir: Path
    main_configs: dict[str, dict[str, Any]]
    planned: set[str] = field(default_factory=set)

    def static_tasks(self) -> list[tuple[int, dict[str, Any]]]:
        """Return (item rank, config) of items 2 and 3, known before any result."""
        configs = []
        if "other_arms" in self.items:
            for arch in OTHER_ARMS:
                configs += [
                    (
                        ITEM_ORDER.index("other_arms"),
                        stitched_config(f"{arch}_base_s{seed}", arch, seed, MAIN_UPDATES),
                    )
                    for seed in range(3)
                ]
        if "lru_6x" in self.items:
            configs += [
                (
                    ITEM_ORDER.index("lru_6x"),
                    stitched_config(f"lru_base6x_s{seed}", "lru", seed, LRU_LONG_UPDATES),
                )
                for seed in range(3)
            ]
        return self._new(configs)

    def extra_seed_tasks(self, unclear_arms: list[str]) -> list[tuple[int, dict[str, Any]]]:
        """Return seeds 3 and 4 of every unclear switch arm and of its base."""
        if "extra_seeds" not in self.items:
            return []
        configs = []
        for arm in unclear_arms:
            base = f"{arm.rpartition('_')[0]}_base"
            for source_arm in (arm, base):
                template = self.main_configs.get(f"{source_arm}_s0")
                if template is None:
                    continue
                for seed in EXTRA_SEEDS:
                    config = json.loads(json.dumps(template))
                    config["name"] = f"{source_arm}_s{seed}"
                    config["train"]["seed"] = seed
                    configs.append((ITEM_ORDER.index("extra_seeds"), config))
        return self._new(configs)

    def long_run_task(self, run_dir: Path, command: list[str]) -> RunTask | None:
        """Return the 60 s stress check of one finished run (item 4), once."""
        name = f"long60_{run_dir.name}"
        if "long_run_stress" not in self.items or name in self.planned:
            return None
        self.planned.add(name)
        return RunTask(
            name,
            {},
            run_dir.parent.parent / "fill_long_run" / run_dir.name,
            kind="fill",
            command=command,
        )

    def _new(self, configs: list[tuple[int, dict[str, Any]]]) -> list[tuple[int, dict[str, Any]]]:
        fresh = [(rank, config) for rank, config in configs if config["name"] not in self.planned]
        self.planned.update(config["name"] for _, config in fresh)
        return fresh
