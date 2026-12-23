"""Pre-flight of the round 2 job: the pack and split against the KNOWN totals, GPUs, disk.

Lesson of 26 Nov: a pack check compares with the known numbers, not only with the split.
"""

import shutil

from deep.jobs.round2.settings import JobSettings

KNOWN_SET_EPISODES = {"val_score": 2102, "val_heldout": 3755}  # job 812102, split f3282695...
KNOWN_OPEN_EPISODES = 24_779  # job 812917: the pack without its sealed test shard (16 folders)
MIN_FREE_DISK_GB = 50.0


class PreflightError(RuntimeError):
    """An input does not match what the round 2 job was planned on."""


def check_inputs(settings: JobSettings) -> dict:
    """Return the checked counts; raise PreflightError on a mismatch (dry runs skip totals)."""
    from deep.training import sources  # noqa: PLC0415 - numpy-only, but keep the job import light

    source = sources.PackedSource(settings.pack, settings.split)
    counts = {name: len(episodes) for name, episodes in source.sets.items()}
    pack_episodes = len(source.view)
    free_gb = shutil.disk_usage(settings.out).free / 1e9
    record = dict(
        sets=counts,
        pack_episodes=pack_episodes,
        split_hash=source.split_id,
        free_disk_gb=round(free_gb, 1),
        devices=list(settings.devices),
    )
    if settings.is_dry:
        return record
    problems = [
        f"{name}: {counts.get(name)} episodes, expected {expected}"
        for name, expected in KNOWN_SET_EPISODES.items()
        if counts.get(name) != expected
    ]
    if pack_episodes != KNOWN_OPEN_EPISODES:
        problems.append(
            f"pack (test shard sealed): {pack_episodes} episodes, expected {KNOWN_OPEN_EPISODES}"
        )
    if free_gb < MIN_FREE_DISK_GB:
        problems.append(f"free disk {free_gb:.0f} GB < {MIN_FREE_DISK_GB:.0f} GB")
    problems += _gpu_problems(settings)
    if problems:
        raise PreflightError("; ".join(problems))
    return record


def _gpu_problems(settings: JobSettings) -> list[str]:
    import torch  # noqa: PLC0415

    wanted = [device for device in settings.devices if device.startswith("cuda")]
    if len(wanted) > torch.cuda.device_count():
        return [f"{len(wanted)} GPUs requested, {torch.cuda.device_count()} visible"]
    return []
