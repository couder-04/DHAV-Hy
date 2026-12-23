"""Atomic writes, two-generation checkpoints, RNG state and the resume trim of metrics.jsonl."""

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from deep.training.hashing import sha_file

LOG = logging.getLogger("s2.trainer")
SLOTS = ("slot0", "slot1")


# The test hook's exception; tests catch it by this name.
class Killed(RuntimeError):  # noqa: N818
    """Raised by the `_kill_at` test hook: the run stops as if killed (no final checkpoint)."""


def atomic_torch(payload: object, path: str | Path) -> None:
    """Write payload with torch.save through a temporary file, flushed to disk."""
    import torch  # noqa: PLC0415 - torch loads when a checkpoint is written

    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "wb") as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def atomic_json(path: str | Path, payload: object) -> None:
    """Write payload as sorted, indented JSON through a temporary file, flushed to disk."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w") as file:
        json.dump(payload, file, indent=1, sort_keys=True, default=float)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def save_checkpoint(ck_dir: str | Path, slot: str, state: dict[str, Any], key: str) -> None:
    """Write state to ck_dir/<slot>.pt (atomic), then its sidecar <slot>.json (SHA-256, resume key).

    A kill between the two leaves a sidecar that no longer matches: that generation is skipped and
    the other one is used.
    """
    ck_dir = Path(ck_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    path = ck_dir / f"{slot}.pt"
    atomic_torch(state, path)
    sidecar = dict(
        file=path.name,
        sha256=sha_file(path),
        update=int(state["update"]),
        resume_key=key,
        time=time.time(),
    )
    atomic_json(ck_dir / f"{slot}.json", sidecar)


def generation_problem(sidecar_path: Path, path: Path) -> tuple[dict | None, str | None]:
    """Return (sidecar, None) for an intact generation, or (None, the reason it is corrupt)."""
    try:
        with open(sidecar_path) as file:
            sidecar = json.load(file)
    except (OSError, ValueError) as error:
        return None, f"sidecar unreadable: {error}"
    if not path.exists():
        return None, "checkpoint file missing"
    digest = sha_file(path)
    if digest != sidecar.get("sha256"):
        return None, f"SHA-256 {digest[:12]} != sidecar {str(sidecar.get('sha256'))[:12]}"
    return sidecar, None


def load_checkpoint(ck_dir: str | Path, key: str) -> tuple[dict | None, str | None, list]:
    """Return the newest valid generation as (state, slot, rejected), or (None, None, rejected).

    rejected: [(slot, reason)] for generations skipped as corrupt. Raises if a valid generation has
    another resume key (this folder belongs to another config) or if every generation present is
    corrupt.
    """
    import torch  # noqa: PLC0415 - torch loads when a checkpoint is read

    ck_dir = Path(ck_dir)
    found, rejected = [], []
    for slot in SLOTS:
        sidecar_path, path = ck_dir / f"{slot}.json", ck_dir / f"{slot}.pt"
        if not sidecar_path.exists() and not path.exists():
            continue
        sidecar, problem = generation_problem(sidecar_path, path)
        if problem is not None:
            rejected.append((slot, problem))
            continue
        if sidecar.get("resume_key") != key:
            raise ValueError(
                f"{path}: resume key {str(sidecar.get('resume_key'))[:12]} != "
                f"this run's {key[:12]} "
                f"(another config, code, data, split, seed or precision): use a fresh --out"
            )
        found.append((int(sidecar["update"]), slot, path))
    if rejected:
        LOG.warning("checkpoint generations rejected: %s", rejected)
    if not found:
        if rejected:
            raise RuntimeError(f"{ck_dir}: every checkpoint generation is corrupt: {rejected}")
        return None, None, rejected
    update, slot, path = max(found)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("resume_key") != key or int(state["update"]) != update:
        raise RuntimeError(f"{path}: content does not match its sidecar")
    return state, slot, rejected


def rng_state() -> dict[str, Any]:
    """Return the torch, numpy, python (and CUDA) RNG states."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    state = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore the RNG states rng_state() returned."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def trim_metrics(path: Path, upto: int) -> None:
    """Keep only the metrics lines of updates <= upto (a resumed run rewrites the rest)."""
    if not path.exists():
        return
    records = path.read_text()
    lines = records.splitlines(keepends=True)
    keep = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                break  # only an unterminated final write can be torn
            raise
        if record["update"] <= upto:
            keep.append(line if line.endswith("\n") else line + "\n")
    clean = "".join(keep)
    if clean != records:
        temporary_path = path.with_name(path.name + ".tmp")
        temporary_path.write_text(clean)
        os.replace(temporary_path, path)
