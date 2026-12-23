"""GPU workers for S2 job 1 (contract E).

One process per GPU (or several, as MPS clients), the data resident once per process, many runs side
by side, each on its own CUDA stream with its own model, optimiser and RNG state.

The trainer is reached through one adapter, so integration only has to point TRAINER at it
(contract C):
    train_run(config, data_view, out_dir, device, stream=None)
        -> run dir with DONE.json, metrics.jsonl, val_pred.npz
The data loader (LOADER) opens the pack once per process: trainer.resident(view, device) when the
trainer has it (the GPU copy of what training reads: seen frames, labels, masks, offsets), else the
memory-mapped PackedView.

Pool(gpus, ...) starts the processes (spawn: CUDA_VISIBLE_DEVICES is set before torch loads, so each
process sees one card as cuda:0). local_pool runs the same API in this process (CPU tests, device
"cpu").
"""

import importlib
import itertools
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from deep.jobs.gpu_process import ProcWorker
from deep.jobs.worker_spec import (
    LOADER,
    TRAINER,
    WorkerOptions,
    WorkerSpec,
    resolve,
    run_one,
)

__all__ = ["LOADER", "TRAINER", "Pool", "WorkerOptions", "default_loader", "local_pool"]
DEFAULT_SETS = ("train", "val_fit", "val_score", "val_heldout")


def set_counts(view: Any, sets: tuple[str, ...]) -> dict[str, int]:  # noqa: ANN401 - PackedView
    """Return the number of episodes of each set in a packed view."""
    return {
        set_name: sum(
            1 for episode_index in view.episode_indices if view.set_of(episode_index) == set_name
        )
        for set_name in sets
    }


def default_loader(
    data: str | Path, device: str, sets: tuple[str, ...] = DEFAULT_SETS
) -> tuple[Any, dict[str, Any]]:
    """Open the pack once (SHA-256 of every mapped file checked); return (view, info).

    The view is trainer.resident(view, device) when the trainer module has it.
    """
    from deep.data import pack  # noqa: PLC0415 - loaded in the worker process

    view = pack.open_packed(data, sets=sets, verify_hashes=True)
    info = {
        "ok": True,
        "rows": int(view.row_count),
        "episodes": int(len(view)),
        "hashes": "verified",
        "views": set_counts(view, sets),
    }
    try:
        trainer_module = importlib.import_module(TRAINER.split(":")[0])
        if hasattr(trainer_module, "resident"):
            view = trainer_module.resident(view, device)
            info["resident"] = "trainer.resident"
            info.update(getattr(view, "sizes", {}) or {})
    except ImportError:
        info["resident"] = "memmap (no trainer module)"
    return view, info


class LocalWorker:
    """One worker in this process (CPU tests, the dry run): data loaded once, runs in threads."""

    def __init__(self, spec: WorkerSpec) -> None:
        self.gpu, self.data = spec.gpu, spec.data
        self.device = spec.options.device or "cpu"
        self.trainer, self.loader = spec.options.trainer, spec.options.loader
        self.view, self.info = None, None
        self._lock = threading.Lock()

    def load(self) -> dict[str, Any]:
        """Load the data once; return the loader's info."""
        with self._lock:
            if self.view is None:
                self.view, self.info = resolve(self.loader)(self.data, self.device)
        return dict(self.info)

    def submit(self, config: dict, out_dir: str | Path) -> Future:
        """Start one run in a thread; return its Future."""
        if self.view is None:
            self.load()
        future = Future()

        def run() -> None:
            try:
                trainer = resolve(self.trainer)
                future.set_result(run_one(trainer, config, self.view, str(out_dir), self.device))
            except Exception as error:  # the error reaches the caller through the Future
                future.set_exception(error)

        threading.Thread(target=run, daemon=True).start()
        return future

    def close(self) -> None:
        """Nothing to close in this process."""


class Pool:
    """Workers per card (procs_per_gpu > 1 = MPS clients, runs spread round robin).

    run() blocks one scheduler thread until its run ends; on the stop flag it stops waiting (the run
    keeps its checkpoint).
    """

    def __init__(
        self,
        gpus: list[int] | tuple[int, ...],
        data: Any,  # noqa: ANN401 - a pack folder (workers load it) or None in the dry run
        *,
        procs_per_gpu: int = 1,
        is_local: bool = False,
        options: WorkerOptions | None = None,
    ) -> None:
        options = options or WorkerOptions()
        worker_class = LocalWorker if is_local else ProcWorker
        self.workers = {
            gpu: [worker_class(WorkerSpec(gpu, data, options)) for _ in range(procs_per_gpu)]
            for gpu in gpus
        }
        self._rr = {gpu: itertools.cycle(workers) for gpu, workers in self.workers.items()}

    def load(self, gpu: int) -> dict[str, Any]:
        """Load the data on every worker of one card; return the first info with counts."""
        start_s = time.time()
        infos = [worker.load() for worker in self.workers[gpu]]
        info = dict(infos[0])
        info.update(processes=len(infos), load_s=round(time.time() - start_s, 2))
        return info

    def run(
        self,
        gpu: int,
        config: dict,
        out_dir: str | Path,
        stop: threading.Event | None = None,
        poll_s: float = 0.2,
    ) -> Any:  # noqa: ANN401 - the trainer's run dir
        """Run one training on the next worker of this card; wait for it unless stop is set."""
        future = next(self._rr[gpu]).submit(config, out_dir)
        while True:
            try:
                return future.result(timeout=poll_s)
            except TimeoutError:
                pass
            if stop is not None and stop.is_set():
                name = Path(out_dir).name
                raise RuntimeError(f"stopped while {name} was running (checkpoint kept)")

    def close(self) -> None:
        """Close every worker."""
        for workers in self.workers.values():
            for worker in workers:
                worker.close()


def local_pool(
    gpus: list[int] | tuple[int, ...],
    data: Any,  # noqa: ANN401 - as Pool
    *,
    options: WorkerOptions | None = None,
    procs_per_gpu: int = 1,
) -> Pool:
    """Return a Pool whose workers run in this process (device "cpu" unless options say)."""
    return Pool(gpus, data, procs_per_gpu=procs_per_gpu, is_local=True, options=options)
