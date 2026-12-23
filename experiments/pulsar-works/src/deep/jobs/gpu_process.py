"""One spawned process per card: the worker main loop and ProcWorker, which routes its results."""

import contextlib
import itertools
import multiprocessing as mp
import os
import queue
import threading
import traceback
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from deep.jobs.worker_spec import WorkerOptions, WorkerSpec, resolve, run_one

TRACE_FRAMES = 5
ROUTE_POLL_S = 0.5


def error_message(request_id: int, error: Exception) -> dict[str, Any]:
    """Return the result message of a failed request (error text and the last trace frames)."""
    return {
        "id": request_id,
        "ok": False,
        "error": f"{type(error).__name__}: {error}",
        "trace": traceback.format_exc(limit=TRACE_FRAMES),
    }


def worker_main(spec: WorkerSpec, requests: mp.Queue, results: mp.Queue) -> None:
    """Run in the spawned process: load the data once, then run each request in a thread."""
    os.environ.update(spec.env)
    device, options = spec.options.device, spec.options
    loaded = {"trainer": None, "view": None}

    def run(request_id: int, config: dict, out_dir: str) -> None:
        try:
            result = run_one(loaded["trainer"], config, loaded["view"], out_dir, device)
            results.put({"id": request_id, "ok": True, "out": str(result)})
        except Exception as error:  # reported to the scheduler, the worker goes on
            results.put(error_message(request_id, error))

    while True:
        message = requests.get()
        if message["op"] == "quit":
            return
        if message["op"] == "load":
            try:
                loaded["trainer"] = resolve(options.trainer)
                if loaded["view"] is None:
                    loaded["view"], info = resolve(options.loader)(spec.data, device)
                else:
                    info = {"ok": True, "note": "already resident"}
                results.put({"id": message["id"], "ok": True, "out": info})
            except Exception as error:  # reported to the scheduler (RES fails)
                results.put(error_message(message["id"], error))
        elif message["op"] == "run":
            if loaded["trainer"] is None:
                results.put({"id": message["id"], "ok": False, "error": "run before load"})
                continue
            arguments = (message["id"], message["cfg"], message["out_dir"])
            threading.Thread(target=run, args=arguments, daemon=True).start()


class ProcWorker:
    """A spawned process holding one card; requests by queue, results routed to Futures."""

    _ids = itertools.count()

    def __init__(self, spec: WorkerSpec) -> None:
        process_context = mp.get_context("spawn")
        self.gpu = spec.gpu
        self.req, self.res = process_context.Queue(), process_context.Queue()
        env = dict(spec.env)
        device = spec.options.device
        if device is None:
            # The process sees only its card, as cuda:0 (set before torch loads).
            env.setdefault("CUDA_VISIBLE_DEVICES", str(spec.gpu))
            device = "cuda:0"
        self.device = device
        options = WorkerOptions(device, spec.options.trainer, spec.options.loader)
        process_spec = WorkerSpec(spec.gpu, spec.data, options, env)
        self.proc = process_context.Process(
            target=worker_main,
            args=(process_spec, self.req, self.res),
            daemon=True,
            name=f"s2gpu{spec.gpu}",
        )
        self.proc.start()
        self.futs = {}
        self._alive = True
        threading.Thread(target=self._route, daemon=True).start()

    def _fail_waiting(self) -> None:
        """Fail every Future still waiting: the worker process died."""
        for future in self.futs.values():
            if not future.done():
                message = f"GPU {self.gpu} worker died (exit {self.proc.exitcode})"
                future.set_exception(RuntimeError(message))

    def _route(self) -> None:
        while self._alive:
            try:
                message = self.res.get(timeout=ROUTE_POLL_S)
            except queue.Empty:
                if not self.proc.is_alive():
                    self._fail_waiting()
                    return
                continue
            future = self.futs.pop(message["id"], None)
            if future is None:
                continue
            if message["ok"]:
                future.set_result(message["out"])
            else:
                error_text = message["error"] + "\n" + message.get("trace", "")
                future.set_exception(RuntimeError(error_text))

    def _send(self, operation: str, **fields: object) -> Future:
        request_id = next(self._ids)
        future = Future()
        self.futs[request_id] = future
        self.req.put({"op": operation, "id": request_id, **fields})
        return future

    def load(self) -> dict[str, Any]:
        """Load the data in the worker process; return the loader's info."""
        return self._send("load").result()

    def submit(self, config: dict, out_dir: str | Path) -> Future:
        """Send one run to the worker process; return its Future."""
        return self._send("run", cfg=config, out_dir=str(out_dir))

    def close(self, timeout_s: float = 10) -> None:
        """Ask the process to quit; terminate it after timeout_s."""
        self._alive = False
        with contextlib.suppress(OSError, ValueError):  # the queue is gone with a dead process
            self.req.put({"op": "quit"})
        self.proc.join(timeout_s)
        if self.proc.is_alive():
            self.proc.terminate()
