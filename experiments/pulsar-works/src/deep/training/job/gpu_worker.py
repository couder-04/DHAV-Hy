"""GPU workers for S2 job 1 (contract E): one process per GPU (or several, as MPS clients), the data resident once per
process, many runs side by side, each on its own CUDA stream with its own model, optimiser and RNG state.

The trainer is reached through one adapter, so integration only has to point TRAINER at it (contract C):
    train_run(config, data_view, out_dir, device, stream=None) -> run dir with DONE.json, metrics.jsonl, val_pred.npz
The data loader (LOADER) opens the pack once per process: trainer.resident(view, device) when the trainer has it (the
GPU copy of what training reads: seen frames, labels, masks, offsets), else the memory-mapped PackedView.

Pool(gpus, ...) starts the processes (spawn: CUDA_VISIBLE_DEVICES is set before torch loads, so each process sees one
card as cuda:0). LocalPool runs the same API in this process (CPU tests, device "cpu").
"""
import importlib
import itertools
import multiprocessing as mp
import os
import queue
import threading
import time
import traceback
from concurrent.futures import Future
from pathlib import Path

TRAINER = os.environ.get("S2_TRAINER", "deep.training.trainer:train_run")
LOADER = os.environ.get("S2_LOADER", "deep.training.job.gpu_worker:default_loader")


def resolve(spec):
    """'module:function' -> the function (callables pass through)."""
    if callable(spec):
        return spec
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def default_loader(data, device, sets=("train", "val_fit", "val_score", "val_heldout")):
    """Open the pack once (SHA-256 of every mapped file checked); trainer.resident(view, device) if it exists."""
    from deep.data import pack as PK
    view = PK.open_packed(data, sets=sets, verify_hashes=True)
    info = {"ok": True, "rows": int(view.n_rows), "episodes": int(len(view)), "hashes": "verified",
            "views": {s: int(sum(1 for e in view.eps if view.set_of(e) == s)) for s in sets}}
    try:
        tr = importlib.import_module(TRAINER.split(":")[0])
        if hasattr(tr, "resident"):
            view = tr.resident(view, device)
            info["resident"] = "trainer.resident"
            info.update(getattr(view, "sizes", {}) or {})
    except ImportError:
        info["resident"] = "memmap (no trainer module)"
    return view, info


def _stream(device):
    if not str(device).startswith("cuda"):
        return None
    import torch
    return torch.cuda.Stream(device=device)


def run_one(trainer, cfg, view, out_dir, device):
    """One run on its own stream (CUDA) or plainly (CPU)."""
    s = _stream(device)
    if s is None:
        return trainer(cfg, view, out_dir, device, stream=None)
    import torch
    with torch.cuda.stream(s):
        out = trainer(cfg, view, out_dir, device, stream=s)
    s.synchronize()
    return out


# ----------------------------------------------------------------------------- in this process
class LocalWorker:
    def __init__(self, gpu, data, device="cpu", trainer=TRAINER, loader=LOADER):
        self.gpu, self.data, self.device = gpu, data, device
        self.trainer, self.loader = trainer, loader
        self.view, self.info = None, None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self.view is None:
                self.view, self.info = resolve(self.loader)(self.data, self.device)
        return dict(self.info)

    def submit(self, cfg, out_dir):
        if self.view is None:
            self.load()
        f = Future()

        def go():
            try:
                f.set_result(run_one(resolve(self.trainer), cfg, self.view, str(out_dir), self.device))
            except Exception as e:                     # noqa: BLE001
                f.set_exception(e)
        threading.Thread(target=go, daemon=True).start()
        return f

    def close(self):
        pass


# ----------------------------------------------------------------------------- one process per GPU
def _proc_main(gpu, data, device, trainer, loader, req, res, env):
    os.environ.update(env)
    trainer_fn, view = None, None

    def go(i, cfg, out_dir):
        try:
            r = run_one(trainer_fn, cfg, view, out_dir, device)
            res.put({"id": i, "ok": True, "out": str(r)})
        except Exception as e:                         # noqa: BLE001
            res.put({"id": i, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=5)})

    while True:
        msg = req.get()
        if msg["op"] == "quit":
            return
        if msg["op"] == "load":
            try:
                trainer_fn = resolve(trainer)
                if view is None:
                    view, info = resolve(loader)(data, device)
                else:
                    info = {"ok": True, "note": "already resident"}
                res.put({"id": msg["id"], "ok": True, "out": info})
            except Exception as e:                     # noqa: BLE001
                res.put({"id": msg["id"], "ok": False, "error": f"{type(e).__name__}: {e}",
                         "trace": traceback.format_exc(limit=5)})
        elif msg["op"] == "run":
            if trainer_fn is None:
                res.put({"id": msg["id"], "ok": False, "error": "run before load"})
                continue
            threading.Thread(target=go, args=(msg["id"], msg["cfg"], msg["out_dir"]), daemon=True).start()


class ProcWorker:
    """A spawned process holding one card; requests by queue, results routed to Futures."""

    _ids = itertools.count()

    def __init__(self, gpu, data, device=None, trainer=TRAINER, loader=LOADER, env=None):
        ctx = mp.get_context("spawn")
        self.gpu = gpu
        self.req, self.res = ctx.Queue(), ctx.Queue()
        env = dict(env or {})
        if device is None:
            env.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
            device = "cuda:0"
        self.device = device
        self.proc = ctx.Process(target=_proc_main, args=(gpu, data, device, trainer, loader, self.req, self.res, env),
                                daemon=True, name=f"s2gpu{gpu}")
        self.proc.start()
        self.futs = {}
        self._alive = True
        threading.Thread(target=self._route, daemon=True).start()

    def _route(self):
        while self._alive:
            try:
                m = self.res.get(timeout=0.5)
            except queue.Empty:
                if not self.proc.is_alive():
                    for f in self.futs.values():
                        if not f.done():
                            f.set_exception(RuntimeError(f"GPU {self.gpu} worker died (exit {self.proc.exitcode})"))
                    return
                continue
            f = self.futs.pop(m["id"], None)
            if f is None:
                continue
            if m["ok"]:
                f.set_result(m["out"])
            else:
                f.set_exception(RuntimeError(m["error"] + "\n" + m.get("trace", "")))

    def _send(self, op, **kw):
        i = next(self._ids)
        f = Future()
        self.futs[i] = f
        self.req.put({"op": op, "id": i, **kw})
        return f

    def load(self):
        return self._send("load").result()

    def submit(self, cfg, out_dir):
        return self._send("run", cfg=cfg, out_dir=str(out_dir))

    def close(self, timeout=10):
        self._alive = False
        try:
            self.req.put({"op": "quit"})
        except (OSError, ValueError):
            pass
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()


class Pool:
    """Workers per card (procs_per_gpu > 1 = MPS clients, runs spread round robin). run() blocks one scheduler
    thread until its run ends; on the stop flag it stops waiting (the run keeps its checkpoint)."""

    def __init__(self, gpus, data, procs_per_gpu=1, local=False, device=None, trainer=TRAINER, loader=LOADER):
        self.workers = {}
        for g in gpus:
            if local:
                self.workers[g] = [LocalWorker(g, data, device or "cpu", trainer, loader)
                                   for _ in range(procs_per_gpu)]
            else:
                self.workers[g] = [ProcWorker(g, data, device, trainer, loader) for _ in range(procs_per_gpu)]
        self._rr = {g: itertools.cycle(ws) for g, ws in self.workers.items()}

    def load(self, gpu):
        t = time.time()
        infos = [w.load() for w in self.workers[gpu]]
        out = dict(infos[0])
        out.update(processes=len(infos), load_s=round(time.time() - t, 2))
        return out

    def run(self, gpu, cfg, out_dir, stop=None, poll=0.2):
        f = next(self._rr[gpu]).submit(cfg, out_dir)
        while True:
            try:
                return f.result(timeout=poll)
            except TimeoutError:
                pass
            except Exception:
                raise
            if stop is not None and stop.is_set():
                raise RuntimeError(f"stopped while {Path(out_dir).name} was running (checkpoint kept)")

    def close(self):
        for ws in self.workers.values():
            for w in ws:
                w.close()


def LocalPool(gpus, data, trainer=TRAINER, loader=LOADER, device="cpu", procs_per_gpu=1):
    return Pool(gpus, data, procs_per_gpu=procs_per_gpu, local=True, device=device, trainer=trainer, loader=loader)
