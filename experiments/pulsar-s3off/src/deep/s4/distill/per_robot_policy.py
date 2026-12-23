"""Run a batch-1 stateful TorchScript policy once per robot, one private copy each.

The team teachers (dark c787840 and 494e3252) are stacks of hand-written TorchScript wrappers
whose buffers hold one robot's state, and their first op is ``reshape(obs, [1, width])``
(found on the vast 5090, 2 Dec 2026). Rewriting them for a batch would change the teachers, so
each robot gets its own state (``policy_state.py``), reset to a fresh one at its episode start.

The copies live in worker processes, each owning a contiguous block of robots. Threads were not
enough: the per-call Python overhead holds the GIL, so a 61-CPU 5090 host ran the teachers on
about one core (3 Dec 2026). Workers are spawned (the parent holds a CUDA context) and get the
policy as TorchScript bytes.
"""

import io
import math
import multiprocessing
import os
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from deep.s4.distill.policy_state import SwappedPolicy, check_against_copies


def usable_cpu_count() -> int:
    """Return the CPUs this process may really use: affinity, capped by a cgroup v2 quota.

    A vast container saw 256 CPUs but had an 18-CPU quota; 255 pool threads, each opening its
    own OpenMP team, exhausted the thread limit and crashed (exit 139, RTX 3090, 3 Dec 2026).
    """
    count = len(os.sched_getaffinity(0))
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.is_file():
        quota, period = limit.read_text().split()[:2]
        if quota != "max":
            count = min(count, max(1, math.floor(int(quota) / int(period))))
    return count


def _receive(connection: Connection) -> tuple | None:
    """Return the next message, or None once the parent closed its end or exited."""
    try:
        return connection.recv()
    except EOFError:
        return None


def _serve_robots(connection: Connection, policy_bytes: bytes, robot_count: int) -> None:
    """Worker loop: hold one shared policy plus one state per robot of this block.

    Each message is (float32 (robots, width) rows, bool (robots,) active, bool (robots,)
    resets); the answer is float32 (robots, output_width), zero for inactive robots.
    """
    torch.set_num_threads(1)  # batch-1 ops are tiny; one OpenMP team per worker is enough
    policy = torch.jit.load(io.BytesIO(policy_bytes), map_location="cpu").eval()
    swapped = SwappedPolicy(policy, robot_count)
    while (message := _receive(connection)) is not None:
        rows, active, resets, output_width = message
        for robot in np.flatnonzero(resets):
            swapped.reset(int(robot))
        outputs = np.zeros((len(rows), output_width), dtype=np.float32)
        for robot in np.flatnonzero(active):
            row = torch.from_numpy(rows[robot : robot + 1])
            outputs[robot] = swapped.call(int(robot), row).reshape(output_width).numpy()
        connection.send(outputs)


class PerRobotPolicy:
    """Hold one CPU copy of a batch-1 policy per robot, spread over worker processes."""

    def __init__(
        self,
        policy: torch.jit.ScriptModule,
        robot_count: int,
        output_width: int,
        *,
        input_width: int,
        worker_count: int,
    ) -> None:
        policy = policy.cpu().eval()
        check_against_copies(policy, input_width)
        buffer = io.BytesIO()
        torch.jit.save(policy, buffer)
        self.output_width = output_width
        self.pending_resets = np.zeros(robot_count, dtype=bool)
        bounds = np.linspace(0, robot_count, min(worker_count, robot_count) + 1).astype(int)
        self.blocks = [
            (int(start), int(stop)) for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        context = multiprocessing.get_context("spawn")
        self.connections: list[Connection] = []
        self.workers = []
        for start, stop in self.blocks:
            parent_end, child_end = context.Pipe()
            worker = context.Process(
                target=_serve_robots,
                args=(child_end, buffer.getvalue(), stop - start),
                daemon=True,
            )
            worker.start()
            self.connections.append(parent_end)
            self.workers.append(worker)

    def reset(self, robots: Tensor) -> None:
        """Mark bool (robots,) rows to get fresh copies before their next evaluation."""
        self.pending_resets |= robots.detach().cpu().numpy().astype(bool)

    @torch.no_grad()
    def __call__(self, inputs: Tensor, active: Tensor) -> Tensor:
        """Map float (robots, width) inputs to (robots, output_width); inactive rows are zero.

        Only active robots advance their copy's state, so a robot's copy sees exactly the
        ticks of its own episode while its teacher is the selected one.
        """
        self.submit(inputs, active)
        return self.collect()

    def submit(self, inputs: Tensor, active: Tensor) -> None:
        """Send one tick to the workers without waiting (see __call__)."""
        rows = inputs.detach().to("cpu", torch.float32).numpy()
        is_active = active.detach().cpu().numpy().astype(bool)
        for connection, (start, stop) in zip(self.connections, self.blocks, strict=True):
            message = (
                rows[start:stop],
                is_active[start:stop],
                self.pending_resets[start:stop],
                self.output_width,
            )
            connection.send(message)
        self.pending_resets[:] = False
        self.device = inputs.device

    def collect(self) -> Tensor:
        """Wait for the submitted tick and return its (robots, output_width) outputs."""
        outputs = np.concatenate([connection.recv() for connection in self.connections])
        return torch.from_numpy(outputs).to(self.device)

    def close(self) -> None:
        """Stop the workers."""
        for connection in self.connections:
            connection.send(None)
        for worker in self.workers:
            worker.join(timeout=10)
