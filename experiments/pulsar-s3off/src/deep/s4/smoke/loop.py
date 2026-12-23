"""Time the S4 per-tick pipeline (simulator step, reader, state builder, terms); no mjlab here.

The pipeline is four callables so the CPU tests can pass stand-ins; the mjlab version is
built in `deep.s4.smoke.mjlab_pipeline`.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s4.env.state_builder import S4StateBuilder, SimulatorReading, TickContext
from deep.s4.terms import TermSpec, evaluate_terms

ACTION_COUNT = 16


@dataclass(frozen=True)
class SmokePipeline:
    """The per-tick work of S4 training without the policy.

    Attributes
    ----------
    step_simulator : Callable[[Tensor], None]
        Advance every robot one policy tick with float32 (env_count, 16) actions.
    read : Callable[[], SimulatorReading]
        Read the simulator into a `SimulatorReading` (the mjlab reader).
    builder : S4StateBuilder
        Turns readings into `S4StepState`.
    terms : tuple[TermSpec, ...]
        Reward and cost terms evaluated on every state.
    """

    step_simulator: Callable[[Tensor], None]
    read: Callable[[], SimulatorReading]
    builder: S4StateBuilder
    terms: tuple[TermSpec, ...]


@dataclass(frozen=True, kw_only=True)
class SmokeRun:
    """How many robots and ticks to time; ``warmup_steps`` are run first and not timed."""

    env_count: int
    step_count: int
    warmup_steps: int
    device: str

    def __post_init__(self) -> None:
        """Reject counts that time nothing."""
        if self.env_count < 1 or self.step_count < 1 or self.warmup_steps < 0:
            raise ValueError("need env_count >= 1, step_count >= 1 and warmup_steps >= 0")


def standing_context(env_count: int, device: str) -> TickContext:
    """Return a zero-command tick context (the commands do not change the work per tick).

    The masses and speeds are placeholders for the term arithmetic, not world values.
    """
    zeros_3 = torch.zeros(env_count, 3, device=device)
    zeros_actions = torch.zeros(env_count, ACTION_COUNT, device=device)
    return TickContext(
        velocity_commands=zeros_3,
        pose_commands=zeros_3.clone(),
        is_command_ramping=torch.zeros(env_count, dtype=torch.bool, device=device),
        heading_target_rad=torch.zeros(env_count, device=device),
        actions=zeros_actions,
        action_std=zeros_actions.clone(),
        max_speed_m_s=torch.ones(env_count, device=device),
        total_mass_kg=torch.ones(env_count, device=device),
        speed_band_index=torch.zeros(env_count, dtype=torch.int64, device=device),
    )


def _synchronise(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _one_tick(pipeline: SmokePipeline, context: TickContext) -> Tensor:
    pipeline.step_simulator(context.actions)
    state = pipeline.builder.build(pipeline.read(), context)
    return evaluate_terms(pipeline.terms, state)


def profile_pipeline(pipeline: SmokePipeline, run: SmokeRun, trace_path: str | None = None) -> dict:
    """Profile a short tick loop and return per-stage self and total CPU times (µs)."""
    context = standing_context(run.env_count, run.device)
    for _ in range(run.warmup_steps):
        _one_tick(pipeline, context)
    stages = ("simulation", "reader", "state", "terms")
    activities = [torch.profiler.ProfilerActivity.CPU]
    if run.device.startswith("cuda"):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profiler:
        for _ in range(run.step_count):
            with torch.profiler.record_function(stages[0]):
                pipeline.step_simulator(context.actions)
            with torch.profiler.record_function(stages[1]):
                reading = pipeline.read()
            with torch.profiler.record_function(stages[2]):
                state = pipeline.builder.build(reading, context)
            with torch.profiler.record_function(stages[3]):
                evaluate_terms(pipeline.terms, state)
    if trace_path is not None:
        profiler.export_chrome_trace(trace_path)
    return {
        event.key: {"calls": event.count, "cpu_us": event.cpu_time_total}
        for event in profiler.key_averages()
        if event.key in stages
    }


def time_pipeline(pipeline: SmokePipeline, run: SmokeRun) -> dict:
    """Run warm-up and timed ticks; return the throughput report (JSON-ready).

    Returns
    -------
    dict
        ``env_count``, ``step_count``, ``elapsed_s``, ``steps_per_s`` (policy ticks of the
        whole batch per second), ``robot_steps_per_s`` (x env_count), the `vram_report` fields
        (None on the CPU) and ``term_values_finite`` (every timed term value finite).
    """
    context = standing_context(run.env_count, run.device)
    for _ in range(run.warmup_steps):
        _one_tick(pipeline, context)
    if run.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(run.device)
    _synchronise(run.device)
    # Kept on the device: a host read every tick would add a sync to the timed loop.
    is_finite = torch.ones((), dtype=torch.bool, device=run.device)
    start_s = time.perf_counter()
    for _ in range(run.step_count):
        term_values = _one_tick(pipeline, context)
        is_finite &= torch.isfinite(term_values).all()
    _synchronise(run.device)
    elapsed_s = time.perf_counter() - start_s
    steps_per_s = run.step_count / elapsed_s
    return {
        "env_count": run.env_count,
        "step_count": run.step_count,
        "warmup_steps": run.warmup_steps,
        "device": run.device,
        "elapsed_s": elapsed_s,
        "steps_per_s": steps_per_s,
        "robot_steps_per_s": steps_per_s * run.env_count,
        **vram_report(run.device),
        "term_values_finite": bool(is_finite),
    }


def vram_report(device: str) -> dict:
    """Return GPU memory in GB: torch's peak allocation and the device's used memory.

    MuJoCo Warp allocates through Warp, not torch, so ``device_used_gb`` (total - free,
    read after the run; it includes other processes on a shared GPU) is the number to
    size runs by. Both are None on the CPU.
    """
    if not device.startswith("cuda"):
        return {"torch_peak_allocated_gb": None, "device_used_gb": None}
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "torch_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "device_used_gb": (total_bytes - free_bytes) / 1e9,
    }
