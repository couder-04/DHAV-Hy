"""Round 4 plan for the round 3 node job: tasks, order, admission inputs and checks.

The 4-0 reference runs are judged by the round 3 step 0 rule (gate.py) but gate nothing: the
arms are independent configs compared afterwards (user, 30 Nov). Every run is packed on the
GPUs (share 1 / runs_per_gpu) and admitted by the measured RAM rule (ram_probe.py).
"""

from typing import Any

from deep.data.split import load_split
from deep.experiments import round4
from deep.experiments.round4_old_data import (
    OLD_PREFIX,
    is_reference,
    old_data_cohort_configs,
    old_data_configs,
)
from deep.jobs.round2.gpu_pool import RunTask
from deep.jobs.round2.job import merged
from deep.jobs.round2.preflight import PreflightError
from deep.jobs.round2.smoke import run_speed
from deep.jobs.round3.settings import JobSettings
from deep.jobs.round3.tasks import make_task

# User, 30 Nov: every round 4 run prepares through memory-mapped rows (M0.9), keeps every set on
# its GPU and releases the host copies (train.data_residency), and copies its per-update indices
# through pinned memory (train.async_index_copies). None of these changes a number.
ROUND4_TRAIN_OPTIONS = {
    "train": {
        "mmap_preparation": True,
        "data_residency": "all_on_device",
        "async_index_copies": True,
    }
}
SPEED_PROBE_UPDATES = 300  # as the round 3 W2 speed probe (tasks.PROBE_UPDATES)
SPEED_TEMPLATE = "r4_N1_s0"
# Options that change the numbers against round 3 (off in every run; the user decides).
SPEED_VARIANTS = {
    "default": {},
    "tf32": {"matmul_precision": "tf32"},
    "bf16": {"precision": "bf16"},
    "compile": {"compile": True},
}


def values_of(settings: JobSettings) -> round4.Round4Values:
    """Return the checked round 4 values of the job's data generation."""
    return round4.values_from(settings.round4_values, data_generation=settings.data_generation)


def part_configs(settings: JobSettings) -> list[tuple[str, dict[str, Any]]]:
    """Return (task kind, config) of the submission part: 4-0 first, then controls and arms."""
    values = values_of(settings)
    if settings.data_generation == "old":
        if settings.data_source is not None:
            return [
                ("gate" if settings.data_source == "C4" else "main", config)
                for config in old_data_cohort_configs(
                    values, settings.old_data, settings.data_source
                )
            ]
        return [
            ("gate" if is_reference(config["name"]) else "main", config)
            for config in old_data_configs(values, settings.old_data)
        ]
    reference = [("gate", config) for config in round4.reference_configs(values)]
    controls = [("main", config) for config in round4.control_configs(values)]
    if settings.part == "ref":
        return reference + controls
    if settings.part == "arms":
        return [("main", config) for config in round4.arm_configs(values)]
    if settings.part == "data":
        configs = round4.part_configs(values, "data", settings.data_source)
        return [("main", config) for config in configs]
    arms = [("main", config) for config in round4.arm_configs(values)]
    return reference + controls + arms


def build_tasks(settings: JobSettings) -> dict[str, RunTask]:
    """Return every task of the part with mapped rows and the packed GPU share."""
    overrides = merged(ROUND4_TRAIN_OPTIONS, settings.workers.config_overrides)
    share = 1 / settings.runs_per_gpu
    tasks = {
        config["name"]: make_task(settings, merged(config, overrides), kind, gpu_share=share)
        for kind, config in part_configs(settings)
    }
    if settings.speed_probe == "off":
        return tasks
    template_name = SPEED_TEMPLATE
    if settings.data_generation == "old":
        template_name = f"{OLD_PREFIX}_N1_s0"
    candidates = (
        old_data_configs(values_of(settings), settings.old_data)
        if (settings.data_generation == "old")
        else round4.reference_configs(values_of(settings))
    )
    template = next(config for config in candidates if config["name"] == template_name)
    speed = speed_tasks(settings, merged(template, overrides))
    return speed | tasks


def speed_tasks(settings: JobSettings, template: dict[str, Any]) -> dict[str, RunTask]:
    """Return the short alone runs that measure speed, RAM and GPU memory per option."""
    names = {"off": (), "default": ("default",), "all": tuple(SPEED_VARIANTS)}
    tasks = {}
    for variant in names[settings.speed_probe]:
        config = merged(template, {"name": f"speed_{variant}"})
        training = config["train"]
        budget = SPEED_PROBE_UPDATES
        if settings.workers.is_dry:
            budget = min(budget, training["updates"])
        training.update(SPEED_VARIANTS[variant], updates=budget, log_every=1 if budget < 50 else 50)
        for name in ("early_stop_fraction", "plateau_stop_fraction", "update_cap_multiplier"):
            training.pop(name, None)
        tasks[config["name"]] = make_task(settings, config, "speed")
    return tasks


def speed_row(task: RunTask, exit_code: int, peak_rss_gib: float | None) -> dict[str, Any]:
    """Return one speed_probe.json row: updates/s, peak GPU memory, peak private RAM."""
    updates_per_s, peak_gpu_mib = run_speed(task.run_dir)
    return {
        "options": {
            name: task.config["train"][name]
            for variant in SPEED_VARIANTS.values()
            for name in variant
            if name in task.config["train"]
        },
        "exit_code": exit_code,
        "updates": task.config["train"]["updates"],
        "updates_per_s": updates_per_s,
        "peak_gpu_mib": peak_gpu_mib,
        "peak_rss_anon_gib": peak_rss_gib,
    }


def priority(order: dict[str, int], task: RunTask) -> tuple[int, str]:
    """Order tasks as planned: the 4-0 reference first, then controls and arms."""
    return order.get(task.name, len(order)), task.name


def is_w2_run(task: RunTask) -> bool:
    """Return whether the task uses the W2 fused surprise kernel (design N3)."""
    return "_N3_" in f"{task.name}_"


def check_split(settings: JobSettings) -> dict[str, Any]:
    """Check that the split holds out the second driver named in the round 4 values (C4)."""
    values = values_of(settings)
    split = load_split(settings.workers.split)
    heldout = split.get("heldout_drivers", [split["heldout_driver"]])
    if values.heldout_driver_2 not in heldout or (
        not settings.workers.is_dry and heldout[1:] != [values.heldout_driver_2]
    ):
        raise PreflightError(f"split holds out {heldout}, not {values.heldout_driver_2}")
    if not settings.workers.is_dry and len(heldout) < 2:
        raise PreflightError(f"C4 needs two held-out drivers, the split has {heldout}")
    return {"heldout_drivers": heldout}


def receipt_fields(settings: JobSettings) -> dict[str, Any]:
    """Return the plan inputs recorded in job_inputs.json (resume refuses a change)."""
    return {
        "plan": settings.plan,
        "part": settings.part,
        "data_source": settings.data_source,
        "round4_values": settings.round4_values,
        "runs_per_gpu": settings.runs_per_gpu,
        "gpu_memory_gb": settings.gpu_memory_gb,
        "speed_probe": settings.speed_probe,
        **(
            {"data_generation": "old", "old_data": vars(settings.old_data)}
            if settings.data_generation == "old"
            else {}
        ),
    }
