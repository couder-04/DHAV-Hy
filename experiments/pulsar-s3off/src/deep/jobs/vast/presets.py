"""vast.ai machine presets of the vast plan (PLAN_vast.md, user 1 Dec: RTX 5090 preferred).

A preset fixes the machine (offer filter, image, disk, torch build) and the command the
instance runs (a launcher in ``vast/``). The run itself fills the rest of a ``VastJob``: code
revision, datasets, label and the cost limits, which have no defaults (user, 1 Dec: the vast
budget is small). Interruptible offers are used only when the preset's work resumes from its
last outputs and the caller asks for them.

The GPU names follow vast's offer naming (spaces as underscores); check them against a
read-only ``vastai search offers`` listing before the first rental.
"""

from dataclasses import dataclass, replace

from deep.jobs.vast.plan import VastJob

BLACKWELL_GPUS = ("RTX_5090", "RTX_PRO_6000_WS", "RTX_PRO_6000_S")  # sm_120: cu128 torch
HOPPER_GPUS = ("H100_SXM", "H100_PCIE", "H100_NVL")  # the locked cu126 torch works as is
GPU_IMAGE = "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04"  # CUDA 12.8 runs both families
CPU_IMAGE = "ubuntu:24.04"
RESULTS_DIR = "/workspace/results"


@dataclass(frozen=True)
class OfferFilter:
    """What an offer must have. ``gpu_names`` empty = a CPU box (no GPU condition)."""

    gpu_names: tuple[str, ...]
    gpu_count_min: int
    gpu_count_max: int
    host_ram_gb_min: int
    cpu_cores_min: int
    disk_gb_min: int

    def query(self, max_dollars_per_hour: float) -> str:
        """Return the ``vastai search offers`` query, capped at ``max_dollars_per_hour``."""
        terms = ["rentable=true", f"dph_total<={max_dollars_per_hour:g}"]
        if self.gpu_names:
            terms.append(f"gpu_name in [{','.join(self.gpu_names)}]")
            terms += [f"num_gpus>={self.gpu_count_min}", f"num_gpus<={self.gpu_count_max}"]
        terms += [
            f"cpu_ram>={self.host_ram_gb_min}",
            f"cpu_cores_effective>={self.cpu_cores_min}",
            f"disk_space>={self.disk_gb_min}",
        ]
        return " ".join(terms)


@dataclass(frozen=True)
class VastPreset:
    """One machine kind and the launcher it runs (relative to the repo checkout)."""

    name: str
    description: str
    offer: OfferFilter
    image: str
    run_command: str
    checkpoint_source_dir: str
    is_resumable: bool  # the launcher skips finished work when started again
    torch_cuda: str = "auto"
    is_main_env_synced: bool = True
    analysis_command: str = "true"


@dataclass(frozen=True)
class CostLimits:
    """The caller's spending limits; every field is required (no defaults)."""

    max_dollars_per_hour: float
    max_hours: float
    is_interruptible_wanted: bool


@dataclass(frozen=True)
class RunSource:
    """Where the instance gets code and data and where results go (no secrets)."""

    label: str
    repo_ssh_url: str
    repo_commit: str
    data_dataset: str
    relay_dataset: str


# Sizes: box A / CPU box from PLAN_vast.md; the other host RAM, core and disk floors are
# implementer choices (to be revised after phase 0).
PRESETS = {
    preset.name: preset
    for preset in (
        VastPreset(
            "probe",
            "phase 0, 1 x 5090, < 1 h: CPU tests, S4 smoke, one 300-update S2 run",
            OfferFilter(BLACKWELL_GPUS[:1], 1, 1, 64, 16, 120),
            GPU_IMAGE,
            "bash vast/probe.sh",
            f"{RESULTS_DIR}/probe",
            is_resumable=False,
        ),
        VastPreset(
            "box_a",
            "4-8 x 5090, host RAM >= 256 GB: the round-4 chain (old data, rescoring)",
            OfferFilter(BLACKWELL_GPUS[:1], 4, 8, 256, 32, 400),
            GPU_IMAGE,
            "bash vast/round4_chain.sh",
            f"{RESULTS_DIR}/round4_chain",
            is_resumable=True,
        ),
        VastPreset(
            "box_b",
            "1-2 x 5090: S4 (smoke first)",
            OfferFilter(BLACKWELL_GPUS[:1], 1, 2, 64, 16, 150),
            GPU_IMAGE,
            "bash vast/s4_smoke.sh",
            f"{RESULTS_DIR}/s4_smoke",
            is_resumable=False,
            is_main_env_synced=False,
        ),
        VastPreset(
            "cpu_collect",
            "64-128 cores: new S2 data collection",
            OfferFilter((), 0, 0, 128, 64, 300),
            CPU_IMAGE,
            "bash vast/collection.sh",
            f"{RESULTS_DIR}/collection",
            is_resumable=True,
            torch_cuda="",
        ),
        VastPreset(
            "cpu_s3",
            "64-128 cores: S3 job C",
            OfferFilter((), 0, 0, 128, 64, 200),
            CPU_IMAGE,
            "bash vast/s3_job_c.sh",
            f"{RESULTS_DIR}/s3_job_c",
            is_resumable=False,
            torch_cuda="",
        ),
    )
}


def with_gpus(preset: VastPreset, gpu_names: tuple[str, ...]) -> VastPreset:
    """Return the preset on other GPUs (e.g. RTX 6000 Pro, or H100 as the fallback)."""
    if not preset.offer.gpu_names:
        raise ValueError(f"{preset.name} is a CPU box")
    unknown = sorted(set(gpu_names) - set(BLACKWELL_GPUS + HOPPER_GPUS))
    if unknown:
        raise ValueError(f"unknown GPU names {unknown}")
    return replace(preset, offer=replace(preset.offer, gpu_names=tuple(gpu_names)))


def offer_type(preset: VastPreset, limits: CostLimits) -> str:
    """Return "bid" (interruptible) only for resumable work the caller wants it for."""
    if limits.is_interruptible_wanted and not preset.is_resumable:
        raise ValueError(f"{preset.name} cannot resume, so it must not run interruptible")
    return "bid" if limits.is_interruptible_wanted else "on-demand"


def job_from_preset(preset: VastPreset, limits: CostLimits, source: RunSource) -> VastJob:
    """Return the full ``VastJob`` of one preset run."""
    return VastJob(
        offer_query=preset.offer.query(limits.max_dollars_per_hour),
        image=preset.image,
        disk_gb=preset.offer.disk_gb_min,
        label=source.label,
        repo_ssh_url=source.repo_ssh_url,
        repo_commit=source.repo_commit,
        data_dataset=source.data_dataset,
        relay_dataset=source.relay_dataset,
        run_command=preset.run_command,
        analysis_command=preset.analysis_command,
        checkpoint_source_dir=preset.checkpoint_source_dir,
        max_hours=limits.max_hours,
        max_dollars_per_hour=limits.max_dollars_per_hour,
        offer_type=offer_type(preset, limits),
        torch_cuda=preset.torch_cuda,
        is_main_env_synced=preset.is_main_env_synced,
    )
