"""Load and identify the shared collection runtimes used by S3 workers."""

import os
import signal
from dataclasses import asdict, dataclass, replace
from importlib import import_module
from pathlib import Path
from socket import gethostname

import numpy as np

from deep.data.collection.actuators import ACTUATOR_MODEL_VERSIONS
from deep.data.collection.cli import COMMAND_NAMES, _load_drivers
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_runner import DriverRuntime, raise_episode_timeout
from deep.data.collection.episode_world import SimulationStack, prepare_scene
from deep.data.collection.scene import scene_xml
from deep.jobs.s3_tests.planner import PolicyRange
from deep.jobs.s3_tests.policy_source import find_export, verify_export
from deep.jobs.s3_tests.simulator_source import require_mujoco_version, scripts_sha256, xml_hashes
from deep.jobs.s3_tests.storage import read_json
from deep.s0.physics import surface_properties
from deep.s3.geometry import StanceGeometry, at_stance
from deep.s3.harness.episode import EpisodeEnvironment, EpisodeResult, run_episode
from deep.s3.harness.grid import Cell
from deep.s3.harness.run_options import HarnessOptions, apply_official_gains
from deep.s3.harness.timeline import Timing
from deep.s3.harness.world_setup import WorldOptions, parameters

ACTUATOR = "measured_mirrored"  # v6 default; HarnessOptions.actuator_model overrides it


@dataclass(frozen=True)
class RuntimeSettings:
    """Paths, scene namespace and per-episode wall allowance in seconds."""

    scripts: Path
    policies_dir: Path
    manifest: Path
    output: Path
    scene_tag: str
    timeout_s: float
    timing: Timing = Timing()
    world: WorldOptions = WorldOptions()
    harness: HarnessOptions = HarnessOptions()


def _geometry(
    stack: SimulationStack, settings: RuntimeSettings, driver: DriverRuntime
) -> tuple[StanceGeometry, dict[str, str]]:
    values = parameters(Cell(test="G0", axis="stance", speed_m_s=0), 0, settings.world)
    surface = surface_properties(values)
    xml, deck_m, _ = scene_xml(
        stack.scene_builder, values, surface, np.random.default_rng(0), "s3_g0"
    )
    path = stack.scene_builder.write_scene(xml, f"scene_s3_{settings.scene_tag}_g0.xml")
    xml_sources = xml_hashes(xml, Path(path).parent)
    return (
        at_stance(prepare_scene(stack, path, values, surface, deck_m), driver.runtime),
        xml_sources,
    )


def _contract(driver: DriverRuntime, declared: dict) -> tuple[dict, PolicyRange]:
    if any(name not in declared for name in COMMAND_NAMES):
        raise ValueError(f"deploy.yaml requires declared ranges for {COMMAND_NAMES}")
    lower, upper = (tuple(map(float, bounds)) for bounds in driver.command_range)
    if any(
        not np.isfinite([low, high]).all() or not low <= 0 <= high
        for low, high in zip(lower, upper, strict=True)
    ):
        raise ValueError("deploy command ranges must be finite and include zero")
    runtime = driver.runtime
    contract = {
        "command_lower": lower,
        "command_upper": upper,
        "policy_dt_s": float(runtime.policy_dt),
        "history_layout": str(runtime.history_layout),
        "history_ticks": int(runtime.num_obs_history // runtime.num_one_step_obs),
        "observation_width": int(runtime.num_one_step_obs),
        "gains_kp": np.asarray(runtime.kp).tolist(),
        "gains_kd": np.asarray(runtime.kd).tolist(),
        "action_scale": np.asarray(runtime.per_joint_scale).tolist(),
        "stance_rad": np.asarray(runtime.default_joint_pos).tolist(),
        "raw_action_clip": np.asarray(runtime.raw_action_clip).tolist(),
        "term_clips": {
            name: np.asarray(value).tolist() for name, value in runtime.term_clips.items()
        },
    }
    if not np.isclose(runtime.policy_dt, 0.02):
        raise ValueError(
            f"deploy policy_dt {runtime.policy_dt} s differs from the 50 Hz trace period"
        )
    return contract, PolicyRange(lower, upper)


class PolicyRuntime:
    """Hold the preflighted runtimes and their immutable provenance."""

    def __init__(self, settings: RuntimeSettings, code_hash: str) -> None:
        mujoco_version = import_module("mujoco").__version__
        require_mujoco_version(mujoco_version)
        self.simulator_sources: dict[str, str | dict[str, str]] = {
            "mujoco_version": mujoco_version,
            "evaluator_scripts_sha256": scripts_sha256(settings.scripts),
        }
        self.settings = settings
        self.policies: dict[str, dict] = {}
        self.ranges: dict[str, PolicyRange] = {}
        self.drivers: dict[str, DriverRuntime] = {}
        self.geometry: dict[str, dict] = {}
        self.config = CollectionConfig(
            scripts_dir=str(settings.scripts),
            driver_dirs=(),
            output_dir=settings.output,
            duration_s=0,
            command_mode="driver",
            hold="uniform",
            episode_timeout_s=settings.timeout_s,
            actuator_model=settings.harness.actuator_model,
            is_delay_always_enabled=True,
        )
        for entry in read_json(settings.manifest)["drivers"]:
            try:
                self._load(entry)
            except Exception as error:
                raise RuntimeError(
                    f"could not load pinned policy {entry['name']} "
                    f"({entry['repo']}@{entry['commit']}:{entry['path']}): {error}"
                ) from error
        # The manifest may omit the flagship (user, 29 Nov: 8 policies on param_iuac); the
        # planner then has no P1 lines and no T4 / T5. Every listed policy must still load.
        if not self.policies:
            raise ValueError("S3 manifest lists no policies")
        self.provenance = {
            "code_hash": code_hash,
            "host": gethostname(),
            "node": gethostname().split(".")[0],
            "mujoco_version": mujoco_version,
            "numpy_version": np.__version__,
            "torch_version": import_module("torch").__version__,
            "actuator": settings.harness.actuator_model,
            "actuator_version": ACTUATOR_MODEL_VERSIONS[settings.harness.actuator_model],
        }

    def _load(self, entry: dict) -> None:
        name = entry["name"]
        directory = find_export(self.settings.policies_dir, name)
        if directory is None:
            raise FileNotFoundError(f"no export with SOURCE.json for {name}")
        hashes = verify_export(directory, entry)
        deploy_path = directory / "deploy.yaml"
        policy_path = next(
            (
                directory / file_name
                for file_name in ("final.pt", "policy.pt")
                if (directory / file_name).is_file()
            ),
            directory / "final.pt",
        )
        if name == "dark_62d9c6a" and policy_path.name != "final.pt":
            raise ValueError("flagship requires final.pt")
        deploy = import_module("yaml").safe_load(deploy_path.read_text())
        self.stack, (driver,), _ = _load_drivers(
            replace(self.config, driver_dirs=(str(directory),))
        )
        contract, self.ranges[name] = _contract(driver, deploy.get("twist_command", {}))
        # The contract keeps the declared gains; official gains are recorded beside them.
        applied_gains = (
            {"applied_gains": apply_official_gains(driver.runtime)}
            if self.settings.harness.gains == "official"
            else {}
        )
        self.drivers[name] = driver
        geometry, xml_sources = _geometry(self.stack, self.settings, driver)
        if "xml" in self.simulator_sources and self.simulator_sources["xml"] != xml_sources:
            raise ValueError("scene or robot XML changed during preflight")
        self.simulator_sources["xml"] = xml_sources
        self.geometry[name] = asdict(geometry)
        self.policies[name] = (
            entry
            | {
                "export_dir": str(directory),
                "policy_file": policy_path.name,
                "contract": contract,
                "md5": hashes,
            }
            | applied_gains
        )

    def episode(self, policy: str, cell: Cell, seed: int) -> EpisodeResult:
        """Run a scripted episode in a worker with a recoverable wall-time alarm."""
        driver = self.drivers[policy]
        environment = EpisodeEnvironment(
            driver=driver,
            stack=self.stack,
            config=self.config,
            scene_tag=self.settings.scene_tag,
            timing=self.settings.timing,
            world_options=self.settings.world,
            recording=self.settings.harness.recording,
        )
        signal.signal(signal.SIGALRM, raise_episode_timeout)
        signal.setitimer(signal.ITIMER_REAL, self.settings.timeout_s)
        try:
            result = run_episode(
                environment, cell, seed, os.getpid(), self.geometry[policy]["base_clearance_m"]
            )
        except Exception:
            driver.runtime.actuator.__dict__.pop("limits", None)
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return EpisodeResult(result.row | self.provenance, result.trace)


def warm_worker() -> None:
    """Start the fork pool before the scheduler launches any threads."""
