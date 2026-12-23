"""Build the vast.ai command plan for one job; secrets appear only as ``$ENV_VAR`` names.

Secrets never travel on a command line: the read-only deploy key, the
Kaggle credentials and the vast API key the instance uses to release itself
are FILES whose local paths come from environment variables
(``PULSAR_DEPLOY_KEY_PATH``, ``PULSAR_KAGGLE_CREDENTIALS_PATH``,
``PULSAR_VAST_API_KEY_PATH``);
they are copied to the instance with ``vastai copy`` and read there by
``setup_instance.sh``. Printed commands show the variable names only, and
every printed line and the staged job.env are checked for secret values.
"""

import os
import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

DEPLOY_KEY_ENV = "PULSAR_DEPLOY_KEY_PATH"
KAGGLE_CREDENTIALS_ENV = "PULSAR_KAGGLE_CREDENTIALS_PATH"
VAST_API_KEY_ENV = "PULSAR_VAST_API_KEY_PATH"
# Environment values that must never be printed or staged.
SECRET_VALUE_ENVS = (
    DEPLOY_KEY_ENV,
    KAGGLE_CREDENTIALS_ENV,
    VAST_API_KEY_ENV,
    "KAGGLE_KEY",
    "KAGGLE_API_TOKEN",
    "VAST_API_KEY",
)
OFFER_TYPES = ("on-demand", "bid")  # bid = interruptible
SETUP_SCRIPT = Path(__file__).with_name("setup_instance.sh")
REMOTE_SETUP_DIR = "/workspace/pulsar_setup"
REMOTE_SECRETS_DIR = "/workspace/pulsar_secrets"
REMOTE_RESULTS_DIR = "/workspace/results"
# Restarts (a resumed interruptible offer, a host reboot) start the setup again; it resumes or,
# once the job finished, does nothing. Before the first launch the folder is absent: no-op.
ONSTART_COMMAND = (
    f"cd {REMOTE_SETUP_DIR} 2>/dev/null && DRY_RUN=0 nohup bash setup_instance.sh "
    ">> /workspace/setup.log 2>&1 &"
)


class SecretLeakError(RuntimeError):
    """A secret value would appear in printed or staged text."""


class VastCommandError(RuntimeError):
    """A vast command failed, with only the redacted command retained."""


@dataclass(frozen=True)
class SecretPath:
    """A local secret file path, known only through an environment variable."""

    env_var: str

    def resolve(self) -> str:
        """Return the path from the environment (only when executing)."""
        value = os.environ.get(self.env_var)
        if not value:
            raise KeyError(f"set {self.env_var} to the secret file path")
        return value


Argument = str | SecretPath


@dataclass(frozen=True, kw_only=True)
class VastJob:
    """One vast.ai job: machine, code revision, data, commands (no secrets in here).

    Cost guard (user, 1 Dec): ``max_hours`` (required) is the instance's whole life from the
    setup start; the work gets ``max_hours`` minus ``results_grace_s`` and the instance then
    destroys itself (setup_instance.sh). ``max_dollars_per_hour`` (required) caps the offer
    search and is the bid of an interruptible (``offer_type="bid"``) instance.
    ``torch_cuda``: "" keeps the locked cu126 torch, "cu128" or "auto" (cu128 on sm_120).
    """

    offer_query: str
    image: str
    disk_gb: int
    label: str
    repo_ssh_url: str
    repo_commit: str
    data_dataset: str
    relay_dataset: str
    run_command: str
    analysis_command: str
    checkpoint_source_dir: str
    checkpoint_interval_s: int = 900  # M1-C brief: checkpoint every 15 min
    s4_env_dir: str = "envs/s4"  # M1-B's separate S4 uv project (never the main --extra s4)
    max_hours: float
    max_dollars_per_hour: float
    offer_type: str = "on-demand"
    results_grace_s: int = 900  # implementer choice: time to push results before the deadline
    torch_cuda: str = ""
    is_main_env_synced: bool = False

    def __post_init__(self) -> None:
        """Refuse a job without working cost limits."""
        if not self.max_hours * 3600 > self.results_grace_s:
            raise ValueError("max_hours must be longer than results_grace_s")
        if not self.max_dollars_per_hour > 0:
            raise ValueError("max_dollars_per_hour must be positive")
        if self.offer_type not in OFFER_TYPES:
            raise ValueError(f"offer_type must be one of {OFFER_TYPES}")
        if self.torch_cuda not in ("", "auto", "cu126", "cu128"):
            raise ValueError("torch_cuda must be '', 'auto', 'cu126' or 'cu128'")


@dataclass(frozen=True)
class Step:
    """One planned command with a short description."""

    description: str
    arguments: tuple[Argument, ...]
    phase: str = "launch"


def render(arguments: Sequence[Argument]) -> str:
    """Return a printable shell line; secret paths show as ``$ENV_VAR``."""
    return " ".join(
        f"local:${argument.env_var}" if isinstance(argument, SecretPath) else shlex.quote(argument)
        for argument in arguments
    )


def assert_no_secrets(text: str) -> str:
    """Raise ``SecretLeakError`` if any secret environment value occurs in ``text``."""
    for env_var in SECRET_VALUE_ENVS:
        value = os.environ.get(env_var)
        if value and value in text:
            raise SecretLeakError(f"the value of {env_var} would be printed or staged")
    return text


def job_env_text(job: VastJob, instance_id: int | None = None) -> str:
    """Return the staged job.env (the job's non-secret settings and the instance id)."""
    lines = [f"{name.upper()}={shlex.quote(str(value))}" for name, value in asdict(job).items()]
    if instance_id is not None:
        lines.append(f"INSTANCE_ID={int(instance_id)}")
    return assert_no_secrets("\n".join(lines) + "\n")


def plan_steps(
    job: VastJob, staging_dir: Path | None, ids: tuple[int | None, int | None], ssh_target: str
) -> list[Step]:
    """Return the ordered steps; ``ids`` = (offer id, instance id), ``ssh_target`` = "PORT HOST"."""
    offer_id, instance_id = ids
    remote = f"C.{instance_id}"
    port, host = ssh_target.split()
    create = ("vastai", "create", "instance", str(offer_id), "--image", job.image)
    create += ("--disk", str(job.disk_gb), "--ssh", "--label", job.label)
    create += ("--onstart-cmd", ONSTART_COMMAND)
    if job.offer_type == "bid":
        create += ("--bid_price", f"{job.max_dollars_per_hour:g}")
    find = ("vastai", "search", "offers", job.offer_query, "--type", job.offer_type)
    start = (
        f"cd {REMOTE_SETUP_DIR} && DRY_RUN=0 nohup bash setup_instance.sh "
        "> /workspace/setup.log 2>&1 &"
    )
    return [
        Step("find offers (cheapest first)", (*find, "-o", "dph_total"), "find"),
        Step("create the instance", create, "create"),
        Step(
            "stage setup script and job.env",
            ("vastai", "copy", f"local:{staging_dir}/", f"{remote}:{REMOTE_SETUP_DIR}/"),
        ),
        Step(
            "copy the read-only deploy key (file)",
            (
                "vastai",
                "copy",
                SecretPath(DEPLOY_KEY_ENV),
                f"{remote}:{REMOTE_SECRETS_DIR}/deploy_key",
            ),
        ),
        Step(
            "copy the Kaggle credentials (file)",
            (
                "vastai",
                "copy",
                SecretPath(KAGGLE_CREDENTIALS_ENV),
                f"{remote}:{REMOTE_SECRETS_DIR}/kaggle.json",
            ),
        ),
        Step(
            "copy the vast API key the instance releases itself with (file)",
            (
                "vastai",
                "copy",
                SecretPath(VAST_API_KEY_ENV),
                f"{remote}:{REMOTE_SECRETS_DIR}/vast_api_key",
            ),
        ),
        Step("show the ssh address", ("vastai", "ssh-url", str(instance_id))),
        Step(
            "start setup + run in the background (DRY_RUN=0 on the instance)",
            ("ssh", "-p", port, f"root@{host}", start),
        ),
        Step(
            "results back to the laptop",
            ("vastai", "copy", f"{remote}:{REMOTE_RESULTS_DIR}/", f"local:results_{job.label}/"),
            "fetch",
        ),
    ]


def stage(job: VastJob, staging_dir: Path, instance_id: int | None = None) -> None:
    """Write setup_instance.sh and job.env (with the instance id) into a new staging folder."""
    environment = job_env_text(job, instance_id)
    staging_dir.mkdir(parents=True, exist_ok=False)
    (staging_dir / "setup_instance.sh").write_text(SETUP_SCRIPT.read_text(encoding="utf-8"))
    (staging_dir / "job.env").write_text(environment, encoding="utf-8")


def run_plan(
    steps: list[Step], *, is_executed: bool, runner: Callable[[list[str]], None] | None = None
) -> None:
    """Print every step (secrets as names); execute only within one phase."""
    if is_executed and len({step.phase for step in steps}) > 1:
        raise ValueError("execute one Vast phase at a time")
    for index, step in enumerate(steps, start=1):
        line = assert_no_secrets(render(step.arguments))
        print(f"[{index}] {step.description}\n    {'RUN' if is_executed else 'DRY RUN'}: {line}")
        if not is_executed:
            continue
        resolved = [
            f"local:{argument.resolve()}" if isinstance(argument, SecretPath) else argument
            for argument in step.arguments
        ]
        try:
            if runner is not None:
                runner(resolved)
            else:
                has_secret_path = any(
                    isinstance(argument, SecretPath) for argument in step.arguments
                )
                output = subprocess.DEVNULL if has_secret_path else None
                subprocess.run(resolved, check=True, stdout=output, stderr=output)
        except subprocess.CalledProcessError as error:
            return_code = error.returncode
        else:
            continue

        raise VastCommandError(f"command exited with status {return_code}: {line}")
