"""Build the vast.ai command plan for one job; secrets appear only as ``$ENV_VAR`` names.

Secrets never travel on a command line: the read-only deploy key and the
Kaggle credentials are FILES whose local paths come from environment
variables (``PULSAR_DEPLOY_KEY_PATH``, ``PULSAR_KAGGLE_CREDENTIALS_PATH``);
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
# Environment values that must never be printed or staged.
SECRET_VALUE_ENVS = (DEPLOY_KEY_ENV, KAGGLE_CREDENTIALS_ENV, "KAGGLE_KEY", "KAGGLE_API_TOKEN")
SETUP_SCRIPT = Path(__file__).with_name("setup_instance.sh")
REMOTE_SETUP_DIR = "/workspace/pulsar_setup"
REMOTE_SECRETS_DIR = "/workspace/pulsar_secrets"
REMOTE_RESULTS_DIR = "/workspace/results"


class SecretLeakError(RuntimeError):
    """A secret value would appear in printed or staged text."""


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
    """One vast.ai job: machine, code revision, data, commands (no secrets in here)."""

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


@dataclass(frozen=True)
class Step:
    """One planned command with a short description."""

    description: str
    arguments: tuple[Argument, ...]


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


def job_env_text(job: VastJob) -> str:
    """Return the staged job.env (shell assignments of the job's non-secret settings)."""
    lines = [f"{name.upper()}={shlex.quote(str(value))}" for name, value in asdict(job).items()]
    return assert_no_secrets("\n".join(lines) + "\n")


def plan_steps(
    job: VastJob, staging_dir: Path, ids: tuple[int, int], ssh_target: str
) -> list[Step]:
    """Return the ordered steps; ``ids`` = (offer id, instance id), ``ssh_target`` = "PORT HOST"."""
    offer_id, instance_id = ids
    remote = f"C.{instance_id}"
    port, host = ssh_target.split()
    create = ("vastai", "create", "instance", str(offer_id), "--image", job.image)
    start = (
        f"cd {REMOTE_SETUP_DIR} && DRY_RUN=0 nohup bash setup_instance.sh "
        "> /workspace/setup.log 2>&1 &"
    )
    return [
        Step("find offers", ("vastai", "search", "offers", job.offer_query)),
        Step(
            "create the instance",
            (*create, "--disk", str(job.disk_gb), "--ssh", "--label", job.label),
        ),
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
        Step("show the ssh address", ("vastai", "ssh-url", str(instance_id))),
        Step(
            "start setup + run in the background (DRY_RUN=0 on the instance)",
            ("ssh", "-p", port, f"root@{host}", start),
        ),
        Step(
            "results back to the laptop",
            ("vastai", "copy", f"{remote}:{REMOTE_RESULTS_DIR}/", f"local:results_{job.label}/"),
        ),
    ]


def stage(job: VastJob, staging_dir: Path) -> None:
    """Write setup_instance.sh and job.env into a new local staging folder."""
    staging_dir.mkdir(parents=True, exist_ok=False)
    (staging_dir / "setup_instance.sh").write_text(SETUP_SCRIPT.read_text(encoding="utf-8"))
    (staging_dir / "job.env").write_text(job_env_text(job), encoding="utf-8")


def run_plan(
    steps: list[Step], *, is_executed: bool, runner: Callable[[list[str]], None] | None = None
) -> None:
    """Print every step (secrets as names); execute in order only when ``is_executed``."""
    for index, step in enumerate(steps, start=1):
        line = assert_no_secrets(render(step.arguments))
        print(f"[{index}] {step.description}\n    {'RUN' if is_executed else 'DRY RUN'}: {line}")
        if not is_executed:
            continue
        resolved = [
            f"local:{argument.resolve()}" if isinstance(argument, SecretPath) else argument
            for argument in step.arguments
        ]
        (runner or _subprocess_run)(resolved)


def _subprocess_run(arguments: list[str]) -> None:
    subprocess.run(arguments, check=True)
