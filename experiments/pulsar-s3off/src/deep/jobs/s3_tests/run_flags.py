"""Command-line flags for the S3 harness options (all defaults reproduce v6)."""

from argparse import ArgumentParser, ArgumentTypeError, Namespace

from deep.data.collection.actuators import ACTUATOR_MODEL_VERSIONS
from deep.jobs.s3_tests.presets import PRESET_LAST_PRIORITY, PRESETS
from deep.s3.harness.grid import DEFAULT_GRID_SPEEDS, GridSpeeds
from deep.s3.harness.run_options import (
    V6_ACTUATOR_MODEL,
    EpisodeRecordingOptions,
    HarnessOptions,
)


def speed_list(text: str) -> tuple[float, ...]:
    """Parse "2,4,6,8,9,10" into speeds in m/s.

    Whole numbers stay ints so cell identifiers match the v6 cells at the
    same speeds (the identifier hashes the JSON of the cell).
    """
    try:
        values = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise ArgumentTypeError(f"speeds must be comma-separated numbers: {text!r}") from error
    if not values or any(value < 0 for value in values):
        raise ArgumentTypeError(f"speeds must be non-negative and non-empty: {text!r}")
    return tuple(int(value) if value.is_integer() else value for value in values)


def add_harness_flags(parser: ArgumentParser) -> None:
    """Add the options of ``HarnessOptions`` to an S3 command line."""
    parser.add_argument(
        "--gains",
        choices=("policy", "official"),
        default="policy",
        help="policy: each deploy.yaml's gains (v6); official: leg kp 40 kd 1, wheel kd 0.5, "
        "wheel clip 45 rad/s",
    )
    parser.add_argument(
        "--actuator-model",
        choices=sorted(ACTUATOR_MODEL_VERSIONS),
        default=V6_ACTUATOR_MODEL,
        help="leg torque-speed law: measured_mirrored (v6) or sim (organisers' DC-motor law)",
    )
    parser.add_argument(
        "--all-cells",
        action="store_true",
        help="no pruning and no first-fail stop: every in-range cell gets the confirmation seeds",
    )
    parser.add_argument(
        "--speeds", type=speed_list, default=DEFAULT_GRID_SPEEDS.shared_m_s, help="T1, T3, T8b"
    )
    parser.add_argument("--brake-speeds", type=speed_list, default=DEFAULT_GRID_SPEEDS.brake_m_s)
    parser.add_argument(
        "--grip-drop-speeds", type=speed_list, default=DEFAULT_GRID_SPEEDS.grip_drop_m_s
    )
    parser.add_argument(
        "--self-contact", action="store_true", help="record robot-robot contact and clearance"
    )
    parser.add_argument(
        "--smoothness", action="store_true", help="record per-phase smoothness metrics"
    )
    parser.add_argument(
        "--self-contact-physics-rate",
        action="store_true",
        help="with --self-contact: read self contact every physics step, gate on the whole run",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="a named job (e.g. job_c_2026_11_30); replaces every option flag above",
    )


def last_priority(parsed: Namespace, requested: int) -> int:
    """Return the last priority to run: a preset may lower ``requested``."""
    preset_priority = PRESET_LAST_PRIORITY.get(getattr(parsed, "preset", None) or "")
    return requested if preset_priority is None else min(requested, preset_priority)


def harness_options(parsed: Namespace) -> HarnessOptions:
    """Build the run options from parsed flags; a missing flag takes its default."""
    defaults = ArgumentParser()
    add_harness_flags(defaults)
    args = Namespace(**(vars(defaults.parse_args([])) | vars(parsed)))
    if args.preset is not None:
        return PRESETS[args.preset]
    return HarnessOptions(
        gains=args.gains,
        actuator_model=args.actuator_model,
        is_all_cells=args.all_cells,
        speeds=GridSpeeds(
            shared_m_s=args.speeds,
            brake_m_s=args.brake_speeds,
            grip_drop_m_s=args.grip_drop_speeds,
        ),
        recording=EpisodeRecordingOptions(
            is_self_contact_recorded=args.self_contact,
            is_smoothness_recorded=args.smoothness,
            is_self_contact_physics_rate=args.self_contact_physics_rate,
        ),
    )
