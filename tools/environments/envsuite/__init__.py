"""DHAV-Hy evaluation suite (frozen, seeded, versioned).

    import envsuite
    pol = envsuite.load_policy("examples/zero_policy.py")
    res = envsuite.evaluate(pol, scenarios=["flat_tracking"], out_dir="results")

Everything that defines an episode (terrain, seeds, command schedules, pushes,
payloads, friction, actuator limits) is fixed by the suite version; changing
it needs a new suite version. ``SUITE_VERSION`` is the default (latest) suite;
older suites stay reproducible with ``evaluate(..., suite="v1")``.
"""

__version__ = "1.2.2"
SUITE_VERSION = "v1.2.2"
SUITES = ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2")

ENV_IDS_V1 = (
    "flat_speed_sweep",
    "flat_tracking",
    "rough_5cm",
    "rough_10cm",
    "steps_10cm",
    "slopes_15deg",
    "push_recovery",
    "payload_shift",
    "low_friction",
    "mixed_course",
)

ENV_IDS_V1_1 = ENV_IDS_V1 + (
    "dash_100m",
    "dash_100m_grass",
    "dash_100m_marble",
    "stand_push_250n",
    "slopes_25deg",
    "lateral_shuffle",
)

ENV_IDS_V1_2_ONLY = (
    "cmd_sweep_flat",
    "terrain_sweep_flat",
    "terrain_sweep_uneven",
    "terrain_sweep_stairs",
    "top_speed_fine",
    "dash_standing",
    "dash_standing_payload",
    "turn_at_speed",
    "composite_60s",
    "stress_payload_mass",
    "stress_payload_com",
    "stress_voltage",
    "stress_kt",
    "stress_kp",
    "stress_cmd_delay",
    "stress_obs_delay",
    "stress_friction",
    "stress_push",
    "stress_rolling",
    "stress_obstacle",
    "stress_slope",
)
"""Suite v1.2 is the benchmark scenario set only (the v1 / v1.1 scenarios stay
runnable with ``suite="v1"`` / ``"v1.1"``)."""
ENV_IDS_V1_2 = ENV_IDS_V1_2_ONLY
ENV_IDS_V1_2_1_ONLY = (
    "stress_stairs",
    "stress_drop",
)
"""Unscored stress scenarios added in v1.2.1 (see ``UNSCORED_ENV_IDS``)."""
ENV_IDS_V1_2_1 = ENV_IDS_V1_2 + ENV_IDS_V1_2_1_ONLY
"""Suite v1.2.1 runs the v1.2 scenarios (suite defaults changed: ``vx_max`` 5.0,
dash speed reference 5.0, standing history init) plus two unscored stress
scenarios, ``stress_stairs`` and ``stress_drop``."""
ENV_IDS_V1_2_2 = ENV_IDS_V1_2_1
"""Suite v1.2.2 runs the v1.2.1 scenarios unchanged; only the wheel motor curve
changes (no-load speed from the deploy contract, see ``SuiteProfile.wheel_no_load_from_deploy``)."""
UNSCORED_ENV_IDS = ENV_IDS_V1_2_1_ONLY
"""Scenarios that are run and reported (``selection.unscored_stress``,
``stress_*`` columns) but never enter the aggregate score, the domain
subscores, ``simple_sum`` or the ordered selection."""

ENV_IDS_XTERRA = (
    "hard_stop_flat",
    "cross_slope_5deg",
)
"""xTerra farm scenarios (``scenarios_xterra``): builtins that belong to no frozen
suite. ``farm_real`` and ``farm_speed`` reference them; they come after every suite
tuple so the manifest order and the digests of the suite scenarios do not change."""

ENV_IDS = ENV_IDS_V1_1 + ENV_IDS_V1_2_ONLY + ENV_IDS_V1_2_1_ONLY + ENV_IDS_XTERRA
"""Every scenario name, in canonical order (the default suite is ``SUITE_VERSION``)."""


def suite_env_ids(suite: str | None = None) -> tuple[str, ...]:
    """Scenario names of ``suite`` ("v1", "v1.1", "v1.2", "v1.2.1" or "v1.2.2"; default: the latest)."""
    suite = normalise_suite(suite)
    return {"v1": ENV_IDS_V1, "v1.1": ENV_IDS_V1_1, "v1.2": ENV_IDS_V1_2,
            "v1.2.1": ENV_IDS_V1_2_1, "v1.2.2": ENV_IDS_V1_2_2}[suite]


def normalise_suite(suite: str | None) -> str:
    if suite is None:
        return SUITE_VERSION
    s = str(suite).strip().lower()
    s = {"1": "v1", "1.0": "v1", "v1.0": "v1", "1.1": "v1.1", "v1_1": "v1.1",
         "1.2": "v1.2", "v1_2": "v1.2", "1.2.0": "v1.2", "v1.2.0": "v1.2",
         "1.2.1": "v1.2.1", "v1_2_1": "v1.2.1",
         "1.2.2": "v1.2.2", "v1_2_2": "v1.2.2"}.get(s, s)
    if s not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {list(SUITES)}")
    return s


def list_scenarios(suite: str | None = None) -> list[str]:
    """Scenario names of ``suite`` (default: the latest), in canonical order."""
    return list(suite_env_ids(suite))


def load_policy(path_or_spec, deploy=None, seed: int = 0):
    """Load a policy (Python file/module/spec, .pt, .onnx, 'zero', 'random'). See envsuite.policy."""
    from .policy import load_policy as _lp
    return _lp(path_or_spec, deploy=deploy, seed=seed)


def evaluate(policy, scenarios=None, out_dir="results", seed: int = 0, video: bool = True,
             episodes: int | None = None, **kwargs) -> dict:
    """Run ``policy`` on the suite; writes ``out_dir/results.json``. See envsuite.api.evaluate.

    ``episodes`` None = the suite's seed count (3 for v1.2 and later, 1 for v1 / v1.1)."""
    from .api import evaluate as _ev
    return _ev(policy, scenarios=scenarios, out_dir=out_dir, seed=seed, video=video,
               episodes=episodes, **kwargs)


__all__ = ["__version__", "SUITE_VERSION", "SUITES", "ENV_IDS", "ENV_IDS_V1", "ENV_IDS_V1_1",
           "ENV_IDS_V1_2", "ENV_IDS_V1_2_1", "ENV_IDS_V1_2_2", "ENV_IDS_XTERRA", "UNSCORED_ENV_IDS", "suite_env_ids", "list_scenarios", "load_policy", "evaluate"]
