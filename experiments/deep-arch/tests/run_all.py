"""Run all checks with one scratch directory.

Usage: python -m tests.run_all <scratch dir>
"""

import argparse
import importlib
import traceback
from pathlib import Path

SUITES = (
    ("tests.golden.test_s0_golden", "s0_golden"),
    ("tests.golden.test_s1_golden", None),
    ("tests.golden.test_s2a_golden", None),
    ("tests.golden.test_s2b_golden", None),
    ("tests.golden.test_s2c_golden", "s2c_golden"),
    ("tests.golden.test_data_a_golden", "data_a_golden"),
    ("tests.golden.test_data_b_golden", "data_b_golden"),
    ("tests.golden.test_training_golden", "training_golden"),
    ("tests.golden.test_experiments_golden", "experiments_golden"),
    ("tests.golden.test_jobs_golden", "jobs_golden"),
    ("tests.test_experiment_registry", None),
    ("tests.test_s1_contract", None),
    ("tests.s0.test_sampler", "test_sampler"),
    ("tests.s0.test_round4_sampling", None),
    ("tests.run_tests", "rt"),
    ("tests.s2.test_features", "test_features"),
    ("tests.s2.test_nets", None),
    ("tests.s2.test_streaming_export", "s2_streaming_export"),
    ("tests.s2.test_switches", None),
    ("tests.s2.test_round3_fixes", None),
    ("tests.s2.test_surprise_fused", None),
    ("tests.data.test_s2data", "test_s2data"),
    ("tests.data.test_collect_round3", "test_collect_round3"),
    ("tests.data.test_round4_collection", "round4_collection"),
    ("tests.data.test_d109_data", "d109_data"),
    ("tests.data.test_actuator_braking", "test_actuator_braking"),
    ("tests.data.test_mass_fix", "test_mass_fix"),
    ("tests.data.test_fall_labels", None),
    ("tests.data.test_fall_context", None),
    ("tests.data.test_fall_rates", "test_fall_rates"),
    ("tests.s3.test_harness", "s3_harness"),
    ("tests.s3.test_metrics", "s3_metrics"),
    ("tests.s3.test_jobs", "s3_jobs"),
    ("tests.s3.test_param_sbatch", "s3_param_sbatch"),
    ("tests.s3.test_parallel_seeds", "s3_parallel_seeds"),
    ("tests.s3.test_m0_options", "s3_m0_options"),
    ("tests.s3.test_m0_recording", "s3_m0_recording"),
    ("tests.s3.test_job_c", "s3_job_c"),
    ("tests.s3.test_summary", "s3_summary"),
    ("tests.s4.test_references", "s4_references"),
    ("tests.s4.test_terms", None),
    ("tests.s4.test_learning", None),
    ("tests.s4.test_ppo_actor_start", "s4_ppo_actor_start"),
    ("tests.s4.test_env", None),
    ("tests.s4.test_state_builder", None),
    ("tests.s4.test_mjlab_reader", None),
    ("tests.s4.test_robot_environment", None),
    ("tests.s4.test_observations", None),
    ("tests.s4.test_draws", None),
    ("tests.s4.test_train", None),
    ("tests.s4.test_robot_train", None),
    ("tests.s4.test_m2_references", None),
    ("tests.s4.test_m2_distill", None),
    ("tests.s4.test_per_robot_teacher", None),
    ("tests.s4.test_m2_auxiliary", None),
    ("tests.s4.test_m2_arms_off", None),
    ("tests.s4.test_battery", "s4_battery"),
    ("tests.s4.test_battery_regressions", "s4_battery_regressions"),
    ("tests.s4.test_export", "s4_export"),
    ("tests.s4.test_export_training_parity", "s4_export_training_parity"),
    ("tests.s4.test_checkpoint_test", "s4_checkpoint_test"),
    ("tests.s4.test_evaluator_dc", "s4_evaluator_dc"),
    ("tests.s4.test_wheel_speed_cap", "s4_wheel_speed_cap"),
    ("tests.s4.test_wheel_cap_battery", "s4_wheel_cap_battery"),
    ("tests.s4.test_wheel_cap_plots", "s4_wheel_cap_plots"),
    ("tests.s4.test_b0_fixes", "s4_b0_fixes"),
    ("tests.s4.test_actor_input_scale", "s4_actor_input_scale"),
    ("tests.s4.test_initial_student", "s4_initial_student"),
    ("tests.s4.test_deepak_mk9", "s4_deepak_mk9"),
    ("tests.s4.test_step0_changes", "s4_step0_changes"),
    ("tests.s4.test_distill_fixes", "s4_distill_fixes"),
    ("tests.s4.test_arch3_pipeline", "s4_arch3_pipeline"),
    ("tests.s4.test_regime_anchor", "s4_regime_anchor"),
    ("tests.s4.test_skating_terms", "s4_skating_terms"),
    ("tests.s4.test_extra_rewards", None),
    ("tests.s4.test_curriculum", None),
    ("tests.s4.test_b0_v4_limiter_speed", "s4_b0_v4_limiter_speed"),
    ("tests.s4.test_d109_battery", "s4_d109_battery"),
    ("tests.s4.test_d109_training", None),
    ("tests.s4.test_smoke", None),
    ("tests.s4.test_tick_graph_parity", "s4_tick_graph_parity"),
    ("tests.s4.test_s0_terrain", "s4_s0_terrain"),
    ("tests.infra.test_relay_and_vast", "infra_relay_vast"),
    ("tests.infra.test_kaggle_archives", "infra_kaggle_archives"),
    ("tests.infra.test_vast_setup", "infra_vast_setup"),
    ("tests.infra.test_vast_launch", "infra_vast_launch"),
    ("tests.infra.test_garuda_round4", "infra_garuda_round4"),
    ("tests.s3.test_limiter_contract", "s3_limiter_contract"),
    ("tests.s3.test_limiter_caps", "s3_limiter_caps"),
    ("tests.s3.test_limiter_governor", "s3_limiter_governor"),
    ("tests.s3.test_limiter_export", "s3_limiter_export"),
    ("tests.s3.test_limiter_belief", "s3_limiter_belief"),
    ("tests.s3.test_limiter_b0", "s3_limiter_b0"),
    ("tests.s3.test_limiter_build", "s3_limiter_build"),
    ("tests.s3.test_risk_head", "s3_risk_head"),
    ("tests.training.test_trainer", "test_trainer"),
    ("tests.training.test_round4_preparation", "round4_preparation"),
    ("tests.training.test_stitching", "test_stitching"),
    ("tests.training.test_controls", "test_controls"),
    ("tests.training.test_s2job", "test_s2job"),
    ("tests.training.test_round2_job", "test_round2_job"),
    ("tests.training.test_round3_job", "test_round3_job"),
    ("tests.training.test_round4_job", "test_round4_job"),
    ("tests.training.test_round4_chain", "round4_chain"),
    ("tests.standard_report.test_data_tables", "standard_report_data"),
    ("tests.standard_report.test_scoring", "standard_report_scoring"),
    ("tests.standard_report.test_run_tables", "standard_report_runs"),
    ("tests.standard_report.test_fall_scoring", "standard_report_falls"),
    ("tests.standard_report.test_spike_scoring", "standard_report_spikes"),
    ("tests.standard_report.test_round4_scoring", None),
    ("tests.standard_report.test_d109_scoring", None),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="scratch directory for test outputs")
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    passed = skipped = failed = 0
    for module, subdir in SUITES:
        name = module.rsplit(".", 1)[-1]
        try:
            suite = importlib.import_module(module)
            results = suite.run() if subdir is None else suite.run(out / subdir)
        except Exception:
            results = [("run()", "FAIL", traceback.format_exc())]

        suite_passed = sum(status == "pass" for _, status, _ in results)
        suite_skipped = sum(status == "skip" for _, status, _ in results)
        suite_failed = len(results) - suite_passed - suite_skipped
        status = "FAIL" if suite_failed else "pass" if suite_passed else "skip"
        counts = f"{suite_passed} pass, {suite_skipped} skip, {suite_failed} FAIL"
        print(f"[{status}] suite: {name} ({counts})", flush=True)
        for check, result, note in results:
            if result != "pass":
                print(f"  [{result}] {check}\n{note}", flush=True)
        passed += suite_passed
        skipped += suite_skipped
        failed += suite_failed

    print(f"{passed} pass, {skipped} skip, {failed} FAIL")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
