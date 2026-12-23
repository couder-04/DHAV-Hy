"""CPU tests for wheel-cap plots, report extensions, and per-cap comparison tables."""

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from deep.s4.battery.compare import comparison_table, wheel_cap_comparison_table
from deep.s4.battery.config import WHEEL_CAP_SET, WHEEL_RADIUS_M, band_label
from deep.s4.battery.report import TRACE_DUMP_KEY, read_policy_result, write_policy_result
from deep.s4.battery.wheel_cap_plots import (
    CheckpointPoint,
    TimeseriesPlotOptions,
    plot_cap_compliance_heatmap,
    plot_checkpoint_anneal_trends,
    plot_comparison_wheel_cap_figures,
    plot_policy_wheel_cap_figures,
    plot_skate_share_vs_speed,
    plot_speed_loss_vs_ref45,
    plot_speed_vs_command_by_cap,
    plot_torque_and_slip_vs_cap,
    plot_wheel_speed_timeseries,
)
from deep.s4.battery.wheel_cap_score import wheel_cap_result
from tests.s4.battery_fixtures import make_config
from tests.unittest_adapter import run_test_case

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _synthetic_trace(cap_rad_s: float) -> dict[str, np.ndarray]:
    time_s = np.linspace(0.0, 4.0, 201, dtype=np.float32)
    phase = np.where(time_s < 0.8, 0, np.where(time_s < 3.4, 2, 3)).astype(np.int32)
    command_vx_m_s = np.where(phase == 2, 8.0, 0.0).astype(np.float32)
    base_wheel_rad_s = np.minimum(cap_rad_s - 0.3, 12.0 * time_s) * (phase == 2)
    offsets = np.array([0.0, -0.4, 0.2, -0.1], dtype=np.float32)
    wheel_vel_rad_s = np.maximum(0.0, base_wheel_rad_s[:, None] + offsets[None, :])
    rolling_m_s = wheel_vel_rad_s.mean(axis=1) * WHEEL_RADIUS_M
    vx_m_s = (rolling_m_s + np.where(phase == 2, 2.2, 0.0)).astype(np.float32)
    return {
        "time_s": time_s,
        "wheel_vel_rad_s": wheel_vel_rad_s,
        "vx_m_s": vx_m_s,
        "command_vx_m_s": command_vx_m_s,
        "phase": phase,
    }


def _synthetic_cap_runs(
    *,
    speed_bonus_m_s: float = 0.0,
    breach_cap33_rad_s: float = 0.0,
    cap_model: str = "target_clip",
    has_trace: bool = False,
) -> list[dict]:
    runs = []
    caps_rad_s = (33.0, 34.0, 35.0, 45.0)
    commands_m_s = (2.0, 6.5, 8.5, 11.0)
    for cap_rad_s in caps_rad_s:
        cap_scale = 0.88 + 0.003 * (cap_rad_s - 33.0)
        for cmd_m_s in commands_m_s:
            kind = "cap_dash" if cmd_m_s >= 11.0 else "cap_band"
            scenario = f"{kind}_{cmd_m_s:g}_c{cap_rad_s:g}"
            for seed_index in (0, 1):
                mean_vx_m_s = (
                    min(cmd_m_s, cmd_m_s * cap_scale) + speed_bonus_m_s + 0.04 * seed_index
                )
                peak_vx_m_s = mean_vx_m_s + 0.35
                roll_m_s = min(mean_vx_m_s, cap_rad_s * WHEEL_RADIUS_M * 0.96)
                skate_m_s = max(0.0, mean_vx_m_s - roll_m_s)
                over_rad_s = breach_cap33_rad_s if abs(cap_rad_s - 33.0) < 1e-9 else -0.4
                peak_w_rad_s = cap_rad_s + over_rad_s
                row = {
                    "scenario": scenario,
                    "scenario_set": WHEEL_CAP_SET,
                    "kind": kind,
                    "band": band_label(cmd_m_s),
                    "command_m_s": cmd_m_s,
                    "seed": 313 + seed_index,
                    "seed_index": seed_index,
                    "wheel_speed_cap_rad_s": cap_rad_s,
                    "wheel_cap_model": cap_model,
                    "mean_vx_m_s": mean_vx_m_s,
                    "peak_vx_m_s": peak_vx_m_s,
                    "sustained_peak_vx_m_s": mean_vx_m_s + 0.15,
                    "vx_error_rms_m_s": abs(cmd_m_s - mean_vx_m_s),
                    "peak_wheel_speed_rad_s": peak_w_rad_s,
                    "wheel_over_cap_margin_rad_s": over_rad_s,
                    "wheel_rolling_speed_mean_m_s": roll_m_s,
                    "leg_skate_speed_mean_m_s": skate_m_s,
                    "leg_skate_share": skate_m_s / mean_vx_m_s if mean_vx_m_s >= 0.5 else None,
                    "wheel_at_cap_fraction": min(1.0, cmd_m_s / 10.0),
                    "wheel_torque_sat_fraction": min(1.0, 0.2 + 0.06 * cmd_m_s),
                    "leg_torque_sat_fraction": min(1.0, 0.1 + 0.04 * cmd_m_s),
                    "wheel_spinout_mean_m_s": 0.12 + 0.015 * cmd_m_s,
                    "wheel_slip_rms_m_s": 0.25 + 0.02 * cmd_m_s,
                    "time_to_100m_s": (100.0 / mean_vx_m_s) if kind == "cap_dash" else None,
                    "projected_100m_time_s": (100.0 / mean_vx_m_s) if kind == "cap_dash" else None,
                    "fell": False,
                    "harness_fall_events": 0,
                    "organiser_fell": False,
                    "leg_hit_events": 0,
                    "leg_hit_ticks": 0,
                    "self_contact_ticks": 0,
                }
                if has_trace and kind == "cap_dash" and seed_index == 0:
                    row[TRACE_DUMP_KEY] = _synthetic_trace(cap_rad_s)
                runs.append(row)
    return runs


def _synthetic_d77_result(policy: str, arm: str, seed_label: str, speed_m_s: float) -> dict:
    runs = [
        {
            "scenario": f"flat_{cmd_m_s:g}",
            "scenario_set": "d77",
            "kind": "flat",
            "band": band_label(cmd_m_s),
            "command_m_s": cmd_m_s,
            "seed": 313 + seed_index,
            "seed_index": seed_index,
            "mean_vx_m_s": speed_m_s + 0.05 * seed_index,
            "peak_vx_m_s": speed_m_s + 0.3 + 0.05 * seed_index,
            "vx_error_rms_m_s": 0.1,
            "fell": False,
            "harness_fall_events": 0,
            "leg_hit_events": 0,
            "leg_hit_ticks": 0,
        }
        for cmd_m_s in (6.5, 8.5)
        for seed_index in (0, 1)
    ]
    return {
        "policy": policy,
        "arm": arm,
        "training_seed": seed_label,
        "scenario_sets": ["d77"],
        "episode_seed_count": 2,
        "d77": {
            "gate_pass": True,
            "gate_failures": [],
            "top_speed_m_s": speed_m_s + 0.3,
            "mean_speed_m_s": speed_m_s,
            "score": speed_m_s + 0.15,
        },
        "organiser_2026_11_30": {"falls": 0},
        "lines": [],
        "runs": runs,
    }


def _synthetic_cap_policy_result(  # noqa: PLR0913
    policy: str,
    arm: str,
    seed_label: str,
    *,
    speed_bonus_m_s: float = 0.0,
    breach_cap33_rad_s: float = 0.0,
    has_trace: bool = False,
) -> dict:
    config = make_config()
    score_rules = replace(config.score, is_wheel_speed_gated=True)
    base = _synthetic_d77_result(policy, arm, seed_label, 6.0 + speed_bonus_m_s)
    cap_runs = _synthetic_cap_runs(
        speed_bonus_m_s=speed_bonus_m_s,
        breach_cap33_rad_s=breach_cap33_rad_s,
        has_trace=has_trace,
    )
    all_runs = base["runs"] + cap_runs
    return base | {
        "scenario_sets": ["d77", WHEEL_CAP_SET],
        "wheel_cap": wheel_cap_result(all_runs, score_rules),
        "runs": all_runs,
    }


class WheelCapPlotsTest(unittest.TestCase):
    """Verify all seven wheel-cap figures, report extensions, and comparison tables."""

    def _assert_valid_png(self, path: Path) -> None:
        self.assertTrue(path.is_file(), f"missing plot file {path}")
        content = path.read_bytes()
        self.assertGreater(len(content), 0, f"empty plot file {path}")
        self.assertTrue(content.startswith(PNG_MAGIC), f"invalid PNG header in {path}")

    def test_all_seven_figures_render_non_empty_pngs(self) -> None:
        runs = _synthetic_cap_runs(cap_model="clip") + _synthetic_cap_runs(
            speed_bonus_m_s=-0.2, cap_model="torque_line"
        )
        policy_a = _synthetic_cap_policy_result("ckpt_0", "base", "s0", breach_cap33_rad_s=1.2)
        policy_b = _synthetic_cap_policy_result("ckpt_150", "tuned", "s0", speed_bonus_m_s=0.4)
        policy_c = _synthetic_cap_policy_result("ckpt_500", "tuned", "s1", speed_bonus_m_s=0.8)
        checkpoints = [
            CheckpointPoint(update_count=0, result=policy_a),
            CheckpointPoint(update_count=150, result=policy_b),
            CheckpointPoint(update_count=500, result=policy_c),
        ]
        with tempfile.TemporaryDirectory() as tmp_name:
            out_dir = Path(tmp_name)
            trace_path = out_dir / "cap_dash_11_c33_seed0.npz"
            np.savez_compressed(trace_path, **_synthetic_trace(33.0))
            written = [
                Path(plot_speed_vs_command_by_cap(runs, out_dir / "speed_vs_command_by_cap.png")),
                Path(
                    plot_wheel_speed_timeseries(
                        trace_path,
                        out_dir / "wheel_speed_timeseries_cap_dash_11_c33.png",
                        TimeseriesPlotOptions(cap_rad_s=33.0),
                    )
                ),
                Path(plot_speed_loss_vs_ref45(runs, out_dir / "speed_loss_vs_ref45.png")),
                Path(
                    plot_checkpoint_anneal_trends(
                        checkpoints, out_dir / "checkpoint_anneal_trends.png"
                    )
                ),
                Path(plot_skate_share_vs_speed(runs, out_dir / "skate_share_vs_speed.png")),
                Path(
                    plot_cap_compliance_heatmap(
                        [policy_a, policy_b, policy_c], out_dir / "cap_compliance_heatmap.png"
                    )
                ),
                Path(plot_torque_and_slip_vs_cap(runs, out_dir / "torque_and_slip_vs_cap.png")),
            ]
            for figure_path in written:
                self._assert_valid_png(figure_path)

    def test_report_and_batch_plot_helpers_with_and_without_wheel_cap(self) -> None:
        plain_result = _synthetic_d77_result("plain_0", "base", "s0", 6.0)
        cap_result = _synthetic_cap_policy_result("cap_0", "tuned", "s0", has_trace=True)
        with tempfile.TemporaryDirectory() as tmp_name:
            root = Path(tmp_name)
            plain_dir = root / "plain"
            write_policy_result(plain_result, plain_dir)
            self.assertEqual(
                sorted(path.name for path in plain_dir.iterdir()),
                ["battery.json", "runs.csv"],
            )
            self.assertEqual(read_policy_result(plain_dir / "battery.json"), plain_result)
            self.assertEqual(plot_policy_wheel_cap_figures(plain_result, root / "no_plots"), [])

            cap_dir = root / "cap"
            write_policy_result(cap_result, cap_dir)
            summary_csv = cap_dir / "wheel_cap_summary.csv"
            self.assertTrue(summary_csv.is_file())
            with summary_csv.open(encoding="utf-8") as stream:
                summary_rows = list(csv.DictReader(stream))
            self.assertEqual(
                [float(row["cap_rad_s"]) for row in summary_rows], [33.0, 34.0, 35.0, 45.0]
            )
            loaded = read_policy_result(cap_dir / "battery.json")
            self.assertTrue(all(TRACE_DUMP_KEY not in rec for rec in loaded["runs"]))
            trace_files = sorted((cap_dir / "traces").glob("*.npz"))
            self.assertEqual(len(trace_files), 4)

            policy_pngs = plot_policy_wheel_cap_figures(
                loaded, root / "policy_plots", trace_folder=cap_dir / "traces"
            )
            self.assertEqual(len(policy_pngs), 8)
            for png_path in policy_pngs:
                self._assert_valid_png(Path(png_path))
            comp_pngs = plot_comparison_wheel_cap_figures(
                [loaded],
                root / "comp_plots",
                checkpoints=[CheckpointPoint(update_count=0, result=loaded)],
            )
            self.assertEqual(len(comp_pngs), 2)
            for png_path in comp_pngs:
                self._assert_valid_png(Path(png_path))

    def test_compare_unchanged_without_wheel_cap_and_compares_at_cap33(self) -> None:
        config = make_config()
        plain_results = [
            _synthetic_d77_result("ref_s0", "ref", "s0", 6.0),
            _synthetic_d77_result("ref_s1", "ref", "s1", 6.1),
            _synthetic_d77_result("new_s0", "new", "s0", 7.2),
            _synthetic_d77_result("new_s1", "new", "s1", 7.3),
        ]
        d77_rows = comparison_table(plain_results, "ref", config.score, config.compare)
        self.assertEqual([row["arm"] for row in d77_rows], ["ref", "new"])
        self.assertEqual(d77_rows[0]["verdict"], "reference")
        # Same verdicts as the compare.py before the wheel-cap change (checked on this input).
        self.assertEqual(d77_rows[1]["verdict_across_seeds"], "wins")
        self.assertEqual(
            d77_rows[1]["verdict_bootstrap_episodes"],
            "undecided (needs repeated episodes at a command)",
        )

        cap_results = [
            _synthetic_cap_policy_result("ref_s0", "ref", "s0", speed_bonus_m_s=0.0),
            _synthetic_cap_policy_result("ref_s1", "ref", "s1", speed_bonus_m_s=0.05),
            _synthetic_cap_policy_result("win_s0", "win", "s0", speed_bonus_m_s=0.9),
            _synthetic_cap_policy_result("win_s1", "win", "s1", speed_bonus_m_s=0.95),
            _synthetic_cap_policy_result(
                "bad_s0", "bad", "s0", speed_bonus_m_s=1.2, breach_cap33_rad_s=1.5
            ),
            _synthetic_cap_policy_result(
                "bad_s1", "bad", "s1", speed_bonus_m_s=1.2, breach_cap33_rad_s=1.5
            ),
        ]
        per_seed_rules = replace(config.compare, win_rule="per_seed_bootstrap")
        cap_rows = wheel_cap_comparison_table(
            cap_results, "ref", 33.0, config.score, per_seed_rules
        )
        by_arm = {row["arm"]: row for row in cap_rows}
        self.assertEqual(by_arm["ref"]["verdict"], "reference")
        self.assertEqual(by_arm["win"]["verdict"], "wins")
        self.assertIn("gate", by_arm["bad"]["verdict"])


def run(_output_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """Run the checks under the repo runner (tests/run_all.py)."""
    return run_test_case(WheelCapPlotsTest)


if __name__ == "__main__":
    unittest.main()
