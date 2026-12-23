"""Unit tests for Code Pack 2B: Arch 3 hybrid policy (TinyS3Governor + HistoryMlpActor + export)."""

import math
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.limiter.tiny_governor import TinyGovernorConfig, TinyS3Governor
from deep.s4.actor.history_mlp import (
    HISTORY_ACTOR_HIDDEN_SIZES,
    HISTORY_ACTOR_PARAMETER_LIMIT,
    HISTORY_ACTOR_WIDE_HIDDEN_SIZES,
    HistoryActorConfig,
    HistoryMlpActor,
    fold_observation_norm,
)
from deep.s4.actor.network import ActorConfig, SquashedGaussianActor, parameter_count
from deep.s4.export.arch3_pipeline import (
    Arch3ExportConfig,
    Arch3Policy,
    Arch3PolicyConfig,
    export_arch3,
    verify_arch3_agent_metadata,
)
from deep.s4.export.deploy import DeclaredCommands, DeployContractError, DeployHistory
from deep.s4.export.export import ExportCheckError
from deep.s4.export.pipeline import FRAME_TERM_WIDTHS, STEP_MAJOR_LAYOUT, TERM_MAJOR_LAYOUT
from deep.s4.export.protocol import ACTION_COUNT, TrainingOnlyModuleError, mark_training_only
from deep.s4.wiring import robot_action_layout
from tests.s3 import run_checks
from tests.s4.test_export import _template

# The 0.5 ms p99 budget holds on the GPU workstations; slower CPUs (the 7.6 GB laptop measured
# 0.65 ms) set ARCH3_LATENCY_LIMIT_MS so the correctness checks still run. The measured latency
# is always printed in the report.
ARCH3_LATENCY_LIMIT_MS = float(os.environ.get("ARCH3_LATENCY_LIMIT_MS", "0.5"))


def _frame(
    vx: float = 0.0,
    vy: float = 0.0,
    wz: float = 0.0,
    tilt_deg: float = 0.0,
    batch_size: int = 1,
) -> torch.Tensor:
    frame = torch.zeros(batch_size, FRAME_SIZE, dtype=torch.float32)
    frame[:, 0] = vx
    frame[:, 1] = vy
    frame[:, 2] = wz
    tilt_rad = math.radians(tilt_deg)
    frame[:, 6] = -math.sin(tilt_rad)
    frame[:, 7] = 0.0
    frame[:, 8] = -math.cos(tilt_rad)
    return frame


def _pack_term_major(frames_oldest_first: np.ndarray) -> torch.Tensor:
    blocks = []
    start = 0
    for width in FRAME_TERM_WIDTHS:
        blocks.append(frames_oldest_first[:, start : start + width].reshape(-1))
        start += width
    return torch.from_numpy(np.concatenate(blocks).astype(np.float32)).unsqueeze(0)


def _pack_step_major_newest_first(frames_oldest_first: np.ndarray) -> torch.Tensor:
    newest_first = frames_oldest_first[::-1].copy()
    return torch.from_numpy(newest_first.astype(np.float32)).reshape(1, -1)


def _deploy_template_path(output: Path) -> Path:
    path = output / "template_deploy.yaml"
    path.write_text(yaml.safe_dump(_template()), encoding="utf-8")
    return path


def test_tiny_governor_buffers_params_and_deadband(_output: Path) -> None:
    governor = TinyS3Governor(TinyGovernorConfig(), batch_size=2)
    assert parameter_count(governor) == 0
    assert [name for name, _ in governor.named_buffers()] == ["governed_command"]
    assert governor.governed_command.shape == (2, 3)

    # Small commands at or below deadband (0.05) snap to exact 0.0.
    small = _frame(vx=0.05, vy=-0.049, wz=0.02, batch_size=2)
    out = governor(small)
    torch.testing.assert_close(out, torch.zeros(2, 3), atol=0.0, rtol=0.0)

    # Commands strictly above deadband advance within slew limits.
    above = _frame(vx=0.08, vy=-0.06, wz=0.10, batch_size=2)
    out_above = governor(above)
    torch.testing.assert_close(
        out_above,
        torch.tensor([[0.08, -0.06, 0.10], [0.08, -0.06, 0.10]]),
        atol=1e-6,
        rtol=0.0,
    )


def test_tiny_governor_accel_and_brake_slew_limits(_output: Path) -> None:
    config = TinyGovernorConfig(tick_s=0.02, a_accel_m_s2=6.0, a_brake_m_s2=4.0)
    governor = TinyS3Governor(config, batch_size=1)

    # 0 -> 9 m/s acceleration: every tick delta <= 6.0 * 0.02 = 0.12 m/s.
    vx_trace = [0.0]
    for _ in range(80):
        governed = governor(_frame(vx=9.0))
        vx_trace.append(float(governed[0, 0]))
    accel_rates = np.diff(vx_trace) / config.tick_s
    assert accel_rates.max() <= config.a_accel_m_s2 + 1e-4
    assert accel_rates.min() >= -1e-6
    assert math.isclose(vx_trace[-1], 9.0, abs_tol=1e-5)

    # 9 -> 0 m/s emergency brake: every tick decel magnitude <= 4.0 m/s^2.
    brake_trace = [vx_trace[-1]]
    for _ in range(120):
        governed = governor(_frame(vx=0.0))
        brake_trace.append(float(governed[0, 0]))
    brake_rates = np.diff(brake_trace) / config.tick_s
    assert brake_rates.min() >= -(config.a_brake_m_s2 + 1e-4)
    assert brake_rates.max() <= 1e-6
    assert brake_trace[-1] == 0.0
    # At 4 m/s^2 from 9 m/s, stopping takes 2.25 s = 113 ticks, so tick 50 is still > 4.5 m/s.
    assert brake_trace[50] > 4.5

    # Symmetric slew on lateral vy (3.0 m/s^2) and yaw wz (6.0 rad/s^2).
    governor.reset(None)
    vy_trace = [0.0]
    wz_trace = [0.0]
    for _ in range(30):
        governed = governor(_frame(vx=0.0, vy=-1.2, wz=2.4))
        vy_trace.append(float(governed[0, 1]))
        wz_trace.append(float(governed[0, 2]))
    vy_rates = np.abs(np.diff(vy_trace)) / config.tick_s
    wz_rates = np.abs(np.diff(wz_trace)) / config.tick_s
    assert vy_rates.max() <= config.a_lat_m_s2 + 1e-4
    assert wz_rates.max() <= config.a_yaw_rad_s2 + 1e-4
    assert math.isclose(vy_trace[-1], -1.2, abs_tol=1e-5)
    assert math.isclose(wz_trace[-1], 2.4, abs_tol=1e-5)


def test_tiny_governor_tilt_cap_and_reset(_output: Path) -> None:
    config = TinyGovernorConfig(
        tick_s=0.02,
        flat_tilt_rad=math.radians(12.0),
        steep_tilt_rad=math.radians(25.0),
        declared_vx_max_m_s=11.0,
        steep_vx_cap_m_s=3.0,
    )
    governor = TinyS3Governor(config, batch_size=3)

    # Drive 3 envs simultaneously: 0 deg (flat), 12 deg (flat edge), 25 deg (steep).
    batch_frame = torch.cat(
        (
            _frame(vx=11.0, vy=1.0, wz=1.5, tilt_deg=0.0),
            _frame(vx=11.0, vy=0.0, wz=0.0, tilt_deg=12.0),
            _frame(vx=11.0, vy=0.0, wz=0.0, tilt_deg=25.0),
        ),
        dim=0,
    )
    out = torch.zeros(3, 3)
    for _ in range(100):
        out = governor(batch_frame)
    # Flat ground (<= 12 deg) has ZERO cap up to 11.0 m/s.
    assert math.isclose(float(out[0, 0]), 11.0, abs_tol=1e-5)
    assert math.isclose(float(out[1, 0]), 11.0, abs_tol=1e-5)
    # 25 deg slope smoothly caps to steep_vx_cap_m_s = 3.0 m/s.
    assert math.isclose(float(out[2, 0]), 3.0, abs_tol=1e-5)

    # Intermediate tilt (18.5 deg) lands strictly between 3.0 and 11.0 m/s.
    mid_gov = TinyS3Governor(config, batch_size=1)
    mid_out = torch.zeros(1, 3)
    for _ in range(100):
        mid_out = mid_gov(_frame(vx=11.0, tilt_deg=18.5))
    assert 5.5 < float(mid_out[0, 0]) < 8.5

    # Selective reset zeroes only masked environments; reset(None) clears all.
    governor.reset(torch.tensor([True, False, True]))
    assert float(governor.governed_command[0].abs().max()) == 0.0
    assert math.isclose(float(governor.governed_command[1, 0]), 11.0, abs_tol=1e-5)
    assert float(governor.governed_command[2].abs().max()) == 0.0
    governor.reset(None)
    assert float(governor.governed_command.abs().max()) == 0.0

    # TorchScript parity on standalone TinyS3Governor.
    scripted = torch.jit.script(TinyS3Governor(config, batch_size=3))
    eager = TinyS3Governor(config, batch_size=3)
    for _ in range(10):
        torch.testing.assert_close(scripted(batch_frame), eager(batch_frame), atol=0.0, rtol=0.0)


def test_history_mlp_actor_params_and_interface(_output: Path) -> None:
    layout = robot_action_layout(4.0)
    torch.manual_seed(0)

    # Default (512, 256, 128) and wide (768, 512, 256) exact parameter counts < 1,000,000.
    default_actor = HistoryMlpActor(
        layout, HistoryActorConfig(hidden_sizes=HISTORY_ACTOR_HIDDEN_SIZES)
    )
    default_det_params = parameter_count(default_actor.export_deterministic())
    default_full_params = parameter_count(default_actor)
    assert default_det_params == 474_000
    assert default_full_params == 474_016
    assert default_full_params < HISTORY_ACTOR_PARAMETER_LIMIT

    wide_actor = HistoryMlpActor(
        layout, HistoryActorConfig(hidden_sizes=HISTORY_ACTOR_WIDE_HIDDEN_SIZES)
    )
    wide_det_params = parameter_count(wide_actor.export_deterministic())
    wide_full_params = parameter_count(wide_actor)
    assert wide_det_params == 990_736
    assert wide_full_params == 990_752
    assert wide_full_params < HISTORY_ACTOR_PARAMETER_LIMIT
    print(
        f"HistoryMlpActor params: 512-256-128={default_det_params:,} "
        f"(full {default_full_params:,}); "
        f"768-512-256={wide_det_params:,} (full {wide_full_params:,})"
    )

    # Interface and TanhGaussian parity with SquashedGaussianActor.
    ref_actor = SquashedGaussianActor(
        default_actor.observation_size,
        layout,
        ActorConfig(
            initial_action_std=0.5,
            action_std_floor=0.05,
            hidden_sizes=HISTORY_ACTOR_HIDDEN_SIZES,
        ),
    )
    ref_actor.load_state_dict(default_actor.state_dict(), strict=False)
    default_actor.set_spread_caps(0.8, 1.2)
    ref_actor.set_spread_caps(0.8, 1.2)
    default_actor.reset_action_std(0.35)
    ref_actor.reset_action_std(0.35)
    default_actor.project_spread()
    ref_actor.project_spread()

    obs = torch.randn(4, 600)
    dist_hist = default_actor(obs)
    dist_ref = ref_actor(obs)
    torch.testing.assert_close(default_actor.latent(obs), ref_actor.latent(obs), atol=0.0, rtol=0.0)
    torch.testing.assert_close(dist_hist.mean, dist_ref.mean, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        dist_hist.pre_squash_std, dist_ref.pre_squash_std, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        default_actor.act_deterministic(obs),
        ref_actor.act_deterministic(obs),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        default_actor.action_std(), ref_actor.action_std(), atol=0.0, rtol=0.0
    )
    pre_squash = torch.randn(4, ACTION_COUNT) * 0.5
    torch.testing.assert_close(
        dist_hist.log_prob(pre_squash), dist_ref.log_prob(pre_squash), atol=0.0, rtol=0.0
    )


def test_history_mlp_actor_pose_mask_and_norm_folding(_output: Path) -> None:
    layout = robot_action_layout(4.0)
    torch.manual_seed(1)
    default_actor = HistoryMlpActor(layout, HistoryActorConfig())
    masked_actor = HistoryMlpActor(layout, HistoryActorConfig(mask_pose_slots=True))

    # Pose-slot masking zeroes [57:60] of every history frame.
    obs_a = torch.randn(3, 600)
    obs_b = obs_a.clone()
    for tick in range(10):
        obs_b[:, tick * FRAME_SIZE + 57 : tick * FRAME_SIZE + 60] += 9.5
    with torch.no_grad():
        torch.testing.assert_close(
            masked_actor.act_deterministic(obs_a),
            masked_actor.act_deterministic(obs_b),
            atol=0.0,
            rtol=0.0,
        )

    # Folded observation normalisation matches explicit (obs - mean) / std within 1e-5.
    mean = torch.randn(600) * 1.5
    std = torch.rand(600) * 2.0 + 0.2
    raw_obs = torch.randn(16, 600) * 2.0
    norm_obs = (raw_obs - mean) / std
    folded = fold_observation_norm(default_actor, mean, std)
    method_folded = default_actor.fold_observation_norm(mean, std)
    with torch.no_grad():
        expected = default_actor.act_deterministic(norm_obs)
        actual = folded.act_deterministic(raw_obs)
        method_actual = method_folded.act_deterministic(raw_obs)
    max_fold_gap = float((actual - expected).abs().max())
    assert max_fold_gap <= 1e-5, f"fold_observation_norm gap {max_fold_gap} > 1e-5"
    torch.testing.assert_close(actual, method_actual, atol=0.0, rtol=0.0)

    # Folded norm on a pose-masked actor matches masked_actor((obs - mean) / std) within 1e-5.
    masked_folded = masked_actor.fold_observation_norm(mean, std)
    with torch.no_grad():
        expected_masked = masked_actor.act_deterministic(norm_obs)
        actual_masked = masked_folded.act_deterministic(raw_obs)
    assert float((actual_masked - expected_masked).abs().max()) <= 1e-5


def test_arch3_reset_preserves_repeated_live_frame_and_resets_on_new_episode(
    _output: Path,
) -> None:
    torch.manual_seed(2)
    layout = robot_action_layout(4.0)
    governor = TinyS3Governor(TinyGovernorConfig(), batch_size=1)
    actor = HistoryMlpActor(layout, HistoryActorConfig())
    policy = Arch3Policy(
        governor,
        actor,
        Arch3PolicyConfig(
            history_ticks=10,
            history_layout=TERM_MAJOR_LAYOUT,
            is_reset_on_backfilled_history=True,
            is_reset_on_first_call=True,
        ),
    ).eval()
    scripted = torch.jit.script(policy)

    # Episode 1 starts with a backfilled frame commanding vx = 6.0 m/s.
    frame_ep1 = _frame(vx=6.0).squeeze(0).numpy()
    backfilled_ep1 = _pack_term_major(np.tile(frame_ep1, (10, 1)))
    with torch.no_grad():
        first_action = scripted(backfilled_ep1)
        first_u = float(scripted.governor.governed_command[0, 0])
        assert math.isclose(first_u, 0.12, abs_tol=1e-6)

        # Feed the EXACT SAME live frame for 12 consecutive ticks (more than H=10!).
        # Repeated live frames MUST NOT trigger a false episode reset.
        for tick in range(1, 13):
            scripted(backfilled_ep1)
            expected_u = min(6.0, 0.12 * (tick + 1))
            actual_u = float(scripted.governor.governed_command[0, 0])
            assert math.isclose(
                actual_u, expected_u, abs_tol=1e-5
            ), f"tick {tick}: false reset detected (got u_x={actual_u}, expected {expected_u})"

        # Start Episode 2 with a NEW backfilled frame (vx = 3.0 m/s) -> MUST reset governor!
        frame_ep2 = _frame(vx=3.0).squeeze(0).numpy()
        backfilled_ep2 = _pack_term_major(np.tile(frame_ep2, (10, 1)))
        scripted(backfilled_ep2)
        ep2_u = float(scripted.governor.governed_command[0, 0])
        assert math.isclose(ep2_u, 0.12, abs_tol=1e-6), f"expected reset to 0.12, got {ep2_u}"

        # Return to Episode 1 backfilled frame -> MUST reset and match tick 0 bit-for-bit!
        replayed_first_action = scripted(backfilled_ep1)
        torch.testing.assert_close(replayed_first_action, first_action, atol=0.0, rtol=0.0)

    # First-call reset clears pre-existing governor state even on a non-backfilled frame.
    dirty_gov = TinyS3Governor(TinyGovernorConfig(), batch_size=1)
    dirty_gov.governed_command.fill_(5.0)
    first_call_policy = Arch3Policy(
        dirty_gov,
        actor,
        Arch3PolicyConfig(
            history_ticks=10,
            history_layout=TERM_MAJOR_LAYOUT,
            is_reset_on_backfilled_history=False,
            is_reset_on_first_call=True,
        ),
    ).eval()
    non_backfilled = np.random.default_rng(11).normal(size=(10, FRAME_SIZE)).astype(np.float32)
    non_backfilled[-1, 0] = 6.0
    non_backfilled[-1, 6:9] = (0.0, 0.0, -1.0)
    with torch.no_grad():
        first_call_policy(_pack_term_major(non_backfilled))
    assert math.isclose(
        float(first_call_policy.governor.governed_command[0, 0]), 0.12, abs_tol=1e-6
    )


def test_arch3_export_parity_contract_and_latency(output: Path) -> None:
    torch.manual_seed(3)
    layout = robot_action_layout(4.0)
    template_path = _deploy_template_path(output)
    commands = DeclaredCommands(
        lin_vel_x=(-2.0, 11.0),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-2.0, 2.0),
        vx_max_m_s=11.0,
    )

    # 1. Default (512, 256, 128) export with term-major layout, deploy.yaml, agent.yaml, latency.
    governor = TinyS3Governor(TinyGovernorConfig(), batch_size=1)
    actor = HistoryMlpActor(layout, HistoryActorConfig(hidden_sizes=HISTORY_ACTOR_HIDDEN_SIZES))
    export_cfg = Arch3ExportConfig(
        history=DeployHistory(
            history_ticks=10,
            history_layout=TERM_MAJOR_LAYOUT,
            is_backfilled=True,
        ),
        commands=commands,
        template_deploy_path=template_path,
        govern_all_history_frames=True,
        is_reset_on_backfilled_history=True,
        is_reset_on_first_call=True,
        equality_tick_count=60,
        max_parity_gap=0.0,
        latency_warmup_calls=50,
        latency_call_count=500,
        latency_limit_ms=ARCH3_LATENCY_LIMIT_MS,
        latency_statistic="p99_ms",
    )
    report = export_arch3(governor, actor, export_cfg, output / "arch3_512")
    assert report["parameters"] == {"governor": 0, "actor": 474_000}
    for key, value in report["parity"].items():
        assert value == 0.0, f"expected 0.0 parity for {key}, got {value}"
    latency_512 = report["latency"]
    print(
        f"Arch3 (512-256-128) x86 1-thread batch-1 latency: "
        f"median={latency_512['median_ms']:.4f} ms, p99={latency_512['p99_ms']:.4f} ms "
        f"(warmup={latency_512['warmup_calls']}, calls={latency_512['call_count']})"
    )
    assert latency_512["p99_ms"] < 0.5, f"p99 {latency_512['p99_ms']:.4f} ms >= 0.5 ms"

    # Verify deploy.yaml and agent.yaml on disk.
    deploy = yaml.safe_load((output / "arch3_512" / "deploy.yaml").read_text(encoding="utf-8"))
    agent_meta = yaml.safe_load((output / "arch3_512" / "agent.yaml").read_text(encoding="utf-8"))
    assert deploy["history_size"] == 10 and deploy["commands"]["vx_max"] == 11.0
    assert deploy["damping"] == [1.0, 1.0, 1.0, 0.5] * 4
    assert agent_meta["actor_hidden_dims"] == [512, 256, 128]
    assert agent_meta["actor_parameter_count"] == 474_000

    # 2. Step-major newest-first + govern_all_history_frames=False + mask_pose_slots=True parity.
    step_cfg = Arch3ExportConfig(
        history=DeployHistory(
            history_ticks=10,
            history_layout=STEP_MAJOR_LAYOUT,
            is_backfilled=True,
        ),
        govern_all_history_frames=False,
        equality_tick_count=40,
        max_parity_gap=0.0,
        latency_warmup_calls=10,
        latency_call_count=50,
        latency_limit_ms=5.0,
    )
    masked_actor = HistoryMlpActor(layout, HistoryActorConfig(mask_pose_slots=True))
    step_report = export_arch3(
        TinyS3Governor(TinyGovernorConfig(), batch_size=1),
        masked_actor,
        step_cfg,
        output / "arch3_step_major",
    )
    assert all(gap == 0.0 for gap in step_report["parity"].values())
    loaded_step = torch.jit.load(str(output / "arch3_step_major" / "final.pt"), map_location="cpu")
    frames = np.random.default_rng(7).normal(size=(10, FRAME_SIZE)).astype(np.float32)
    step_obs = _pack_step_major_newest_first(frames)
    with torch.no_grad():
        out_step = loaded_step(step_obs)
    assert out_step.shape == (1, ACTION_COUNT) and torch.isfinite(out_step).all()

    # 3. Wide (768, 512, 256) export & latency report.
    wide_actor = HistoryMlpActor(
        layout, HistoryActorConfig(hidden_sizes=HISTORY_ACTOR_WIDE_HIDDEN_SIZES)
    )
    wide_cfg = Arch3ExportConfig(
        history=DeployHistory(
            history_ticks=10,
            history_layout=TERM_MAJOR_LAYOUT,
            is_backfilled=True,
        ),
        equality_tick_count=40,
        max_parity_gap=0.0,
        latency_warmup_calls=50,
        latency_call_count=500,
        latency_limit_ms=2.0,
    )
    wide_report = export_arch3(
        TinyS3Governor(TinyGovernorConfig(), batch_size=1),
        wide_actor,
        wide_cfg,
        output / "arch3_768",
    )
    assert wide_report["parameters"] == {"governor": 0, "actor": 990_736}
    assert all(gap == 0.0 for gap in wide_report["parity"].values())
    latency_768 = wide_report["latency"]
    print(
        f"Arch3 (768-512-256) x86 1-thread batch-1 latency: "
        f"median={latency_768['median_ms']:.4f} ms, p99={latency_768['p99_ms']:.4f} ms"
    )


def test_arch3_contract_refusals(output: Path) -> None:
    layout = robot_action_layout(4.0)
    actor = HistoryMlpActor(layout, HistoryActorConfig())
    governor = TinyS3Governor(TinyGovernorConfig(), batch_size=1)

    # Mismatched agent.yaml hidden dims (like Single_Network's 512 vs 768 bug) must be refused.
    bad_meta = {
        "input_dim": 600,
        "output_dim": 16,
        "actor_hidden_dims": [768, 512, 256],
        "actor_parameter_count": 474_000,
    }
    try:
        verify_arch3_agent_metadata(bad_meta, actor.export_deterministic(), history_ticks=10)
    except DeployContractError as error:
        assert "actor_hidden_dims" in str(error)
    else:
        raise AssertionError("mismatched agent.yaml hidden dims must be refused")

    # Training-only submodule must be refused.
    marked_actor = HistoryMlpActor(layout, HistoryActorConfig())
    mark_training_only(marked_actor.trunk[0])
    try:
        export_arch3(governor, marked_actor, Arch3ExportConfig(), output / "marked")
    except TrainingOnlyModuleError as error:
        assert "actor.trunk.0" in str(error)
    else:
        raise AssertionError("training-only module must be refused")

    # Actor over parameter limit must be refused.
    try:
        export_arch3(
            governor,
            actor,
            Arch3ExportConfig(actor_parameter_limit=474_000),
            output / "too_big",
        )
    except ExportCheckError as error:
        assert "D98" in str(error)
    else:
        raise AssertionError("actor >= parameter limit must be refused")


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the Arch 3 pipeline test suite."""
    return run_checks(output_dir, globals())
