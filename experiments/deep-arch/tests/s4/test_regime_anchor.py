"""Unit tests for the disjoint regime router and regime-selective KL anchor."""

import sys
import traceback
from itertools import product
from pathlib import Path

import torch
from torch import Tensor, nn

from deep.s4.actor import TanhGaussian
from deep.s4.auxiliary.anchor import (
    AnchorConfig,
    AnchorLoss,
    RegimeAnchorConfig,
    anchor_distance,
    anchor_loss,
    regime_anchor_weights,
)
from deep.s4.distill.regime import REGIME_NAMES, RegimeRouterConfig, RegimeTeacherRouter
from deep.s4.fading import FadeSchedule

_FADE = FadeSchedule(
    start_weight=1.0, fade_start_fraction=0.0, fade_end_fraction=0.5, shape="linear"
)


class _ZeroAnchorPolicy(nn.Module):
    """Frozen anchor returning mean=0, std=1 for any observation batch."""

    def __init__(self, action_dim: int = 2) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.bias = nn.Parameter(torch.zeros(action_dim))

    def forward(self, observations: Tensor) -> TanhGaussian:
        batch = observations.shape[0]
        mean = torch.zeros(batch, self.action_dim, device=observations.device) + self.bias
        return TanhGaussian(mean, torch.ones_like(mean), torch.ones(self.action_dim))


def test_regime_router_zero_overlap_and_complete_coverage_grid():
    router = RegimeTeacherRouter()
    vx_values = (-1.5, 0.0, 1.49, 1.5, 2.5, 2.51, 6.5, 6.51, 9.0)
    vy_values = (0.0, 0.14, 0.15, 0.4)
    wz_values = (0.0, 0.15, 0.5)
    slope_values = (0.0, 3.0, 5.0, 12.0, 25.0)
    stair_values = (False, True)
    payload_values = (0.0, 2.0, 10.0)
    grip_values = (0.1, 0.35, 0.5, 0.7, 1.0)

    grid = list(
        product(
            vx_values,
            vy_values,
            wz_values,
            slope_values,
            stair_values,
            payload_values,
            grip_values,
        )
    )
    vx = torch.tensor([row[0] for row in grid], dtype=torch.float32)
    vy = torch.tensor([row[1] for row in grid], dtype=torch.float32)
    wz = torch.tensor([row[2] for row in grid], dtype=torch.float32)
    slope = torch.tensor([row[3] for row in grid], dtype=torch.float32)
    stair = torch.tensor([row[4] for row in grid], dtype=torch.bool)
    payload = torch.tensor([row[5] for row in grid], dtype=torch.float32)
    grip = torch.tensor([row[6] for row in grid], dtype=torch.float32)

    masks = router.regime_masks(
        vx_cmd=vx,
        vy_cmd=vy,
        wz_cmd=wz,
        slope_deg=slope,
        is_stair=stair,
        payload_kg=payload,
        grip=grip,
    )
    assert set(masks.keys()) == set(REGIME_NAMES)
    total_membership = sum(mask.to(torch.int64) for mask in masks.values())
    # Exact mathematical partition: zero overlap and zero uncovered points.
    assert bool(
        (total_membership == 1).all()
    ), f"min={int(total_membership.min())}, max={int(total_membership.max())}"
    # Every specialist regime is exercised by the grid.
    for regime_name in REGIME_NAMES:
        assert int(masks[regime_name].sum()) > 0, f"regime {regime_name} never hit"

    # Deterministic across repeated invocations.
    indices_first = router.route_indices(
        vx_cmd=vx,
        vy_cmd=vy,
        wz_cmd=wz,
        slope_deg=slope,
        is_stair=stair,
        payload_kg=payload,
        grip=grip,
    )
    indices_second = router.route_indices(
        vx_cmd=vx,
        vy_cmd=vy,
        wz_cmd=wz,
        slope_deg=slope,
        is_stair=stair,
        payload_kg=payload,
        grip=grip,
    )
    assert torch.equal(indices_first, indices_second)


def test_regime_router_every_boundary_and_priority():
    router = RegimeTeacherRouter()

    # 1. Stairs override every speed/slope/grip combination.
    assert router.route_one(vx_cmd=1.0, is_stair=True) == "stair"
    assert router.route_one(vx_cmd=8.0, slope_deg=25.0, grip=0.1, is_stair=True) == "stair"

    # 2. Steep slope (>= 12 deg) and low grip (<= 0.35) force low_robust.
    assert router.route_one(vx_cmd=4.0, slope_deg=12.0) == "low_robust"
    assert router.route_one(vx_cmd=8.0, slope_deg=-25.0) == "low_robust"
    assert router.route_one(vx_cmd=1.0, vy_cmd=0.4, slope_deg=15.0) == "low_robust"
    assert router.route_one(vx_cmd=8.0, grip=0.35) == "low_robust"
    assert router.route_one(vx_cmd=0.5, wz_cmd=0.5, grip=0.1) == "low_robust"

    # 3. Low-speed strafe / spin (|vx| < 1.5, |vy| >= 0.15 or |wz| >= 0.15) -> lateral.
    assert router.route_one(vx_cmd=0.0, vy_cmd=0.15) == "lateral"
    assert router.route_one(vx_cmd=1.49, wz_cmd=-0.15) == "lateral"
    assert router.route_one(vx_cmd=-1.0, vy_cmd=0.3) == "lateral"
    # At |vx| == 1.5 (boundary) or |vy| < 0.15 & |wz| < 0.15 -> low_robust.
    assert router.route_one(vx_cmd=1.5, vy_cmd=0.3) == "low_robust"
    assert router.route_one(vx_cmd=1.0, vy_cmd=0.14, wz_cmd=0.14) == "low_robust"

    # 4. Nominal low speed (vx <= 2.5) -> low_robust; just above -> mid.
    assert router.route_one(vx_cmd=-1.5) == "low_robust"
    assert router.route_one(vx_cmd=0.0) == "low_robust"
    assert router.route_one(vx_cmd=2.5) == "low_robust"
    assert router.route_one(vx_cmd=2.51) == "mid"

    # 5. Mid vs Sprint boundary at vx == 6.5.
    assert router.route_one(vx_cmd=6.5) == "mid"
    assert router.route_one(vx_cmd=6.51) == "sprint"
    assert (
        router.route_one(
            vx_cmd=9.0, vy_cmd=0.15, wz_cmd=-0.15, slope_deg=3.0, payload_kg=2.0, grip=0.7
        )
        == "sprint"
    )

    # 6. Violating any sprint constraint falls back cleanly to mid (never sprint).
    assert router.route_one(vx_cmd=8.0, slope_deg=3.1) == "mid"
    assert router.route_one(vx_cmd=8.0, vy_cmd=0.16) == "mid"
    assert router.route_one(vx_cmd=8.0, wz_cmd=0.16) == "mid"
    assert router.route_one(vx_cmd=8.0, payload_kg=2.1) == "mid"
    assert router.route_one(vx_cmd=8.0, grip=0.69) == "mid"


def test_regime_router_teacher_mapping_and_config_validation():
    router = RegimeTeacherRouter()
    teachers = ("draco", "lat", "s8", "L23", "T27")
    mapping = {
        "low_robust": "draco",
        "lateral": "lat",
        "stair": "s8",
        "mid": "L23",
        "sprint": "T27",
    }
    selected = router.route_teacher_indices(
        teachers,
        regime_to_teacher=mapping,
        vx_cmd=torch.tensor([1.0, 0.0, 1.0, 4.0, 8.0]),
        vy_cmd=torch.tensor([0.0, 0.3, 0.0, 0.0, 0.0]),
        wz_cmd=torch.zeros(5),
        slope_deg=torch.zeros(5),
        is_stair=torch.tensor([False, False, True, False, False]),
        payload_kg=torch.zeros(5),
        grip=torch.ones(5),
    )
    assert selected.tolist() == [0, 1, 2, 3, 4]

    # Missing teacher for a routed regime must raise ValueError.
    try:
        router.route_teacher_indices(
            ("draco",),
            regime_to_teacher={"low_robust": "draco"},
            vx_cmd=torch.tensor([8.0]),
            vy_cmd=torch.zeros(1),
            wz_cmd=torch.zeros(1),
            slope_deg=torch.zeros(1),
            is_stair=torch.zeros(1, dtype=torch.bool),
            payload_kg=torch.zeros(1),
            grip=torch.ones(1),
        )
    except ValueError as error:
        assert "sprint" in str(error)
    else:
        raise AssertionError("unmapped routed regime should raise ValueError")

    # Invalid threshold ordering must raise ValueError.
    try:
        RegimeRouterConfig(low_max_vx_m_s=7.0, sprint_min_vx_m_s=6.5)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid speed threshold ordering must be rejected")


def test_regime_anchor_weights_uniform_phase_a_and_phase_b():
    commands = torch.tensor(
        [
            [2.0, 0.0, 0.0],  # 0: low speed flat
            [5.0, 0.0, 0.0],  # 1: phase A boundary flat
            [5.5, 0.0, 0.0],  # 2: phase B boundary flat (>5.0, <=5.5)
            [7.5, 0.0, 0.0],  # 3: flat calm sprint
            [7.5, 0.0, 0.0],  # 4: sloped sprint (15 deg)
            [7.5, 0.0, 0.0],  # 5: pushed sprint
            [7.5, 0.0, 0.0],  # 6: stair sprint
        ],
        dtype=torch.float32,
    )
    slope_deg = torch.tensor([0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0])
    is_pushed = torch.tensor([False, False, False, False, False, True, False])
    is_stair = torch.tensor([False, False, False, False, False, False, True])

    uniform = regime_anchor_weights(
        commands, mode="uniform", slope_deg=slope_deg, is_pushed=is_pushed, is_stair=is_stair
    )
    assert uniform.tolist() == [1.0] * 7

    phase_a = regime_anchor_weights(
        commands,
        mode="phase_a_speed",
        slope_deg=slope_deg,
        is_pushed=is_pushed,
        is_stair=is_stair,
    )
    # Strong (1.0) on vx<=5.0, slopes, pushes, stairs; 0.0 on flat calm vx>5.0 (indices 2, 3).
    assert phase_a.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    phase_b = regime_anchor_weights(
        commands,
        mode="phase_b_safety",
        slope_deg=slope_deg,
        is_pushed=is_pushed,
        is_stair=is_stair,
    )
    # 2.0x on flat calm vx>5.5 (index 3 only); 1.0x everywhere else.
    assert phase_b.tolist() == [1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0]

    # Custom non-zero phase_a sprint weight works too.
    custom = regime_anchor_weights(
        commands,
        mode="phase_a_speed",
        slope_deg=slope_deg,
        is_pushed=is_pushed,
        is_stair=is_stair,
        config=RegimeAnchorConfig(phase_a_anchor_weight=1.5, phase_a_sprint_weight=0.1),
    )
    torch.testing.assert_close(custom, torch.tensor([1.5, 1.5, 0.1, 0.1, 1.5, 1.5, 1.5]))


def test_anchor_loss_sample_weights_and_regime_modes():
    bounds = torch.ones(2)
    policy = TanhGaussian(
        torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        torch.ones(3, 2),
        bounds,
    )
    anchor = TanhGaussian(torch.zeros(3, 2), torch.ones(3, 2), bounds)
    per_sample_kl = anchor_distance(policy, anchor, "kl")  # [0.5, 2.0, 4.5]

    # Default omitted sample_weights matches uniform mean exactly.
    default_loss = anchor_loss(policy, anchor, "kl")
    assert abs(float(default_loss) - float(per_sample_kl.mean())) < 1e-7

    # Explicit sample_weights: [1.0, 0.0, 2.0] -> (0.5 + 0.0 + 9.0) / 3 = 9.5 / 3.
    weighted = anchor_loss(policy, anchor, "kl", sample_weights=torch.tensor([1.0, 0.0, 2.0]))
    assert abs(float(weighted) - 9.5 / 3.0) < 1e-6

    # AnchorLoss integration with Phase A and Phase B regime modes.
    # Obs[:, :3] holds (vx, vy, wz): row 0 = 2.0, row 1 = 5.2, row 2 = 7.0.
    actor_obs = torch.tensor([[2.0, 0.0, 0.0], [5.2, 0.0, 0.0], [7.0, 0.0, 0.0]])
    batch = {"actor_observations": actor_obs, "advantages": torch.zeros(3)}

    uniform_cfg = AnchorConfig(
        distance="kl", fade=_FADE, advantage_gate=None, anchor_input="actor_observations"
    )
    phase_a_cfg = AnchorConfig(
        distance="kl",
        fade=_FADE,
        advantage_gate=None,
        anchor_input="actor_observations",
        regime_mode="phase_a_speed",
    )
    phase_b_cfg = AnchorConfig(
        distance="kl",
        fade=_FADE,
        advantage_gate=None,
        anchor_input="actor_observations",
        regime_mode="phase_b_safety",
    )
    loss_uniform = AnchorLoss(_ZeroAnchorPolicy(), uniform_cfg)(batch, policy, None)["anchor"]
    loss_phase_a = AnchorLoss(_ZeroAnchorPolicy(), phase_a_cfg)(batch, policy, None)["anchor"]
    loss_phase_b = AnchorLoss(_ZeroAnchorPolicy(), phase_b_cfg)(batch, policy, None)["anchor"]

    assert abs(float(loss_uniform) - (0.5 + 2.0 + 4.5) / 3.0) < 1e-6
    # Phase A keeps row 0 (vx=2.0 <= 5.0), zeroes rows 1 & 2 (vx=5.2, 7.0 > 5.0).
    assert abs(float(loss_phase_a) - 0.5 / 3.0) < 1e-6
    # Phase B doubles row 2 (vx=7.0 > 5.5), keeps 1.0x on rows 0 & 1.
    assert abs(float(loss_phase_b) - (0.5 + 2.0 + 2.0 * 4.5) / 3.0) < 1e-6

    # Explicit negative sample weight must raise ValueError.
    try:
        anchor_loss(policy, anchor, "kl", sample_weights=torch.tensor([1.0, -0.5, 1.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("negative sample_weights must raise ValueError")


def run(out: Path | None = None) -> list[tuple[str, str, str]]:
    """Run all test_ functions in this module and return (name, status, note) tuples."""
    del out
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    outcomes = run(out_dir)
    for test_name, status, note in outcomes:
        print(f"[{status}] {test_name}" + (f"\n{note}" if note else ""))
    if any(status != "pass" for _, status, _ in outcomes):
        raise SystemExit(1)
