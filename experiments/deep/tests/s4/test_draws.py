"""Check S4 command and world draws: band shares, ranges, feasibility, episode lengths."""

import traceback

import numpy as np
import torch

from deep.s4.commands import (
    SPEED_BAND_COUNT,
    CommandConfig,
    CommandRamp,
    GrowingRegion,
    JoystickCommandSampler,
    RegionConfig,
)
from deep.s4.worlds import (
    EPISODE_LENGTH_SHARES,
    EPISODE_LENGTHS_S,
    S4WorldConfig,
    S4WorldSampler,
    draw_episode_lengths_s,
    s4_feasibility_checks,
)

DRAW_COUNT = 10_000


def _command_config(**overrides):
    settings = {
        "top_speed_m_s": 11.0,
        "band_weights": (1.0,) * SPEED_BAND_COUNT,
        "kind_shares": {"forward": 1.0, "reverse": 0.0, "standstill": 0.0},
        "sideways_share": 0.3,
        "turn_share": 0.3,
        "pose_share": 0.5,
        "pose_margin_fraction": 0.1,
        "resample_interval_s": (2.0, 6.0),
        "ramp_share": 0.5,
        "ramp_rate_m_s2": 2.0,
        "is_capped_by_world": False,
    }
    return CommandConfig(**{**settings, **overrides})


def test_band_shares_and_top_speed():
    draw = JoystickCommandSampler(_command_config(), seed=0).draw(
        torch.full((DRAW_COUNT,), 20.0), 11.0
    )
    shares = torch.bincount(draw.speed_band_index, minlength=SPEED_BAND_COUNT).float() / DRAW_COUNT
    assert torch.allclose(shares, torch.full((SPEED_BAND_COUNT,), 1 / 6), atol=0.02), shares
    forward_m_s = draw.velocity_commands[:, 0]
    assert float(forward_m_s.max()) > 10.9 and float(forward_m_s.max()) <= 11.0
    assert float(forward_m_s.min()) >= 0.0


def test_region_and_world_cap_limit_speeds():
    sampler = JoystickCommandSampler(_command_config(is_capped_by_world=True), seed=1)
    max_speed = torch.rand(DRAW_COUNT) * 8.0
    draw = sampler.draw(max_speed, 4.0)
    forward_m_s = draw.velocity_commands[:, 0]
    assert bool((forward_m_s <= max_speed + 1e-6).all()) and float(forward_m_s.max()) <= 4.0


def test_reverse_standstill_sideways_pose():
    config = _command_config(kind_shares={"forward": 0.5, "reverse": 0.3, "standstill": 0.2})
    draw = JoystickCommandSampler(config, seed=2).draw(torch.full((DRAW_COUNT,), 20.0), 11.0)
    velocity = draw.velocity_commands
    is_standing = (velocity == 0).all(dim=1)
    is_reverse = velocity[:, 0] < 0
    assert abs(float(is_standing.float().mean()) - 0.2) < 0.02
    assert abs(float(is_reverse.float().mean()) - 0.3) < 0.02
    assert float(velocity[:, 0].min()) >= -2.0
    assert float(velocity[:, 1].abs().max()) <= 1.5 and float(velocity[:, 2].abs().max()) <= 2.0
    pose = draw.pose_commands
    assert float(pose[:, 0].min()) >= -0.33 - 1e-6 and float(pose[:, 0].max()) <= 0.055 + 1e-6
    assert (
        float(pose[:, 1].abs().max()) <= 0.33 + 1e-6
        and float(pose[:, 2].abs().max()) <= 0.22 + 1e-6
    )
    moving_with_pose = (~is_standing) & (pose.abs().sum(dim=1) > 0)
    assert float(moving_with_pose.float().mean()) > 0.3


def test_region_grows_and_ramp_limits_rate():
    region = GrowingRegion(
        RegionConfig(initial_top_m_s=2.0, step_m_s=1.0, success_threshold=0.8), 11.0
    )
    assert region.update(0.5) == 2.0 and region.update(0.9) == 3.0
    ramp = CommandRamp(2, ramp_rate_m_s2=2.0)
    targets = torch.tensor([[4.0, 0.0, 0.0], [4.0, 0.5, 0.0]])
    ramp.set_targets(torch.tensor([True, True]), targets, torch.tensor([True, False]))
    commands, is_ramping = ramp.step(0.02)
    torch.testing.assert_close(commands[:, 0], torch.tensor([0.04, 4.0]))
    assert is_ramping.tolist() == [True, False]


def test_rejected_worlds_are_infeasible():
    sampler = S4WorldSampler(S4WorldConfig(grip_split_share=0.5, grip_split_ratio_range=(0.5, 2.0)))
    worlds, rejected = sampler.draw_with_rejections(400, seed=0)
    assert len(worlds) == 400 and rejected
    for candidate in rejected:
        assert not all(s4_feasibility_checks(candidate).values())
    for world in worlds:
        assert all(s4_feasibility_checks(world.to_dict()).values())
    ratios = np.array([world["grip_split_ratio"] for world in worlds])
    assert 0.3 < float(np.mean(ratios != 1.0)) < 0.7
    assert ratios.min() >= 0.5 and ratios.max() <= 2.0
    slopes = np.array([world["slope_deg"] for world in worlds])
    assert np.abs(slopes).max() > 15.0


def test_episode_length_shares():
    lengths = draw_episode_lengths_s(DRAW_COUNT, np.random.default_rng(0))
    for length_s, share in zip(EPISODE_LENGTHS_S, EPISODE_LENGTH_SHARES, strict=True):
        assert abs(float(np.mean(lengths == length_s)) - share) < 0.015


def run():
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
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
