"""G1 joint-angle reference q_ref(phase, v) and G2 rhythm f(v) from the gait-cycle extractor (D85).

Input: the JSON dict of `deep.s4.references.gait_cycle.extract_references`. Its mean cycle at
speed v has ``phase_bins`` rows; row b is the mean angle over phases
[b, b + 1) 2 pi / bins, where the phase is 2 pi f t + phi_FL_thigh (the FL thigh crosses its
mean going up at phase 0). So:

- q_ref(phi, v): linear interpolation between bin centres (b + 0.5) 2 pi / bins, wrapping
  around the cycle, then linear interpolation between the two recorded speeds around v.
  Speeds outside the recorded range use the nearest recorded speed (no extrapolation).
- f(v): linear interpolation of the recorded stride frequencies over speed, clamped likewise.

Speeds whose runs all fell (no cycle) are skipped. A cycle with an empty bin is rejected: the
recording is too short for the bin count, and filling it would invent a pose.
"""

import math

import torch
from torch import Tensor, nn

from deep.s4.references.gait_cycle import JOINT_NAMES

LEG_JOINT_COUNT = len(JOINT_NAMES)  # 12: hip, thigh, knee of FL, FR, RL, RR


def interpolation_weights(values: Tensor, grid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return (lower index, upper index, upper weight) of values on an increasing grid.

    Values outside the grid are clamped to its ends. ``values`` is float (num_envs,),
    ``grid`` float (point_count,); the indices are int64 and the weight float, all (num_envs,).
    """
    clamped = values.clamp(grid[0], grid[-1])
    upper = torch.searchsorted(grid, clamped).clamp(1, max(grid.shape[0] - 1, 1))
    lower = upper - 1
    if grid.shape[0] == 1:
        zeros = torch.zeros_like(upper)
        return zeros, zeros, torch.zeros_like(clamped)
    span = grid[upper] - grid[lower]
    return lower, upper, (clamped - grid[lower]) / span


class GaitReference(nn.Module):
    """Recorded mean gait cycles and stride frequencies, interpolated over phase and speed.

    Parameters
    ----------
    extracted : dict
        Output of `extract_references` (``g1_mean_cycle_rad``, ``g2_rhythm``, ``joint_order``).
    """

    speeds_m_s: Tensor
    cycles_rad: Tensor
    frequencies_hz: Tensor

    def __init__(self, extracted: dict) -> None:
        super().__init__()
        if tuple(extracted["joint_order"]) != JOINT_NAMES:
            raise ValueError("the reference must list joints in the gait_cycle JOINT_NAMES order")
        usable = sorted(
            (float(speed), speed, cycle)
            for speed, cycle in extracted["g1_mean_cycle_rad"].items()
            if cycle is not None
        )
        if not usable:
            raise ValueError("the reference has no speed with a usable gait cycle")
        cycles = torch.tensor([cycle for _, _, cycle in usable], dtype=torch.float32)
        if torch.isnan(cycles).any():
            raise ValueError("a mean gait cycle has an empty phase bin; record longer windows")
        speeds_m_s = torch.tensor([speed for speed, _, _ in usable], dtype=torch.float32)
        frequencies_hz = torch.tensor(
            [extracted["g2_rhythm"][speed_key]["frequency_hz"] for _, speed_key, _ in usable],
            dtype=torch.float32,
        )
        self.register_buffer("speeds_m_s", speeds_m_s)
        self.register_buffer("cycles_rad", cycles)
        self.register_buffer("frequencies_hz", frequencies_hz)

    @property
    def phase_bins(self) -> int:
        """Number of phase bins per recorded cycle."""
        return self.cycles_rad.shape[1]

    def frequency_hz(self, forward_command_m_s: Tensor) -> Tensor:
        """Return float32 (num_envs,) stride frequency f(v) (Hz) for forward commands (m/s)."""
        if self.speeds_m_s.device != forward_command_m_s.device:
            self.to(forward_command_m_s.device)
        lower, upper, weight = interpolation_weights(forward_command_m_s.float(), self.speeds_m_s)
        return torch.lerp(self.frequencies_hz[lower], self.frequencies_hz[upper], weight)

    def joint_angles_rad(self, phase_rad: Tensor, forward_command_m_s: Tensor) -> Tensor:
        """Return float32 (num_envs, 12) q_ref(phi, v) (rad), gait_cycle joint order.

        Parameters
        ----------
        phase_rad : Tensor
            float (num_envs,) gait phase in [0, 2 pi) (rad).
        forward_command_m_s : Tensor
            float (num_envs,) commanded forward speed (m/s).
        """
        if self.speeds_m_s.device != phase_rad.device:
            self.to(phase_rad.device)
        bin_position = phase_rad.float() / (2.0 * math.pi) * self.phase_bins - 0.5
        lower_bin_float = torch.floor(bin_position)
        bin_weight = (bin_position - lower_bin_float).unsqueeze(1)
        lower_bin = torch.remainder(lower_bin_float.long(), self.phase_bins)
        upper_bin = torch.remainder(lower_bin + 1, self.phase_bins)
        lower_speed, upper_speed, speed_weight = interpolation_weights(
            forward_command_m_s.float(), self.speeds_m_s
        )

        def cycle_at(speed_index: Tensor) -> Tensor:
            lower_angles = self.cycles_rad[speed_index, lower_bin]
            upper_angles = self.cycles_rad[speed_index, upper_bin]
            return torch.lerp(lower_angles, upper_angles, bin_weight)

        return torch.lerp(cycle_at(lower_speed), cycle_at(upper_speed), speed_weight.unsqueeze(1))
