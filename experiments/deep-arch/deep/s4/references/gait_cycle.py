"""Extract G1 (mean gait cycle) and G2 (rhythm f(v), A(v), leg phase offsets) from sprints (D85).

Method, per run, on the steady window (after the command has reached its
target plus ``settle_s``):

- Frequency f: dominant peak of the FFT of the FL thigh angle (mean
  removed, Hann window, zero-padded 16x so the bin is 1/16 of 1/T). The
  thigh swings once per stride in every gait, so its fundamental is the
  stride rate.
- Amplitude A and phase per joint: projection of the joint angle on
  exp(-i 2 pi f t) over the window (a one-frequency DFT). For
  q = c + A sin(2 pi f t + phi) this returns A and phi exactly over whole
  cycles. A is the fundamental amplitude (rad).
- Leg phase offsets: thigh phase of each leg minus the FL thigh phase,
  wrapped to (-pi, pi]. A projection was chosen over a Hilbert transform
  because the window is steady and one frequency describes it; it needs no
  band-pass filter and has no end effects.
- Mean cycle (G1): each tick gets the phase 2 pi f t + phi_FL_thigh; joint
  angles are averaged in ``phase_bins`` equal bins over [0, 2 pi).

Runs that fell are counted and left out. Usage:
``python -m deep.s4.references.gait_cycle <recording folder> <out json>``.
"""

import json
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

JOINT_NAMES = tuple(
    f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "knee")
)
THIGH_COLUMNS = {leg: JOINT_NAMES.index(f"{leg}_thigh") for leg in ("FL", "FR", "RL", "RR")}
ZERO_PADDING = 16


@dataclass(frozen=True)
class GaitRhythm:
    """One run's rhythm.

    f in Hz, (12,) amplitudes in rad, (4,) leg offsets in rad and the
    (phase_bins, 12) mean cycle in rad.
    """

    frequency_hz: float
    amplitude_rad: NDArray[np.float64]
    leg_phase_offset_rad: NDArray[np.float64]
    mean_cycle_rad: NDArray[np.float64]


def dominant_frequency_hz(signal: NDArray[np.floating], period_s: float) -> float:
    """Return the strongest non-zero frequency (Hz) of a (tick_count,) signal."""
    centred = (signal - signal.mean()) * np.hanning(len(signal))
    padded_count = ZERO_PADDING * len(signal)
    spectrum = np.abs(np.fft.rfft(centred, n=padded_count))
    frequencies_hz = np.fft.rfftfreq(padded_count, d=period_s)
    spectrum[0] = 0.0
    return float(frequencies_hz[int(np.argmax(spectrum))])


def fundamental(
    angles_rad: NDArray[np.floating], time_s: NDArray[np.floating], frequency_hz: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (joint_count,) amplitudes (rad) and phases (rad, sine reference) at f."""
    basis = np.exp(-2j * np.pi * frequency_hz * time_s)
    centred = angles_rad - angles_rad.mean(axis=0)
    projection = 2 * (basis @ centred) / len(time_s)
    # For A sin(x + phi) = A cos(x + phi - pi/2) the projection is A exp(i(phi - pi/2)).
    return np.abs(projection), np.angle(projection) + np.pi / 2


def wrap_rad(angle_rad: NDArray[np.floating] | float) -> NDArray[np.float64]:
    """Wrap angles to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(angle_rad, dtype=np.float64), 2 * np.pi)


def run_rhythm(
    angles_rad: NDArray[np.floating], time_s: NDArray[np.floating], phase_bins: int = 50
) -> GaitRhythm:
    """Extract the rhythm of one steady (tick_count, 12) window."""
    if len(time_s) < 2:
        raise ValueError("gait rhythm extraction needs at least two steady ticks")
    period_s = float(np.median(np.diff(time_s)))
    frequency_hz = dominant_frequency_hz(angles_rad[:, THIGH_COLUMNS["FL"]], period_s)
    amplitude_rad, phase_rad = fundamental(angles_rad, time_s, frequency_hz)
    thigh_phase_rad = phase_rad[list(THIGH_COLUMNS.values())]
    tick_phase_rad = np.mod(2 * np.pi * frequency_hz * time_s + thigh_phase_rad[0], 2 * np.pi)
    bins = np.minimum((tick_phase_rad / (2 * np.pi) * phase_bins).astype(int), phase_bins - 1)
    mean_cycle_rad = np.full((phase_bins, angles_rad.shape[1]), np.nan)
    for bin_index in range(phase_bins):
        in_bin = bins == bin_index
        if in_bin.any():
            mean_cycle_rad[bin_index] = angles_rad[in_bin].mean(axis=0)
    return GaitRhythm(
        frequency_hz, amplitude_rad, wrap_rad(thigh_phase_rad - thigh_phase_rad[0]), mean_cycle_rad
    )


def steady_window(trace: dict[str, NDArray], settle_s: float) -> NDArray[np.bool_]:
    """Return the (tick_count,) mask after the command first reaches its final value + settle_s."""
    command_m_s = trace["command"][:, 0]
    if not command_m_s.size:
        return np.zeros(0, dtype=bool)
    reached = np.flatnonzero(np.isclose(command_m_s, command_m_s[-1]) & (command_m_s != 0))
    if not reached.size:
        return np.zeros(len(command_m_s), dtype=bool)
    return trace["time_s"] >= trace["time_s"][reached[0]] + settle_s


def speed_references(traces: list[dict[str, NDArray]], settle_s: float, phase_bins: int) -> dict:
    """Combine one speed's runs; fallen runs are counted and left out.

    f and A are means over runs, offsets a circular mean, the cycle a mean.
    """
    rhythms = []
    for trace in traces:
        if trace["fall"].any():
            continue
        mask = steady_window(trace, settle_s)
        rhythms.append(
            run_rhythm(trace["joint_position_rad"][mask], trace["time_s"][mask], phase_bins)
        )
    result: dict = {
        "runs": len(traces),
        "fell": len(traces) - len(rhythms),
        "used_runs": len(rhythms),
    }
    if not rhythms:
        return result
    offsets = np.stack([rhythm.leg_phase_offset_rad for rhythm in rhythms])
    frequencies_hz = [rhythm.frequency_hz for rhythm in rhythms]
    return result | {
        "frequency_hz": float(np.mean(frequencies_hz)),
        "frequency_std_hz": float(np.std(frequencies_hz)),
        "amplitude_rad": dict(
            zip(
                JOINT_NAMES,
                np.mean([r.amplitude_rad for r in rhythms], axis=0).tolist(),
                strict=True,
            )
        ),
        "leg_phase_offset_rad": dict(
            zip(THIGH_COLUMNS, np.angle(np.exp(1j * offsets).mean(axis=0)).tolist(), strict=True)
        ),
        "mean_cycle_rad": np.nanmean(
            [rhythm.mean_cycle_rad for rhythm in rhythms], axis=0
        ).tolist(),
    }


def extract_references(recording: Path, settle_s: float = 2.0, phase_bins: int = 50) -> dict:
    """Read a sprint recording folder (index.json + .npz) and return G1 / G2 per speed."""
    with (recording / "index.json").open(encoding="utf-8") as index_file:
        runs = json.load(index_file)["runs"]
    by_speed: dict[float, list[dict[str, NDArray]]] = {}
    for run in runs:
        with np.load(recording / run["file"]) as arrays:
            by_speed.setdefault(run["speed_m_s"], []).append(dict(arrays))
    per_speed = {
        f"{speed:g}": speed_references(traces, settle_s, phase_bins)
        for speed, traces in sorted(by_speed.items())
    }
    return {
        "method": "FFT peak of FL thigh for f; one-frequency DFT projection for A and phase",
        "settle_s": settle_s,
        "phase_bins": phase_bins,
        "joint_order": list(JOINT_NAMES),
        "g2_rhythm": {
            speed: {key: values[key] for key in values if key != "mean_cycle_rad"}
            for speed, values in per_speed.items()
        },
        "g1_mean_cycle_rad": {
            speed: values.get("mean_cycle_rad") for speed, values in per_speed.items()
        },
    }


def main() -> None:
    """Write the G1 / G2 references of one recording as JSON."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("out_json", type=Path)
    parser.add_argument("--settle-s", type=float, default=2.0)
    parser.add_argument("--phase-bins", type=int, default=50)
    args = parser.parse_args()
    if args.out_json.exists():
        raise FileExistsError(f"refusing to overwrite {args.out_json}")
    references = extract_references(args.recording, args.settle_s, args.phase_bins)
    args.out_json.write_text(json.dumps(references, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
