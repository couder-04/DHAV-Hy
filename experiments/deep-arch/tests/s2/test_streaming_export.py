"""Test the round-4 export with synthetic checkpoints and the S4 loader."""

import json
import os
import subprocess
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn

from deep.experiments.round4 import Round4Values, arm_configs, reference_configs
from deep.s2 import networks, targets
from deep.s2.belief_vector import BELIEF_COLUMN_NAMES, TWO_PART_HEAD_NAMES, belief_column
from deep.s4.observations.belief import load_belief_network
from deep.training.preparation import network_options, resolved_sigma_floors
from deep.training.sources import packed_inputs
from tests.s2.test_nets import cfg

ROOT = Path(__file__).resolve().parents[2]


class _GripMember(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(60, 4)
        self.body = nn.GRU(4, 4, batch_first=True)
        self.head = nn.Linear(4, 6)
        self.register_buffer("xm", torch.zeros(60))
        self.register_buffer("xs", torch.ones(60))
        self.register_buffer("ym", torch.zeros(3))
        self.register_buffer("ys", torch.ones(3))

    def forward(self, frames: Tensor) -> Tensor:
        hidden, _ = self.body(self.input(frames))
        return self.head(hidden)


class _GripDeploy(nn.Module):
    def __init__(self):
        super().__init__()
        self.observer_members = nn.ModuleList(_GripMember() for _ in range(3))
        self.register_buffer("grip_grid", torch.linspace(-4.0, 4.0, 61))
        self.register_buffer("grip_offset", torch.tensor(0.02))

    def forward(self, frames: Tensor) -> Tensor:
        return torch.stack([member(frames) for member in self.observer_members])


def _fixture(run, run_dir):
    names = run["guesses"]
    kinds = [targets.HEAD_BY_NAME_WITH_OPTIONAL[name].kind for name in names]
    gaussian_names = [name for name, kind in zip(names, kinds, strict=True) if kind == "gauss"]
    positions = tuple(i for i, name in enumerate(gaussian_names) if name in TWO_PART_HEAD_NAMES)
    _, options, extra = network_options(run)
    fraction_only = extra.pop("sigma_floor_fraction_only_heads")
    extra["sigma_floor_fraction_only_indices"] = [gaussian_names.index(n) for n in fraction_only]
    if extra.get("store_per_constant"):
        extra["head_names"] = names
    tau = extra.pop("grip_lower_bound_tau", None)
    if tau is not None:
        extra["grip_quantile"] = {
            "position": gaussian_names.index("grip_lower_bound"),
            "tau": tau,
            "prior": -0.5,
        }
    _, channels = packed_inputs(run)
    age_names = ("age_t", "age_log1p_t")
    if all(name in channels for name in age_names):
        extra["age_columns"] = [channels.index(name) for name in age_names]
    config = replace(
        cfg(n_ch=len(channels), kinds=kinds, scale=0.25, **extra),
        spike_positions=positions,
        sigma_floor=resolved_sigma_floors(names, None, options["sigma_floor_fraction"]),
        **options,
    )
    model = networks.build(config, 0).eval()
    model.ch_m.copy_(torch.linspace(-0.4, 0.6, config.n_ch))
    model.ch_s.copy_(torch.linspace(0.6, 1.7, config.n_ch))
    model.sc.y_m.copy_(torch.linspace(-1.0, 1.0, len(names)))
    model.sc.y_s.copy_(torch.linspace(0.1, 2.0, len(names)))
    model.sc.calib.copy_(torch.linspace(0.5, 1.1, len(names)))
    model.sc.logit_shift.copy_(torch.linspace(-0.3, 0.5, len(names)))
    for index, position in enumerate(positions):
        model.sc.spike_value[model.gauss_indices[position]] = 0.25 + 0.125 * index
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True)
    (run_dir / "run_config.json").write_text(json.dumps(run), encoding="utf-8")
    torch.save(
        dict(update=1, score=0.1, cfg=config.to_dict(), model=model.state_dict()),
        checkpoint_dir / "best.pt",
    )
    return model


def _predict(model, names, channels):
    periods = torch.full_like(channels[..., 0], 0.02)
    prediction = model.predict(None, channels, periods_s=periods)
    columns = {}
    for part in ("mu", "sigma", "p"):
        indices = model.bern_indices if part == "p" else model.gauss_indices
        for index, label in enumerate(indices):
            columns[f"{names[label]}.{part}"] = prediction[part][..., index]
    for index, position in enumerate(model.spike_positions):
        label = model.gauss_indices[position]
        columns[f"{names[label]}.p"] = prediction["spike_p"][..., index]
    return torch.stack([columns[name] for name in BELIEF_COLUMN_NAMES], dim=-1)


def _export_cli(run_dir, output):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "deep.s2.streaming_export",
            "--run-dir",
            str(run_dir),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


@torch.inference_mode()
def _parity(run, out, *, use_batch_script=False):
    run_dir = out / run["name"]
    model = _fixture(run, run_dir)
    export = run_dir / "streaming.pt"
    if use_batch_script:
        subprocess.run(
            ["bash", "param/s2_streaming_export.sbatch"],
            cwd=ROOT,
            env={
                **os.environ,
                "RUN_DIR": str(run_dir),
                "OUTPUT": str(export),
                "PY": sys.executable,
                "SRC": str(ROOT),
            },
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        _export_cli(run_dir, export)
    network = load_belief_network(export)
    channels = torch.randn(3, 28, model.config.n_ch)
    channels[1, 4, 0] = torch.nan
    names = run["guesses"]
    spikes = model.sc.spike_value[[names.index(name) for name in TWO_PART_HEAD_NAMES]]
    torch.testing.assert_close(network.spike_values, spikes, atol=0, rtol=0)
    expected = _predict(model, names, channels)
    network.reset_envs(torch.ones(3, dtype=torch.bool))
    actual = torch.stack([network(frame) for frame in channels.unbind(1)], dim=1)
    assert actual.shape == (3, 28, 113)
    assert actual.dtype == torch.float32 and actual.isfinite().all()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

    reset_at = (7, 13, 27)
    expected_reset = torch.cat(
        [
            _predict(model, names, channels[i : i + 1, start:])[:, -1]
            for i, start in enumerate(reset_at)
        ]
    )
    network.reset_envs(torch.ones(3, dtype=torch.bool))
    for tick, frame in enumerate(channels.unbind(1)):
        network.reset_envs(torch.tensor([tick == start for start in reset_at]))
        last = network(frame, torch.randn(3, 16))
    torch.testing.assert_close(last, expected_reset, atol=1e-5, rtol=0)
    torch.testing.assert_close(network(channels[:2, 0]), expected[:2, 0], atol=1e-5, rtol=0)
    print(f"{run['name']}: max column error {(actual - expected).abs().max().item():.3g}")

    if torch.cuda.is_available():
        cuda_network = load_belief_network(export).cuda()
        cuda_channels = channels.cuda()
        for tick, frame in enumerate(cuda_channels.unbind(1)):
            cuda_network.reset_envs(
                torch.tensor([tick == start for start in reset_at], device="cuda")
            )
            last = cuda_network(frame)
        torch.testing.assert_close(last.cpu(), expected_reset, atol=1e-5, rtol=0)
    else:
        print(f"{run['name']}: CUDA skipped (no available device)")


@torch.inference_mode()
def _combined(out, export):
    combined_export = out / "combined.pt"
    sai = out / "sai"
    sai_policy = sai / "policy" / "final.pt"
    sai_policy.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(_GripDeploy().eval()).save(str(sai_policy))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "deep.s2.combined",
            "--ours",
            str(export),
            "--sai-repo",
            str(sai),
            "--output",
            str(combined_export),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    ours = load_belief_network(export)
    combined = load_belief_network(combined_export)
    grip_p, grip_mu, grip_sigma = (belief_column("grip", part) for part in ("p", "mu", "sigma"))
    shared = [index for index in range(113) if index not in (grip_p, grip_mu, grip_sigma)]
    frames = torch.randn(3, 5, 60)
    for tick, frame in enumerate(frames.unbind(1)):
        mask = torch.tensor([tick == 2, tick == 3, False])
        ours.reset_envs(mask)
        combined.reset_envs(mask)
        original, result = ours(frame), combined(frame)
        torch.testing.assert_close(result[:, shared], original[:, shared], rtol=0, atol=0)
        assert (result[:, grip_p] == 0).all() and (result[:, grip_sigma] > 0).all()
        assert result.isfinite().all() and combined.grip_lower().isfinite().all()


def _periods(configs, out):
    n1, *_, n4 = configs
    leak = {"store_leak_s": 0.8, "store_fast_s": 0.2, "store_leak_scope": "ground_heads"}
    store = dict(n1, name="store_periods", net={**n1["net"], **leak})
    lru = dict(n4, name="lru_periods", net={**n4["net"], "lru_keep_cap_s": 0.6})
    _parity(store, out, use_batch_script=True)
    _parity(lru, out)


def run(out: Path) -> list[tuple[str, str, str]]:
    torch.manual_seed(5)
    torch.set_num_threads(1)
    values = Round4Values(0.02, 0.1, 1.5, "fixture")
    configs = reference_configs(values)[:4]
    checks = [(config["name"], _parity, (config, out)) for config in configs]
    grip_arm = arm_configs(values)[0]
    checks.append((grip_arm["name"], _parity, (grip_arm, out)))
    checks.append(("period-dependent networks and batch script", _periods, (configs, out)))
    export = out / configs[0]["name"] / "streaming.pt"
    checks.append(("combined --ours", _combined, (out, export)))
    results = []
    for name, check, args in checks:
        try:
            check(*args)
        except subprocess.CalledProcessError as error:
            results.append((name, "FAIL", f"{traceback.format_exc()}\n{error.stderr}"))
        except Exception:
            results.append((name, "FAIL", traceback.format_exc()))
        else:
            results.append((name, "pass", ""))
    return results
