"""Regression checks for measured S3 values and streaming grip interchange."""

import csv
import json
import os
import shlex
import subprocess
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from deep.data.pack import PackWriter
from deep.s2.belief_vector import S2_BELIEF_SIZE, belief_column
from deep.s2.combined import CombinedS2, load_grip
from deep.s3.limiter.config import B0Formulas
from deep.s3.limiter.export import load_limiter, save_limiter
from deep.s3.limiter.limiter import S3Limiter
from deep.s3.limiter.mirror_check import mirror_check
from deep.s3.limiter.values_from_data import PEAKS, measure
from deep.s4.robot_config import load_robot_config
from deep.standard_report.grip_compare import compare
from deep.training import trainer
from deep.training.sources import PackedSource
from tests.data.test_s2data import build
from tests.s3.limiter_fixtures import make_config
from tests.training.test_trainer import cfg_of

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent / "deep_work"
SAI = WORK / "ext/Extreme-S2-S3"
XML = WORK / "garuda_stage/stack/robot_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"


class OurExport(nn.Module):
    """A streaming stand-in for the round-4 artifact's normal entry point."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("state", torch.zeros((2, 1)))
        self.register_buffer("columns", torch.arange(S2_BELIEF_SIZE))

    @torch.jit.export
    def reset_envs(self, mask: Tensor) -> None:
        self.state[mask] = 0

    def forward(self, frames: Tensor) -> Tensor:
        self.state += frames[:, :1]
        return self.state + self.columns


def test_combined(out: Path) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(7)
    frames = torch.randn(2, 6, 60)
    sai = torch.jit.load(str(SAI / "policy/final.pt"), map_location="cpu").eval()
    ours = torch.jit.script(OurExport())
    model = CombinedS2(torch.jit.script(OurExport()), load_grip(SAI)).eval()
    export = out / "combined.pt"
    torch.jit.script(model).save(str(export))
    combined = torch.jit.load(str(export), map_location="cpu")
    baseline = torch.jit.script(
        CombinedS2(torch.jit.script(OurExport()), load_grip(SAI), use_combined=False).eval()
    )
    p, mu, sigma = (belief_column("grip", part) for part in ("p", "mu", "sigma"))
    other = [i for i in range(S2_BELIEF_SIZE) if i not in (p, mu, sigma)]
    with torch.inference_mode():
        candidate = load_grip(SAI).sequence(frames)
        for tick in range(frames.shape[1]):
            frame = frames[:, tick]
            original = ours(frame)
            result = combined(frame)
            expected = sai.diagnose(frames[:, : tick + 1])
            torch.testing.assert_close(baseline(frame), original, rtol=0, atol=0)
            torch.testing.assert_close(result[:, other], original[:, other], rtol=0, atol=0)
            torch.testing.assert_close(result[:, p], torch.zeros(2))
            torch.testing.assert_close(result[:, mu], expected["claude_mean"][:, 2])
            torch.testing.assert_close(result[:, sigma], candidate[1][:, tick])
            torch.testing.assert_close(combined.grip_lower(), expected["claude_grip_lower"])
        combined.reset_envs(torch.tensor([True, False]))
        result = combined(frames[:, 0])
        expected_a = sai.diagnose(frames[:1, :1])
        expected_b = sai.diagnose(torch.cat((frames[1:], frames[1:, :1]), dim=1))
        torch.testing.assert_close(
            result[:, mu], torch.cat((expected_a["claude_mean"], expected_b["claude_mean"]))[:, 2]
        )
        torch.testing.assert_close(
            combined.grip_lower(),
            torch.cat((expected_a["claude_grip_lower"], expected_b["claude_grip_lower"])),
        )


def test_values(out: Path) -> None:
    summary = out / "episodes.csv"
    with summary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("policy", "cell_id", "seed", "outcome", "fall", *PEAKS))
        writer.writerow(("policy", "cell", 1, "pass", False, 0.1, 0.6, 0.1, 0.5))
        writer.writerow(("policy", "cell", 2, "pass", False, 0.5, 0.1, 0.5, 0.7))
        writer.writerow(("policy", "cell", 3, "fail", True, 0.9, 0.1, 0.1, 0.1))
    trace = out / "governor.npz"
    clock = np.arange(100) * 0.02
    np.savez(
        trace,
        time_s=clock,
        governed_vx_m_s=2 + (np.arange(100) % 2) * 0.01,
        governor_target_vx_m_s=np.full(len(clock), 2.0),
    )
    values = measure([summary, trace])
    assert values["provenance"]["Q17"]["episodes"] == 2
    assert np.isclose(values["torque_headroom_margin"], 0.3)
    assert np.isclose(values["governor_rate_deadband_m_s2"], 0.5)
    measured = out / "values.json"
    measured.write_text(json.dumps(values))
    config = load_robot_config(ROOT / "deep/s4/configs/b0.json", values_path=measured)
    assert np.isclose(config.environment.governor_rate_deadband_m_s2, 0.5)
    limiter_path = out / "limiter.pt"
    limiter = S3Limiter(replace(make_config(), b0=B0Formulas(torque_headroom_margin=0.1)), 1)
    save_limiter(limiter, limiter_path, values_path=measured)
    assert np.isclose(load_limiter(limiter_path).torque_margin_speed.margin, 0.3)


def test_grip_comparison(out: Path) -> None:
    fixture = build(out / "grip_pack")
    pack = out / "grip_labels"
    PackWriter(
        fixture["dirs"], fixture["split"], pack, offline_labels=("grip_change",),
    ).write()
    run_dir = out / "grip_run"
    config = cfg_of(updates=4)
    config["guesses"] = ["grip", "grip_lower_bound"]
    config["net"]["grip_lower_bound_tau"] = 0.10
    trainer.run(PackedSource(pack, fixture["split"]), config, run_dir)
    report = compare(pack, fixture["split"], run_dir, SAI, 4)
    assert report["metrics"]["round4_bound"] == "grip_lower_bound head"
    scores = report["scores"]
    assert {row["split"] for row in scores} == {"both", "val_score", "val_heldout"}
    assert {row["group"] for row in scores} == {"driver", "overall"}
    assert {row["window"] for row in scores} == {"all", "first_1s"}
    by_model = {}
    for row in scores:
        key = tuple(row[field] for field in ("split", "group", "name", "window"))
        by_model.setdefault(key, {})[row["model"]] = row["ticks"]
        if row["ticks"]:
            assert np.isfinite([row["rmse"], row["nll"], row["lower_coverage"]]).all()
            assert 0 <= row["lower_coverage"] <= 1
    assert all(
        counts["round4"] == counts["sai"] for counts in by_model.values()
    )


def test_mirror(out: Path) -> None:
    report = mirror_check(XML)
    (out / "mirror.json").write_text(json.dumps(report, indent=2))
    assert report["joint_sign_errors"] == 0
    assert max(joint["max_action_error"] for joint in report["joints"].values()) == 0
    assert max(joint["max_velocity_error_rad_s"] for joint in report["joints"].values()) < 1e-3


def _commands(script: str, args: list[str], settings: dict[str, str]) -> list[list[str]]:
    result = subprocess.run(
        ["bash", script, *args, "--print-command"],
        cwd=ROOT, env=os.environ | settings, check=True, text=True, capture_output=True,
    )
    return [shlex.split(line) for line in result.stdout.splitlines()]


def test_param_arguments(out: Path) -> None:
    settings = {
        "S4_REPO": str(ROOT), "ARMS_FILE": "", "CUDA_VISIBLE_DEVICES": "3,7",
        "ROBOT_XML": "/assets/robot with spaces.xml", "BELIEF_PATH": "/assets/belief.pt",
        "LIMITER_PATH": "/assets/limiter.pt", "S3_VALUES": "/assets/values.json",
        "TEACHERS": "/assets/teachers.json", "OUT": str(out), "SEED": "15", "SEED2": "29",
        "STEPS": "8",
    }
    commands = _commands("param/s4_train.sbatch", [], settings)
    assert len(commands) == 2
    for command, device, seed in zip(commands, ("3", "7"), ("15", "29"), strict=True):
        assert command[0] == f"CUDA_VISIBLE_DEVICES={device}"
        assert command[2:6] == ["-m", "deep.s4.train", "--device", "cuda:0"]
        options = dict(zip(command[6::2], command[7::2], strict=True))
        assert options == {
            "--config": "deep/s4/configs/b0.json", "--seed": seed,
            "--robot-xml": settings["ROBOT_XML"], "--belief-path": settings["BELIEF_PATH"],
            "--limiter-path": settings["LIMITER_PATH"], "--s3-values": settings["S3_VALUES"],
            "--teachers": settings["TEACHERS"], "--output-dir": str(out / f"seed_{seed}"),
            "--steps": "8",
        }
    single = _commands(
        "param/s4_train.sbatch", [], settings | {"SEED2": "", "CUDA_VISIBLE_DEVICES": "7"}
    )
    assert len(single) == 1 and "--seed" in single[0]


def test_vast_arguments(out: Path) -> None:
    prefix = "vast/direct/"
    state = str(out / "rent.json")
    rent, = _commands(prefix + "rent.sh", ["23", "robot_b0", "2.5", state], {})
    assert rent[:4] == ["vastai", "create", "instance", "23"]
    assert rent[rent.index("--image") + 1] == "vastai/pytorch:cuda-13.0.3-auto"
    assert rent[rent.index("--label") + 1] == "robot_b0"
    assert {"--ssh", "--direct", "--raw"} <= set(rent)
    assert not Path(state).exists()
    settings = {
        "BELIEF_PATH": "/assets/belief.pt", "LIMITER_PATH": "/assets/limiter.pt",
        "S3_VALUES": "/assets/values.json", "ROBOT_ASSETS": "/assets/robot",
        "ROBOT_XML_REL": "xmls/robot.xml", "TEACHER_ASSETS": "/assets/teachers",
        "TEACHERS_REL": "teachers.json", "SEED": "42",
    }
    endpoint = ["vast.example", "4321"]
    prepare, push, unpack = _commands(prefix + "push.sh", [*endpoint, state], settings)
    assert prepare[:6] == unpack[:6] == [
        "ssh", "-o", "BatchMode=yes", "-p", "4321", "root@vast.example",
    ]
    assert push[:5] == ["scp", "-o", "BatchMode=yes", "-P", "4321"]
    assert push[-1].endswith("/incoming.tgz")
    launch, = _commands(prefix + "run.sh", [], settings)
    assert launch[1:7] == ["-m", "deep.s4.train", "--device", "cuda:0", "--seed", "42"]
    assert launch[launch.index("--robot-xml") + 1].endswith("/robot/xmls/robot.xml")
    assert launch[launch.index("--s3-values") + 1].endswith("/s3_values.json")
    pull, = _commands(prefix + "pull.sh", [*endpoint, str(out)], {})
    assert pull == [
        "scp", "-o", "BatchMode=yes", "-P", "4321", "-r",
        "root@vast.example:/workspace/robot_s4/results", str(out) + "/",
    ]
    destroy, = _commands(prefix + "destroy.sh", ["345"], {})
    assert destroy == ["vastai", "destroy", "instance", "345", "-y"]


def run(out: Path) -> list[tuple[str, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for test in (
        test_combined, test_values, test_grip_comparison, test_mirror,
        test_param_arguments, test_vast_arguments,
    ):
        try:
            test(out)
        except Exception:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", ""))
    return results
