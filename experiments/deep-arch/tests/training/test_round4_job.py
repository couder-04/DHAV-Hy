"""Round 4 on the round 3 job: run lists, required values, data residency, and a CPU dry run."""

import hashlib
import json
import sys
import traceback
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np

from deep.data.split import load_split
from deep.experiments import round3, round4
from deep.jobs.round3 import ram_probe
from deep.jobs.round3.settings import parse, settings_from

# sha256 of the round 3 step 0 + step 1 configs before round 4 existed (19 configs).
ROUND3_CONFIGS_SHA256 = "896331cb3e04a840c6c603789fbb3075f65013ade650c82d328e94a7f52fa93c"
VALUES = dict(
    reference_updates=100,
    drop_min_height_m=0.05,
    push_min_impulse_n_s=10.0,
    grip_lower_bound_tau=0.1,
    event_tick_weight=3.0,
    heldout_driver_2="test_driver",
)


def test_round3_plan_unchanged():
    configs = round3.step0_configs() + round3.step1_configs(True)
    text = json.dumps(configs, sort_keys=True).encode()
    assert len(configs) == 19 and hashlib.sha256(text).hexdigest() == ROUND3_CONFIGS_SHA256
    arguments = parse(["--pack", "p", "--split", "s", "--out", "o", "--dry"])
    settings = settings_from(arguments)
    assert settings.plan == "round3" and settings.workers.run_names == ()
    assert settings.round4_values == {} and settings.part is None


def test_round4_run_lists():
    values = round4.values_from(VALUES)
    counts = {part: len(round4.part_configs(values, part, None)) for part in ("ref", "arms")}
    counts.update(
        {arm: len(round4.part_configs(values, "data", arm)) for arm in round4.DATA_SOURCE_ARMS}
    )
    assert counts == {"ref": 16, "arms": 18, "S2-1": 3, "S2-6": 3, "S2-4c": 3}, counts
    every = round4.part_configs(values, "all", None)
    names = [config["name"] for config in every]
    assert len(every) == 34 and len(set(names)) == 34 and names[0] == "r4_N1_s0"
    for config in every:
        assert config["net"]["sigma_floor_fraction_only_heads"] == [
            "torque_headroom",
            "grip_margin",
        ]
        assert {"drop_height_log", "push_impulse_log"} <= set(config["guesses"])
    by_name = {config["name"]: config for config in every}
    s2_3 = by_name["r4_N1_S2-3_s1"]["train"]
    assert s2_3["updates"] * s2_3["update_cap_multiplier"] == 557_280
    assert s2_3["plateau_stop_fraction"] == 0.1 and s2_3["early_stop_fraction"] is None
    assert by_name["r4_N1_S2-2_s0"]["net"]["grip_lower_bound_tau"] == 0.1
    assert by_name["r4_N1_S2-4a_s0"]["train"]["event_tick_weight"] == 3.0
    assert by_name["r4_N1_S2-4b_s0"]["features"] == {"fast_signals": True}
    assert by_name["r4_N1_S2-5a_s0"]["train"]["lr"] == 0.5e-3
    assert by_name["r4_N1_s2"]["train"]["updates"] == 100
    assert by_name["r4_N3_s0"]["net"]["store_surprise_fused"]
    assert len(round4.entries()) == 17


def test_required_values_refused():
    base = ["--pack", "p", "--split", "s", "--out", "o", "--dry", "--plan", "round4"]
    defaulted = {"reference_updates", "grip_lower_bound_tau"}
    defaults = {name: value for name, value in VALUES.items() if name not in defaulted}
    parsed = parse([*base, "--round4-values", json.dumps(defaults)])
    values = round4.values_from(parsed.round4_values)
    assert values.reference_updates == 69_660
    assert values.grip_lower_bound_tau == 0.10
    for missing in VALUES.keys() - defaulted:
        partial = {name: value for name, value in VALUES.items() if name != missing}
        try:
            parse([*base, "--round4-values", json.dumps(partial)])
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError(f"started without {missing}")
    for wrong in (["--part", "data"], ["--data-source", "S2-1"], ["--runs", "N1_s0"]):
        try:
            parse([*base, "--round4-values", json.dumps(VALUES), *wrong])
        except SystemExit:
            continue
        raise AssertionError(f"accepted {wrong}")
    try:
        parse(["--pack", "p", "--split", "s", "--out", "o", "--part", "ref"])
    except SystemExit:
        pass
    else:
        raise AssertionError("round 3 accepted a round 4 option")
    arguments = parse([*base, "--round4-values", json.dumps(VALUES)])
    assert settings_from(arguments).part == "all" and len(arguments.part_runs) == 34


def _prepared_stores(source, config):
    from deep.training import preparation  # noqa: PLC0415

    tracemalloc.start()
    try:
        prepared = preparation.prepare(source, config)
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return prepared, retained, peak


def test_data_residency(out: Path):
    """All sets resident, host copies released: equal stores, batches and losses."""
    from deep.training import trainer  # noqa: PLC0415
    from deep.training.sampler import EpisodeSampler  # noqa: PLC0415
    from deep.training.sources import PackedSource  # noqa: PLC0415
    from tests.data import test_s2data  # noqa: PLC0415
    from tests.training.test_trainer import cfg_of  # noqa: PLC0415

    fixture = test_s2data.build(out / "pack_fixture")
    source = PackedSource(fixture["pack"], fixture["split"])
    default_config = cfg_of(updates=4)
    device_config = cfg_of(updates=4, data_residency="all_on_device")
    _prepared_stores(source, default_config)  # warm-up: the first call fills one-time caches
    default, default_retained, default_peak = _prepared_stores(source, default_config)
    on_device, device_retained, device_peak = _prepared_stores(source, device_config)
    assert default.key == on_device.key
    for name, store in default.stores.items():
        other = on_device.stores[name]
        assert other.y is not None
        assert store.x.numpy().tobytes() == other.x.numpy().tobytes()
        np.testing.assert_array_equal(store.Y_host, other.Y_host)
        if not len(store):
            continue
        members = EpisodeSampler(len(store), 7, 3).batch_at(0)
        inputs, labels = store.gather(members, 50)
        other_inputs, other_labels = other.gather(members, 50)
        assert inputs.numpy().tobytes() == other_inputs.numpy().tobytes()
        if labels is not None:
            assert labels.numpy().tobytes() == other_labels.numpy().tobytes()
    runs = {}
    for label, config in (("default", default_config), ("all_on_device", device_config)):
        trainer.run(source, config, out / label)
        with (out / label / "metrics.jsonl").open(encoding="utf-8") as metrics:
            rows = [json.loads(line) for line in metrics if line.strip()]
        runs[label] = [
            {name: value for name, value in row.items() if "loss" in name or "score" in name}
            for row in rows
        ]
    assert runs["default"] == runs["all_on_device"] and runs["default"][0], runs
    return (
        f"traced host bytes retained/peak: default {default_retained}/{default_peak}, "
        f"all_on_device {device_retained}/{device_peak}; {len(runs['default'])} metric rows equal"
    )


class _FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid


class _FakeRunning:
    def __init__(self, name: str, run_dir: Path, pid: int) -> None:
        self.task = type("Task", (), {"name": name, "run_dir": run_dir})()
        self.process = _FakeProcess(pid)


def test_memory_probe(out: Path):
    import os  # noqa: PLC0415

    own_gib = ram_probe.private_ram_gib(os.getpid())
    assert 0 < own_gib < 4
    run_dir = out / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    probe = ram_probe.RunRamProbe(out / "ram_probe.json")
    probe.sample([_FakeRunning("a", run_dir, os.getpid())], is_forced=True)
    assert probe.run_ram_gb() is None and probe.run_gpu_gb() is None  # not trained yet
    (run_dir / "metrics.jsonl").write_text(json.dumps({"update": 1, "gpu_mem_mb": 10240}) + "\n")
    probe.sample([_FakeRunning("a", run_dir, os.getpid())], is_forced=True)
    assert abs(probe.run_ram_gb() - probe.peak_gib_by_run["a"] * 1.25) < 1e-9
    assert abs(probe.run_gpu_gb() - (10 * 1.25 + 1)) < 1e-9  # 13.5 GB per run
    assert ram_probe.has_gpu_room(4, 13.5, 80.0) and not ram_probe.has_gpu_room(5, 13.5, 80.0)
    assert json.loads((out / "ram_probe.json").read_text())["trained_runs"] == ["a"]


def test_side_collection_command():
    from deep.jobs.round2.collection import batch_command  # noqa: PLC0415
    from deep.jobs.round3 import side_collection  # noqa: PLC0415

    ours = ["--out", "c", "--workers", "10", "--deadline-s", "5", "--target-episodes", "800"]
    arguments, collector = side_collection.parse([*ours, "--", "--scripts", "s", "--drivers", "a"])
    settings = side_collection.settings_from(arguments, collector)
    command = batch_command(settings, 2, 10)
    assert command[1:5] == ["-m", "deep.data.collect", "--scripts", "s"]
    # The module must really run something under -m (cli.py alone only imports).
    entry = Path(__file__).resolve().parents[2] / "deep" / "data" / "collect.py"
    assert 'if __name__ == "__main__":' in entry.read_text()
    assert command[command.index("--out") + 1].endswith("s2_round4_batch_0002")
    assert command[-1] == str(settings.first_seed + 20_000) and settings.niceness == 19
    try:
        side_collection.parse([*ours, "--", "--seed", "3"])
    except SystemExit:
        return
    raise AssertionError("a per-batch collector option was accepted")


def test_empty_batches_stop_the_collection(out: Path):
    """A collector that exits 0 without episodes counts as failed and stops the loop."""
    from types import SimpleNamespace  # noqa: PLC0415

    from deep.jobs.round2.collection import CollectionRunner  # noqa: PLC0415
    from deep.jobs.round2.settings import CollectionSettings  # noqa: PLC0415

    settings = CollectionSettings(
        command_prefix=(sys.executable, "-c", "pass"),
        out_dir=out / "empty",
        max_failed_batches=3,
        batch_prefix="empty_batch",
    )
    monitor = SimpleNamespace(latest=SimpleNamespace(ram_share=0.0))
    runner = CollectionRunner(settings, monitor, lambda: 1)
    runner.start()
    runner._thread.join(timeout=120)
    records = [
        json.loads(line) for line in (out / "empty" / "collection.jsonl").read_text().splitlines()
    ]
    assert [record.get("episodes") for record in records[:3]] == [0, 0, 0]
    assert "stopped" in records[-1] and len(records) == 4


def test_report_row_of_a_failed_gate(out: Path):
    """A failed run's gate record carries exit_code beside the criteria (crash of 1 Dec)."""
    from types import SimpleNamespace  # noqa: PLC0415

    from deep.jobs.round3.reporting import run_row  # noqa: PLC0415

    out.mkdir(parents=True, exist_ok=True)
    task = SimpleNamespace(name="r4o_N1_S2-2_s0", run_dir=out, expected_s=1.0)
    gate = {"passed": False, "exit_code": 1, "finite": {"passed": True}}
    row = run_row(task, {"status": "failed", "exit_code": 1}, gate)
    assert row["gate_passed"] is False and row["gate_finite_passed"] is True
    assert "gate_exit_code_passed" not in row


def _metric_losses(run_dir: Path) -> list[dict]:
    with (run_dir / "metrics.jsonl").open(encoding="utf-8") as metrics:
        rows = [json.loads(line) for line in metrics if line.strip()]
    return [{name: value for name, value in row.items() if "loss" in name} for row in rows]


def test_speed_options(out: Path):
    """Pinned index copies change no number; every option trains one tiny CPU step."""
    import torch  # noqa: PLC0415

    from deep.training import trainer  # noqa: PLC0415
    from deep.training.sources import PackedSource  # noqa: PLC0415
    from tests.data import test_s2data  # noqa: PLC0415
    from tests.training.test_trainer import cfg_of  # noqa: PLC0415

    fixture = test_s2data.build(out / "pack_fixture")
    source = PackedSource(fixture["pack"], fixture["split"])
    stitch = {"enabled": True, "batch_sequences": 2}
    losses = {}
    for is_async in (False, True):
        config = cfg_of("tcn", updates=4, stitch=stitch, async_index_copies=is_async)
        trainer.run(source, config, out / f"async_{is_async}")
        losses[is_async] = _metric_losses(out / f"async_{is_async}")
    assert losses[False] == losses[True] and losses[False], losses
    notes = []
    for name, option in (
        ("tf32", {"matmul_precision": "tf32"}),
        ("bf16", {"precision": "bf16"}),
        ("compile", {"compile": True}),
    ):
        config = cfg_of("tcn", updates=1, stitch=stitch, **option)
        done = trainer.run(source, config, out / name)
        assert done["updates"] == 1, (name, done)
        notes.append(name)
    if not torch.cuda.is_available():
        notes.append("skipped: pinned non-blocking copies and TF32 need CUDA (CPU path only)")
    return "; ".join(notes)


def test_dry_round4_job(out: Path):
    """A 4-0 run and an arm on the tiny pack: gate judged, the arm not held back by it."""
    from deep.jobs.round3 import __main__ as entry  # noqa: PLC0415
    from deep.jobs.round3 import job as job_module  # noqa: PLC0415
    from tests.data import test_s2data  # noqa: PLC0415

    fixture = test_s2data.build(out / "pack_fixture")
    heldout = load_split(fixture["split"])["heldout_driver"]
    values = dict(VALUES, heldout_driver_2=heldout, reference_updates=4)
    original = job_module.evaluate_gate
    job_module.evaluate_gate = lambda run_dir: replace(original(run_dir), passed=False)
    try:
        code = entry.main(
            [
                *("--pack", str(fixture["pack"]), "--split", str(fixture["split"])),
                *("--out", str(out / "job"), "--dry", "--plan", "round4"),
                *("--round4-values", json.dumps(values)),
                *("--runs", "r4_N1_s0,r4_N1_S2-4b_s0"),
                *("--config-overrides", json.dumps({"guesses": list(round3.GUESSES)})),
            ]
        )
    finally:
        job_module.evaluate_gate = original
    assert code == 0
    summary = json.loads((out / "job" / "report_job_summary.json").read_text())
    status = {row["run"]: row["status"] for row in summary["runs"]}
    assert status == {"r4_N1_s0": "done", "r4_N1_S2-4b_s0": "done"}, status
    assert not (out / "job" / "speed_probe.json").exists()
    gate = json.loads((out / "job" / "step0" / "r4_N1_s0_gate.json").read_text())
    assert gate["passed"] is False  # judged, and the arm still ran
    config = json.loads((out / "job" / "runs" / "r4_N1_S2-4b_s0" / "run_config.json").read_text())
    assert config["train"]["data_residency"] == "all_on_device"
    assert config["train"]["mmap_preparation"] and config["features"]["fast_signals"]
    assert config["train"]["async_index_copies"] and "compile" not in config["train"]
    inputs = json.loads((out / "job" / "job_inputs.json").read_text())
    assert inputs["plan"] == "round4" and inputs["heldout_drivers"] == [heldout]
    assert len(inputs["configs"]) == 34
    assert (out / "job" / "report" / "runs" / "r4_N1_S2-4b_s0" / "head_gains.csv").is_file()


def run(out: Path) -> list[tuple[str, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for check, needs_dir in (
        (test_round3_plan_unchanged, False),
        (test_round4_run_lists, False),
        (test_required_values_refused, False),
        (test_side_collection_command, False),
        (test_empty_batches_stop_the_collection, True),
        (test_report_row_of_a_failed_gate, True),
        (test_memory_probe, True),
        (test_speed_options, True),
        (test_data_residency, True),
        (test_dry_round4_job, True),
    ):
        try:
            detail = check(out / check.__name__) if needs_dir else check()
            results.append((check.__name__, "pass", detail or ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        checks = run(Path(sys.argv[1] if len(sys.argv) > 1 else scratch))
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
