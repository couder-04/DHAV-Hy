"""Exercise stitched episode sampling, carried state and output files on the CPU."""

import argparse
import json
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from deep.jobs.graph.training_runs import config_sha
from deep.s2 import losses, targets
from deep.s2.networks import GuesserConfig, build
from deep.s2.networks.age import age_step, log_age
from deep.s2.networks.chunk import ChunkClock
from deep.training import hashing, run_config, trainer
from deep.training.prediction_files import load_pred
from deep.training.run_config import StitchSettings
from deep.training.sampler import EpisodeSampler
from deep.training.stitched_sampler import StitchedSampler
from deep.training.stitched_sequence import (
    ROBOT_VALUE_HEADS,
    episode_durations_s,
    robot_segment_keys,
    sequence_rows,
)
from deep.training.stitched_training import StitchedTraining
from deep.training.store import Store, StoreRows
from tests.training.test_trainer import cfg_of, fixture

ARMS = ("tcn_store", "tcn", "lru", "attn_full")


def tiny_store():
    lengths = [5, 7, 9]
    periods_s = [0.125, 0.25, 0.125]
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(sum(lengths) + 1, 3)).astype(np.float32)
    labels = rng.normal(size=(sum(lengths) + 1, 2)).astype(np.float32)
    labels[:, 1] = labels[:, 1] > 0
    labels[-1] = np.nan
    masks = [np.arange(length) % 3 != 1 for length in lengths]
    labels[:-1][~np.concatenate(masks)] = np.nan
    metadata = [
        dict(key=f"episode_{index}", epi=index, t=np.arange(length) * period_s)
        for index, (length, period_s) in enumerate(zip(lengths, periods_s, strict=True))
    ]
    store = Store(
        StoreRows(list(range(len(lengths))), inputs, labels, masks, lengths, metadata), "cpu"
    )
    store.n_sup = store.cnt_g = store.cnt_b = np.array([mask.sum() for mask in masks])
    return store


def tiny_model(arm, **extra):
    torch.manual_seed(0)
    return build(
        GuesserConfig(0, 3, ["gauss", "bern"], {}, extra=dict(arch=arm, scale=0.08, **extra)),
        0,
    )


def test_concatenation(_out):
    store = tiny_store()
    durations_s = episode_durations_s(store)
    settings = StitchSettings(min_length_s=2, max_length_s=3, batch_sequences=2)
    sampler = StitchedSampler(durations_s, 3, settings)
    for update in range(3):
        for sequence in sampler.batch_at(update):
            rows = sequence_rows(sequence, store, durations_s)
            members = np.array(sequence.episode_indices)
            duration_s = durations_s[members].sum()
            rng = np.random.default_rng([3, sequence.sequence_id])
            target_s = rng.uniform(settings.min_length_s, settings.max_length_s)
            assert durations_s[members[:-1]].sum() < target_s <= duration_s
            assert settings.min_length_s <= duration_s <= settings.max_length_s + durations_s.max()
            inputs, labels = store.gather(members, int(store.lens[members].max()))
            lengths = store.lens[members]
            expected_inputs = torch.cat(
                [part[:length] for part, length in zip(inputs, lengths, strict=True)]
            )
            expected_labels = torch.cat(
                [part[:length] for part, length in zip(labels, lengths, strict=True)]
            )
            torch.testing.assert_close(store.x[rows.row_indices], expected_inputs, rtol=0, atol=0)
            torch.testing.assert_close(
                store.y[rows.row_indices], expected_labels, rtol=0, atol=0, equal_nan=True
            )
            np.testing.assert_array_equal(
                torch.isfinite(store.y[rows.row_indices]).any(-1),
                np.concatenate([store.sup[index] for index in members]),
            )
            np.testing.assert_array_equal(rows.episode_indices, np.repeat(members, lengths))
            np.testing.assert_array_equal(rows.sequence_id, sequence.sequence_id)
            first_ticks = np.r_[0, np.cumsum(lengths[:-1])]
            np.testing.assert_array_equal(rows.seam_age_s[first_ticks], 0)
            np.testing.assert_array_equal(
                rows.seam_age_s, np.concatenate([store.meta[index]["t"] for index in members])
            )
            np.testing.assert_allclose(
                rows.sequence_time_s[first_ticks], np.r_[0, np.cumsum(durations_s[members[:-1]])]
            )
            assert np.all(np.diff(rows.sequence_time_s) > 0)
            for chunk in rows.chunks(0.5):
                time_windows = np.floor(rows.sequence_time_s[chunk] / 0.5)
                assert time_windows[0] == time_windows[-1]


def test_sampler_order(_out):
    durations_s = episode_durations_s(tiny_store())
    settings = StitchSettings(min_length_s=1, max_length_s=2, batch_sequences=2)
    sampler = StitchedSampler(durations_s, 2, settings)
    same_seed = StitchedSampler(durations_s, 2, settings)
    other_seed = StitchedSampler(durations_s, 0, settings)
    batches = [sampler.batch_at(update) for update in range(7)]
    reverse = [same_seed.batch_at(update) for update in reversed(range(7))]
    assert batches == reverse[::-1]
    flattened = [
        index for batch in batches for sequence in batch for index in sequence.episode_indices
    ]
    original = EpisodeSampler(len(durations_s), 2, len(flattened)).batch_at(0)
    np.testing.assert_array_equal(flattened, original)
    keys = ["one", "two", "three"]
    assert sampler.receipt(7, keys) == same_seed.receipt(7, keys) != other_seed.receipt(7, keys)
    validation = [
        index for sequence in sampler.validation_sequences() for index in sequence.episode_indices
    ]
    np.testing.assert_array_equal(validation, original[: len(durations_s)])
    updates = sampler.updates_for_passes(2)
    assert (
        sampler.episode_count_at(updates - 1)
        < 2 * len(durations_s)
        <= sampler.episode_count_at(updates)
    )


def test_seam_state_and_chunk_parity(_out):
    inputs = torch.randn((2, 29, 3), generator=torch.Generator().manual_seed(1))
    seam_tick = 13
    for arm in ARMS:
        model = tiny_model(arm)
        state = model.zero_state(2, inputs)
        features = []
        for start_tick, end_tick in ((0, 5), (5, seam_tick), (seam_tick, 25), (25, 29)):
            part, state = model.trunk_chunk(
                inputs[:, start_tick:end_tick], state, ChunkClock(start_tick)
            )
            features.append(part)
        carried = torch.cat(features, dim=1)
        torch.testing.assert_close(carried, model.trunk(inputs), atol=2e-6, rtol=1e-5, msg=arm)
        second_episode = inputs[:, seam_tick:]
        restarted, _ = model.trunk_chunk(second_episode, model.zero_state(2, inputs), ChunkClock())
        assert (carried[:, seam_tick] - restarted[:, 0]).abs().max() > 1e-3, arm
        torch.testing.assert_close(
            restarted[:, 0], model.trunk(second_episode)[:, 0], atol=2e-6, rtol=1e-5, msg=arm
        )

        earlier = inputs[:, :seam_tick].clone().requires_grad_()
        later = inputs[:, seam_tick:].clone().requires_grad_()
        _, state = model.trunk_chunk(earlier, model.zero_state(2, earlier), ChunkClock())
        features, _ = model.trunk_chunk(later, state, ChunkClock(seam_tick))
        (earlier_gradient,) = torch.autograd.grad(features.sum(), earlier, allow_unused=True)
        assert earlier_gradient is None, arm


def test_truncated_accumulation(_out):
    store = tiny_store()
    settings = StitchSettings(min_length_s=2, max_length_s=2, chunk_s=10, batch_sequences=2)
    weights = torch.ones(1)
    for arm in ARMS:
        whole_model = tiny_model(arm)
        stitched = StitchedTraining(store, 1, settings)
        whole = stitched.accumulate(whole_model, 0, weights, "fp32")
        reference_model = tiny_model(arm)
        reference = whole_batch_loss(reference_model, stitched, weights)
        torch.testing.assert_close(whole.nll + whole.ce, reference.detach(), atol=1e-6, rtol=0)
        reference.backward()
        short_model = tiny_model(arm)
        short = StitchedTraining(store, 1, replace(settings, chunk_s=5)).accumulate(
            short_model, 0, weights, "fp32"
        )
        long_model = tiny_model(arm)
        long = StitchedTraining(store, 1, replace(settings, chunk_s=0.5)).accumulate(
            long_model, 0, weights, "fp32"
        )
        for part in ("nll", "ce"):
            torch.testing.assert_close(
                getattr(whole, part), getattr(short, part), atol=1e-6, rtol=0
            )
            torch.testing.assert_close(getattr(whole, part), getattr(long, part), atol=1e-6, rtol=0)
        for whole_parameter, short_parameter, reference_parameter in zip(
            whole_model.parameters(),
            short_model.parameters(),
            reference_model.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(
                whole_parameter.grad, short_parameter.grad, atol=1e-6, rtol=0
            )
            torch.testing.assert_close(
                whole_parameter.grad, reference_parameter.grad, atol=1e-6, rtol=0
            )
        assert whole.supervised_ticks == short.supervised_ticks == long.supervised_ticks
        assert whole.label_entries == short.label_entries == long.label_entries
        assert whole.label_entries == 2 * whole.supervised_ticks


def whole_batch_loss(model, stitched, weights):
    """Reduce all label entries at once as the reference for chunk accumulation."""
    outputs, labels = [], []
    store = stitched.store
    for sequence in stitched.sampler.batch_at(0):
        rows = sequence_rows(sequence, store, stitched.durations_s)
        channels = store.x[rows.row_indices].unsqueeze(0)
        clock = ChunkClock(0, torch.as_tensor(rows.sequence_time_s, dtype=torch.float32))
        predictions, _, _ = model.forward_chunk(channels, model.zero_state(1, channels), clock)
        outputs.append(predictions)
        labels.append(store.y[rows.row_indices].unsqueeze(0))
    batch = {name: torch.cat([part[name] for part in outputs], dim=1) for name in outputs[0]}
    total, _ = losses.loss(model, batch, torch.cat(labels, dim=1), positive_weight=weights)
    return total


def test_age_modes(_out):
    tick_count = 701
    default_age = log_age(1, tick_count, "cpu")
    capped_age = log_age(1, tick_count, "cpu", age_mode="capped_12s")
    expected_age = torch.log1p(torch.arange(tick_count, dtype=torch.float32) * 0.02)
    torch.testing.assert_close(default_age.flatten(), expected_age, atol=0, rtol=0)
    torch.testing.assert_close(
        capped_age.flatten(), expected_age.clamp_max(np.log1p(12)), atol=0, rtol=0
    )
    torch.testing.assert_close(
        age_step(1, tick_count - 1, "cpu", age_mode="capped_12s"), capped_age[:, -1]
    )
    assert not log_age(1, tick_count, "cpu", age_mode="none").any()
    assert not age_step(1, tick_count - 1, "cpu", age_mode="none").any()

    elapsed_s = torch.tensor([0.0, 10.0, 15.0])
    clock = ChunkClock(0, elapsed_s)
    channels = torch.zeros((1, 3, 3))
    for age_mode, seconds_cap_s in (("default", 15), ("capped_12s", 12), ("none", 0)):
        model = tiny_model("tcn", age_mode=age_mode, age_columns=[0, 1])
        age_s = elapsed_s.clamp_max(seconds_cap_s)
        torch.testing.assert_close(clock.log_age(channels, age_mode).flatten(), age_s.log1p())
        inputs = model.normalise_channels(channels, elapsed_s=elapsed_s)
        torch.testing.assert_close(inputs[0, :, 0], age_s.clamp_max(10))
        torch.testing.assert_close(inputs[0, :, 1], age_s.log1p())
        assert sum(parameter.numel() for parameter in model.parameters()) == sum(
            parameter.numel() for parameter in tiny_model("tcn").parameters()
        )


def test_three_updates_and_config(out):
    data = fixture(out / "fixture")
    source, prepared = data["src"], data["prep"]
    config = cfg_of("tcn_store", updates=3, batch_episodes=2, micro=2)
    config["net"]["extra"] = {"scale": 0.08}
    disabled = {**config, "train": {**config["train"], "stitch": {"enabled": False}}}
    disabled["net"] = {**config["net"], "age_mode": "default"}
    default_settings, disabled_settings = run_config.train_cfg(config), run_config.train_cfg(
        disabled
    )
    assert disabled_settings == default_settings
    assert config_sha(config) == config_sha(disabled)
    assert hashing.resume_key(config, prepared, default_settings) == hashing.resume_key(
        disabled, prepared, disabled_settings
    )
    defaults = run_config.train_cfg(
        {**config, "train": {**config["train"], "stitch": {"enabled": True}}}
    )
    assert defaults["stitch"] == dict(
        enabled=True,
        min_length_s=24.0,
        max_length_s=60.0,
        chunk_s=12.0,
        batch_sequences=2,
        validation_seed=0,
        is_batched=True,
        micro_sequences=0,
    )
    config["train"]["stitch"] = dict(enabled=True, min_length_s=2.5, max_length_s=3.2, chunk_s=0.65)
    config["train"]["max_len"] = 1
    settings = run_config.train_cfg(config)
    assert settings["max_len"] is None
    assert config_sha(config) != config_sha(disabled)
    assert hashing.resume_key(config, prepared, settings) != hashing.resume_key(
        disabled, prepared, disabled_settings
    )
    run_dir = out / "run"
    done = trainer.run(source, config, run_dir)
    assert done["updates"] == 3
    assert (
        json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))["fit_set"]
        == "val_fit"
    )
    records = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["sequences"] for record in records] == [4, 6]
    assert 0 < records[0]["seams"] < records[1]["seams"]
    assert set(ROBOT_VALUE_HEADS) <= targets.HEAD_BY_NAME.keys()
    for set_name in ("val_score", "val_heldout"):
        verify_prediction_files(run_dir, set_name, done)


def verify_prediction_files(run_dir, set_name, done):
    original = load_pred(run_dir, set_name)
    stitched = load_pred(run_dir, f"{set_name}_stitched")
    extras = {"sequence_id", "seam_age_s", "sequence_time_s", "trunk_norm"}
    assert stitched.keys() - original.keys() == extras
    assert done["files"][f"{set_name}_stitched_pred.npz"] == hashing.sha_file(stitched["path"])
    for name in extras:
        expected_dtype = np.int64 if name == "sequence_id" else np.float32
        assert stitched[name].shape == original["epi"].shape
        assert stitched[name].dtype == expected_dtype
        assert np.isfinite(stitched[name]).all()
    assert (stitched["trunk_norm"] > 0).all()
    original_order = np.lexsort((original["tick"], original["epi"]))
    stitched_order = np.lexsort((stitched["tick"], stitched["epi"]))
    for name in ("epi", "epi_key", "tick", "t", "Y", "events"):
        np.testing.assert_array_equal(
            original[name][original_order], stitched[name][stitched_order]
        )
    segments = robot_segment_keys(stitched["sequence_id"], stitched["epi"])
    assert len(np.unique(segments, axis=0)) == len(np.unique(stitched["epi"]))
    np.testing.assert_allclose(stitched["seam_age_s"], stitched["t"], atol=1e-7)
    assert (stitched["sequence_time_s"] >= stitched["seam_age_s"]).all()


BATCH_VARIANTS = (
    *((arm, {}) for arm in ARMS),
    ("tcn_store", dict(store_leak_s=12.0, store_surprise_k=3.0)),
    ("tcn_store", dict(store_fast_s=2.0)),
    ("lru", dict(lru_keep_cap_s=12.0)),
    ("tcn_store", dict(driver_adversary={"lambda": 0.1, "hidden": None, "classes": 2})),
)


def test_batched_matches_reference(_out):
    """Padded batches give the one-at-a-time loss; gradients too when no sequence is cut."""
    store = tiny_store()
    for index, metadata in enumerate(store.meta):
        metadata["epi_driver"] = (40, 10, 40)[index]
    weights = torch.ones(1)
    for chunk_s in (10.0, 0.5):
        settings = StitchSettings(
            min_length_s=1, max_length_s=3, chunk_s=chunk_s, batch_sequences=3
        )
        for arm, extra in BATCH_VARIANTS:
            updates = {}
            for is_batched in (True, False):
                model = tiny_model(arm, **extra)
                stitched = StitchedTraining(store, 2, replace(settings, is_batched=is_batched))
                lengths = {
                    len(sequence.episode_indices) for sequence in stitched.sampler.batch_at(0)
                }
                updates[is_batched] = (stitched.accumulate(model, 0, weights, "fp32"), model)
            (batched, batched_model), (reference, reference_model) = updates[True], updates[False]
            assert len(lengths) > 1 or chunk_s < 10, "the batch should mix sequence lengths"
            for part in ("nll", "ce"):
                torch.testing.assert_close(
                    getattr(batched, part), getattr(reference, part), atol=1e-5, rtol=1e-5
                )
            if chunk_s == 10.0:  # one chunk: identical truncation, identical gradients
                for batched_parameter, reference_parameter in zip(
                    batched_model.parameters(), reference_model.parameters(), strict=True
                ):
                    if reference_parameter.grad is None:
                        assert batched_parameter.grad is None
                        continue
                    torch.testing.assert_close(
                        batched_parameter.grad, reference_parameter.grad, atol=1e-5, rtol=1e-4
                    )
            micro = StitchedTraining(store, 2, replace(settings, micro_sequences=1))
            micro_update = micro.accumulate(tiny_model(arm, **extra), 0, weights, "fp32")
            torch.testing.assert_close(micro_update.nll, batched.nll, atol=1e-5, rtol=1e-5)


def run(out):
    """Return the fixture checks in the shared suite's result format."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    results = []
    try:
        for check in (
            test_concatenation,
            test_sampler_order,
            test_seam_state_and_chunk_parity,
            test_truncated_accumulation,
            test_age_modes,
            test_three_updates_and_config,
            test_batched_matches_reference,
        ):
            try:
                check(Path(out))
            except Exception:
                results.append((check.__name__, "FAIL", traceback.format_exc()))
            else:
                results.append((check.__name__, "pass", ""))
    finally:
        torch.set_num_threads(previous_threads)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    arguments = parser.parse_args()
    checks = run(arguments.out)
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
