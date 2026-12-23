"""Exercise Round 2 controls, the locked training mask and the run matrix."""

import argparse
import io
import json
import traceback
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from deep.experiments import cli, registry, round2
from deep.jobs import screen
from deep.s2.networks.chunk import ChunkClock
from deep.training import preparation
from deep.training.label_controls import donor_indices, donor_labels, oracle_columns
from deep.training.run_config import StitchSettings, config_for_hash, train_cfg
from deep.training.stitched_training import StitchedTraining
from deep.training.tick_periods import episode_periods_s
from tests.training.test_stitching import tiny_model, tiny_store
from tests.training.test_trainer import cfg_of, fixture


def test_oracle_inputs(out):
    labels = np.array([[4, 0], [np.nan, 1], [8, np.nan]], dtype=np.float32)
    scaler = (np.array([4, 0.25]), np.array([2, 0.5]))
    expected = np.array([[0, -0.5, 0, 0], [0, 1.5, 1, 0], [2, 0, 0, 1]])
    np.testing.assert_array_equal(oracle_columns(labels, scaler), expected)

    packed = fixture(out)
    base = packed["prep"]
    config = cfg_of("tcn", oracle_inputs=True)
    oracle = preparation.prepare(packed["src"], config)
    channel_count = len(base.names)
    assert oracle.names == base.names + [f"oracle_{head}" for head in base.guesses] + [
        f"oracle_missing_{head}" for head in base.guesses
    ]
    for set_name, base_store in base.stores.items():
        oracle_store = oracle.stores[set_name]
        torch.testing.assert_close(oracle_store.x[:, :channel_count], base_store.x, rtol=0, atol=0)
        torch.testing.assert_close(base_store.y, oracle_store.y, rtol=0, atol=0, equal_nan=True)
        expected_columns = oracle_columns(base_store.Y_host[:-1], (base.y_m, base.y_s))
        is_supervised = np.concatenate(base_store.sup)
        assert is_supervised.any()
        np.testing.assert_array_equal(
            oracle_store.x[:-1, channel_count:].numpy()[is_supervised],
            expected_columns[is_supervised],
        )
    model, model_config, _ = preparation.build_model(oracle, config)
    assert model_config.n_ch == channel_count + 2 * len(base.guesses)
    assert model(None, oracle.stores["train"].x[:2][None])["mu"].shape[1] == 2


def test_shuffled_labels(out):
    donors = donor_indices(9, 0)
    assert sorted(donors) == list(range(9))
    assert np.all(donors != np.arange(9))
    np.testing.assert_array_equal(donors, donor_indices(9, 0))
    donor = np.array([[2.0], [np.nan], [5.0]])
    mask = np.array([True, False, True])
    labels, aligned_mask = donor_labels(donor, mask, 4)
    np.testing.assert_array_equal(labels[:, 0], [2.0, np.nan, 5.0, np.nan])
    np.testing.assert_array_equal(aligned_mask, [True, False, True, False])
    labels, aligned_mask = donor_labels(donor, mask, 1)
    np.testing.assert_array_equal(labels[:, 0], [2.0])
    np.testing.assert_array_equal(aligned_mask, [True])

    packed = fixture(out)
    base = packed["prep"]
    shuffled = preparation.prepare(packed["src"], cfg_of(shuffled_labels={"seed": 0}))
    assert base.key != shuffled.key
    for set_name, base_store in base.stores.items():
        shuffled_store = shuffled.stores[set_name]
        assert torch.equal(base_store.x, shuffled_store.x)
        if set_name != "train":
            torch.testing.assert_close(
                base_store.y, shuffled_store.y, rtol=0, atol=0, equal_nan=True
            )
    train_store = base.stores["train"]
    shuffled_train = shuffled.stores["train"]
    for receiver, donor_index in enumerate(donor_indices(len(train_store), 0)):
        donor_start = train_store.off[donor_index]
        donor_end = donor_start + train_store.lens[donor_index]
        start = train_store.off[receiver]
        length = train_store.lens[receiver]
        expected, expected_mask = donor_labels(
            train_store.y[donor_start:donor_end].numpy(), train_store.sup[donor_index], length
        )
        np.testing.assert_array_equal(shuffled_train.y[start : start + length].numpy(), expected)
        np.testing.assert_array_equal(shuffled_train.sup[receiver], expected_mask)


def test_recorded_periods_and_locked_training(_out):
    store = tiny_store()
    store.meta[0]["t"][1:3] += 0.025
    store.meta[0]["period_s"] = 0.1
    np.testing.assert_allclose(episode_periods_s(store.meta[0]), [0.1, 0.15, 0.125, 0.1, 0.125])
    for index, metadata in enumerate(store.meta):
        metadata["epi_driver"] = (40, 10, 40)[index]
    model = tiny_model(
        "tcn_store",
        trunk_dropout=0.1,
        store_leak_s=12.0,
        driver_adversary={"lambda": 0.1, "hidden": None, "classes": 2},
    )
    settings = StitchSettings(
        min_length_s=2, max_length_s=2, chunk_s=0.5, batch_sequences=2, is_batched=False
    )
    stitched = StitchedTraining(store, 0, settings)
    original_forward = model.forward_chunk
    masks = []

    def collect(channels, state, clock):
        assert clock.periods_s.shape == channels.shape[1:2]
        masks.append((clock.start_tick, clock.dropout_mask))
        return original_forward(channels, state, clock)

    model.forward_chunk = collect
    update = stitched.accumulate(model, 0, torch.ones(1), "fp32")
    assert update.label_entries and torch.isfinite(update.nll)
    mask_groups = []
    for start_tick, mask in masks:
        if start_tick == 0:
            mask_groups.append([])
        mask_groups[-1].append(mask)
    assert len(mask_groups) == 2 and all(len(group) > 1 for group in mask_groups)
    assert all(mask is group[0] for group in mask_groups for mask in group)
    assert mask_groups[0][0] is not mask_groups[1][0]
    assert any(parameter.grad.abs().sum() > 0 for parameter in model.driver_judge.parameters())


def test_k5_full_history(_out):
    model = tiny_model("attn_full", attn_efficient_chunks=True, attn_causal=True)
    inputs = torch.randn((2, 15, 3), requires_grad=True)
    state = model.zero_state(2, inputs)
    chunks = []
    for start_tick, end_tick in ((0, 3), (3, 8), (8, 9), (9, 15)):
        chunk, state = model.trunk_chunk(
            inputs[:, start_tick:end_tick], state, ChunkClock(start_tick)
        )
        chunks.append(chunk)
    torch.testing.assert_close(torch.cat(chunks, 1), model.trunk(inputs), atol=2e-6, rtol=1e-5)
    (gradient,) = torch.autograd.grad(chunks[-1].square().sum(), inputs)
    assert torch.count_nonzero(gradient[:, :9]) == 0
    assert torch.count_nonzero(gradient[:, 9:]) > 0
    changed = inputs.detach().clone()
    changed[:, :3] += 2
    assert (model.trunk(changed)[:, -1] - model.trunk(inputs)[:, -1]).abs().max() > 1e-4


def test_round2_matrix(_out):
    expected = {
        "base": {},
        "W1": {"net": {"store_leak_s": 12.0, "store_leak_scope": "all"}},
        "W2": {"net": {"store_surprise_k": 3.0}},
        "W3": {"net": {"store_fast_s": 2.0}},
        "W4": {"net": {"store_per_constant": True}},
        "W5a": {"net": {"age_mode": "capped_12s"}},
        "W5b": {"net": {"age_mode": "none"}},
        "W6": {"features": {"physics_inputs": True}},
        "W7": {"train": {"driver_adversary": {"lambda": 0.1, "hidden": None}}},
        "W8": {"net": {"sigma_floor_overrides": {"tick_s": 0.0001}}},
        "W9": {"net": {"trunk_dropout": 0.1}},
        "K1": {"train": {"oracle_inputs": True}},
        "K2": {"train": {"shuffled_labels": {"seed": 0}}},
        "K5": {"net": {"extra": {"attn_causal": True}, "attn_efficient_chunks": True}},
    }
    expected_tags = {
        "tcn_store": set(expected) - {"K5"},
        "tcn": set(expected) - {"W1", "W2", "W3", "W4", "K5"},
        "lru": set(expected) - {"W2", "W3", "W4", "K5"},
        "attn_full": {"K5"},
    }
    configs = round2.run_configs()
    seen = defaultdict(set)
    counts = dict(matrix=0, controls=0)
    for config in configs:
        arm = config["arch"]
        tag, seed_text = config["name"].removeprefix(f"{arm}_").rsplit("_s", 1)
        seed = int(seed_text)
        seen[(arm, seed)].add(tag)
        counts["controls" if tag.startswith("K") else "matrix"] += 1
        switch = expected[tag]
        if (arm, tag) == ("lru", "W1"):
            switch = {"net": {"lru_keep_cap_s": 12.0}}
        assert config.get("net", {}) == switch.get("net", {})
        assert config.get("features", {}) == switch.get("features", {})
        assert config["train"] == {
            "seed": seed,
            "updates": 69_660,
            "stitch": {"enabled": True},
            **switch.get("train", {}),
        }
        assert train_cfg(config)["batch_episodes"] == 8
        assert train_cfg(config)["precision"] == "fp32"
    assert counts == {"matrix": 78, "controls": 21}
    assert len({config["name"] for config in configs}) == 99
    assert seen == {(arm, seed): tags for arm, tags in expected_tags.items() for seed in range(3)}
    families = [entry for entry in registry.REGISTRY if entry.source == "round2"]
    assert len(families) == 33 and all(entry.seeds == (0, 1, 2) for entry in families)
    output = io.StringIO()
    with redirect_stdout(output):
        assert cli.main(["round2", "--list"]) == 0
    assert [json.loads(line) for line in output.getvalue().splitlines()] == configs
    assert screen.run_configs(argparse.Namespace(experiment="round2")) == configs
    assert config_for_hash({"arch": "tcn"}) == config_for_hash(
        {
            "arch": "tcn",
            "features": {"physics_inputs": False},
            "train": {"oracle_inputs": False, "shuffled_labels": None, "driver_adversary": None},
        }
    )


def run(out):
    """Return all checks in the shared suite's result format."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # restored after: thread count changes float sums in later suites
    try:
        return _run_checks(out)
    finally:
        torch.set_num_threads(previous_threads)


def _run_checks(out):
    results = []
    for check in (
        test_oracle_inputs,
        test_shuffled_labels,
        test_recorded_periods_and_locked_training,
        test_k5_full_history,
        test_round2_matrix,
    ):
        try:
            check(out)
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    checks = run(parser.parse_args().out)
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
