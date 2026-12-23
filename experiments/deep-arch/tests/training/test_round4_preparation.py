"""CPU-only checks of the round-4 schedule, objective, features, and mapped batches."""

import math
import traceback
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s2 import features
from deep.s2.losses import pinball_loss
from deep.s2.sigma_floors import _physical_sigma_floor
from deep.training import preparation
from deep.training.accumulation import loss_sums
from deep.training.sampler import EpisodeSampler
from deep.training.schedule import cosine_over_cap, n_updates, reached_plateau
from deep.training.sources import PackedSource
from tests.data import test_s2data
from tests.training.test_trainer import cfg_of


def floors():
    """An absolute floor is ignored only for the selected Gaussian head."""
    model = SimpleNamespace(
        config=SimpleNamespace(
            sigma_floor=[0.005, 0.005],
            sigma_floor_fraction=0.01,
            extra={"sigma_floor_fraction_only_indices": [0]},
        ),
        sc=SimpleNamespace(y_s=torch.tensor([0.2, 0.3])),
        gauss_indices=[0, 1],
    )
    torch.testing.assert_close(_physical_sigma_floor(model), torch.tensor([0.002, 0.005]))


def pinball():
    """Check both signs of the residual and the gradient of the estimate."""
    estimate = torch.tensor([1.0, 3.0], requires_grad=True)
    loss = pinball_loss(torch.tensor([3.0, 1.0]) - estimate, 0.25)
    torch.testing.assert_close(loss, torch.tensor([0.5, 1.5]))
    loss.sum().backward()
    torch.testing.assert_close(estimate.grad, torch.tensor([-0.25, 0.75]))


def event_tick_weight():
    """Threefold loss on the event tick, retaining masks and old default."""
    model = SimpleNamespace(gauss_indices=[], bern_indices=[0])
    labels = torch.tensor([[0.0], [1.0], [float("nan")]])
    outputs = {"logit": torch.zeros_like(labels)}
    args = (model, outputs, labels, torch.ones(1))
    _, legacy = loss_sums(*args)
    _, weighted = loss_sums(*args, torch.tensor([1.0, 3.0, 9.0]))
    assert math.isclose(legacy.item(), 2 * math.log(2), rel_tol=1e-6)
    assert math.isclose(weighted.item(), 4 * math.log(2), rel_tol=1e-6)


def fast_signal():
    """Use the physical wheel-speed jump and the same first-tick fill on both paths."""
    settings = features.FeatureConfig(fast_signals=True)
    frames = np.zeros((3, 60), np.float32)
    start = FRAME_SLICES["joint_speeds"].start
    columns = start + np.asarray(WHEEL_JOINTS)
    frames[1, columns] = JOINT_SPEED_SCALE * np.array([1, -2, 3, -4])
    frames[2] = frames[1]
    batcher = features.FeatureBuilder(settings)
    values, fill = batcher.batch(frames)
    stream = features.FeatureStream(settings)
    streamed, stream_fill = map(
        np.stack, zip(*(stream.step(frame) for frame in frames), strict=True)
    )
    torch_values, torch_fill = batcher.batch_torch(torch.from_numpy(frames)[None])
    np.testing.assert_array_equal(fill, stream_fill)
    np.testing.assert_array_equal(fill, torch_fill[0])
    np.testing.assert_array_equal(values, streamed)
    np.testing.assert_array_equal(values, torch_values[0])
    np.testing.assert_allclose(values[1:, -4:], [[1, 2, 3, 4], [0, 0, 0, 0]])
    assert fill[0, -4:].all()
    assert not fill[1:, -4:].any()


def plateau_and_cosine():
    """A flat score uses all its patience while an improving score never plateaus."""
    cap = n_updates({"updates": 10, "update_cap_multiplier": 8}, 1)
    patience = round(0.10 * cap)
    assert cap == 80
    assert (
        next(update for update in range(1, cap) if reached_plateau(update, 1, cap, patience)) == 9
    )
    assert not any(reached_plateau(update, update, cap, patience) for update in range(1, cap))
    np.testing.assert_allclose([cosine_over_cap(n, cap, 1, 0) for n in (0, 40, 80)], [1, 0.5, 0])


def _measure_preparation(source, *, mapped):
    phases = {}

    def track(name):
        operation = getattr(preparation, name)

        def measured(*args, **kwargs):
            start = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            result = operation(*args, **kwargs)
            retained, peak = tracemalloc.get_traced_memory()
            previous_retained, previous_peak = phases.get(name, (0, 0))
            phases[name] = (previous_retained + retained - start, max(previous_peak, peak))
            return result

        return measured

    tracemalloc.start()
    try:
        with (
            patch.object(preparation, "read_sets", track("read_sets")),
            patch.object(preparation, "fit_scalers", track("fit_scalers")),
            patch.object(preparation, "build_set_store", track("build_set_store")),
        ):
            prepared = preparation.prepare(source, cfg_of(mmap_preparation=mapped))
        retained, peak = tracemalloc.get_traced_memory()
        return prepared, retained, max(peak, *(phase[1] for phase in phases.values())), phases
    finally:
        tracemalloc.stop()


def mapped_batches(directory):
    """Compare fixed-seed batches from both loaders bit for bit, including NaNs."""
    fixture = test_s2data.build(directory)
    size = sum(path.stat().st_size for path in fixture["pack"].rglob("*") if path.is_file())
    assert size < 50_000_000
    source = PackedSource(fixture["pack"], fixture["split"])
    legacy, old_retained, old_peak, old_phases = _measure_preparation(source, mapped=False)
    mapped, new_retained, new_peak, new_phases = _measure_preparation(source, mapped=True)
    for name in ("ch_m", "ch_s", "y_m", "y_s", "base"):
        np.testing.assert_array_equal(getattr(legacy, name), getattr(mapped, name))
    for name, store in legacy.stores.items():
        alternate = mapped.stores[name]
        assert isinstance(alternate.Y_host, np.memmap)
        for field in ("cnt_g", "cnt_b", "n_sup"):
            np.testing.assert_array_equal(getattr(store, field), getattr(alternate, field))
        if not len(store):
            continue
        sampler = EpisodeSampler(len(store), 42, 3)
        for update in range(3):
            members = sampler.batch_at(update)
            for old, new in zip(
                store.gather(members, 65), alternate.gather(members, 65), strict=True
            ):
                if old is None:
                    assert new is None
                else:
                    assert old.numpy().tobytes() == new.numpy().tobytes()
    return (
        f"pack={size}B; tracemalloc retained/peak "
        f"legacy={old_retained}/{old_peak}B mapped={new_retained}/{new_peak}B; "
        f"phase net retained/absolute peak, legacy={old_phases}, mapped={new_phases}"
    )


def run(directory):
    """Run preparation checks without optimising model parameters."""
    results = []
    for test, args in (
        (floors, ()),
        (pinball, ()),
        (event_tick_weight, ()),
        (fast_signal, ()),
        (plateau_and_cosine, ()),
        (mapped_batches, (Path(directory),)),
    ):
        try:
            detail = test(*args)
        except Exception:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", detail or ""))
    return results
