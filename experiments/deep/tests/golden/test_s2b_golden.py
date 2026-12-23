"""Compare Stage 2 network outputs with pre-refactor CPU captures."""

import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deep.s1.frame_layout import FADE_BANK_S
from deep.s2 import losses, networks
from deep.s2.networks import blocks

GOLDEN_PATH = Path(__file__).with_name("s2b.json")
CHECKPOINT_DIR = Path(__file__).with_name("s2b_ckpt")
SEED = 2659
TICK_COUNT = 12


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _fingerprint(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {name: _fingerprint(field) for name, field in value.items()}
    if isinstance(value, tuple):
        return [_fingerprint(field) for field in value]
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    return [str(array.dtype), list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]


def _fixed(shape, dtype=torch.float32):
    values = torch.arange(np.prod(shape), dtype=dtype)
    return ((values % 23 - 11) / 8).reshape(shape)


def _arm_config(arm_name, **extra):
    return networks.GuesserConfig(
        n_in=0,
        n_ch=2,
        kinds=["gauss", "bern", "gauss"],
        slices={},
        n_raw=2,
        n_thin=1,
        hidden=(4,),
        n_next=2,
        n_act=1,
        sigma_floor=[0.02, 0.05],
        extra={"arch": arm_name, **extra},
    )


def _arm_input():
    channels = _fixed((2, TICK_COUNT, 2))
    channels[0, 3, 1] = torch.nan
    return torch.empty(2, TICK_COUNT, 0), channels


def _registry_hashes():
    config = _arm_config("tcn")
    return {
        "order": _json_hash(list(networks.ARCHS)),
        "counts": _json_hash(networks.weight_counts(config)),
        "scales": _json_hash(
            {name: networks.solve_scale(config, name=name) for name in networks.ARCHS}
        ),
    }


def _arm_hashes(arm_name):
    model = networks.build(_arm_config(arm_name), 0).eval()
    features, channels = _arm_input()
    output = model(features, channels)
    model.reset(channels.shape[0])
    streamed_ticks = [model.step(frame) for frame in channels.unbind(1)]
    streamed = {
        name: torch.stack([tick[name] for tick in streamed_ticks], dim=1) for name in output
    }
    if networks.ARCHS[arm_name].requires_parity:
        for name in output:
            torch.testing.assert_close(streamed[name], output[name], rtol=0, atol=2e-5)
    return {
        "keys": _json_hash(list(model.state_dict())),
        "parameter_shapes": _json_hash(
            {name: list(parameter.shape) for name, parameter in model.named_parameters()}
        ),
        "scale": _json_hash(model.config.extra["scale"]),
        "forward": _fingerprint(output),
        "stream": _fingerprint(streamed),
        "predict": _fingerprint(model.predict(features, channels)),
        "rng": _fingerprint(torch.get_rng_state()),
    }


def _checkpoint_hashes(arm_name):
    checkpoint = torch.load(
        CHECKPOINT_DIR / f"{arm_name}.pt", map_location="cpu", weights_only=True
    )
    config = networks.GuesserConfig.from_dict(checkpoint["cfg"])
    assert config.to_dict() == checkpoint["cfg"]
    assert networks.GuesserConfig.from_dict(config.to_dict()) == config
    model = networks.build(config, 0).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return {
        "cfg": _json_hash(config.to_dict()),
        "keys": _json_hash(list(model.state_dict())),
        "forward": _fingerprint(model(*_arm_input())),
    }


def _feature_config(architecture, mixture_count):
    return networks.GuesserConfig(
        n_in=12,
        n_ch=2,
        kinds=["gauss", "bern", "gauss"],
        slices={"F1": (0, 4), "F2": (4, 6), "F3": (6, 8), "count": (8, 9), "mask": (9, 12)},
        n_raw=2,
        n_thin=1,
        hidden=(5, 4),
        arch=architecture,
        h2_filters=2,
        h2_kernels=(2,),
        h5_summary=2,
        h5_hidden=4,
        mdn=mixture_count,
        learned_fill=True,
        attn_d=4,
        attn_head_hidden=3,
        n_next=2,
        n_act=1,
        sigma_floor=[0.02, 1e-5],
    )


def _feature_input(dtype):
    features = _fixed((4, 12), dtype)
    features[:, 9:12] = torch.tensor([[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 1]])
    actions = _fixed((4, 1), dtype)
    labels = torch.tensor(
        [[0.2, 0, 0.3], [0.4, 1, torch.nan], [-0.5, torch.nan, 0.1], [torch.nan, 1, 0]],
        dtype=dtype,
    )
    return features, actions, labels


def _feature_hashes(architecture, dtype):
    # The attention rival emits single Gaussians and has no H5 decoder.
    config = _feature_config(architecture, 2 if architecture == "mlp" else 0)
    model = networks.Guesser(config).to(dtype).eval()
    model.fill_param.copy_(_fixed(model.fill_param.shape, dtype))
    model.sc.y_m.copy_(torch.tensor([0.1, 0.0, -0.5], dtype=dtype))
    model.sc.y_s.copy_(torch.tensor([2.0, 1.0, 0.5], dtype=dtype))
    model.sc.calib.copy_(torch.tensor([0.02, 1.0, 2.0], dtype=dtype))
    model.base_rate = np.array([0.25])
    features, actions, labels = _feature_input(dtype)
    output = model(features, actions)
    next_frames = _fixed((4, 2), dtype)
    next_frames[1, 0] = torch.nan
    has_next_frame = torch.tensor([True, True, False, True])
    positive_weight = torch.tensor([2.0], dtype=dtype)
    networks.set_logit_shift(model, -positive_weight.log())
    return {
        "cfg": _json_hash(config.to_dict()),
        "keys": _json_hash(list(model.state_dict())),
        "forward": _fingerprint(output),
        "loss": _fingerprint(
            losses.loss(
                model,
                output,
                labels,
                next_targets=losses.NextFrameTargets(next_frames, has_next_frame),
                positive_weight=positive_weight,
            )
        ),
        "head_losses": _fingerprint(losses.head_losses(model, output, labels)),
        "prior_losses": _fingerprint(losses.prior_losses(model, labels.numpy())),
        "shift": _fingerprint(model.sc.logit_shift),
        "to_units": _fingerprint(networks.to_units(model, output)),
        "logsig_lo": _fingerprint(losses.logsig_lo(model)),
    }


def _attention_with_mdn_config():
    model = networks.Guesser(_feature_config("attention", 2)).eval()
    features, actions, _ = _feature_input(torch.float32)
    return {"forward": _fingerprint(model(features, actions))}


def _legacy_checkpoint_hashes():
    checkpoint = torch.load(CHECKPOINT_DIR / "h1_legacy.pt", map_location="cpu", weights_only=True)
    config = networks.GuesserConfig.from_dict(checkpoint["cfg"])
    assert config.to_dict() == checkpoint["cfg"]
    assert networks.GuesserConfig.from_dict(config.to_dict()) == config
    migrated = networks.migrate_checkpoint(checkpoint)
    model = networks.Guesser(config).eval()
    model.load_state_dict(migrated["state_dict"], strict=True)
    features, actions, _ = _feature_input(torch.float32)
    return {
        "top_level": _json_hash(sorted(migrated)),
        "keys": _json_hash(list(migrated["state_dict"])),
        "state_dict": _fingerprint(migrated["state_dict"]),
        "cfg": _json_hash(migrated["cfg"]),
        "predict": _fingerprint(model.predict(features, actions)),
    }


def _recurrence_hashes(dtype):
    channels = _fixed((2, TICK_COUNT, 2), dtype)
    keep = channels.sigmoid()
    initial = _fixed((2, 2), dtype)
    loop = blocks.linear_scan_loop(keep, channels, initial)
    scan = blocks.linear_scan(keep, channels, initial)
    scan_log = blocks.linear_scan(None, channels, initial, log_keep=keep.log())
    torch.testing.assert_close(scan, loop)
    torch.testing.assert_close(scan_log, loop)
    bank = blocks.slow_fades(channels)
    state = None
    steps = []
    for tick_index, frame in enumerate(channels.unbind(1)):
        state, step = blocks.fades_step(state, frame, tick_index)
        steps.append((state, step))
    return {
        "loop": _fingerprint(loop),
        "scan": _fingerprint(scan),
        "scan_log": _fingerprint(scan_log),
        "slow_fades": _fingerprint(bank),
        "slow_fades_loop": _fingerprint(blocks.slow_fades(channels, is_scan_enabled=False)),
        "fades_step": _fingerprint(tuple(steps)),
    }


def _window_hashes(dtype):
    channels = _fixed((2, TICK_COUNT, 3), dtype)
    convolution = blocks.CausalConv(3, 4, 3, dilation=2).to(dtype)
    buffer = convolution.zero_state(2, channels)
    ring = channels.new_zeros(2, 6, 3)
    ages = torch.tensor([0, 2, 5])
    steps = []
    for tick_index, frame in enumerate(channels.unbind(1)):
        value, buffer = convolution.step(frame, buffer)
        ring, rows = blocks.ring_rows(ring, frame, ages, tick_index)
        steps.append((value, buffer, ring, rows))
    return {
        "causal_conv": _fingerprint(convolution(channels)),
        "gather_rows": _fingerprint(blocks.gather_rows(channels, ages)),
        "window_steps": _fingerprint(tuple(steps)),
        "log_age": _fingerprint(blocks.log_age(2, TICK_COUNT, "cpu", dtype)),
        "age_step": _fingerprint(blocks.age_step(2, TICK_COUNT - 1, "cpu", dtype)),
    }


def _attention_hashes(dtype):
    attention = nn.MultiheadAttention(8, 2, batch_first=True).to(dtype)
    features = _fixed((2, 4, 8), dtype)
    is_visible = torch.tensor([[True, True, False, False], [True, False, True, False]])
    return {
        "causal": _fingerprint(blocks.mha(attention, features, features, is_causal=True)),
        "masked": _fingerprint(blocks.mha(attention, features[:, :2], features, is_visible)),
    }


def _fade_readout_hashes():
    weights = _fixed((3, 2 * (2 + 1 + len(FADE_BANK_S))), torch.float64).numpy()
    return {"fade_readout": _json_hash(networks.t_eff_from_bank(weights, 2, 2, 1))}


def _cases():
    yield "registry", _registry_hashes, ()
    for arm_name in networks.ARCHS:
        yield arm_name, _arm_hashes, (arm_name,)
        yield f"checkpoint_{arm_name}", _checkpoint_hashes, (arm_name,)
    for dtype in (torch.float32, torch.float64):
        for architecture in ("mlp", "attention"):
            yield f"h1_{architecture}_{dtype}", _feature_hashes, (architecture, dtype)
        yield f"recurrence_{dtype}", _recurrence_hashes, (dtype,)
        yield f"window_{dtype}", _window_hashes, (dtype,)
        yield f"attention_{dtype}", _attention_hashes, (dtype,)
    yield "attention_with_mdn_config", _attention_with_mdn_config, ()
    yield "legacy_checkpoint", _legacy_checkpoint_hashes, ()
    yield "fade_readout", _fade_readout_hashes, ()


@torch.no_grad()
def run():
    with GOLDEN_PATH.open(encoding="utf-8") as golden_file:
        expected = json.load(golden_file)
    results = []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            for name, capture, arguments in _cases():
                try:
                    torch.manual_seed(SEED)
                    golden = expected.pop(name)
                    actual = capture(*arguments)
                    mismatches = sorted(
                        field
                        for field in actual.keys() | golden.keys()
                        if actual.get(field) != golden.get(field)
                    )
                    assert actual == golden, f"golden fields differ: {mismatches}"
                except Exception:
                    results.append((name, "FAIL", traceback.format_exc()))
                else:
                    results.append((name, "pass", ""))
    finally:
        torch.set_num_threads(previous_threads)
    if expected:
        results.append(("unused fixtures", "FAIL", ", ".join(expected)))
    return results
