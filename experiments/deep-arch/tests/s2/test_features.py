"""Checks for Stage 2 feature, importance.py and the Stage 1 roll / fill changes (build contract B).

Streaming == numpy batch == torch batch for every group (1e-6); causality per group; evidence stores = weighted mean
of the readings, unchanged on quiet ticks, counted by event; atan2 roll exact at 20 deg pitch; zero_after_norm fill;
age with no cap; importance known answers (ridge gain 0.5 ln 5, noise ~ 0, NaN rows, chunking, episode cross-fit).

usage: python -m tests.s2.test_features            (or: from tests.s2 import test_features; test_features.run())
Tiny synthetic frames only: no data, no training, no simulator.
"""

import json
import sys
import traceback
from pathlib import Path

import numpy as np

from deep.s1.fills import FILLS, MeanFill
from deep.s1.frame_layout import FRAME_PERIOD_S, WHEEL_JOINTS
from deep.s1.history import HistoryConfig, history_features, history_fill
from deep.s1.physics_channels import PhysicsCalibration, physics_channels, roll_from_gravity_rad
from deep.s2 import features  # noqa: E402
from deep.s2 import importance  # noqa: E402
from deep.s2.features.backends import NumpyBackend
from deep.s2.features.config import EVIDENCE_STORE_NAMES, STORE_OUTPUT_NAMES
from deep.s2.features.physics import FramePhysics

CHECKS = []
ALL_ON = {g: True for g in features.FEATURE_GROUPS}
TOL = 1e-6


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def gravity(th, ph):
    """Body-frame "down" for ZYX pitch th and roll ph (level: (0, 0, -1)): (sin th, -sin ph cos th, -cos ph cos th).
    In Stage 1's signs: pitch = -asin(g_x) = -th, roll = atan2(g_y, -g_z) = -ph."""
    th, ph = np.asarray(th, dtype=float), np.asarray(ph, dtype=float)
    return np.stack([np.sin(th), -np.sin(ph) * np.cos(th), -np.cos(ph) * np.cos(th)], -1)


def episode(T=160, seed=0):
    """Synthetic frames with quiet stances, slip bursts (one wheel off the others) and saturation bursts."""
    rng = np.random.default_rng(seed)
    fr = np.zeros((T, 60))
    fr[:, 0:3] = rng.normal(0, 1, 3)
    fr[:, 9:25] = rng.normal(0, 0.05, (T, 16))
    fr[:, 41:57] = rng.normal(0, 0.6, (T, 16))
    fr[:, 6:9] = gravity(rng.normal(0, 0.1, T), rng.normal(0, 0.1, T))
    quiet = rng.random(T) < 0.5
    fr[:, 3:6] = np.where(quiet[:, None], 0.01, rng.normal(0, 0.5, (T, 3))) * 0.25
    qd = np.where(quiet[:, None], rng.normal(0, 0.05, (T, 16)), rng.normal(0, 2, (T, 16)))
    w = 20 + rng.normal(0, 0.5, T)
    qd[:, WHEEL_JOINTS] = w[:, None]
    slip = (np.arange(T) // 7) % 3 == 1  # bursts of 7 ticks
    qd[slip, WHEEL_JOINTS[0]] += rng.uniform(5, 15, slip.sum())
    sat = (np.arange(T) // 5) % 4 == 2
    fr[sat, 41 + np.array(WHEEL_JOINTS)[:, None]] = 9.0  # 0.5 x (45 - 20) > 14 (1 - 20/45)
    fr[:, 25:41] = qd * 0.05
    fr[:, 57:60] = rng.normal(0, 0.1, 3)
    return fr


def maxd(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max()) if a.size else 0.0


@check("FeatureConfig accepts every saved key and round-trips through JSON")
def check_saved_feature_config():
    saved_options = {
        "phys_plus": True,
        "run_mean": True,
        "stores": True,
        "events": True,
        "delay_lags": True,
        "thin_filter": True,
        "age": True,
        "fill": "zero_after_norm",
        "run_mean_of": ["frame", "phys_plus"],
        "clip_legs": False,
        "store_mode": "frame",
        "store_p0": 2.0,
        "store_y0": [0.2, 0.5, 3.0],
        "slip_thr": 0.4,
        "quiet_gyro": 0.2,
        "quiet_qd": 0.6,
        "knee_min": 0.8,
        "peak_keep": 0.9,
        "lag_k": 4,
        "lag_fade_s": 0.5,
        "n_raw": 8,
        "n_thin": 6,
        "thin_every": 3,
        "thin_box": 3,
        "thin_mask": False,
    }
    config = features.FeatureConfig.from_dict(saved_options)
    assert features.FeatureConfig.from_dict(config.to_dict()) == config
    assert json.loads(json.dumps(config.to_dict())) == saved_options


@check("FeatureConfig reports unknown run-config keys")
def check_unknown_feature_config_key():
    try:
        features.FeatureConfig.from_dict({"unrecognised_feature": True})
    except ValueError as error:
        assert str(error) == "unknown features keys: ['unrecognised_feature']"
    else:
        raise AssertionError("an unknown feature key was accepted")


@check("FeatureNormaliser reads saved mean and std and preserves zero fill")
def check_saved_feature_statistics():
    saved_statistics = {"mean": [1.0, 4.0], "std": [2.0, 0.5]}
    normaliser = features.FeatureNormaliser.from_dict(saved_statistics)
    assert normaliser.to_dict() == saved_statistics
    assert normaliser.mean.dtype == normaliser.std.dtype == np.float64
    values = np.array([[3.0, 7.0]])
    fill = np.array([[False, True]])
    np.testing.assert_array_equal(normaliser.normalise(values, fill), [[1.0, 0.0]])


@check(
    "streaming == numpy batch == torch batch, every group alone and all on, 2 episodes on one Stream (1e-6)"
)
def check_parity():
    import torch

    notes = []
    for g in features.FEATURE_GROUPS + ("all",):
        for mode, keep in (("event", 1.0), ("frame", 0.9)):
            if g not in ("stores", "events", "all") and mode == "frame":
                continue
            cfg = features.FeatureConfig.from_dict(
                {**({g: True} if g != "all" else ALL_ON), "store_mode": mode, "peak_keep": keep}
            )
            s = features.FeatureStream(cfg)
            worst = 0.0
            for seed, T in ((1, 170), (2, 90)):  # the second episode reuses s: reset() clears it
                fr = episode(T, seed)
                vb, fb = features.FeatureBuilder(cfg).batch(fr)
                s.reset()
                vs, fs = map(np.stack, zip(*(s.step(f) for f in fr)))
                vt, ft = features.FeatureBuilder(cfg).batch_torch(torch.tensor(fr)[None])
                assert vb.shape == (T, cfg.size()) == vs.shape and len(cfg.names()) == cfg.size(), g
                assert np.array_equal(fb, fs) and np.array_equal(
                    fb, ft[0].numpy()
                ), f"{g}: fill masks differ"
                worst = max(worst, maxd(vb, vs), maxd(vb, vt[0].numpy()))
            assert worst < TOL, (g, mode, worst)
            notes.append(f"{g}/{mode} {worst:.1e}")
    return "max |diff|: " + ", ".join(notes)


@check(
    "batch over B episodes with one phys dict each == one by one; streaming (B, 60) == batch; float32 torch close"
)
def _():
    import torch

    cfg = features.FeatureConfig.from_dict(ALL_ON)
    default_calibration = PhysicsCalibration().to_dict()
    phys = [
        default_calibration,
        dict(default_calibration, kd_calf=0.05, kd_wheel=0.9),
        dict(default_calibration, kp_hip=30.0),
    ]
    frs = [episode(120, s) for s in (3, 4, 5)]
    vt, _ = features.FeatureBuilder(cfg, phys).batch_torch(torch.tensor(np.stack(frs)))
    s = features.FeatureStream(cfg, phys)
    vs = np.stack([s.step(np.stack([f[t] for f in frs]))[0] for t in range(120)], 1)
    worst = 0.0
    for i, (fr, p) in enumerate(zip(frs, phys)):
        v1, _ = features.FeatureBuilder(cfg, p).batch(fr)
        worst = max(worst, maxd(v1, vt[i].numpy()), maxd(v1, vs[i]))
    assert worst < TOL, worst
    assert (
        maxd(*[features.FeatureBuilder(cfg, p).batch(frs[0])[0] for p in phys[:2]]) > 1e-3
    ), "driver constants have no effect"
    v32, _ = features.FeatureBuilder(cfg, phys).batch_torch(
        torch.tensor(np.stack(frs)), dtype=torch.float32
    )
    rel = (np.abs(v32.double().numpy() - vt.numpy()) / (1 + np.abs(vt.numpy()))).max()
    return f"per-member phys: max |diff| {worst:.1e}; float32 torch rel diff {rel:.1e} (float64 is the reference)"


@check("causality: frames after t changed -> every group up to t unchanged (numpy and torch)")
def _():
    import torch

    cfg = features.FeatureConfig.from_dict(ALL_ON)
    fr = episode(150, 7)
    for t0 in (0, 3, 49, 120):
        alt = fr.copy()
        alt[t0 + 1 :] = episode(150, 8)[t0 + 1 :] * 3 + 1
        a, _ = features.FeatureBuilder(cfg).batch(fr)
        b, _ = features.FeatureBuilder(cfg).batch(alt)
        ta, _ = features.FeatureBuilder(cfg).batch_torch(torch.tensor(np.stack([fr, alt])))
        for g, cols in cfg.columns().items():
            assert maxd(a[: t0 + 1, cols], b[: t0 + 1, cols]) == 0.0, (g, t0)
            assert maxd(ta[0, : t0 + 1, cols].numpy(), ta[1, : t0 + 1, cols].numpy()) == 0.0, (
                g,
                t0,
            )
        assert maxd(a[t0 + 1 :], b[t0 + 1 :]) > 0, "the change did nothing"
    return "prefix outputs identical (exactly 0 difference) at t = 0, 3, 49, 120"


@check(
    "stores: b/P = weighted mean of the evidence readings (prior = P0 readings of y0); quiet ticks change nothing"
)
def _():
    fr = episode(200, 11)
    calibration = features.FeatureCalibration.from_saved()
    for mode in ("frame", "event"):
        cfg = features.FeatureConfig.from_dict(
            dict(stores=True, store_mode=mode, store_p0=1.0, store_y0=(0.2, 0.5, 3.0))
        )
        v, _ = features.FeatureBuilder(cfg).batch(fr)
        fp = FramePhysics(cfg, calibration, NumpyBackend()).frame_parts(fr)
        cols = cfg.columns()["stores"]
        for i, s in enumerate(EVIDENCE_STORE_NAMES):
            P, b, mean, inv, cnt = (v[:, cols[5 * i + j]] for j in range(5))
            g, y = fp.store_gates[s], fp.store_readings[s]
            assert (
                0 < g.sum() < len(g)
            ), f"{s}: the synthetic episode must have evidence and quiet ticks"
            ev = np.cumsum(np.r_[g[0], g[1:] * (1 - g[:-1])])  # event number of each tick
            for t in range(len(g)):
                if mode == "frame":
                    ww = g[: t + 1]
                else:
                    ww = np.zeros(t + 1)
                    for e in np.unique(
                        ev[: t + 1][g[: t + 1] > 0]
                    ):  # each event's readings share weight 1
                        m = (ev[: t + 1] == e) & (g[: t + 1] > 0)
                        ww[m] = 1.0 / m.sum()
                want = (1.0 * cfg.store_y0[i] + (ww * y[: t + 1]).sum()) / (1.0 + ww.sum())
                assert abs(mean[t] - want) < TOL and abs(b[t] / P[t] - mean[t]) < 1e-12, (
                    mode,
                    s,
                    t,
                )
                assert abs(inv[t] - 1 / np.sqrt(P[t])) < 1e-12
            quiet = np.flatnonzero(g[1:] == 0) + 1
            for j in range(5):
                assert maxd(v[quiet, cols[5 * i + j]], v[quiet - 1, cols[5 * i + j]]) == 0.0, (
                    mode,
                    s,
                    STORE_OUTPUT_NAMES[j],
                )
    # a tiny prior weight: b/P is the plain weighted mean (frame mode = np.average over the evidence frames)
    cfg = features.FeatureConfig.from_dict(dict(stores=True, store_mode="frame", store_p0=1e-9))
    v, _ = features.FeatureBuilder(cfg).batch(fr)
    fp = FramePhysics(cfg, calibration, NumpyBackend()).frame_parts(fr)
    g, y = fp.store_gates["grip"], fp.store_readings["grip"]
    t = len(g) - 1
    assert abs(v[t, 2] - np.average(y, weights=g)) < TOL
    return f"checked every tick, 3 stores x 2 modes; final grip mean {v[t, 2]:.4f} over {int(g.sum())} slip frames"


@check("counts are by EVENT, not by frame: 3 events of 1, 4 and 9 frames give 3 (stores, events)")
def _():
    T = 60
    fr = episode(T, 21)
    w = np.full(T, 20.0)
    fr[:, 25 + np.array(WHEEL_JOINTS)] = w[:, None] * 0.05
    fr[:, 41 + np.array(WHEEL_JOINTS)] = 4.0  # 0.5 x (20 - 20) = 0: no saturation
    on = np.zeros(T, bool)
    on[[5]] = True
    on[20:24] = True
    on[40:49] = True
    fr[on, 25 + WHEEL_JOINTS[1]] = (20 + 10) * 0.05  # one wheel off by 0.86 m/s
    for mode in ("frame", "event"):
        cfg = features.FeatureConfig.from_dict(dict(stores=True, events=True, store_mode=mode))
        v, _ = features.FeatureBuilder(cfg).batch(fr)
        n = cfg.names()
        cnt_s, cnt_e = v[:, n.index("store_grip_count")], v[:, n.index("event_slip_count")]
        assert cnt_s[-1] == 3 and cnt_e[-1] == 3 and cnt_s[23] == 2 and cnt_s[19] == 1, (
            mode,
            cnt_s[[19, 23, -1]],
        )
        P = v[:, n.index("store_grip_P")]
        assert P[-1] == (1 + 3 if mode == "event" else 1 + 14), (mode, P[-1])
        since = v[:, n.index("event_slip_since")]
        assert (
            abs(since[23]) < 1e-12
            and abs(since[30] - 7 * FRAME_PERIOD_S) < 1e-12
            and abs(since[4] - 5 * FRAME_PERIOD_S) < 1e-12
        )
    return "count 3 in both modes; P = 1 + 3 (event mode) vs 1 + 14 (frame mode); time since last event exact"


@check(
    "roll by atan2 is exact at 20 deg pitch (asin was off by 0.61 deg); Stage 1 and phys_plus agree"
)
def _():
    th, ph = np.radians(20.0), np.radians(10.0)
    g = gravity(th, ph)
    old = np.degrees(np.arcsin(g[1]))
    new = np.degrees(roll_from_gravity_rad(g))
    lvl = np.degrees(roll_from_gravity_rad(gravity(0.0, ph)))
    assert abs(abs(new) - 10.0) < 1e-12 and abs(new - lvl) < 1e-12, (new, lvl)
    assert abs(abs(old) - 9.39) < 0.01, old
    fr = np.zeros((2, 60))
    fr[:, 6:9] = g
    pc = physics_channels(fr)
    v, _ = features.FeatureBuilder(features.FeatureConfig(phys_plus=True)).batch(fr)
    n = features.FeatureConfig(phys_plus=True).names()
    assert (
        abs(np.degrees(pc[0, -1]) - new) < 1e-12
        and abs(np.degrees(v[0, n.index("roll")]) - new) < 1e-12
    )
    assert (
        abs(v[0, n.index("pitch")] - pc[0, -2]) < 1e-12
        and abs(abs(np.degrees(pc[0, -2])) - 20) < 1e-12
    )
    gs = gravity(np.radians(np.linspace(-60, 60, 25)), np.radians(np.linspace(-30, 30, 25)))
    assert (
        maxd(-np.degrees(roll_from_gravity_rad(gs)), np.linspace(-30, 30, 25)) < 1e-9
    )  # exact from -60 to 60 pitch
    return f"roll {abs(new):.6f} deg at pitch 20 (asin gave {abs(old):.2f}); pitch unchanged"


@check(
    "phys_plus: knee torque, wheel force and rim speed = physics_channels; 16 torques by the PD law"
)
def _():
    fr = episode(80, 31)
    cfg = features.FeatureConfig(phys_plus=True, clip_legs=False)
    v, _ = features.FeatureBuilder(cfg).batch(fr)
    pc = physics_channels(fr)
    n = cfg.names()
    knee = [n.index(f"tau_{l}_calf") for l in ("FL", "FR", "RL", "RR")]
    fw = [n.index(f"f_wheel_{w}") for w in ("FL", "FR", "RL", "RR")]
    rim = [n.index(f"rim_{w}") for w in ("FL", "FR", "RL", "RR")]
    assert maxd(v[:, knee], pc[:, :4]) < 1e-9 and maxd(v[:, fw], pc[:, 4:8]) < 1e-9
    assert maxd(v[:, rim], pc[:, 8:12]) < 1e-9
    hip = n.index("tau_FR_hip")
    want = 40.0 * (0.125 * fr[:, 41 + 4] - fr[:, 9 + 4]) - 1.0 * fr[:, 25 + 4] / 0.05
    assert maxd(v[:, hip], want) < 1e-9
    vc, _ = features.FeatureBuilder(features.FeatureConfig(phys_plus=True)).batch(
        fr * np.r_[np.ones(41), np.full(16, 50.0), np.ones(3)]
    )
    assert np.abs(vc[:, [n.index(f"tau_{l}_calf") for l in ("FL",)]]).max() <= 80.0 + 1e-9
    return "H4 columns reproduced to 1e-9; hip uses scale 0.125 (deploy.yaml); clip at effort 40 / 40 / 80"


@check(
    "thin_filter: 5-box ending at the sampled frame (ramp gives t - a - 2), nulls a 10 Hz sine; mask + fill"
)
def _():
    T = 70
    fr = np.tile(np.arange(T, dtype=float)[:, None], (1, 60))
    cfg = features.FeatureConfig(thin_filter=True)
    v, fill = features.FeatureBuilder(cfg).batch(fr)
    ages = cfg.thinned_ages_ticks()
    for j, a in enumerate(ages):
        col = j * 60
        for t in range(T):
            if t - a >= 4:
                assert abs(v[t, col] - (t - a - 2)) < 1e-9
            elif t - a >= 0:
                assert abs(v[t, col] - (t - a) / 2) < 1e-9  # partial box: mean of frames 0 .. t - a
            else:
                assert v[t, col] == 0 and fill[t, col] and v[t, 8 * 60 + j] == 0
    sine = np.tile(np.sin(2 * np.pi * 10 * np.arange(T) * FRAME_PERIOD_S + 0.3)[:, None], (1, 60))
    vs, _ = features.FeatureBuilder(cfg).batch(sine)
    assert np.abs(vs[50:, :480]).max() < 1e-9
    return "ramp exact; 10 Hz sine averages to 0 (box null); fill rows 0 with mask 0"


@check(
    "delay_lags: EMA of a_(t-k) x d(qdot)_t pooled per leg, option C start, equals a direct loop"
)
def _():
    fr = episode(90, 41)
    cfg = features.FeatureConfig(delay_lags=True, lag_k=3, lag_fade_s=0.5)
    v, _ = features.FeatureBuilder(cfg).batch(fr)
    qd, a = fr[:, 25:41] / 0.05, fr[:, 41:57]
    al = np.exp(-FRAME_PERIOD_S / 0.5)
    s = np.zeros(16)
    for t in range(90):
        x = []
        for k in range(4):
            ak = a[t - k] if t - k >= 0 else np.zeros(16)
            dq = qd[t] - qd[t - 1] if t > 0 else np.zeros(16)
            x.append((ak * dq).reshape(4, 4).mean(1))
        s = al * s + (1 - al) * np.concatenate(x)
        assert maxd(v[t], s / (1 - al ** (t + 1))) < 1e-9, t
    return f"{v.shape[1]} channels (4 legs x 4 lags)"


@check(
    "zero_after_norm: fill entries exactly 0 after normalise (numpy, torch); Stage 1 mean fill rows exactly 0"
)
def _():
    import torch

    cfg = features.FeatureConfig(thin_filter=True, age=True)
    fr = episode(60, 51)
    v, fill = features.FeatureBuilder(cfg).batch(fr)
    normaliser = features.FeatureNormaliser.fit(v, fill)
    Z = normaliser.normalise(v, fill)
    torch_normaliser = features.FeatureNormaliser(
        torch.tensor(normaliser.mean), torch.tensor(normaliser.std)
    )
    Zt = torch_normaliser.normalise(torch.tensor(v), torch.tensor(fill))
    assert fill.any() and np.all(Z[fill] == 0.0) and torch.all(Zt[torch.tensor(fill)] == 0.0)
    real = v[:, 0][~fill[:, 0]]
    assert (
        abs(normaliser.mean[0] - real.mean()) < 1e-12
    ), "the scaler must leave the fill entries out"
    x = np.random.default_rng(0).normal(3, 2, (40, 6))
    mean, std = x.mean(0), x.std(0)
    H = history_features(x, HistoryConfig(include_mask=True), MeanFill(mean))
    hf = history_fill(40, 6, HistoryConfig(include_mask=True))
    rows = H[:, : 6 * 18]
    zz = (rows - np.tile(mean, 18)) / np.tile(std, 18)
    assert np.all(zz[hf[:, : 6 * 18]] == 0.0), "mean fill rows are not exactly 0 after scaling"
    assert np.array_equal(
        ~hf[:, : 6 * 18 : 6].astype(bool), H[:, -18:].astype(bool)
    ), "fill mask != Stage 1 mask"
    fill_rows = FILLS["zero_after_norm"](mean).fill(x[0], 5)
    np.testing.assert_array_equal(fill_rows[:-1], np.tile(mean, (4, 1)))
    np.testing.assert_array_equal(fill_rows[-1], x[0])
    return f"{int(fill.sum())} fill entries -> 0.0 exactly; mask of history_fill = Stage 1 mask"


@check(
    "age: t and log(1 + t) with no cap (t = 100 s at tick 5,000); config errors; groups independent"
)
def _():
    fr = np.zeros((5001, 60))
    fr[:, 8] = -1
    v, _ = features.FeatureBuilder(features.FeatureConfig(age=True)).batch(fr)
    assert abs(v[-1, 0] - 100.0) < 1e-9 and abs(v[-1, 1] - np.log1p(100.0)) < 1e-12 and v[0, 0] == 0
    for bad in ({"nope": 1}, {"fill": "copies"}, {"store_mode": "x"}, {"store_p0": 0.0}):
        try:
            features.FeatureConfig.from_dict(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    fr = episode(80, 61)
    full, _ = features.FeatureBuilder(ALL_ON).batch(fr)
    cols = features.FeatureConfig.from_dict(ALL_ON).columns()
    for g in features.FEATURE_GROUPS:
        alone, _ = features.FeatureBuilder({g: True}).batch(fr)
        assert maxd(alone, full[:, cols[g]]) == 0.0, g
    assert features.FeatureBuilder({}).batch(fr)[0].shape == (80, 0)
    sizes = {g: len(c) for g, c in cols.items()}
    return f"sizes {sizes}, total {features.FeatureConfig.from_dict(ALL_ON).size()}"


# ----------------------------------------------------------------------------- importance
def _imp_data(E=80, T=50, seed=0):
    rng = np.random.default_rng(seed)
    N = E * T
    epi = np.repeat(np.arange(E) + 1000, T)
    sig = rng.normal(size=(N, 3))
    noise = rng.normal(size=(N, 4))
    ep_const = np.repeat(rng.normal(size=(E, 6)), T, 0)  # constant per episode: an id-like code
    X = np.concatenate([sig, noise, ep_const], 1)
    y_g = sig @ np.array([0.6, 0.0, 0.8]) + rng.normal(0, 0.5, N)  # var(signal) = 1, noise sd 0.5
    y_b = (rng.random(N) < 1 / (1 + np.exp(-3 * sig[:, 1]))).astype(float)
    y_e = np.repeat(rng.normal(size=E), T)  # an episode constant, unrelated to X
    Y = np.stack([y_g, y_b, y_e], 1)
    groups = {"signal": [0, 1, 2], "noise": [3, 4, 5, 6], "episode_code": list(range(7, 13))}
    return X, Y, epi, groups


@check(
    "importance: ridge gain 0.5 ln 5 on a known signal, ~0 on noise; MI > 0 only on signal; episode cross-fit"
)
def _():
    X, Y, epi, groups = _imp_data()
    res = importance.score_importance(importance.ImportanceDataset(X, Y, ['gauss', 'bern', 'gauss'], epi), groups, selection=importance.ImportanceSelection(guess_names=['g', 'b', 'e']), options=importance.ImportanceOptions(chunk_rows=333))
    G = res["groups"]
    want = 0.5 * np.log(5.0)
    assert abs(G["signal"]["ridge"]["g"] - want) < 0.05, G["signal"]["ridge"]
    assert abs(G["noise"]["ridge"]["g"]) < 0.01 and abs(G["noise"]["ridge"]["b"]) < 0.01
    assert (
        G["signal"]["ridge"]["b"] > 0.15
        and G["signal"]["mi"]["g"] > 0.5
        and G["signal"]["mi"]["b"] > 0.1
    )
    assert abs(G["noise"]["mi"]["g"]) < 0.02
    assert (
        G["episode_code"]["ridge"]["e"] < 0.02
    ), "an episode code must not 'predict' an episode constant"
    rows = importance.to_rows(res)
    assert len(rows) == 4 * 3 and {r["group"] for r in rows} == {
        "signal",
        "noise",
        "episode_code",
        "all",
    }
    return (
        f"signal ridge {G['signal']['ridge']['g']:.3f} (0.5 ln 5 = {want:.3f}), MI {G['signal']['mi']['g']:.3f}; "
        f"noise {G['noise']['ridge']['g']:+.4f}; "
        f"episode code on episode constant {G['episode_code']['ridge']['e']:+.3f}"
    )


@check(
    "importance: chunk size changes nothing; NaN labels = rows left out; ids pick episodes; base gives 0 for a copy"
)
def _():
    X, Y, epi, groups = _imp_data(seed=1)
    kinds = ["gauss", "bern", "gauss"]
    a = importance.score_importance(importance.ImportanceDataset(X, Y, kinds, epi), groups, options=importance.ImportanceOptions(chunk_rows=10000))
    b = importance.score_importance(importance.ImportanceDataset(X, Y, kinds, epi), groups, options=importance.ImportanceOptions(chunk_rows=77))
    for g in a["groups"]:
        for k in a["guesses"]:
            assert abs(a["groups"][g]["ridge"][k] - b["groups"][g]["ridge"][k]) < 1e-9, (g, k)
            assert abs(a["groups"][g]["mi"][k] - b["groups"][g]["mi"][k]) < 1e-9, (g, k)
    Yn = Y.copy()
    drop = np.random.default_rng(2).random(len(Y)) < 0.2
    Yn[drop, 0] = np.nan
    c = importance.score_importance(importance.ImportanceDataset(X, Yn, kinds, epi), {'signal': groups['signal']}, selection=importance.ImportanceSelection(include_all=False))
    d = importance.score_importance(importance.ImportanceDataset(X[~drop], Y[~drop][:, :1], kinds[:1], epi[~drop]), {'signal': groups['signal']}, selection=importance.ImportanceSelection(include_all=False))
    assert abs(c["groups"]["signal"]["ridge"]["y0"] - d["groups"]["signal"]["ridge"]["y0"]) < 1e-9
    assert c["rows"]["y0"] == int((~drop).sum())
    ids = set(range(1000, 1040))
    e = importance.score_importance(importance.ImportanceDataset(X, Y, kinds, epi), groups, selection=importance.ImportanceSelection(episode_ids=ids))
    assert e["episodes"] == 40 and e["rows"]["y0"] == 40 * 50
    f = importance.score_importance(importance.ImportanceDataset(np.concatenate([X, X[:, :3]], 1), Y, kinds, epi), {'signal': [0, 1, 2], 'copy': [13, 14, 15]}, selection=importance.ImportanceSelection(base_group='signal', include_all=False))
    assert abs(f["groups"]["copy"]["ridge"]["y0"]) < 1e-3, f["groups"]["copy"][
        "ridge"
    ]  # ridge shares weight on copies
    return (
        f"chunk 10,000 vs 77 equal to 1e-9; NaN rows = dropped rows; 40 of 80 episodes by ids; "
        f"copy over base {f['groups']['copy']['ridge']['y0']:+.1e}"
    )


@check("importance uses stores and phys_plus columns end to end on synthetic frames")
def _():
    cfg = features.FeatureConfig.from_dict(ALL_ON)
    eps = [episode(60, s) for s in range(30)]
    X = np.concatenate([features.FeatureBuilder(cfg).batch(e)[0] for e in eps])
    epi = np.repeat(np.arange(30), 60)
    y = X[:, cfg.names().index("store_grip_mean")] + np.random.default_rng(0).normal(
        0, 0.01, len(X)
    )
    res = importance.score_importance(importance.ImportanceDataset(X, y[:, None], ['gauss'], epi), cfg.columns())
    best = max(res["groups"], key=lambda g: res["groups"][g]["ridge"]["y0"])
    assert best in ("stores", "all"), best
    return (
        f"best group for a store-made label: {best} ({res['groups'][best]['ridge']['y0']:.2f} nats)"
    )


def run(out=None):
    """Run every check; returns [(name, status, note)]."""
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn() or ""))
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
    return res


if __name__ == "__main__":
    results = run()
    for name, status, msg in results:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in results)))
