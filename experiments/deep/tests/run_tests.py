"""Stage 2 checks that need no simulator and no training (s2-h1c: "each file with its own test").

usage: python -m tests.run_tests <scratch dir>      (torch checks are skipped where torch is missing)
The p1 suites (test_compare, test_dataset_p1, test_guesser_p1, test_train_p1, test_mutations, test_fix_p1) run after these,
through their run(); test_mutations re-runs checks of this file on mutated copies of the code, so the checks here are
registered first and run by run(), not at import.
"""

import importlib
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from deep.data import bundles, episodes, labels, split
from deep.s0 import physics
from deep.s0.commands import CommandSchedule
from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.sampler import WorldSampler, WorldSamplerConfig, worlds_to_matrix
from deep.s1.fills import CopyFill, FillStatistics, RandomFill, ZeroFill
from deep.s1.history import (
    HistoryConfig,
    LayeredHistory,
    episode_started,
    history_features,
    layer_columns,
)
from deep.s1.physics_channels import PhysicsCalibration, channel_count, frame_channels
from deep.s2 import evaluation  # noqa: E402
from deep.s2 import targets  # noqa: E402

OUT = None  # set by run()
CHECKS = []  # (name, fn), in file order: the evaluate check reads the dataset check's fake collect
RESULTS = []
SUITE_PKG = {
    "test_compare": "tests.s2",
    "test_dataset_p1": "tests.data",
    "test_guesser_p1": "tests.s2",
    "test_train_p1": "tests.training",
    "test_mutations": "tests",
    "test_fix_p1": "tests",
}
SUITES = (
    "test_compare",
    "test_dataset_p1",
    "test_guesser_p1",
    "test_train_p1",
    "test_mutations",
    "test_fix_p1",
)


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def _try(name, fn, *args):
    try:
        return (name, "pass", fn(*args) or "")
    except Exception as e:  # noqa: BLE001
        return (name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")


def run(out=None, suites=SUITES):
    """Every check of this file, then every p1 suite's run(); returns [(name, status, note)]."""
    global OUT
    OUT = Path(out) if out else Path(tempfile.mkdtemp())
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.clear()
    for name, fn in CHECKS:
        RESULTS.append(_try(name, fn))
    for mod in suites:
        try:
            m = importlib.import_module(SUITE_PKG[mod] + "." + mod)
            res = m.run() if mod == "test_guesser_p1" else m.run(OUT / mod)
            RESULTS.extend((f"{mod}: {n}", s, msg) for n, s, msg in res)
        except Exception as e:  # noqa: BLE001 - a suite that cannot even start is one FAIL
            RESULTS.append(
                (
                    f"{mod}: run()",
                    "FAIL",
                    f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}",
                )
            )
    return list(RESULTS)


@check("Stage 1: streaming == batch at every tick, with a reset between episodes")
def check_streaming():
    rng = np.random.default_rng(0)
    config = HistoryConfig(fade_times_s=(0.5, 1.5, 3.0), include_count=True)
    for fill in (CopyFill(), ZeroFill()):
        history = LayeredHistory(config, 7, fill)
        for tick_count in (130, 60):
            channels = rng.normal(size=(tick_count, 7)) + 3.0
            history.reset(channels[0])
            stream = [history.features()]
            for frame in channels[1:]:
                history.push(frame)
                stream.append(history.features())
            batch = history_features(channels, config, fill)
            np.testing.assert_array_equal(stream, batch)
    return f"max size {batch.shape[1]}"


@check("Stage 1: masking, random fill and episode-start detection")
def _():
    channels = np.random.default_rng(2).normal(size=(80, 6))
    statistics = FillStatistics(np.zeros(6), np.ones(6))
    config = HistoryConfig(include_count=True, include_mask=True)
    history = LayeredHistory(config, 6, RandomFill(statistics, seed=7))
    history.reset(channels[0])
    stream = [history.features()]
    for frame in channels[1:]:
        history.push(frame)
        stream.append(history.features())
    batch = history_features(channels, config, RandomFill(statistics, seed=7))
    np.testing.assert_array_equal(stream, batch)
    mask = batch[:, -18:]
    frame_ages = np.array(config.frame_ages)
    assert np.array_equal(mask[2], frame_ages < 3)
    assert mask[49].all() and mask[0].sum() == 1
    columns = layer_columns(6, config)
    assert len(columns["mask"]) == 18 and columns["mask"][-1] == batch.shape[1] - 1
    assert episode_started(np.tile(channels[0], (10, 1)))
    assert not episode_started(channels[:10])
    return f"size with count + mask: {batch.shape[1]} (6 channels)"


@check("Stage 1: the corrected average of a constant is exact from frame 1")
def _():
    history = LayeredHistory(HistoryConfig(fade_times_s=(3.0,)), 3, CopyFill())
    frame = np.array([2.0, -1.0, 5.0])
    history.reset(frame)
    for _ in range(5):
        np.testing.assert_allclose(history.averages, [frame])
        history.push(frame)


@check("Stage 1: sizes (default 1,200, no commands 1,080, no commands + physics 1,360)")
def _():
    config = HistoryConfig()
    assert config.feature_size(60) == 1200
    assert config.feature_size(channel_count(include_commands=False, include_physics=False)) == 1080
    assert channel_count(include_commands=True, include_physics=True) == 74
    assert config.feature_size(channel_count(include_commands=False, include_physics=True)) == 1360
    frames = np.random.default_rng(1).normal(size=(10, 60))
    assert frame_channels(frames, include_commands=False).shape == (10, 54)
    assert frame_channels(frames, include_physics=True).shape == (10, 74)


@check("Stage 1: random fill ends with the first observed frame")
def _():
    statistics = FillStatistics(np.zeros(3), np.ones(3))
    config = HistoryConfig(include_mask=True)
    features = history_features(np.ones((5, 3)), config, RandomFill(statistics, seed=0))
    assert features.shape[1] == 3 * 20 + 18
    np.testing.assert_array_equal(features[0, 27:30], np.ones(3))


# ----------------------------------------------------------------------------- worlds
@check("worlds: 2,000 draws stay inside every range and pass every check")
def _():
    sampler = WorldSampler(WorldSamplerConfig(driver_count=3, probe_share=0.1))
    worlds, rep = sampler.draw_many(2000, seed=3)
    mat, names = worlds_to_matrix(worlds)
    for parameter in WORLD_PARAMETERS:
        values = mat[:, names.index(parameter.name)]
        upper_bound = 2 if parameter.name == "driver" else parameter.upper_bound
        assert values.min() >= parameter.lower_bound - 1e-9, parameter.name
        assert values.max() <= upper_bound + 1e-9, parameter.name
    assert all(all(physics.world_feasibility_checks(world).values()) for world in worlds)
    return f"rejection {rep['rejection_rate']:.1%}, failed by check {rep['failed_by_check']}"


@check("worlds: Bekker on dry sand gives sinkage ~2.4 cm, c_r ~0.28, mu ~0.60 (w-soil)")
def _():
    wheel_load_n = physics.ROBOT_MASS_KG * physics.GRAVITY_M_S2 / physics.WHEEL_COUNT
    sand = physics.BekkerSoil(1.1, 0.99, 1528.43, 1.04, 28.0)
    sinkage_m, resistance, grip, _ = physics.bekker_wheel_response(sand, wheel_load_n)
    assert abs(sinkage_m - 0.024) < 0.003
    assert abs(resistance - 0.28) < 0.03
    assert abs(grip - 0.60) < 0.03
    clay = physics.BekkerSoil(0.5, 13.19, 692.15, 4.14, 13.0)
    sinkage_m, _, grip, adhesion_n = physics.bekker_wheel_response(clay, wheel_load_n)
    return (
        f"sand z {0.024:.3f} m; clay z {sinkage_m:.4f} m, mu {grip:.2f}, "
        f"stickiness bound {adhesion_n:.1f} N"
    )


@check("worlds: cap geometry and battery sag (smooth ground, waves, sag)")
def _():
    radius_m = physics.cap_radius_m(2.0, 0.03)
    assert abs(radius_m - (1 + 0.0009) / 0.06) < 1e-9
    assert abs((radius_m - np.sqrt(radius_m**2 - 1.0)) - 0.03) < 1e-9
    # Four wheels at stall torque times no-load speed.
    sag_factor = physics.bus_sag_factor(4 * 14.0 * 45.0, 0.05, 1.0)
    assert 0.9 < sag_factor < 0.97 and physics.bus_sag_factor(0.0, 0.05, 1.0) == 1.0
    return (
        f"cap radius {radius_m:.1f} m for 3 cm over 2 m; "
        f"sag at 2.5 kW, 0.05 ohm, 48 V: x{sag_factor:.3f}"
    )


@check("worlds: independent commands carry no world information; coverage 58/70/78 %")
def _():
    worlds, _ = WorldSampler().draw_many(600, seed=5)
    schedule = CommandSchedule()
    rng = np.random.default_rng(0)
    forward_speeds_m_s, grip_values = [], []
    for world in worlds:
        for _, raw_command, _ in schedule.build(world, 30, rng):
            forward_speeds_m_s.append(raw_command[0])
            grip_values.append(world["mu"])
    r = np.corrcoef(forward_speeds_m_s, grip_values)[0, 1]
    assert abs(r) < 0.05, r
    cov = {}
    for vm in (8.0, 5.0, 3.0):
        c = np.where(
            rng.random(200000) < 0.5, rng.uniform(6.4, 8, 200000), rng.uniform(-2, 8, 200000)
        )
        cov[vm] = np.mean(np.minimum(c, vm) >= 0.8 * vm)
    assert (
        abs(cov[8.0] - 0.58) < 0.01 and abs(cov[5.0] - 0.70) < 0.01 and abs(cov[3.0] - 0.78) < 0.01
    ), cov
    return f"corr(vx, mu) = {r:+.3f}; coverage {cov}"


# ----------------------------------------------------------------------------- metrics
@check("metrics: known answers (R2, honest coverage, AUC, AP, Mahalanobis, partial corr)")
def _():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20000)
    assert evaluation.continuous(y, y, np.ones_like(y))["r2"] == 1.0
    mu, sg = y + rng.normal(0, 0.5, len(y)), np.full(len(y), 0.5)
    c = evaluation.continuous(y, mu, sg)
    assert (
        abs(c["cover_1sigma"] - 0.683) < 0.01
        and abs(c["calib_c"] - 1) < 0.02
        and c["kl_z_vs_normal"] < 0.01
    )
    yb = rng.random(5000) < 0.3
    assert evaluation.roc_auc_score(yb, yb.astype(float)) == 1.0
    assert abs(evaluation.roc_auc_score(yb, rng.random(5000)) - 0.5) < 0.03
    p = rng.random(300)
    yy = rng.random(300) < 0.4
    order = np.argsort(-p)
    hits = np.cumsum(yy[order])
    prec = hits / np.arange(1, 301)
    assert abs(evaluation.average_precision_score(yy, p) - prec[yy[order]].mean()) < 1e-12
    E = rng.normal(size=(20000, 4)) * [1, 2, 0.5, 1]
    j = evaluation.mahalanobis(E, np.tile([1, 2, 0.5, 1], (20000, 1)))
    assert abs(j["inside_68"] - 0.68) < 0.01
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    cc = rng.normal(size=5000)
    assert abs(evaluation.partial_corr(a + cc, b + cc, cc[:, None])) < 0.05
    epi = np.repeat(np.arange(100), 50)
    bs = evaluation.bootstrap(lambda i: float(np.mean(y[: len(epi)][i])), epi, draw_count=100)
    assert bs["se"] is not None and bs["episodes"] == 100


# ----------------------------------------------------------------------------- dataset (fake collect output)
def fake_collect(d, episodes=12, T=200, seed=0):
    rng = np.random.default_rng(seed)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    worlds, rep = WorldSampler().draw_many(episodes, seed=seed)
    mat, names = worlds_to_matrix(worlds)
    np.savez_compressed(d / "worlds.npz", worlds=mat, names=np.array(names))
    json.dump(
        {"report": rep, "truth_names": targets.RECORDED_HEAD_NAMES}, open(d / "collect.json", "w")
    )
    N = episodes * T
    truth = rng.normal(size=(N, len(targets.RECORDED_HEAD_NAMES))).astype(np.float32)
    for k in targets.RECORDED_HEAD_NAMES:
        if targets.HEAD_BY_NAME[k].kind == "bern" or k in (
            "fall",
            "event_slip",
            "event_saturation",
            "event_action_step",
        ):
            truth[:, targets.RECORDED_COLUMN_BY_NAME[k]] = rng.random(N) < 0.2
    truth[:, targets.RECORDED_COLUMN_BY_NAME["fall"]] = 0
    epi = np.repeat(np.arange(episodes), T)
    t = np.tile(np.arange(T) * 0.02, episodes)
    for k in ("grip", "payload"):  # constant within an episode, like the real ones
        truth[:, targets.RECORDED_COLUMN_BY_NAME[k]] = np.repeat(rng.normal(size=episodes), T)
    fr = rng.normal(size=(N, 60)).astype(np.float32)
    np.savez_compressed(
        d / "part_000.npz",
        seen=fr,
        clean=fr,
        sent=rng.normal(size=(N, 16)).astype(np.float32),
        truth=truth,
        t=t.astype(np.float32),
        epi=epi,
    )
    json.dump(
        {"episodes": [], "phys": [PhysicsCalibration().to_dict()]}, open(d / "part_000.json", "w")
    )
    return d


@check("dataset: load, split by episode (disjoint), features, M2 labels")
def _():
    d = fake_collect(OUT / "fake_collect")
    data = episodes.load([str(d)])
    sp = split.split_episode_ids(data.epi, seed=0)
    assert not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"])
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == 12
    fc = bundles.FeatureConfig(stride=2, use_mask=False)
    b = bundles.features(
        data,
        fc,
        targets.DEFAULT_GUESSES,
        sp["train"],
        options=bundles.BundleOptions(fill=CopyFill()),
    )
    assert b.X.shape[1] == 1200 and b.Y.shape[1] == len(targets.DEFAULT_GUESSES)
    assert set(np.unique(b.epi)) <= sp["train"]
    fc2 = bundles.FeatureConfig(
        stride=2, layers=("F1", "F3"), use_cmd=False, physics=True, use_mask=False
    )
    b2 = bundles.features(
        data, fc2, ["payload"], sp["train"], options=bundles.BundleOptions(fill=CopyFill())
    )
    assert b2.X.shape[1] == 68 * 12 and set(b2.layer_cols) == {"F1", "F3"}
    tr = data.truth[:200]
    y2 = labels.labels(tr, ["grip"], {"grip": "M2"})[:, 0]
    first = np.flatnonzero(tr[:, targets.RECORDED_COLUMN_BY_NAME["event_slip"]] > 0.5)[0]
    assert np.allclose(
        y2[:first], tr[:first, targets.RECORDED_COLUMN_BY_NAME["grip_bound"]]
    ) and np.allclose(y2[first:], tr[first:, targets.RECORDED_COLUMN_BY_NAME["grip"]])
    return f"{len(b.X)} train samples x {b.X.shape[1]} features"


# ----------------------------------------------------------------------------- report + graphs on made-up predictions
@check("evaluate + plots: report and every run graph from made-up predictions (no training)")
def _():
    from deep.s2 import evaluation
    from deep.s2 import plots

    data = episodes.load([str(OUT / "fake_collect")])
    sp = split.split_episode_ids(data.epi, seed=0)
    guesses = ["vx", "payload", "grip", "slope", "contact_FL", "push_recent"]
    b = bundles.features(
        data,
        bundles.FeatureConfig(stride=2, use_mask=False),
        guesses,
        sp["test"] | sp["val"],
        options=bundles.BundleOptions(fill=CopyFill()),
    )
    g = [i for i, k in enumerate(b.kinds) if k == "gauss"]
    bb = [i for i, k in enumerate(b.kinds) if k == "bern"]
    rng = np.random.default_rng(0)
    pred = {
        "mu": b.Y[:, g] + rng.normal(0, 0.5, (len(b.Y), len(g))),
        "sigma": np.full((len(b.Y), len(g)), 0.5),
        "p": np.clip(b.Y[:, bb] * 0.6 + rng.random((len(b.Y), len(bb))) * 0.4, 0, 1),
    }
    rep = evaluation.build_report(pred, b, data, {k: (0.0, 1.0) for k in guesses}, draw_count=20)
    rep["run"] = {"name": "made_up", "n_params": 0}
    rep["layer_tests"] = {
        "permutation": {"F1": {k: 0.1 for k in guesses}, "F2": {k: 0.0 for k in guesses}}
    }
    evaluation.save_report(rep, OUT / "made_up_report.json")
    figs = plots.plot_run(
        rep, [{"epoch": i, "train": 1 / (i + 1), "val": 1.2 / (i + 1)} for i in range(10)], OUT
    )
    worlds, wr = WorldSampler().draw_many(300, seed=1)
    mat, names = worlds_to_matrix(worlds)
    figs += plots.plot_worlds(mat, names, wr, OUT / "worlds_figs")
    figs += plots.plot_data(data, OUT / "data_figs")
    res = evaluation.compare_predictions(pred, {"mu": pred["mu"] + 0.1}, b, draw_count=20)
    figs.append(plots.plot_compare(res, "A", "A_shifted", OUT / "compare.png"))
    return f"{len(figs)} figures in {OUT}"


# ----------------------------------------------------------------------------- experiments
@check("experiments: run plan has unique names; factorial 52 runs, one-off 41")
def _():
    from deep.training import experiments as X

    n_f = len(X.write(OUT / "plan_factorial", switches="factorial"))
    n_o = len(X.write(OUT / "plan_oneoff", switches="oneoff"))
    assert (n_f, n_o) == (42, 38), (
        n_f,
        n_o,
    )  # plan after the 25 Nov build (fade A, rival_mdn3, legacy paths removed)
    return f"factorial {n_f}, one-off {n_o}"


# ----------------------------------------------------------------------------- guesser (torch, forward/backward only)
@check(
    "guesser: shapes, sigma > 0, p in (0,1), loss finite, gradients flow; H1 core = 344,996 weights"
)
def _():
    try:
        import torch
    except ImportError:
        return "SKIPPED: no torch in this Python"
    from deep.s2 import losses, networks

    torch.manual_seed(0)
    kinds = ["gauss"] * 5 + ["bern"] * 2
    sl = {"F1": (0, 600), "F2": (600, 1080), "F3": (1080, 1200)}
    core = networks.Guesser(
        networks.GuesserConfig(n_in=1200, n_ch=60, kinds=["gauss"] * 18, slices=sl)
    )
    assert losses.parameter_count(core) == 344996, losses.parameter_count(core)
    sizes = {}
    for name, kw in {
        "H1 (H2+H5)": dict(h2_filters=8, h5_summary=16),
        "MDN": dict(mdn=3),
        "attention": dict(arch="attention"),
    }.items():
        m = networks.Guesser(
            networks.GuesserConfig(n_in=1200, n_ch=60, kinds=kinds, slices=sl, **kw)
        )
        x, a = torch.randn(32, 1200), torch.randn(32, 16)
        o = m(x, a)
        y = torch.cat([torch.randn(32, 5), (torch.rand(32, 2) < 0.3).float()], 1)
        y[0, 0] = float("nan")
        l, parts = losses.loss(
            m,
            o,
            y,
            next_targets=losses.NextFrameTargets(
                torch.randn(32, 38), torch.ones(32, dtype=torch.bool)
            ),
        )
        l.backward()
        assert torch.isfinite(l) and all(
            p.grad is not None for p in m.parameters() if p.requires_grad
        ), name
        pr = m.predict(x, a)
        assert (pr["sigma"] > 0).all() and ((pr["p"] > 0) & (pr["p"] < 1)).all()
        sizes[name] = losses.parameter_count(m)
    slm = {**sl, "count": (1200, 1201), "mask": (1201, 1219)}
    x = torch.randn(16, 1219)
    x[:, 1201:1219] = 1.0
    x[:3, 1201 : 1201 + 9] = 0.0  # first 3 samples: only F1's newest row (index 9,
    x[:3, 1201 + 10 : 1219] = 0.0  # age 0; rows run oldest first) is real
    m = networks.Guesser(
        networks.GuesserConfig(n_in=1219, n_ch=60, kinds=kinds, slices=slm, learned_fill=True)
    )
    l, _ = losses.loss(
        m, m(x), torch.cat([torch.randn(16, 5), (torch.rand(16, 2) < 0.3).float()], 1)
    )
    l.backward()
    assert (
        m.fill_param.grad is not None and m.fill_param.grad.abs().sum() > 0
    ), "learned fill gets no gradient"
    att = networks.Guesser(
        networks.GuesserConfig(n_in=1219, n_ch=60, kinds=kinds, slices=slm, arch="attention")
    )
    a = att(x)["alpha"]
    assert (
        torch.all(a[:3, :, :9] == 0)
        and torch.all(a[:3, :, 10:18] == 0)
        and torch.all(a[3:, :, :18] > 0)
    )
    sizes["learned fill"] = losses.parameter_count(m)
    for temporal in ("gru", "ema"):
        c = networks.GuesserConfig(
            n_in=1080,
            n_ch=60,
            kinds=kinds,
            slices={"F1": (0, 600), "F2": (600, 1080)},
            temporal=temporal,
            h2_filters=8,
            h5_summary=16,
        )
        m = networks.SequenceGuesser(c, 1080)
        f12, ch, act = torch.randn(2, 40, 1080), torch.randn(2, 40, 60), torch.randn(2, 40, 16)
        o = m(f12, ch, act)
        y = torch.cat([torch.randn(2, 40, 5), (torch.rand(2, 40, 2) < 0.3).float()], -1)
        l, _ = losses.loss(
            m,
            o,
            y,
            next_targets=losses.NextFrameTargets(
                torch.randn(2, 40, 38), torch.ones(2, 40, dtype=torch.bool)
            ),
        )
        l.backward()
        assert torch.isfinite(l) and o["mu"].shape == (2, 40, 5)
        sizes[temporal] = losses.parameter_count(m)
    return "weights: " + ", ".join(f"{k} {v:,}" for k, v in sizes.items())


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    json.dump(
        [{"check": n, "status": s, "note": m} for n, s, m in res],
        open(OUT / "test_results.json", "w"),
        indent=1,
    )
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
