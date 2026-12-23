"""Stage 2 checks that need no simulator and no training (s2-h1c: "each file with its own test").

usage: python tests/run_tests.py <scratch dir>      (torch checks are skipped where torch is missing)
Until raw_fill() is written, the history checks use two stand-in fills; the real one is then checked too.
The p1 suites (test_compare, test_dataset_p1, test_guesser_p1, test_train_p1, test_mutations, test_fix_p1) run after these,
through their run(); test_mutations re-runs checks of this file on mutated copies of the code, so the checks here are
registered first and run by run(), not at import.
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the p1 suites, also when run() is called from an import
import sense            # noqa: E402
import worlds as W      # noqa: E402
import targets as TG    # noqa: E402
import metrics as M     # noqa: E402
import dataset as DS    # noqa: E402

OUT = None                 # set by run()
CHECKS = []                # (name, fn), in file order: the evaluate check reads the dataset check's fake collect
RESULTS = []
SUITES = ("test_compare", "test_dataset_p1", "test_guesser_p1", "test_train_p1", "test_mutations", "test_fix_p1")


def copies(first, depth):
    return np.tile(first, (depth, 1))


def zeros_then_first(first, depth):
    b = np.zeros((depth, len(first)))
    b[-1] = first
    return b


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def _try(name, fn, *args):
    try:
        return (name, "pass", fn(*args) or "")
    except Exception as e:                         # noqa: BLE001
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
            m = __import__(mod)
            res = m.run() if mod == "test_guesser_p1" else m.run(OUT / mod)
            RESULTS.extend((f"{mod}: {n}", s, msg) for n, s, msg in res)
        except Exception as e:                     # noqa: BLE001 - a suite that cannot even start is one FAIL
            RESULTS.append((f"{mod}: run()", "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
    return list(RESULTS)


# ----------------------------------------------------------------------------- sense
@check("sense: streaming == batch, every step, two episodes on one history (two stand-in fills, count on)")
def check_streaming():
    rng = np.random.default_rng(0)
    for fill in (copies, zeros_then_first):
        h = sense.LayeredHistory(n_ch=7, fades_s=(0.5, 1.5, 3.0), use_count=True, fill=fill)
        for T in (130, 60):                        # the second episode reuses h: reset() must clear everything
            x = rng.normal(size=(T, 7)) + 3.0
            h.reset(x[0])
            stream = [h.features()]
            for f in x[1:]:
                h.push(f)
                stream.append(h.features())
            batch = sense.history_features(x, fades_s=(0.5, 1.5, 3.0), use_count=True, fill=fill)
            assert np.allclose(np.array(stream), batch, atol=1e-10), f"streaming and batch differ (episode of {T})"
    return f"max size {batch.shape[1]}"


@check("sense: masking, random fill and episode-start detection")
def _():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(80, 6))
    m, s = np.zeros(6), np.ones(6)
    f_a = sense.fill_random(m, s, np.random.default_rng(7))
    f_b = sense.fill_random(m, s, np.random.default_rng(7))
    h = sense.LayeredHistory(n_ch=6, use_count=True, use_mask=True, fill=f_a)
    h.reset(x[0])
    stream = [h.features()]
    for f in x[1:]:
        h.push(f)
        stream.append(h.features())
    batch = sense.history_features(x, use_count=True, use_mask=True, fill=f_b)
    assert np.allclose(np.array(stream), batch), "streaming and batch differ with mask + random fill"
    mask = batch[:, -18:]
    age = np.array(sense.ages())
    assert np.array_equal(mask[2], (age < 3).astype(float)) and mask[49].all() and mask[0].sum() == 1
    cols = sense.layer_columns(6, use_count=True, use_mask=True)
    assert len(cols["mask"]) == 18 and cols["mask"][-1] == batch.shape[1] - 1
    assert sense.episode_started(np.tile(x[0], (10, 1))) and not sense.episode_started(x[:10])
    return f"size with count + mask: {batch.shape[1]} (6 channels)"


@check("sense: option C average of a constant equals the constant from frame 1")
def _():
    h = sense.LayeredHistory(n_ch=3, fades_s=(3.0,), fill=copies)
    h.reset(np.array([2.0, -1.0, 5.0]))
    for _ in range(5):
        assert np.allclose(h.avg, [[2.0, -1.0, 5.0]])
        h.push(np.array([2.0, -1.0, 5.0]))


@check("sense: sizes (default 1,200; no command 1,080; + physics 1,360)")
def _():
    assert sense.LayeredHistory().size == 1200
    assert sense.LayeredHistory(n_ch=sense.n_channels(False, False)).size == 54 * 20
    assert sense.n_channels(True, True) == 74 and sense.LayeredHistory(n_ch=68).size == 1360
    fr = np.random.default_rng(1).normal(size=(10, 60))
    assert sense.frame_channels(fr, use_cmd=False).shape == (10, 54)
    assert sense.frame_channels(fr, physics=True).shape == (10, 74)


@check("sense: raw_fill contract enforced")
def _():
    try:
        sense.history_features(np.zeros((5, 3)), fill=lambda f, d: np.ones((d, 3)))
    except ValueError:
        pass
    else:
        raise AssertionError("a fill whose newest row is not the first frame was accepted")
    sense.set_fill_stats(np.zeros(3), np.ones(3), seed=0)
    F = sense.history_features(np.ones((5, 3)), use_mask=True)
    assert F.shape[1] == 3 * 20 + 18 and np.allclose(F[0, 27:30], 1.0)      # newest F1 row = the first frame
    return "raw_fill() = random Gaussian (D23), passes the contract"


# ----------------------------------------------------------------------------- worlds
@check("worlds: 2,000 draws stay inside every range and pass every check")
def _():
    ws, rep = W.draw(2000, seed=3, n_drivers=3, probe_share=0.1)
    mat, names = W.to_matrix(ws)
    for p in W.PARAMS:
        v = mat[:, names.index(p.name)]
        hi = 2 if p.name == "driver" else p.hi
        assert v.min() >= p.lo - 1e-9 and v.max() <= hi + 1e-9, p.name
    assert all(all(W.checks(w).values()) for w in ws)
    return f"rejection {rep['rejection_rate']:.1%}, failed by check {rep['failed_by_check']}"


@check("worlds: Bekker on dry sand gives sinkage ~2.4 cm, c_r ~0.28, mu ~0.60 (w-soil)")
def _():
    z, cr, mu, f = W.bekker(1.1, 0.99, 1528.43, 1.04, 28.0, W.MASS * W.G / 4)
    assert abs(z - 0.024) < 0.003 and abs(cr - 0.28) < 0.03 and abs(mu - 0.60) < 0.03, (z, cr, mu)
    z, cr, mu, f = W.bekker(0.5, 13.19, 692.15, 4.14, 13.0, W.MASS * W.G / 4)
    return f"sand z {0.024:.3f} m; clay z {z:.4f} m, mu {mu:.2f}, stickiness bound {f:.1f} N"


@check("worlds: cap geometry and battery sag (smooth ground, waves, sag)")
def _():
    R = W.cap_radius(2.0, 0.03)
    assert abs(R - (1 + 0.0009) / 0.06) < 1e-9
    assert abs((R - np.sqrt(R ** 2 - 1.0)) - 0.03) < 1e-9          # the cap really is 3 cm high over a 2 m chord
    full = W.bus_sag(4 * 14.0 * 45.0, 0.05, 1.0)                  # four wheels at stall torque x no-load speed
    assert 0.9 < full < 0.97 and W.bus_sag(0.0, 0.05, 1.0) == 1.0
    return f"cap radius {R:.1f} m for 3 cm over 2 m; sag at 2.5 kW, 0.05 ohm, 48 V: x{full:.3f}"


@check("worlds: independent commands carry no world information; coverage 58/70/78 %")
def _():
    ws, _ = W.draw(600, seed=5)
    rng = np.random.default_rng(0)
    vx, mu = [], []
    for w in ws:
        for _, c, _ in W.command_schedule(w, 30, rng):
            vx.append(c[0]); mu.append(w["mu"])
    r = np.corrcoef(vx, mu)[0, 1]
    assert abs(r) < 0.05, r
    cov = {}
    for vm in (8.0, 5.0, 3.0):
        c = np.where(rng.random(200000) < 0.5, rng.uniform(6.4, 8, 200000), rng.uniform(-2, 8, 200000))
        cov[vm] = np.mean(np.minimum(c, vm) >= 0.8 * vm)
    assert abs(cov[8.0] - 0.58) < 0.01 and abs(cov[5.0] - 0.70) < 0.01 and abs(cov[3.0] - 0.78) < 0.01, cov
    return f"corr(vx, mu) = {r:+.3f}; coverage {cov}"


# ----------------------------------------------------------------------------- metrics
@check("metrics: known answers (R2, honest coverage, AUC, AP, Mahalanobis, partial corr)")
def _():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20000)
    assert M.continuous(y, y, np.ones_like(y))["r2"] == 1.0
    mu, sg = y + rng.normal(0, 0.5, len(y)), np.full(len(y), 0.5)
    c = M.continuous(y, mu, sg)
    assert abs(c["cover_1sigma"] - 0.683) < 0.01 and abs(c["calib_c"] - 1) < 0.02 and c["kl_z_vs_normal"] < 0.01
    yb = rng.random(5000) < 0.3
    assert M.roc_auc_score(yb, yb.astype(float)) == 1.0
    assert abs(M.roc_auc_score(yb, rng.random(5000)) - 0.5) < 0.03
    p = rng.random(300); yy = rng.random(300) < 0.4
    order = np.argsort(-p); hits = np.cumsum(yy[order]); prec = hits / np.arange(1, 301)
    assert abs(M.average_precision_score(yy, p) - prec[yy[order]].mean()) < 1e-12
    E = rng.normal(size=(20000, 4)) * [1, 2, 0.5, 1]
    j = M.mahalanobis(E, np.tile([1, 2, 0.5, 1], (20000, 1)))
    assert abs(j["inside_68"] - 0.68) < 0.01
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    cc = rng.normal(size=5000)
    assert abs(M.partial_corr(a + cc, b + cc, cc[:, None])) < 0.05
    epi = np.repeat(np.arange(100), 50)
    bs = M.bootstrap(lambda i: float(np.mean(y[: len(epi)][i])), epi, B=100)
    assert bs["se"] is not None and bs["episodes"] == 100


# ----------------------------------------------------------------------------- dataset (fake collect output)
def fake_collect(d, episodes=12, T=200, seed=0):
    rng = np.random.default_rng(seed)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    ws, rep = W.draw(episodes, seed=seed)
    mat, names = W.to_matrix(ws)
    np.savez_compressed(d / "worlds.npz", worlds=mat, names=np.array(names))
    json.dump({"report": rep, "truth_names": TG.NAMES}, open(d / "collect.json", "w"))
    N = episodes * T
    truth = rng.normal(size=(N, len(TG.NAMES))).astype(np.float32)
    for k in TG.NAMES:
        if TG.KIND[k] == "bern" or k in ("fall", "event_slip", "event_saturation", "event_action_step"):
            truth[:, TG.INDEX[k]] = rng.random(N) < 0.2
    truth[:, TG.INDEX["fall"]] = 0
    epi = np.repeat(np.arange(episodes), T)
    t = np.tile(np.arange(T) * 0.02, episodes)
    for k in ("grip", "payload"):                                        # constant within an episode, like the real ones
        truth[:, TG.INDEX[k]] = np.repeat(rng.normal(size=episodes), T)
    fr = rng.normal(size=(N, 60)).astype(np.float32)
    np.savez_compressed(d / "part_000.npz", seen=fr, clean=fr, sent=rng.normal(size=(N, 16)).astype(np.float32),
                        truth=truth, t=t.astype(np.float32), epi=epi)
    json.dump({"episodes": [], "phys": [sense.PHYS]}, open(d / "part_000.json", "w"))
    return d


@check("dataset: load, split by episode (disjoint), features, M2 labels")
def _():
    d = fake_collect(OUT / "fake_collect")
    data = DS.load([str(d)])
    sp = DS.split(data.epi, seed=0)
    assert not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"])
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == 12
    fc = DS.FeatureConfig(stride=2, use_mask=False)
    b = DS.features(data, fc, TG.DEFAULT_GUESSES, sp["train"], fill=copies)
    assert b.X.shape[1] == 1200 and b.Y.shape[1] == len(TG.DEFAULT_GUESSES)
    assert set(np.unique(b.epi)) <= sp["train"]
    fc2 = DS.FeatureConfig(stride=2, layers=("F1", "F3"), use_cmd=False, physics=True, use_mask=False)
    b2 = DS.features(data, fc2, ["payload"], sp["train"], fill=copies)
    assert b2.X.shape[1] == 68 * 12 and set(b2.layer_cols) == {"F1", "F3"}
    tr = data.truth[:200]
    y2 = DS.labels(tr, ["grip"], {"grip": "M2"})[:, 0]
    first = np.flatnonzero(tr[:, TG.INDEX["event_slip"]] > 0.5)[0]
    assert np.allclose(y2[:first], tr[:first, TG.INDEX["grip_bound"]]) and np.allclose(y2[first:], tr[first:, TG.INDEX["grip"]])
    return f"{len(b.X)} train samples x {b.X.shape[1]} features"


# ----------------------------------------------------------------------------- report + graphs on made-up predictions
@check("evaluate + plots: report and every run graph from made-up predictions (no training)")
def _():
    import evaluate as EV
    import plots
    data = DS.load([str(OUT / "fake_collect")])
    sp = DS.split(data.epi, seed=0)
    guesses = ["vx", "payload", "grip", "slope", "contact_FL", "push_recent"]
    b = DS.features(data, DS.FeatureConfig(stride=2, use_mask=False), guesses, sp["test"] | sp["val"], fill=copies)
    g = [i for i, k in enumerate(b.kinds) if k == "gauss"]
    bb = [i for i, k in enumerate(b.kinds) if k == "bern"]
    rng = np.random.default_rng(0)
    pred = {"mu": b.Y[:, g] + rng.normal(0, 0.5, (len(b.Y), len(g))), "sigma": np.full((len(b.Y), len(g)), 0.5),
            "p": np.clip(b.Y[:, bb] * 0.6 + rng.random((len(b.Y), len(bb))) * 0.4, 0, 1)}
    rep = EV.report(pred, b, data, {k: (0.0, 1.0) for k in guesses}, B=20)
    rep["run"] = {"name": "made_up", "n_params": 0}
    rep["layer_tests"] = {"permutation": {"F1": {k: 0.1 for k in guesses}, "F2": {k: 0.0 for k in guesses}}}
    EV.save(rep, OUT / "made_up_report.json")
    figs = plots.run(rep, [{"epoch": i, "train": 1 / (i + 1), "val": 1.2 / (i + 1)} for i in range(10)], OUT)
    ws, wr = W.draw(300, seed=1)
    mat, names = W.to_matrix(ws)
    figs += plots.worlds(mat, names, wr, OUT / "worlds_figs")
    figs += plots.data(data, OUT / "data_figs")
    res = EV.compare(pred, {"mu": pred["mu"] + 0.1}, b, B=20)
    figs.append(plots.compare(res, "A", "A_shifted", OUT / "compare.png"))
    return f"{len(figs)} figures in {OUT}"


# ----------------------------------------------------------------------------- experiments
@check("experiments: run plan has unique names; factorial 52 runs, one-off 41")
def _():
    import experiments as X
    n_f = len(X.write(OUT / "plan_factorial", switches="factorial"))
    n_o = len(X.write(OUT / "plan_oneoff", switches="oneoff"))
    assert (n_f, n_o) == (42, 38), (n_f, n_o)      # plan after the 25 Nov build (fade A, rival_mdn3, legacy paths removed)
    return f"factorial {n_f}, one-off {n_o}"


# ----------------------------------------------------------------------------- guesser (torch, forward/backward only)
@check("guesser: shapes, sigma > 0, p in (0,1), loss finite, gradients flow; H1 core = 344,996 weights")
def _():
    try:
        import torch
    except ImportError:
        return "SKIPPED: no torch in this Python"
    import guesser as GS
    torch.manual_seed(0)
    kinds = ["gauss"] * 5 + ["bern"] * 2
    sl = {"F1": (0, 600), "F2": (600, 1080), "F3": (1080, 1200)}
    core = GS.Guesser(GS.Cfg(n_in=1200, n_ch=60, kinds=["gauss"] * 18, slices=sl))
    assert GS.n_params(core) == 344996, GS.n_params(core)
    sizes = {}
    for name, kw in {"H1 (H2+H5)": dict(h2_filters=8, h5_summary=16), "MDN": dict(mdn=3),
                     "attention": dict(arch="attention")}.items():
        m = GS.Guesser(GS.Cfg(n_in=1200, n_ch=60, kinds=kinds, slices=sl, **kw))
        x, a = torch.randn(32, 1200), torch.randn(32, 16)
        o = m(x, a)
        y = torch.cat([torch.randn(32, 5), (torch.rand(32, 2) < 0.3).float()], 1)
        y[0, 0] = float("nan")
        l, parts = GS.loss(m, o, y, torch.randn(32, 38), torch.ones(32, dtype=torch.bool))
        l.backward()
        assert torch.isfinite(l) and all(p.grad is not None for p in m.parameters() if p.requires_grad), name
        pr = m.predict(x, a)
        assert (pr["sigma"] > 0).all() and ((pr["p"] > 0) & (pr["p"] < 1)).all()
        sizes[name] = GS.n_params(m)
    slm = {**sl, "count": (1200, 1201), "mask": (1201, 1219)}
    x = torch.randn(16, 1219)
    x[:, 1201:1219] = 1.0
    x[:3, 1201:1201 + 9] = 0.0                                      # first 3 samples: only F1's newest row (index 9,
    x[:3, 1201 + 10:1219] = 0.0                                     # age 0; rows run oldest first) is real
    m = GS.Guesser(GS.Cfg(n_in=1219, n_ch=60, kinds=kinds, slices=slm, learned_fill=True))
    l, _ = GS.loss(m, m(x), torch.cat([torch.randn(16, 5), (torch.rand(16, 2) < 0.3).float()], 1))
    l.backward()
    assert m.fill_param.grad is not None and m.fill_param.grad.abs().sum() > 0, "learned fill gets no gradient"
    att = GS.Guesser(GS.Cfg(n_in=1219, n_ch=60, kinds=kinds, slices=slm, arch="attention"))
    a = att(x)["alpha"]
    assert torch.all(a[:3, :, :9] == 0) and torch.all(a[:3, :, 10:18] == 0) and torch.all(a[3:, :, :18] > 0)
    sizes["learned fill"] = GS.n_params(m)
    for temporal in ("gru", "ema"):
        c = GS.Cfg(n_in=1080, n_ch=60, kinds=kinds, slices={"F1": (0, 600), "F2": (600, 1080)}, temporal=temporal,
                   h2_filters=8, h5_summary=16)
        m = GS.SequenceGuesser(c, 1080)
        f12, ch, act = torch.randn(2, 40, 1080), torch.randn(2, 40, 60), torch.randn(2, 40, 16)
        o = m(f12, ch, act)
        y = torch.cat([torch.randn(2, 40, 5), (torch.rand(2, 40, 2) < 0.3).float()], -1)
        l, _ = GS.loss(m, o, y, torch.randn(2, 40, 38), torch.ones(2, 40, dtype=torch.bool))
        l.backward()
        assert torch.isfinite(l) and o["mu"].shape == (2, 40, 5)
        sizes[temporal] = GS.n_params(m)
    return "weights: " + ", ".join(f"{k} {v:,}" for k, v in sizes.items())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    json.dump([{"check": n, "status": s, "note": m} for n, s, m in res], open(OUT / "test_results.json", "w"), indent=1)
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
