"""Checks for the p1 fix round (25 Nov): the findings of rev_codex (P1-xx) and rev_agy (Fxx) that were confirmed.
Each check fails on the code before the fix (see fix.md in the p1 scratch folder for the table).

usage: python -m tests.test_fix_p1 [scratch dir]      or: from tests import test_fix_p1; test_fix_p1.run(dir)
Tiny synthetic tensors and collect folders only. No simulator, no real data.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deep.s2 import targets  # noqa: E402
from deep.data import bundles, episodes, labels, sequence_bundles
from deep.s2 import evaluation   # noqa: E402
from deep.training import train as TR      # noqa: E402
from deep.training.legacy import feature_cache  # noqa: E402
from deep.training.legacy.run_inputs import BundleRequest  # noqa: E402

DT = 0.02
CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def mem_data(T_list, seed=0):
    """In-memory Data: one episode per entry of T_list (ticks), random frames, zero truths, tick_s = 0.02."""
    rng = np.random.default_rng(seed)
    N = sum(T_list)
    epi = np.concatenate([np.full(T, e) for e, T in enumerate(T_list)])
    t = np.concatenate([np.arange(T) * DT for T in T_list])
    truth = np.zeros((N, len(targets.RECORDED_HEAD_NAMES)), np.float32)
    truth[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]] = DT
    fr = rng.normal(size=(N, 60)).astype(np.float32)
    return episodes.Data(
        seen=fr,
        clean=fr.copy(),
        sent=rng.normal(size=(N, 16)).astype(np.float32),
        truth=truth,
        t=t,
        epi=epi,
        worlds=np.zeros((0, 0)),
        world_names=[],
        world_epi=np.zeros(0, int),
    )


def rows_of(data, e):
    return np.flatnonzero(data.epi == e)


# ----------------------------------------------------------------------------- train.py: labels per episode
@check("P1-03/F1 resolve: a blow-up in one training episode does not drop another episode's fall heads")
def _(out):
    data = mem_data([60, 60])
    r0, r1 = rows_of(data, 0), rows_of(data, 1)
    data.truth[r0[5] : r0[-1] + 1, targets.RECORDED_COLUMN_BY_NAME["vx"]] = (
        25.0  # episode 0 blows up at tick 5 (no fall flag)
    )
    data.truth[r1[30] : r1[-1] + 1, targets.RECORDED_COLUMN_BY_NAME["fall"]] = (
        1.0  # episode 1 falls at tick 30 (0.6 s)
    )
    sp = {"train": {0, 1}, "val": set(), "test": set()}
    _, g, _ = TR.resolve({"guesses": ["vx", "fall_h05", "fall_h10"]}, data, sp)
    assert g == ["vx", "fall_h05", "fall_h10"], g
    return "fall_h05, fall_h10 kept"


@check("F5/P1-14 train_prior: blow-up rows and other episodes' M2 events do not reach the report prior")
def _(out):
    data = mem_data([200, 200], seed=1)
    rng = np.random.default_rng(2)
    data.truth[:, targets.RECORDED_COLUMN_BY_NAME["vx"]] = rng.normal(0, 0.5, len(data.epi))
    r0, r1 = rows_of(data, 0), rows_of(data, 1)
    data.truth[r0[100] : r0[-1] + 1, targets.RECORDED_COLUMN_BY_NAME["vx"]] = (
        500.0  # blow-up in training episode 0
    )
    data.truth[r0[2], targets.RECORDED_COLUMN_BY_NAME["event_slip"]] = (
        1.0  # M2: episode 0 sees a slip, episode 1 never does
    )
    data.truth[r0, targets.RECORDED_COLUMN_BY_NAME["grip"]] = 0.3
    data.truth[r1, targets.RECORDED_COLUMN_BY_NAME["grip"]] = 0.9
    data.truth[:, targets.RECORDED_COLUMN_BY_NAME["grip_bound"]] = 0.1
    sp = {"train": {0, 1}, "val": set(), "test": set()}
    pr = TR.train_prior(data, sp, ["vx", "grip"], {"grip": "M2"})
    assert pr["vx"][1] < 1.0, pr                                # 0.5, not ~200
    want = np.r_[np.full(2, 0.1), np.full(98, 0.3), np.full(200, 0.1)]   # ep 0 cut at 100; ep 1 stays on the bound
    assert abs(pr["grip"][0] - want.mean()) < 1e-6, (pr["grip"], want.mean())
    return f"prior vx sd {pr['vx'][1]:.3f}; grip mean {pr['grip'][0]:.4f}"


@check("F10 guard: M2 labels per episode (episode 0's slip does not switch episode 1 from bound to value)")
def _(out):
    data = mem_data([50, 50])
    r0, r1 = rows_of(data, 0), rows_of(data, 1)
    data.truth[r0[2], targets.RECORDED_COLUMN_BY_NAME["event_slip"]] = 1.0
    data.truth[:, targets.RECORDED_COLUMN_BY_NAME["grip"]] = 0.9
    data.truth[:, targets.RECORDED_COLUMN_BY_NAME["grip_bound"]] = 0.1
    sp = {"train": {0}, "val": {1}, "test": set()}
    Y, rows = TR.guard(data, sp, {"modes": {"grip": "M2"}})
    gs = [g for g in targets.DEFAULT_GUESSES if targets.HEAD_BY_NAME[g].kind == "gauss"]
    y1 = Y[data.epi[rows] == 1, gs.index("grip")]
    assert np.allclose(y1, 0.1), y1[:5]
    return "episode 1 on its bound"


# ----------------------------------------------------------------------------- Episodes and bundles
@check("P1-05 sequences: a NaN blow-up frame reaches neither f12, ch nor act (legacy GRU: finite grads)")
def _(out):
    import torch
    from deep.s2 import losses, networks

    data = mem_data([60])
    data.truth[20:, targets.RECORDED_COLUMN_BY_NAME["vx"]] = np.nan  # blow-up at tick 20
    data.seen[20:] = np.nan
    data.sent[20:] = np.nan
    fc = bundles.FeatureConfig(fill="copies", use_mask=False)
    e = sequence_bundles.sequences(
        data,
        fc,
        ["vx", "contact_FL"],
        {0},
        options=sequence_bundles.SequenceOptions(include_history=True),
    )[0]
    for k in ("f12", "ch", "act"):
        assert np.isfinite(e[k]).all(), (k, int((~np.isfinite(e[k])).sum()))
    c = networks.GuesserConfig(
        n_in=e["f12"].shape[1],
        n_ch=fc.n_ch(),
        kinds=["gauss", "bern"],
        slices={"F1": (0, fc.n_ch() * fc.n_raw), "F2": (fc.n_ch() * fc.n_raw, e["f12"].shape[1])},
        n_raw=fc.n_raw,
        n_thin=fc.n_thin,
        temporal="gru",
        gru_hidden=8,
        hidden=(16,),
    )
    m = networks.SequenceGuesser(c, e["f12"].shape[1])
    y = torch.tensor(e["y"])[None]
    y[0, ~torch.tensor(e["valid"])] = float("nan")
    o = m(torch.tensor(e["f12"])[None], torch.tensor(e["ch"])[None], torch.tensor(e["act"])[None])
    l, _ = losses.loss(m, o, y)
    l.backward()
    assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    return "f12, ch, act finite; loss and every grad finite"


@check("P1-15 event_tags: blow-up at 0.10 s, fall flag at 0.60 s -> t_to_fall = 0.10 s at tick 0; fall heads NaN")
def _(out):
    T = 50
    tr = np.zeros((T, len(targets.RECORDED_HEAD_NAMES)))
    tr[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]] = DT
    tr[5:, targets.RECORDED_COLUMN_BY_NAME["vx"]] = 25.0
    tr[30:, targets.RECORDED_COLUMN_BY_NAME["fall"]] = 1.0
    t = np.arange(T) * DT
    ev, names = labels.event_tags(tr, t)
    assert abs(ev[0, names.index("t_to_fall")] - 0.10) < 1e-9, ev[:3]
    assert np.isnan(
        labels.labels(tr, ["fall_h05"], time_s=t)
    ).all()  # contract d: blow-up -> NaN, unchanged
    tr[:, targets.RECORDED_COLUMN_BY_NAME["fall"]] = 0.0
    assert np.isnan(labels.event_tags(tr, t)[0][:, 3]).all()  # blow-up only: never falls
    return "t_to_fall 0.10 s"


@check("F13 push_recent: kicked start, push_dv 0, clock from 0.02 s: the zero-force push at >= 1.0 s is 0")
def _(out):
    t = 0.02 + np.arange(100) * DT
    tr = np.zeros((100, len(targets.RECORDED_HEAD_NAMES)))
    on = ((t >= 0.1) & (t < 0.7)) | ((t >= 1.0) & (t < 1.6))
    tr[:, targets.RECORDED_COLUMN_BY_NAME["push_recent"]] = on
    y = labels.labels(tr, ["push_recent"], time_s=t, world={"push_dv": 0.0, "start": 3})[:, 0]
    assert (y[(t >= 1.0) & (t < 1.6)] == 0).all(), y[(t >= 0.98) & (t < 1.1)]
    assert (y[(t >= 0.12) & (t < 0.7)] == 1).all()
    return "kick kept, scheduled zero push removed"


@check("P1-01 load: a part whose physics constants differ for the same driver is an error, not an overwrite")
def _(out):
    from tests.training import test_train_p1 as T1
    d = T1.write_collect(out / "phys")
    z = dict(np.load(d / "part_000.npz"))
    z["epi"] = z["epi"] + 100
    np.savez_compressed(d / "part_001.npz", **z)
    pj = json.load(open(d / "part_000.json"))
    pj["phys"][0] = {**pj["phys"][0], "kp_calf": pj["phys"][0]["kp_calf"] + 1.0}
    json.dump(pj, open(d / "part_001.json", "w"))
    try:
        episodes.load([str(d)])
    except ValueError as e:
        assert "physics constants" in str(e), e
        return "raised"
    raise AssertionError("second part's physics silently replaced the first")


@check("F14.2 load: a folder name holding '.npz' still finds each part's .json sidecar")
def _(out):
    from tests.training import test_train_p1 as T1
    d = T1.write_collect(out / "runs.npz_copy" / "c")
    data = episodes.load([str(d)])
    assert len(data.epi) and data.phys
    return "loaded"


@check("P1-16 features cache: data changed on disk after load -> error, not a key for other bytes")
def _(out):
    from tests.training import test_train_p1 as T1
    d = T1.write_collect(out / "tou")
    data = episodes.load([str(d)])
    z = dict(np.load(d / "part_000.npz"))
    z["seen"] = z["seen"] + 1.0
    np.savez_compressed(d / "part_000.npz", **z)
    old = os.environ.get("S2_FEATURE_CACHE")
    os.environ["S2_FEATURE_CACHE"] = str(out / "tou_cache")
    try:
        feature_cache.features(
            data,
            BundleRequest(bundles.FeatureConfig(fill="copies", use_mask=False), ["vx"]),
            {0},
            [str(d)],
        )
    except RuntimeError as e:
        assert "changed" in str(e), e
        return "raised"
    finally:
        if old is None:
            os.environ.pop("S2_FEATURE_CACHE", None)
        else:
            os.environ["S2_FEATURE_CACHE"] = old
    raise AssertionError("cache written under the new bytes' key with the old bytes' features")


# ----------------------------------------------------------------------------- evaluation.py
@check("P1-12 nll_per_guess: NaN bern truths are unknown, not negatives ([1, NaN], p [0.8, 0.99] -> 0.2231)")
def _(out):
    b = SimpleNamespace(Y=np.array([[1.0], [np.nan]]), guesses=["fall_h05"], kinds=["bern"])
    v = evaluation.nll_per_guess({"mu": np.zeros((2, 0)), "sigma": np.zeros((2, 0)), "p": np.array([[0.8], [0.99]])}, b)
    assert abs(v["fall_h05"] + math.log(0.8)) < 1e-9, v
    return f"{v['fall_h05']:.4f}"


@check("P1-12/F8 slice_masks: age = t_since_start; censored ends in neither fall slice; after the fall not 'near'")
def _(out):
    T = 150
    rows = []
    for e, fall_at in ((0, None), (1, 100)):
        tr = np.zeros((T, len(targets.RECORDED_HEAD_NAMES)))
        if fall_at:
            tr[fall_at:, targets.RECORDED_COLUMN_BY_NAME["fall"]] = 1.0
        t = 5.0 + np.arange(T) * DT                            # the clock starts at 5 s
        ev, names = labels.event_tags(tr, t)
        rows.append((np.full(T, e), t, ev))
    epi, t, ev = (np.concatenate([r[i] for r in rows]) for i in range(3))
    bun = SimpleNamespace(epi=epi, t=t, Y=np.zeros((len(epi), 0)), guesses=[], events=ev, event_names=names)
    data = SimpleNamespace(world_epi=np.zeros(0, int), world_names=[], worlds=np.zeros((0, 0)))
    m = evaluation.slice_masks(data, bun)
    age = ev[:, 0]
    assert (m["age_0_1"] == (age < 1)).all() and m["age_0_1"].any()
    e0 = epi == 0
    left = age[e0].max() - age[e0]
    assert not (m["fall_not_within_1s"][e0] & (left < 1.0)).any()   # last second of a survivor: unknown
    assert m["fall_not_within_1s"][e0][left >= 1.0].all()
    ttf = ev[:, 3]
    assert not m["fall_within_1s"][(epi == 1) & (ttf < 0)].any()     # after the fall
    assert m["fall_within_1s"][(epi == 1) & (ttf >= 0) & (ttf <= 1.0)].all()
    return "ok"


@check("P1-08 report: 40 rows and a single gauss head (no 'all' slice, scalar covariance) do not raise")
def _(out):
    n = 40
    rng = np.random.default_rng(0)
    bun = SimpleNamespace(
        epi=np.repeat([0, 1], n // 2),
        t=np.tile(np.arange(n // 2) * DT, 2),
        Y=rng.normal(size=(n, 1)),
        guesses=["vx"],
        kinds=["gauss"],
        events=np.zeros((n, 4)),
        event_names=list(labels.EVENT_NAMES),
    )
    data = SimpleNamespace(world_epi=np.zeros(0, int), world_names=[], worlds=np.zeros((0, 0)))
    pred = {"mu": rng.normal(size=(n, 1)), "sigma": np.ones((n, 1)), "p": np.zeros((n, 0))}
    evaluation.build_report(pred, bun, data, {"vx": (0.0, 1.0)}, draw_count=5)
    bun.Y = rng.normal(size=(60, 1)); bun.epi = np.repeat([0, 1], 30); bun.t = np.tile(np.arange(30) * DT, 2)
    bun.events = np.zeros((60, 4))
    evaluation.build_report({"mu": rng.normal(size=(60, 1)), "sigma": np.ones((60, 1)), "p": np.zeros((60, 0))}, bun, data,
              {"vx": (0.0, 1.0)}, draw_count=5)
    return "40 and 60 rows"


# H1 checkpoints and scalers
@check("P1-09 migrate_checkpoint: an old top-level logit_shift is moved into the state dict (p = sigmoid(raw - log w))")
def _(out):
    import torch
    from deep.s2 import networks

    c = networks.GuesserConfig(
        n_in=12, n_ch=2, kinds=["gauss", "bern"], slices={}, hidden=(4,), n_next=3, n_act=2
    )
    m = networks.Guesser(c)
    with torch.no_grad():
        m.core.heads.lin.weight.zero_()
        m.core.heads.lin.bias.zero_()                           # raw logit 0
    sd = {k: v for k, v in m.state_dict().items() if k != "sc.logit_shift"}
    w = 9.0
    ck = {"state_dict": sd, "cfg": c.to_dict(), "logit_shift": [-math.log(w)]}
    networks.migrate_checkpoint(ck)
    assert "logit_shift" not in ck
    m2 = networks.Guesser(networks.GuesserConfig.from_dict(ck["cfg"]))
    m2.load_state_dict(ck["state_dict"])
    p = float(m2.predict(torch.zeros(1, 12), torch.zeros(1, 2))["p"][0, 0])
    want = 1 / (1 + math.exp(math.log(w)))                     # independent: sigmoid(0 - log 9) = 0.1
    assert abs(p - want) < 1e-6, (p, want)
    return f"p {p:.4f} = {want:.4f}"


@check("F7 Scalers.fit: an all-NaN column gives mean 0, sd 1 (not NaN buffers)")
def _(out):
    import torch
    from deep.s2 import networks

    sc = networks.Scalers(3, 2, 2, 1)
    X = np.c_[np.random.default_rng(0).normal(size=(10, 2)), np.full(10, np.nan)]
    samples = networks.ScalerSamples(
        X, np.zeros((10, 2)), np.full((10, 2), np.nan), np.zeros((10, 1)), np.zeros(10, bool)
    )
    sc.fit(samples, ["gauss", "gauss"])
    for k in ("x_m", "x_s", "nx_m", "nx_s"):
        assert torch.isfinite(getattr(sc, k)).all(), (k, getattr(sc, k))
    return "finite"


# ----------------------------------------------------------------------------- rivals.py
@check("P1-07 Ridge: a perfect fit gives sigma > 0, a head with no validation label a finite sigma")
def _(out):
    from deep.s2 import rivals
    rng = np.random.default_rng(0)
    X, Xv = rng.normal(size=(200, 3)), rng.normal(size=(50, 3))
    Y = np.c_[X @ [1.0, 2.0, -1.0], X[:, 0]]
    Yv = np.c_[Xv @ [1.0, 2.0, -1.0], np.full(50, np.nan)]
    o = rivals.Ridge().fit(rivals.RivalDataset(X, Y, Xv, Yv), ["gauss", "gauss"]).predict(Xv)
    assert np.isfinite(o["sigma"]).all() and (o["sigma"] > 0).all(), o["sigma"][0]
    return f"sigma {o['sigma'][0].tolist()}"


@check("P1-13/F3 Trees: the validation spread is cross-fitted by episode (predict(val=True)), not in-sample")
def _(out):
    from deep.s2 import rivals
    rng = np.random.default_rng(0)
    X, Xv = rng.normal(size=(400, 4)), rng.normal(size=(600, 4))
    Y = np.c_[X[:, 0] + 0.1 * rng.normal(size=400)]
    scale = rng.uniform(0.05, 2.0, 600)                         # per-row noise size unrelated to X
    Yv = np.c_[Xv[:, 0] + scale * rng.normal(size=600)]
    epi_v = np.repeat(np.arange(30), 20)
    m = rivals.Trees().fit(rivals.RivalDataset(X, Y, Xv, Yv, epi_v), ["gauss"])
    s_in, s_oof = m.predict(Xv)["sigma"][:, 0], m.predict(Xv, is_validation=True)["sigma"][:, 0]
    r = np.abs(m.mean_models[0].predict(Xv) - Yv[:, 0])
    c_in, c_oof = np.corrcoef(s_in, r)[0, 1], np.corrcoef(s_oof, r)[0, 1]
    assert not np.allclose(s_in, s_oof) and c_oof < c_in, (c_in, c_oof)
    try:
        m.predict(Xv[:10], is_validation=True)
    except ValueError:
        pass
    else:
        raise AssertionError("val=True accepted rows that are not the validation rows")
    return f"corr(spread, |r|): in-sample {c_in:.3f}, out-of-fold {c_oof:.3f}"


# ----------------------------------------------------------------------------- train.py runs
@check("P1-02 main: a non-final run into a folder with an old run's test_pred.npz stops")
def _(out):
    d = out / "stale"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "test_pred.npz").write_bytes(b"old")
    json.dump({"name": "x"}, open(d / "cfg.json", "w"))
    try:
        TR.main(["--data", str(out / "none"), "--config", str(d / "cfg.json"), "--out", str(d), "--no-plots"])
    except SystemExit as e:
        assert "test_pred.npz" in str(e), e
        return "stopped"
    raise AssertionError("ran next to a stale test_pred.npz")


@check("P1-08 _run: val_pred.npz is written (and checked by load_pred) before the report, and survives a failing one")
def _(out):
    from tests.training import test_train_p1 as T1
    from deep.training import experiments as XP
    d = T1.write_collect(out / "wb_data")
    keep = evaluation.build_report

    def boom(*a, **k):
        raise RuntimeError("report failed")
    evaluation.build_report = boom
    try:
        T1.train_run(out / "wb_run", d, T1.RIDGE)
    except RuntimeError as e:
        assert "report failed" in str(e)
    finally:
        evaluation.build_report = keep
    p = XP.load_pred(out / "wb_run", "val")
    floor = np.array(
        [targets.SIGMA_FLOOR[g] for g in p["guesses"] if targets.HEAD_BY_NAME[g].kind == "gauss"]
    )
    assert (p["sigma"] >= floor - 1e-12).all()                 # rivals get the NN's physical floor
    return f"{len(p['epi'])} rows written"


@check("F14.3 run_tests.run(): imported from its file path (tests/ not on sys.path) still finds the p1 suites")
def _(out):
    here = Path(__file__).resolve().parent
    code = ("import importlib.util as u, sys\n"
            f"s = u.spec_from_file_location('rt', {str(here / 'run_tests.py')!r})\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m)\n"
            f"r = m.run({str(out / 'rt_import')!r}, suites=('test_compare',))\n"
            "bad = [x for x in r if x[1] == 'FAIL']\n"
            "print(bad[:1]); sys.exit(int(bool(bad)))\n")
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=str(out))
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-800:]
    return "suites found"


def run(out=None):
    """Run every check; returns [(name, "pass" | "FAIL", note)]."""
    out = Path(out) if out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn(out) or ""))
        except Exception as e:                                 # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
    return res


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
