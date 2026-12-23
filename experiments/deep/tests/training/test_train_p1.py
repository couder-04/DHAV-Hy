"""train.py wired to the shared contract (24 Nov, p1): prediction files (a), full-rate events (b), cache key (c),
sigma floors (e), honest p by the logit_shift buffer (f), the selection set, and the sealed test split.

usage: python -m tests.training.test_train_p1 [scratch dir]      or: from tests.training import test_train_p1; test_train_p1.run(dir)
Tiny synthetic collect folders (15 episodes x 160 ticks), a few updates on the CPU. No simulator, no real data.
"""

import json
import os
import pickle
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from deep.data import sequence_bundles
from deep.data import bundles, episodes, labels, split
from deep.s0.sampler import WorldSampler, worlds_to_matrix
from deep.s1.physics_channels import PhysicsCalibration
from deep.s2 import targets  # noqa: E402
from deep.training import train as TR  # noqa: E402
from deep.training.legacy import feature_cache
from deep.training.legacy import rows
from deep.training.legacy.run_inputs import BundleRequest

DT = 0.02
CHECKS = []
GUESSES = ["vx", "payload", "motor", "contact_FL", "push_recent", "fall_h05"]
POISON = 777.0  # every test-episode number in the poisoned copy: any read of it changes or trips something
H1 = {
    "name": "tiny_h1",
    "model": "nn",
    "guesses": GUESSES,
    "features": {"fill": "random", "use_mask": True, "fades_s": [1.0, 3.0]},
    "net": {"hidden": [16], "act": "elu", "h2_filters": 2, "h5_summary": 4},
    "train": {"epochs": 2, "batch": 64, "patience": 5, "seed": 0},
}
TCN = {
    **H1,
    "name": "tiny_tcn",
    "net": {"seq_arch": "tcn", "hidden": [16], "h2_filters": 0, "h5_summary": 0},
    "train": {**H1["train"], "seq_batch": 4, "max_len": 50},
}  # training episodes cut, validation uncut
RIDGE = {**H1, "name": "tiny_ridge", "model": "ridge"}


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def write_collect(d, episodes=15, T=160, seed=0):
    """A fake collect folder with some structure: vx follows the frames, slips at known ticks, one episode falls."""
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
    fr = rng.normal(size=(N, 60)).astype(np.float32)
    truth = np.zeros((N, len(targets.RECORDED_HEAD_NAMES)), np.float32)
    truth[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]] = DT
    truth[:, targets.RECORDED_COLUMN_BY_NAME["vx"]] = fr[:, 25] + 0.1 * rng.normal(size=N)
    truth[:, targets.RECORDED_COLUMN_BY_NAME["payload"]] = np.repeat(
        rng.uniform(0, 10, episodes), T
    )
    truth[:, targets.RECORDED_COLUMN_BY_NAME["motor"]] = np.repeat(
        rng.uniform(0.8, 1.0, episodes), T
    )
    truth[:, targets.RECORDED_COLUMN_BY_NAME["contact_FL"]] = rng.random(N) < 0.3
    truth[:, targets.RECORDED_COLUMN_BY_NAME["push_recent"]] = rng.random(N) < 0.1
    for e in range(episodes):  # a slip on tick 1 + 7e (off the stride-4 grid)
        truth[e * T + 1 + 7 * (e % 5), targets.RECORDED_COLUMN_BY_NAME["slip_flag_FL"]] = 1.0
    truth[3 * T + 120 : 4 * T, targets.RECORDED_COLUMN_BY_NAME["fall"]] = (
        1.0  # episode 3 falls at tick 120
    )
    epi = np.repeat(np.arange(episodes), T)
    t = np.tile(np.arange(T) * DT, episodes).astype(np.float32)
    np.savez_compressed(
        d / "part_000.npz",
        seen=fr,
        clean=fr,
        sent=rng.normal(size=(N, 16)).astype(np.float32),
        truth=truth,
        t=t,
        epi=epi,
    )
    json.dump(
        {"episodes": [], "phys": [PhysicsCalibration().to_dict()]}, open(d / "part_000.json", "w")
    )
    return d


def poison_copy(src, dst):
    """The same folder, with every frame, action and truth of the TEST episodes set to POISON."""
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    z = dict(np.load(dst / "part_000.npz"))
    test = np.isin(z["epi"], list(split.split_episode_ids(z["epi"], seed=0)["test"]))
    for k in ("seen", "clean", "sent", "truth"):
        z[k][test] = POISON
    np.savez_compressed(dst / "part_000.npz", **z)
    return dst, int(test.sum())


def train_run(out, data_dir, cfg, final=False):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    json.dump(cfg, open(out / "cfg.json", "w"))
    TR.main(
        [
            "--data",
            str(data_dir),
            "--config",
            str(out / "cfg.json"),
            "--out",
            str(out),
            "--no-plots",
        ]
        + (["--final"] if final else [])
    )
    return out


def ckpt(run):
    import torch

    return torch.load(Path(run) / "checkpoint.pt", weights_only=False)


def same_ckpt(a, b):
    """Every checkpoint tensor bit-equal, and the non-tensor fields that come from data (fill stats, c_k) too."""
    import torch

    ca, cb = ckpt(a), ckpt(b)
    sa, sb = ca["state_dict"], cb["state_dict"]
    assert sa.keys() == sb.keys()
    diff = [k for k in sa if not torch.equal(sa[k], sb[k])]
    assert not diff, f"checkpoint tensors differ: {diff[:5]}"
    for k in ("fill_stats", "calib", "guesses", "select_heads"):
        assert ca[k] == cb[k], k
    return len(sa)


def same_npz(a, b):
    za, zb = np.load(a), np.load(b)
    assert za.files == zb.files
    for k in za.files:
        assert np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f"), k


# ----------------------------------------------------------------------------- (a) files, (b) events, (e), (f), select
@check(
    "H1 run: val_pred.npz in contract (a) form, no test files; events full rate; floors, shift, select set"
)
def _(out):
    from deep.training import experiments as X

    d = write_collect(out / "data")
    run = train_run(out / "h1", d, H1)
    assert (run / "val_pred.npz").exists() and (run / "report.json").exists()
    assert not (run / "test_pred.npz").exists() and not (run / "report_test.json").exists()
    z = X.load_pred(run, "val")  # the comparator's own contract check
    for k in ("t", "events", "event_names"):
        assert k in np.load(run / "val_pred.npz").files, k
    assert z["guesses"] == GUESSES and z["kinds"] == [targets.HEAD_BY_NAME[g].kind for g in GUESSES]
    assert json.load(open(run / "report.json"))["split"] == "val"
    data = episodes.load([str(d)])
    sp = split.split_episode_ids(data.epi, seed=0)
    assert set(np.unique(z["epi"]).tolist()) == sp["val"] and (z["tick"] % 4 == 0).all()
    names = [str(n) for n in z["event_names"]]
    assert names == labels.EVENT_NAMES, names
    for e in np.unique(z["epi"]):  # events = labels.event_tags at full rate, kept rows
        a, b = [(a, b) for a, b in episodes.episode_slices(data.epi) if data.epi[a] == e][0]
        ev, _ = labels.event_tags(data.truth[a:b], data.t[a:b])
        r = z["epi"] == e
        assert np.allclose(z["events"][r], ev[z["tick"][r]], equal_nan=True)
        assert (
            z["events"][r][0, 1] == 0 and z["events"][r][-1, 1] == 1
        )  # a slip off the stride grid is seen
    c = ckpt(run)
    gauss = [g for g in GUESSES if targets.HEAD_BY_NAME[g].kind == "gauss"]
    assert c["cfg"]["sigma_floor"] == [targets.SIGMA_FLOOR[g] for g in gauss]
    assert c["select_heads"] == [g for g in GUESSES if g != "motor"] and "motor" in c["head_order"]
    bt = bundles.features(
        data,
        bundles.FeatureConfig(**H1["features"]),
        GUESSES,
        sp["train"],
        options=bundles.BundleOptions(
            statistics=bundles.fill_stats(
                data, bundles.FeatureConfig(**H1["features"]), sp["train"]
            )
        ),
    )
    base = np.nan_to_num(
        np.nanmean(bt.Y[:, [targets.HEAD_BY_NAME[g].kind == "bern" for g in GUESSES]], 0), nan=0.5
    )
    want = -np.log(np.clip((1 - base) / np.maximum(base, 1e-3), 1, 50))
    sh = c["state_dict"]["sc.logit_shift"].numpy()[
        [targets.HEAD_BY_NAME[g].kind == "bern" for g in GUESSES]
    ]
    assert np.allclose(sh, want, atol=1e-6), (sh, want)
    assert "logit_shift" not in c  # one place only: the buffer inside the state dict
    return f"{len(z['epi'])} val rows, shift {np.round(sh, 3).tolist()}"


@check("p is honest through the buffer: a constant-rate head predicts about its base rate, not 0.5")
def _(out):
    d = write_collect(out / "data")
    run = out / "h1"
    if not (run / "checkpoint.pt").exists():
        run = train_run(run, d, H1)
    z = np.load(run / "val_pred.npz")
    j = [g for g in GUESSES if targets.HEAD_BY_NAME[g].kind == "bern"].index("contact_FL")
    p = z["p"][:, j]
    rate = 0.3  # contact_FL ~ Bernoulli(0.3), independent of the frames
    c = ckpt(run)
    shift = float(c["state_dict"]["sc.logit_shift"][GUESSES.index("contact_FL")])
    assert abs(shift - (-np.log((1 - rate) / rate))) < 0.15, shift
    lg = np.log(p) - np.log(1 - p)  # undo the buffer: the raw weighted-BCE probability
    raw = 1 / (1 + np.exp(-(lg - shift)))
    assert abs(raw.mean() - p.mean()) > 0.05, "the shift did not act on p"
    assert np.all((p > 0) & (p < 1))
    return f"mean p {p.mean():.3f} (rate {rate}), mean raw {raw.mean():.3f}"


# ----------------------------------------------------------------------------- sealed test split
@check(
    "sealed test: a poisoned test payload gives identical checkpoint tensors and val_pred; no test value read"
)
def _(out):
    d = write_collect(out / "data")
    dp, n_bad = poison_copy(d, out / "data_poisoned")
    ref = out / "h1"
    if not (ref / "checkpoint.pt").exists():
        ref = train_run(ref, d, H1)
    seen = {"ids": set(), "poison": []}
    test_ids = split.split_episode_ids(episodes.load([str(dp)]).epi, seed=0)["test"]
    orig = {k: getattr(bundles, k) for k in ("labels", "event_tags", "features")}
    orig_fc = bundles.frame_channels
    original_sequences = sequence_bundles.sequences

    def watch(name, arr):
        if np.any(np.asarray(arr) == POISON):
            seen["poison"].append(name)

    bundles.labels = lambda tr, *a, **k: (watch("labels", tr), orig["labels"](tr, *a, **k))[1]
    bundles.event_tags = lambda tr, *a, **k: (
        watch("event_tags", tr),
        orig["event_tags"](tr, *a, **k),
    )[1]
    bundles.features = lambda data, cfg, g, ids=None, *a, **k: (
        seen["ids"].update(ids),
        orig["features"](data, cfg, g, ids, *a, **k),
    )[1]
    sequence_bundles.sequences = lambda data, cfg, g, ids, *a, **k: (
        seen["ids"].update(ids),
        original_sequences(data, cfg, g, ids, *a, **k),
    )[1]
    bundles.frame_channels = lambda fr, *a, **k: (watch("frames", fr), orig_fc(fr, *a, **k))[1]
    try:
        bad = train_run(out / "h1_poisoned", dp, H1)
    finally:
        for k, v in orig.items():
            setattr(bundles, k, v)
        bundles.frame_channels = orig_fc
        sequence_bundles.sequences = original_sequences
    assert not seen["poison"], f"test values were read by: {sorted(set(seen['poison']))}"
    assert not (seen["ids"] & test_ids), "a test episode reached a bundle"
    n = same_ckpt(ref, bad)
    same_npz(ref / "val_pred.npz", bad / "val_pred.npz")
    assert "guard test" not in (bad / "run.log").read_text()
    return f"{n_bad} poisoned rows; {n} tensors bit-equal; val_pred equal"


@check(
    "--final: same checkpoint as without it, plus test_pred.npz and report_test.json on the test episodes"
)
def _(out):
    from deep.training import experiments as X

    d = write_collect(out / "data")
    ref = out / "h1"
    if not (ref / "checkpoint.pt").exists():
        ref = train_run(ref, d, H1)
    fin = train_run(out / "h1_final", d, H1, final=True)
    same_ckpt(ref, fin)
    same_npz(ref / "val_pred.npz", fin / "val_pred.npz")
    zt = X.load_pred(fin, "test")
    data = episodes.load([str(d)])
    assert set(np.unique(zt["epi"]).tolist()) == split.split_episode_ids(data.epi, seed=0)["test"]
    assert json.load(open(fin / "report_test.json"))["split"] == "test"
    assert "guard test" in (fin / "run.log").read_text()
    return f"{len(zt['epi'])} test rows"


# ----------------------------------------------------------------------------- sequence path and rivals
@check(
    "A (tcn) run: _seq_bundle carries full-rate events and ticks; val rows = H1's rows, so compare() joins them"
)
def _(out):
    from deep.training import experiments as X

    d = write_collect(out / "data")
    h1 = out / "h1"
    if not (h1 / "checkpoint.pt").exists():
        h1 = train_run(h1, d, H1)
    tcn = train_run(out / "tcn", d, TCN)
    za, zb = X.load_pred(h1, "val"), X.load_pred(tcn, "val")
    ka = sorted(zip(za["epi"].tolist(), za["tick"].tolist()))
    assert ka == sorted(
        zip(zb["epi"].tolist(), zb["tick"].tolist())
    ), "sequence rows differ from the feature path"
    ia, ib = np.lexsort((za["tick"], za["epi"])), np.lexsort((zb["tick"], zb["epi"]))
    assert (
        np.allclose(za["events"][ia], zb["events"][ib], equal_nan=True)
        and zb["events"][:, 1].max() == 1
    )
    assert np.allclose(za["t"][ia], zb["t"][ib])
    res = X.compare(h1, tcn, "val", bootstrap_count=20)
    c = ckpt(tcn)
    assert c["cfg"]["sigma_floor"] == [
        targets.SIGMA_FLOOR[g] for g in GUESSES if targets.HEAD_BY_NAME[g].kind == "gauss"
    ]
    assert np.abs(c["state_dict"]["sc.logit_shift"].numpy()).max() > 0
    return f"{len(ka)} rows (train cut at 50 ticks, val uncut); tallies {res['tallies']}"


@check("ridge rival: val_pred in contract form, no test files")
def _(out):
    from deep.training import experiments as X

    d = write_collect(out / "data")
    run = train_run(out / "ridge", d, RIDGE)
    z = X.load_pred(run, "val")
    assert not (run / "test_pred.npz").exists() and z["guesses"] == GUESSES
    return f"{len(z['epi'])} val rows"


@check(
    "rivals: class-balanced yes/no fits give the honest p (base rate 0.1 on noise inputs), not ~0.5"
)
def _(out):
    from deep.s2 import rivals

    rng = np.random.default_rng(0)
    X, Xv = rng.normal(size=(4000, 3)), rng.normal(size=(2000, 3))
    Y = np.c_[rng.normal(size=4000), rng.random(4000) < 0.1].astype(float)
    Yv = np.c_[rng.normal(size=2000), rng.random(2000) < 0.1].astype(float)
    notes = []
    for M in (rivals.Ridge, rivals.Trees):
        try:
            m = M().fit(rivals.RivalDataset(X, Y, Xv, Yv), ["gauss", "bern"])
        except ImportError:
            notes.append(f"{M.__name__} skipped (no scikit-learn)")
            continue
        p = m.predict(Xv)["p"][:, 0]
        assert abs(p.mean() - 0.1) < 0.03, (M.__name__, p.mean())
        notes.append(f"{M.__name__} mean p {p.mean():.3f}")
    c = rivals.LogisticRegression().fit(X, Y[:, 1] > 0.5)
    c.logit_shift = 0.0  # the old output: balanced, so about 0.5
    assert abs(c.predict_proba(Xv)[:, 1].mean() - 0.5) < 0.05
    return "; ".join(notes)


# ----------------------------------------------------------------------------- (c) cache key, select set
@check(
    "feature cache: key = episodes.cache_key (data bytes, LOADER_VERSION, config); a hit loads the same bundle"
)
def _(out):
    d = write_collect(out / "data")
    data = episodes.load([str(d)])
    fc = bundles.FeatureConfig(fill="copies", use_mask=False)
    cache = out / "cache"
    shutil.rmtree(cache, ignore_errors=True)
    old_env, old_ver = os.environ.get("S2_FEATURE_CACHE"), episodes.LOADER_VERSION
    os.environ["S2_FEATURE_CACHE"] = str(cache)
    try:
        b1 = feature_cache.features(data, BundleRequest(fc, ["vx"]), {0, 1}, [str(d)])
        b2 = feature_cache.features(data, BundleRequest(fc, ["vx"]), {0, 1}, [str(d)])
        n1 = len(list(cache.glob("*.pkl")))
        feature_cache.features(data, BundleRequest(fc, ["vx"]), {0, 2}, [str(d)])  # other ids: another entry
        episodes.LOADER_VERSION = old_ver + "-test"
        data = episodes.load([str(d)])  # loaded under the new loader
        feature_cache.features(data, BundleRequest(fc, ["vx"]), {0, 1}, [str(d)])  # new loader version: another entry
    finally:
        episodes.LOADER_VERSION = old_ver
        if old_env is None:
            os.environ.pop("S2_FEATURE_CACHE", None)
        else:
            os.environ["S2_FEATURE_CACHE"] = old_env
    assert n1 == 1 and len(list(cache.glob("*.pkl"))) == 3
    assert np.array_equal(b1.X, b2.X) and np.array_equal(b1.tick, b2.tick)
    return "1 entry, then +1 for other ids, +1 for a new LOADER_VERSION"


@check("feature cache opens the original dataset.Bundle class reference")
def check_legacy_bundle_cache(output_dir):
    collect_directory = write_collect(output_dir / "data")
    directories = [str(collect_directory)]
    data = episodes.load(directories)
    config = bundles.FeatureConfig(fill="copies", use_mask=False)
    cache_directory = output_dir / "legacy_cache"
    previous_cache = os.environ.get("S2_FEATURE_CACHE")
    os.environ["S2_FEATURE_CACHE"] = str(cache_directory)
    try:
        original = feature_cache.features(data, BundleRequest(config, ["vx"]), {0, 1}, directories)
        (cache_path,) = cache_directory.glob("*.pkl")
        # A GLOBAL opcode lets the test use the original class path without installing it.
        encoded = pickle.dumps(original, protocol=2)
        current_reference = b"cdeep.data.bundles\nBundle\n"
        legacy_reference = b"cdeep.data.dataset\nBundle\n"
        assert current_reference in encoded
        cache_path.write_bytes(encoded.replace(current_reference, legacy_reference, 1))
        restored = feature_cache.features(data, BundleRequest(config, ["vx"]), {0, 1}, directories)
    finally:
        if previous_cache is None:
            os.environ.pop("S2_FEATURE_CACHE", None)
        else:
            os.environ["S2_FEATURE_CACHE"] = previous_cache
    assert isinstance(restored, bundles.Bundle)
    assert np.array_equal(original.X, restored.X)
    assert np.array_equal(original.tick, restored.tick)


@check("select_set: default = heads a later stage reads, minus motor; a list keeps config order")
def _(out):
    g = ["vx", "motor", "grip", "fall_h05", "contact_FL"]
    assert rows.select_set("default", g) == ["vx", "grip", "fall_h05", "contact_FL"]
    assert rows.select_set(None, g) == rows.select_set("default", g)
    assert rows.select_set(["contact_FL", "vx", "nope"], g) == ["vx", "contact_FL"]
    assert all(
        targets.HEAD_BY_NAME[h].read_by
        for h in rows.select_set("default", targets.DEFAULT_GUESSES + targets.FALL_HEAD_NAMES)
    )


def run(out=None):
    """Run every check; returns [(name, "pass" | "FAIL", note)]."""
    out = Path(out) if out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn(out) or ""))
        except Exception as e:  # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
    return res


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
