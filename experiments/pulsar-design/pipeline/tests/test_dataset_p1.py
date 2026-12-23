"""Loader contracts b-e (24 Nov): full-rate event tags, cache key, derived labels (push_recent fix, fall_h05/h10),
targets.SIGMA_FLOOR. Tiny synthetic episodes only, no simulator, no training.

usage: python tests/test_dataset_p1.py [scratch dir]      or: import test_dataset_p1; test_dataset_p1.run(dir)
"""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sense            # noqa: E402
import worlds as W      # noqa: E402
import targets as TG    # noqa: E402
import dataset as DS    # noqa: E402

DT = 0.02
CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def episode(T=200):
    """One quiet episode: all truths 0 (finite, no fall), tick_s = DT, clock k * DT in float32 like collect.py."""
    tr = np.zeros((T, len(TG.NAMES)), np.float32)
    tr[:, TG.INDEX["tick_s"]] = DT
    return tr, (np.arange(T) * DT).astype(np.float32)


def write_dir(d, eps, world_set=None, seed=0):
    """A fake collect folder from a list of truth arrays; world_set: {episode: {column: value}}."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    ws, rep = W.draw(len(eps), seed=seed)
    mat, names = W.to_matrix(ws)
    for e, cols in (world_set or {}).items():
        for k, v in cols.items():
            mat[e, names.index(k)] = v
    np.savez_compressed(d / "worlds.npz", worlds=mat, names=np.array(names))
    json.dump({"report": rep, "truth_names": TG.NAMES}, open(d / "collect.json", "w"))
    truth = np.concatenate(eps)
    N = len(truth)
    t = np.concatenate([np.arange(len(x)) * DT for x in eps]).astype(np.float32)
    epi = np.concatenate([np.full(len(x), i) for i, x in enumerate(eps)])
    fr = np.random.default_rng(seed).normal(size=(N, 60)).astype(np.float32)
    np.savez_compressed(d / "part_000.npz", seen=fr, clean=fr, sent=np.zeros((N, 16), np.float32), truth=truth,
                        t=t, epi=epi)
    json.dump({"episodes": [], "phys": [sense.PHYS]}, open(d / "part_000.json", "w"))
    return d


def copies(first, depth):
    return np.tile(first, (depth, 1))


# ----------------------------------------------------------------------------- (b) event tags
@check("event_tags: slip at tick 1 -> slip_seen from tick 1, at full rate and on the stride-4 rows")
def _(out):
    tr, t = episode()
    tr[1, TG.INDEX["slip_flag_RL"]] = 1.0                     # one tick only
    tr[7, TG.INDEX["saturated"]] = 1.0
    ev, names = DS.event_tags(tr, t)
    assert names == ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"], names
    assert ev.shape == (200, 4)
    assert ev[0, 1] == 0 and (ev[1:, 1] == 1).all(), ev[:5, 1]
    assert (ev[:7, 2] == 0).all() and (ev[7:, 2] == 1).all()
    assert np.allclose(ev[:, 0], np.arange(200) * DT, atol=1e-6)
    assert np.isnan(ev[:, 3]).all()                           # never falls
    d = write_dir(out / "ev", [tr, episode()[0]])
    data = DS.load([str(d)])
    b = DS.features(data, DS.FeatureConfig(stride=4, use_mask=False), ["vx"], {0}, fill=copies)
    assert b.event_names == names and b.events.shape == (50, 4)
    assert b.tick[:3].tolist() == [0, 4, 8] and b.events[0, 1] == 0 and b.events[1, 1] == 1   # the old path missed it
    s = DS.sequences(data, DS.FeatureConfig(use_mask=False), ["vx"], {0}, with_f12=False, score_stride=4)[0]
    assert s["events"].shape == (200, 4) and s["events"][1, 1] == 1 and (s["tick"] == np.arange(200)).all()
    return "slip_seen on from tick 1; stride-4 row at tick 4 sees it"


# ----------------------------------------------------------------------------- (d) fall heads
@check("fall_h05/h10: fall at 3.0 s -> 1 on 2.5-3.0 s, 0 earlier, NaN after; survivor censored at the end")
def _(out):
    tr, t = episode(200)
    tr[150:, TG.INDEX["fall"]] = 1.0                          # t = 3.00 s
    y = DS.labels(tr, ["fall_h05", "fall_h10"], t_ep=t)
    k = np.arange(200)
    assert (y[(k >= 125) & (k <= 150), 0] == 1).all(), y[120:130, 0]       # 2.50 .. 3.00 s
    assert (y[k < 125, 0] == 0).all() and (y[(k >= 100) & (k <= 150), 1] == 1).all() and (y[k < 100, 1] == 0).all()
    assert np.isnan(y[151:]).all()
    ev, _ = DS.event_tags(tr, t)
    assert abs(ev[0, 3] - 3.0) < 1e-5 and abs(ev[125, 3] - 0.5) < 1e-5
    y2 = DS.labels(tr, ["fall_h05"])                          # no clock given: from tick_s, same answer
    assert np.array_equal(y2, y[:, :1], equal_nan=True)
    tr, t = episode(200)                                      # survivor: last tick 3.98 s
    y = DS.labels(tr, ["fall_h05", "fall_h10"], t_ep=t)
    assert (y[t <= 3.48 + 1e-6, 0] == 0).all() and np.isnan(y[t > 3.48 + 1e-3, 0]).all()
    assert (y[t <= 2.98 + 1e-6, 1] == 0).all() and np.isnan(y[t > 2.98 + 1e-3, 1]).all()
    assert TG.KIND["fall_h05"] == TG.KIND["fall_h10"] == "bern" and TG.READER["fall_h05"] == "S5"
    return f"censored ticks h05 {int(np.isnan(y[:, 0]).sum())}, h10 {int(np.isnan(y[:, 1]).sum())}"


@check("blow-up (bad step without a fall flag) -> fall heads NaN, t_to_fall NaN")
def _(out):
    tr, t = episode(200)
    tr[80, TG.INDEX["vx"]] = 50.0                             # |v| > BLOWUP_MS
    y = DS.labels(tr, ["fall_h05", "fall_h10"], t_ep=t)
    assert np.isnan(y).all()
    assert np.isnan(DS.event_tags(tr, t)[0][:, 3]).all()
    tr[81:, TG.INDEX["vx"]] = np.nan
    assert np.isnan(DS.labels(tr, ["fall_h05"], t_ep=t)).all()
    return "all NaN"


# ----------------------------------------------------------------------------- (d) push_recent
@check("push_recent: push_dv 0 -> 0 (kicked start kept before 1 s); push_dv > 0 unchanged; through features()")
def _(out):
    tr, t = episode(200)
    on = (t >= 0.1) & (t < 0.7) | (t >= 2.0) & (t < 2.6)
    tr[:, TG.INDEX["push_recent"]] = on
    raw = DS.labels(tr, ["push_recent"])[:, 0]
    assert np.array_equal(raw, on.astype(np.float32))         # no world: raw truth (old behaviour)
    y0 = DS.labels(tr, ["push_recent"], t_ep=t, world={"push_dv": 0.0, "start": 0})[:, 0]
    assert (y0 == 0).all()
    yk = DS.labels(tr, ["push_recent"], t_ep=t, world={"push_dv": 0.0, "start": 3})[:, 0]
    assert np.array_equal(yk, ((t >= 0.1) & (t < 0.7)).astype(float))
    y1 = DS.labels(tr, ["push_recent"], t_ep=t, world={"push_dv": 1.2, "start": 0})[:, 0]
    assert np.array_equal(y1, on.astype(float))
    d = write_dir(out / "push", [tr, tr.copy(), tr.copy()], {0: {"push_dv": 0.0, "start": 0},
                                                             1: {"push_dv": 0.0, "start": 3},
                                                             2: {"push_dv": 1.5, "push_count": 2, "start": 0}})
    data = DS.load([str(d)])
    b = DS.features(data, DS.FeatureConfig(stride=1, use_mask=False), ["push_recent"], {0, 1, 2}, fill=copies)
    got = [b.Y[b.epi == e, 0].sum() for e in (0, 1, 2)]
    assert got == [0, ((t >= 0.1) & (t < 0.7)).sum(), on.sum()], got
    s = DS.sequences(data, DS.FeatureConfig(use_mask=False), ["push_recent"], {0}, with_f12=False)[0]
    assert s["y"].sum() == 0
    yl = DS.episode_labels(data, ["push_recent"])
    assert yl.shape == (600, 1) and yl[:200].sum() == 0 and yl[400:].sum() == on.sum()
    return f"positives per episode {got}"


# ----------------------------------------------------------------------------- (c) cache key
@check("cache_key: full-file hash (a byte past 1 MiB counts), LOADER_VERSION and cfg in the key")
def _(out):
    d = Path(out / "key")
    d.mkdir(parents=True, exist_ok=True)
    json.dump({"truth_names": TG.NAMES}, open(d / "collect.json", "w"))
    big = np.random.default_rng(0).integers(0, 255, 3 << 20, dtype=np.uint8)
    np.savez(d / "part_000.npz", blob=big)                    # uncompressed, ~3 MiB
    json.dump({"phys": []}, open(d / "part_000.json", "w"))
    p = d / "part_000.npz"
    assert p.stat().st_size > (2 << 20)
    k0 = DS.cache_key([str(d)], {"a": 1, "b": [1, 2]})
    assert k0 == DS.cache_key([str(d)], {"b": [1, 2], "a": 1}) and len(k0) == 64
    assert k0 != DS.cache_key([str(d)], {"a": 2, "b": [1, 2]})
    raw = bytearray(p.read_bytes())
    head = bytes(raw[:1 << 20])
    pos = (1 << 20) + 12345
    raw[pos] ^= 0xFF
    st = p.stat()
    p.write_bytes(bytes(raw))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))    # coarse-clock filesystems: force a new mtime
    assert bytes(p.read_bytes()[:1 << 20]) == head            # the old 1 MiB digest would not see this
    k1 = DS.cache_key([str(d)], {"a": 1, "b": [1, 2]})
    assert k1 != k0
    old = DS.LOADER_VERSION
    try:
        DS.LOADER_VERSION = old + "-x"
        assert DS.cache_key([str(d)], {"a": 1, "b": [1, 2]}) != k1
    finally:
        DS.LOADER_VERSION = old
    assert DS.cache_key([str(d)], {"a": 1, "b": [1, 2]}) == k1
    s1 = d / "part_000.json"
    json.dump({"phys": [1]}, open(s1, "w"))                   # a sidecar is part of the key too
    os.utime(s1, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    assert DS.cache_key([str(d)], {"a": 1, "b": [1, 2]}) != k1
    e = write_dir(out / "key_load", [episode()[0]])
    assert DS.load([str(e)]).digest == DS.cache_key([str(e)])[:16]
    return f"k0 {k0[:12]}, after byte {pos}: {k1[:12]}"


# ----------------------------------------------------------------------------- (e) floors, old signatures
@check("targets: SIGMA_FLOOR > 0 for every gauss head; recorded columns unchanged; old signatures still work")
def _(out):
    gauss = [n for n, k in TG.KIND.items() if k == "gauss"]
    assert set(TG.SIGMA_FLOOR) == set(gauss), set(TG.SIGMA_FLOOR) ^ set(gauss)
    assert all(v > 0 for v in TG.SIGMA_FLOOR.values())
    assert len(TG.NAMES) == 67 and not set(TG.FALL_HEADS) & set(TG.INDEX)
    tr, t = episode(50)
    y = DS.labels(tr, ["vx", "grip", "push_recent"], {"grip": "M1"})            # old call
    assert y.shape == (50, 3)
    b = DS.Bundle(X=np.zeros((2, 0)), Y=np.zeros((2, 1)), nxt=np.zeros((2, 38)), act=np.zeros((2, 16)),
                  has_nxt=np.ones(2, bool), epi=np.zeros(2), t=np.zeros(2), events=np.zeros((2, 3)),
                  guesses=["vx"], kinds=["gauss"], layer_cols={})                 # train.py's _seq_bundle call
    assert b.event_names is None and b.tick is None
    return f"{len(gauss)} gauss floors"


def run(out=None):
    """Run every check; returns [(name, "pass" | "FAIL", note)]."""
    out = Path(out) if out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn(out) or ""))
        except Exception as e:                     # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
    return res


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
