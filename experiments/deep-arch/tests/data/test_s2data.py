"""Data (build contract A): split, pack, clean, analysis on a synthetic multi-folder dataset in the real on-disk format
(collect.json, worlds.npz, part_XXX.npz + part_XXX.json, as collect.py writes them). Tiny, no simulator, no training.

The fixture: 3 folders x 14 requested worlds, 4 drivers (round robin), T = 60 ticks, 2 parts per folder (the second
with its episodes' rows interleaved, as several workers would not write them, so the loaders must sort). Planted:
falls (driver drvA, drvC), blow-ups, one dropped episode (json error, no frames), one missing world (no json, no frames),
one world seed shared by two folders, one copied 50-tick prefix, one folder with an older truth list (no vx_com,
vy_com), zero-force pushes. After the split: one payload label off by 0.5 kg and one NaN frame before the cut.

usage: python -m tests.data.test_s2data [scratch dir]      or: from tests.data import test_s2data; test_s2data.run(dir)
"""

import builtins
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from deep.data import analysis
from deep.data import cleaning
from deep.data import episodes, labels
from deep.data import pack
from deep.data import split
from deep.s0.sampler import WorldSampler, WorldSamplerConfig, worlds_to_matrix
from deep.s1.physics_channels import PhysicsCalibration
from deep.s2 import targets  # noqa: E402

T = 60
N_W = 14
DRIVERS = ["drvA", "drvB", "drvC", "drvD"]
FAMILY = {"drvA": "f1", "drvB": "f1", "drvC": "f2", "drvD": "f3"}
OLD_NAMES = [n for n in targets.RECORDED_HEAD_NAMES if n not in ("vx_com", "vy_com")]
CHECKS = []
FIX = {}  # built once per run(): paths, plan, split, pack


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


# ----------------------------------------------------------------------------- the fixture
def _period(w):
    """Hand version of collect.py: policy_dt = 0.02 (1 + loop_rate), loop_rate nominal (0) when errors_on is off."""
    return 0.02 * (1 + (w["loop_rate"] if w["errors_on"] > 0.5 else 0.0))


def _truth(w, rng, kind, at):
    """(T, 67) truths of one episode written by the collect.py rules, by hand: world labels, clock, signs."""
    p = _period(w)
    tr = np.zeros((T, len(targets.RECORDED_HEAD_NAMES)))
    c = targets.RECORDED_COLUMN_BY_NAME
    tr[:, c["vx"]] = rng.normal(1.0, 0.3, T)
    tr[:, c["vy"]] = rng.normal(0, 0.1, T)
    tr[:, c["height"]] = 0.3 + rng.normal(0, 0.01, T)
    tr[:, c["payload"]] = w["payload_kg"]
    tr[:, c["payload_z"]] = w["payload_z"] if w["payload_kg"] > 0 else 0.0
    tr[:, c["motor"]] = w["kt"] * w["voltage"]
    tr[:, c["battery_r"]] = w["battery_r"]
    tr[:, c["air_drag"]] = w["air_cda"]
    tr[:, c["rolling"]] = w["surf_c_r"]
    tr[:, c["stickiness"]] = w["surf_stick_n"]
    tr[:, c["grip"]] = w["surf_mu"]
    tr[:, c["tick_s"]] = p
    tr[:, c["cmd_delay_ms"]] = w["cmd_delay_ms"] + w["jitter_ms"] / 2  # delays_always: as drawn
    tr[:, c["obs_delay_ms"]] = 1000 * round(w["obs_delay_ms"] / 1000 / p) * p
    for l in targets.WHEEL_NAMES:  # signs: payload up, grip and motor down
        tr[:, c[f"use_{l}_calf"]] = 0.1 + 0.03 * w["payload_kg"] + rng.normal(0, 0.01, T)
        tr[:, c[f"slip_flag_{l}"]] = rng.random(T) < np.clip(0.9 - 0.6 * w["surf_mu"], 0.02, 0.9)
        tr[:, c[f"contact_{l}"]] = 1.0
    tr[:, c["saturated"]] = rng.random(T) < np.clip(1.5 - 1.3 * w["kt"] * w["voltage"], 0.02, 0.9)
    tr[:, c["event_slip"]] = tr[:, [c[f"slip_flag_{l}"] for l in targets.WHEEL_NAMES]].max(1)
    if w["push_count"] > 0:  # collect.py labels pushes even at dv 0
        tr[20:30, c["push_recent"]] = 1.0
    if w["start"] == 3:
        tr[5:35, c["push_recent"]] = 1.0  # t 0.1-0.7 s
    if kind == "fall":
        tr[at:, c["fall"]] = 1.0
    if kind == "blowup":
        tr[at:, c["vx"]] = 1e3
    return tr.astype(np.float32), (np.arange(T) * p).astype(np.float32), p


def _plan(fi, i):
    """(kind, tick) of episode i in folder fi: falls for drvA / drvC, two blow-ups, the rest ends by time."""
    drv = i % 4
    if drv == 0 and i % 8 == 0:
        return "fall", 25 + i
    if drv == 2:
        return "fall", 40
    if (fi, i) in ((0, 3), (1, 7)):
        return "blowup", 30
    return "none", None


def write_folder(d, fi, seed, old=False, dup_seed=None, copy_prefix=None):
    """One collect folder. dup_seed: (episode, seed) to reuse; copy_prefix: (episode, seen, clean, sent) to copy."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    sampler = WorldSampler(WorldSamplerConfig(driver_count=4))
    worlds, rep = sampler.draw_many(N_W, seed=seed)
    mat, names = worlds_to_matrix(worlds)
    np.savez_compressed(d / "worlds.npz", worlds=mat, names=np.array(names))
    tn = OLD_NAMES if old else targets.RECORDED_HEAD_NAMES
    json.dump(
        {
            "report": rep,
            "truth_names": tn,
            "drivers": [f"/x/drivers/{n}" for n in DRIVERS],
            "args": {
                "seed": seed,
                "episodes": N_W,
                "duration": T * 0.02,
                "cmd_mode": "independent",
                "budget": 4,
                "delays_always": True,
                "actuator": "sim",
            },
        },
        open(d / "collect.json", "w"),
    )
    rng = np.random.default_rng(seed)
    plan, keep_eps = {}, {}
    for pi, eps in enumerate((range(0, 7), range(7, N_W))):
        rows, info = [], []
        for i in eps:
            w = dict(zip(names, mat[i]))
            sd = int(worlds[i]["seed"]) if not (dup_seed and dup_seed[0] == i) else int(dup_seed[1])
            if (fi, i) == (1, 5):  # dropped: json error, no frames
                info.append(
                    {
                        "episode": i,
                        "seed": sd,
                        "error": "EpisodeTimeout: episode ran past --episode-timeout",
                    }
                )
                continue
            if (fi, i) == (2, 9):  # missing: nothing at all
                continue
            kind, at = _plan(fi, i)
            tr, t, p = _truth(w, rng, kind, at)
            seen = rng.normal(size=(T, 60)).astype(np.float32)
            clean = seen + rng.normal(0, 0.01, (T, 60)).astype(np.float32)
            sent = rng.normal(size=(T, 16)).astype(np.float32)
            if copy_prefix and copy_prefix[0] == i:
                seen[:50], clean[:50], sent[:50] = (
                    copy_prefix[1][:50],
                    copy_prefix[2][:50],
                    copy_prefix[3][:50],
                )
            keep_eps[i] = (seen, clean, sent)
            info.append({"episode": i, "seed": sd, "period_s": p, "ticks": T, "ticks_expected": T})
            plan[f"{d.name}/part_{pi:03d}/{i}"] = (kind, at, i % 4)
            if old:
                tr = tr[:, [targets.RECORDED_COLUMN_BY_NAME[n] for n in OLD_NAMES]]
            rows.append(
                dict(seen=seen, clean=clean, sent=sent, truth=tr, t=t, epi=np.full(T, i, np.int64))
            )
        cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        if pi == 1:  # interleaved rows, per-episode order kept
            o = np.lexsort((cat["epi"], np.tile(np.arange(T), len(rows))))
            cat = {k: v[o] for k, v in cat.items()}
        np.savez_compressed(d / f"part_{pi:03d}.npz", **cat)
        json.dump(
            {
                "episodes": info,
                "phys": [PhysicsCalibration().to_dict() for _ in DRIVERS],
                "driver_ranges": [[[-2, -1.5, -2], [8, 1.5, 2]] for _ in DRIVERS],
            },
            open(d / f"part_{pi:03d}.json", "w"),
        )
    return d, plan, keep_eps, [int(world["seed"]) for world in worlds]


def build(out, *, planted=True):
    """The three folders, the split and the pack (once per run)."""
    if FIX.get("out") == out and FIX["planted"] == planted:
        return FIX
    root = out / "data"
    if root.exists():
        shutil.rmtree(root)  # our own scratch fixture only
    a, plan_a, eps_a, seeds_a = write_folder(root / "c_alpha", 0, 11)
    b, plan_b, _, _ = write_folder(
        root / "c_beta", 1, 12, old=True, dup_seed=(4, seeds_a[0]) if planted else None
    )
    c, plan_c, _, _ = write_folder(
        root / "c_gamma", 2, 13, copy_prefix=(6,) + eps_a[1] if planted else None
    )
    dirs = [str(a), str(b), str(c)]
    plan = {**plan_a, **plan_b, **plan_c}
    sp_path = out / "split.json"
    split.make_split(dirs, sp_path, gait_family=FAMILY)
    sp = split.load_split(sp_path)
    main = {k for k in plan if split.set_of(sp, k) in split.SETS}
    # planted after the split (labels and frames only: the split's fingerprints cover collect.json and worlds.npz)
    pay = nan_key = None
    if planted:
        pay = sorted(k for k in main if plan[k][0] == "none" and k.startswith("c_alpha/part_000"))[
            0
        ]
        nan_key = sorted(k for k in main if plan[k][0] == "none" and k != pay)[0]
        for key, what in ((pay, "payload"), (nan_key, "nan")):
            folder, part, idx = key.split("/")
            p = root / folder / f"{part}.npz"
            z = dict(np.load(p))
            rows = np.flatnonzero(z["epi"] == int(idx))
            rows = rows[np.argsort(z["t"][rows])]
            if what == "payload":
                col = (targets.RECORDED_HEAD_NAMES if folder != "c_beta" else OLD_NAMES).index(
                    "payload"
                )
                z["truth"][rows, col] += 0.5
            else:
                z["seen"][rows[5], 7] = np.nan
            np.savez_compressed(p, **z)
    pk = out / "pack"
    if pk.exists():
        shutil.rmtree(pk)
    man = pack.PackWriter(dirs, sp_path, pk).write()
    FIX.clear()
    FIX.update(
        out=out,
        dirs=dirs,
        plan=plan,
        split=sp_path,
        sp=sp,
        pack=pk,
        man=man,
        pay=pay,
        nan_key=nan_key,
        main=main,
        root=root,
        planted=planted,
    )
    return FIX


def keys_in(sp, plan, sets):
    return {k for k in plan if split.set_of(sp, k) in sets}


# ----------------------------------------------------------------------------- split
@check("split: keys and sets stable under folder reorder and a move to another parent")
def _(out):
    f = build(out)
    sp1 = split.make_split(f["dirs"][::-1], out / "split_rev.json", gait_family=FAMILY)
    moved = out / "moved"
    if moved.exists():
        shutil.rmtree(moved)
    for d in f["dirs"]:
        shutil.copytree(d, moved / Path(d).name)
    sp2 = split.make_split(
        [str(moved / Path(d).name) for d in f["dirs"]],
        out / "split_mv.json",
        gait_family=FAMILY,
    )
    sp0 = json.load(open(f["split"]))
    assert sp1["split_hash"] == sp0["split_hash"] == sp2["split_hash"], (
        sp0["split_hash"],
        sp1["split_hash"],
    )
    assert sp1["sets"] == sp0["sets"]
    keys = {k for s in sp0["sets"].values() for k in s}
    assert keys <= set(f["plan"]) and all(k.count("/") == 2 for k in keys)
    other = split.make_split(
        f["dirs"], out / "split_s1.json", gait_family=FAMILY, options=split.SplitOptions(seed=1)
    )
    assert other["split_hash"] != sp0["split_hash"], "the split seed changes nothing"
    return f"{len(f['plan'])} saved episodes, hash {sp0['split_hash'][:12]}, same in reversed order and after a move"


@check(
    "split: no world seed or world group across sets (test through its hashes); the shared seed stays together"
)
def _(out):
    f = build(out)
    sp = f["sp"]
    recs, _ = split.scan(f["dirs"])
    assert split.check_split(sp, recs) == [], split.check_split(sp, recs)
    by_seed = {}
    for r in recs:
        by_seed.setdefault(r["seed"], set()).add(split.set_of(sp, r["key"]))
    assert all(len(s) == 1 for s in by_seed.values()), {
        k: v for k, v in by_seed.items() if len(v) > 1
    }
    shared = [s for s, v in by_seed.items() if sum(r["seed"] == s for r in recs) == 2]
    assert len(shared) == 1, shared
    # a planted fault: move one key of the shared pair to another set -> check_split must see it
    pair = [r["key"] for r in recs if r["seed"] == shared[0]]
    s0 = split.set_of(sp, pair[0])
    bad = json.loads(
        json.dumps(
            {k: v for k, v in sp.items() if k not in ("set_of", "test_hashes")}, default=list
        )
    )
    other = [s for s in ("train", "val_fit", "val_score") if s != s0][0]
    if s0 != "test":  # a test key cannot be removed from its hashes: add it instead
        bad["sets"][s0].remove(pair[0])
    bad["sets"][other].append(pair[0])
    bad["set_of"] = {k: s for s, ks in bad["sets"].items() for k in ks}
    bad["test_hashes"] = set(bad["test"]["sha256"])
    assert any(
        "crosses sets" in p for p in split.check_split(bad, recs)
    ), "a moved key was not caught"
    return f"{len(by_seed)} seeds, shared pair in {s0}"


@check(
    "split: held-out driver by the rule (median fall rate in a family with >= 2 drivers), absent from train"
)
def _(out):
    f = build(out)
    sp, plan = f["sp"], f["plan"]
    rate = {}
    for k, (kind, _, dv) in plan.items():
        n, fl = rate.get(DRIVERS[dv], (0, 0))
        rate[DRIVERS[dv]] = (n + 1, fl + (kind == "fall"))
    cand = sorted(
        (rate[d][1] / rate[d][0], d) for d in ("drvA", "drvB")
    )  # family f1 only has 2 drivers
    assert sp["heldout_driver"] == cand[0][1] == "drvB", (sp["heldout_driver"], cand)
    held = {k for k, v in plan.items() if DRIVERS[v[2]] == "drvB"}
    assert set(sp["sets"]["val_heldout"]) == held
    for s in ("train", "val_fit", "val_score"):
        assert not held & set(sp["sets"][s]), s
    fam = {FAMILY[DRIVERS[plan[k][2]]] for k in sp["sets"]["train"]}
    assert fam == {"f1", "f2", "f3"}, fam
    try:
        split.make_split(
            f["dirs"],
            out / "split_bad.json",
            gait_family=FAMILY,
            options=split.SplitOptions(heldout="drvC"),
        )
    except ValueError as e:
        assert "removes gait family" in str(e)
    else:
        raise AssertionError("holding out the only f2 driver was accepted")
    return f"held out {sp['heldout_driver']} ({len(held)} episodes); fall rates {rate}"


@check(
    "split: test keys stored only as SHA-256 (split.json, pack and sealed shard hold no test key text)"
)
def _(out):
    f = build(out)
    sp = f["sp"]
    test = keys_in(sp, f["plan"], ("test",))
    assert test and sp["test"]["n"] == len(test)
    assert {split.key_hash(k) for k in test} == sp["test_hashes"]
    files = [f["split"]] + [p for p in Path(f["pack"]).rglob("*") if p.is_file()]
    for p in files:
        blob = open(p, "rb").read()
        for k in test:
            assert (
                k.encode() not in blob and k.encode("utf-32-le") not in blob
            ), f"test key {k} in {p}"
    sealed = np.load(Path(f["pack"]) / pack.SEALED / "epi_key_sha256.npy")
    assert set(map(str, sealed)) == sp["test_hashes"]
    return f"{len(test)} test keys, none in {len(files)} files"


# ----------------------------------------------------------------------------- pack
@check(
    "pack: arrays, dtypes and rows equal the part files; events and derived labels as dataset; old truth -> NaN"
)
def _(out):
    f = build(out)
    v = pack.open_packed(f["pack"])
    man = f["man"]
    main = f["main"]
    assert len(v) == len(main) == man["episodes"] and v.row_count == T * len(main)
    for k, (shape, dt) in pack.ROWS.items():
        assert v.arrays[k].dtype == dt and v.arrays[k].shape == (v.row_count,) + shape, k
    assert v.arrays["epi_offsets"].dtype == np.int64 and v.arrays["truth"].shape[1] == 67
    by_key = {v.keys[e]: e for e in v.episode_indices}
    assert set(by_key) == main
    n_chk = 0
    for key in sorted(main)[::3]:
        folder, part, idx = key.split("/")
        z = np.load(f["root"] / folder / f"{part}.npz")
        rows = np.flatnonzero(z["epi"] == int(idx))
        rows = rows[np.argsort(z["t"][rows])]
        ep = v.episode(by_key[key])
        assert np.array_equal(ep["seen"], z["seen"][rows], equal_nan=True)
        assert np.array_equal(ep["act"], z["sent"][rows]) and np.array_equal(ep["t"], z["t"][rows])
        assert np.array_equal(ep["tick"], np.arange(T))
        tn = OLD_NAMES if folder == "c_beta" else targets.RECORDED_HEAD_NAMES
        for n in ("vx", "payload", "push_recent", "fall"):
            assert np.array_equal(
                ep["truth"][:, targets.RECORDED_COLUMN_BY_NAME[n]], z["truth"][rows, tn.index(n)]
            ), n
        if folder == "c_beta":
            assert np.isnan(ep["truth"][:, targets.RECORDED_COLUMN_BY_NAME["vx_com"]]).all()
        tr = z["truth"][rows]
        if folder == "c_beta":
            full = np.full((T, 67), np.nan, np.float32)
            full[:, [targets.RECORDED_COLUMN_BY_NAME[n] for n in OLD_NAMES]] = tr
            tr = full
        ev, _ = labels.event_tags(tr, z["t"][rows])
        assert np.allclose(ep["events"], ev, equal_nan=True)
        w = dict(
            zip(
                json.load(open(Path(f["pack"]) / "manifest.json"))["world_names"],
                v.arrays["world"][by_key[key]],
            )
        )
        y = labels.labels(tr, ["fall_h05", "fall_h10", "push_recent"], time_s=z["t"][rows], world=w)
        assert np.allclose(ep["derived"], y, equal_nan=True)
        assert ep["driver"] == DRIVERS[f["plan"][key][2]] and ep["set"] == split.set_of(
            f["sp"], key
        )
        n_chk += 1
    # zero-force pushes are relabelled
    zero = [
        e
        for e in v.episode_indices
        if v.world(e)["push_count"] > 0 and v.world(e)["push_dv"] == 0 and v.world(e)["start"] != 3
    ]
    for e in zero:
        assert not (v.episode(e)["derived"][:, 2] > 0.5).any()
    data = v.to_data()
    assert len(data.epi) == v.row_count and set(np.unique(data.epi)) == set(
        v.episode_indices.tolist()
    )
    return f"{n_chk} episodes compared row by row; {len(zero)} zero-force push episodes relabelled"


@check(
    "pack: manifest SHA-256 per file; a changed byte is caught; a second pack call verifies, never overwrites"
)
def _(out):
    f = build(out)
    man = json.load(open(Path(f["pack"]) / "manifest.json"))
    for k, ff in man["files"].items():
        h = hashlib.sha256(open(Path(f["pack"]) / ff["file"], "rb").read()).hexdigest()
        assert h == ff["sha256"], k
    assert (
        man["loader_version"] == episodes.LOADER_VERSION
        and man["split_hash"] == f["sp"]["split_hash"]
    )
    sm = Path(f["pack"]) / pack.SEALED / "manifest.json"
    assert man["sealed"]["manifest_sha256"] == hashlib.sha256(open(sm, "rb").read()).hexdigest()
    again = pack.PackWriter(f["dirs"], f["split"], f["pack"]).write()
    assert again == man
    cp = out / "pack_tamper"
    if cp.exists():
        shutil.rmtree(cp)
    shutil.copytree(f["pack"], cp)
    p = cp / "truth.npy"
    b = bytearray(open(p, "rb").read())
    b[-3] ^= 0xFF
    open(p, "wb").write(bytes(b))
    episodes._file_hashes.clear()
    try:
        pack.open_packed(cp)
    except ValueError as e:
        assert "truth.npy" in str(e)
    else:
        raise AssertionError("a changed byte in truth.npy was not caught")
    pack.open_packed(cp, verify_hashes=False)  # mapping still works without the check
    return f"{len(man['files'])} files hashed; tamper caught"


@check(
    "open_packed: never opens or lists test_sealed (patched open), refuses 'test', works with the folder locked"
)
def _(out):
    f = build(out)
    sealed = str((Path(f["pack"]) / pack.SEALED).resolve())
    touched = []
    real = dict(
        open=builtins.open,
        io_open=io.open,
        os_open=os.open,
        listdir=os.listdir,
        scandir=os.scandir,
        load=np.load,
    )

    def spy(fn):
        def wrap(p, *a, **k):
            try:
                s = (
                    str(Path(os.fspath(p)).resolve())
                    if isinstance(p, (str, bytes, os.PathLike))
                    else ""
                )
            except TypeError:
                s = ""
            if s.startswith(sealed):
                touched.append((fn.__name__, s))
            return fn(p, *a, **k)

        return wrap

    episodes._file_hashes.clear()
    builtins.open, io.open, os.open = spy(real["open"]), spy(real["io_open"]), spy(real["os_open"])
    os.listdir, os.scandir, np.load = spy(real["listdir"]), spy(real["scandir"]), spy(real["load"])
    try:
        v = pack.open_packed(f["pack"])
        for ep in v.episodes():
            pass
        v.rows("seen")
        v.to_data()
        cleaning.packed_checks(v)
        analysis.summary(v, heads=["vx", "payload", "fall_h05"], mi_rows=2000)
    finally:
        builtins.open, io.open, os.open = real["open"], real["io_open"], real["os_open"]
        os.listdir, os.scandir, np.load = real["listdir"], real["scandir"], real["load"]
    assert not touched, touched[:5]
    for bad in (("test",), ("train", "test"), "test"):
        try:
            pack.open_packed(f["pack"], bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"open_packed accepted {bad}")
    if os.geteuid() != 0:
        os.chmod(sealed, 0)
        try:
            episodes._file_hashes.clear()
            v = pack.open_packed(f["pack"], ("train",))
            assert len(v) == len(keys_in(f["sp"], f["plan"], ("train",)))
        finally:
            os.chmod(sealed, 0o755)
    return "0 opens under test_sealed while opening, iterating, checking and analysing"


# ----------------------------------------------------------------------------- clean: raw
@check(
    "clean raw (DRAW): L2.1 finds exactly the shared seed; N2 counts; N3 finds the copied prefix; L2.4; rebuild"
)
def _(out):
    f = build(out)
    res = cleaning.checks(f["dirs"], split_json=f["split"])
    l21 = res["L2.1"]
    assert (
        l21["status"] == "FAIL"
        and l21["n_problems"] == 1
        and "duplicate world" in l21["problems"][0]
    ), l21
    assert l21["missing_truth_columns"] == {"c_beta": ["vx_com", "vy_com"]}
    n2 = res["N2"]
    n_blow = sum(v[0] == "blowup" for v in f["plan"].values())
    assert n2["requested"] == 3 * N_W
    assert n2["outcomes"] == {
        "usable": 3 * N_W - 2 - n_blow,
        "blowup": n_blow,
        "dropped": 1,
        "missing": 1,
    }, n2
    assert n2["per_folder"]["c_beta"]["dropped"] == 1 and n2["drop_reasons"] == {
        "EpisodeTimeout": 1
    }
    assert sum(c["n"] for c in n2["cells"].values()) == 3 * N_W
    assert n2["status"] == ("warn" if n2["reported_apart"] else "pass")
    n3 = res["N3"]
    assert n3["n_groups"] == 1, n3
    s = {split.set_of(f["sp"], k) for k in ("c_alpha/part_000/1", "c_gamma/part_000/6")} - {
        "excluded"
    }
    assert n3["status"] == ("FAIL" if len(s) > 1 else "warn"), (n3, s)
    l24 = res["L2.4"]
    assert (
        l24["frames_nonfinite_rows"] == 1
        and l24["episodes_with_nonfinite_frames"] == 1
        and l24["status"] == "FAIL"
    )
    assert abs(l24["label_nan_share"]["vx_com"] - 13 / 40) < 0.2  # the old folder's rows
    assert res["split_rebuild"]["status"] == "pass", res["split_rebuild"]
    # a part without its json is an L2.1 problem
    bad = out / "data_nojson"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(f["dirs"][0], bad / "c_alpha")
    os.remove(bad / "c_alpha" / "part_001.json")
    r2 = cleaning.raw_checks([str(bad / "c_alpha")])
    assert any("no json" in p for p in r2["L2.1"]["problems"]), r2["L2.1"]
    return (
        f"N2 {n2['outcomes']}, {len(n2['reported_apart'])} cells apart; N3 copy in sets {sorted(s)}; "
        f"L2.1 {l21['problems'][0][:60]}"
    )


# ----------------------------------------------------------------------------- clean: packed
@check(
    "clean packed (D1): L2.2 catches the payload plant only; clocks, tags, signs pass; filter counts exact; masks"
)
def _(out):
    f = build(out)
    res = cleaning.checks(f["pack"])
    l22 = res["L2.2"]
    assert l22["failed"] == ["payload"], l22["failed"]
    assert l22["labels"]["payload"]["bad"] == 1 and l22["labels"]["payload"]["worst"] == f["pay"]
    assert abs(l22["labels"]["payload"]["max_err"] - 0.5) < 1e-4
    for lab in ("motor", "grip", "tick_s", "cmd_delay_ms", "obs_delay_ms", "rolling", "stickiness"):
        assert l22["labels"][lab]["bad"] == 0 and l22["labels"][lab]["episodes"] == len(
            f["main"]
        ), lab
    assert res["clocks"]["status"] == "pass", res["clocks"]
    assert res["L2.5"]["status"] == "pass", res["L2.5"]
    assert res["L2.6"]["status"] == "pass", res["L2.6"]
    assert res["L2.4"]["frames_nonfinite_rows"] == 1 and res["L2.4"]["status"] == "FAIL"
    assert (
        res["L2.3"]["icc"]["payload"]["icc"] > 0.999
        and "payload" not in res["L2.3"]["moving_constants"]
    )
    # filters: exact counts from the plan
    plan, sp = f["plan"], f["sp"]
    main = f["main"]
    cut = sum(T - plan[k][1] for k in main if plan[k][0] != "none")
    blow = [k for k in main if plan[k][0] == "blowup"]
    blow_train = [k for k in blow if split.set_of(sp, k) == "train"]
    fc = res["filters"]
    assert fc["rows_view"] == T * len(main) and fc["rows_cut"] == cut, fc
    assert fc["rows_nonfinite_masked"] == 1 and fc["rows_ok"] == T * len(main) - cut - 1, fc
    assert fc["episodes_blowup"] == len(blow) and fc["episodes_blowup_train"] == len(blow_train), fc
    train = [k for k in main if split.set_of(sp, k) == "train"]
    want_train_rows = sum(
        (plan[k][1] if plan[k][0] != "none" else T) for k in train if plan[k][0] != "blowup"
    ) - (1 if f["nan_key"] in train else 0)
    assert fc["train_rows"] == want_train_rows and fc["train_episodes_kept"] == len(train) - len(
        blow_train
    ), fc
    masked = {m["head"]: m for m in res["masks"]}
    assert masked["payload"]["check"] == "L2.2" and masked["payload"]["scope"] == "HEAD"
    assert "vx" not in masked and "motor" not in masked
    assert masked["vz"]["check"] == "train_rows"  # all zeros in the fixture
    assert cleaning.verdict(res) == "FAIL"
    od = cleaning.write(res, out / "d1")
    fz = np.load(od / "filters.npz")
    assert fz["train_rows"].sum() == fc["train_rows"]
    assert json.load(open(od / "masks.json")) == res["masks"]
    # expected push counts over all world rows
    pc = res["L2.7"]["push_counts_all_worlds"]
    r2 = cleaning.packed_checks(
        f["pack"], expect_push=(pc["push_count_gt0_dv_gt0"], pc["kicked_start"])
    )
    r3 = cleaning.packed_checks(
        f["pack"], expect_push=(pc["push_count_gt0_dv_gt0"] + 1, pc["kicked_start"])
    )
    assert r2["L2.7"]["status"] in ("pass", "warn") and r3["L2.7"]["status"] == "FAIL"
    return (
        f"rows cut {cut}, masked 1, blow-ups {len(blow)} ({len(blow_train)} in train), "
        f"{len(res['masks'])} head masks; push counts {pc}"
    )


@check("clean: physical-sign rule (right sign passes, wrong sign FAILs, too few episodes warn)")
def _(out):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 20, 60)
    assert cleaning.sign_check(x, 0.03 * x + rng.normal(0, 0.05, 60), +1)["status"] == "pass"
    assert cleaning.sign_check(x, -0.03 * x + rng.normal(0, 0.05, 60), +1)["status"] == "FAIL"
    assert cleaning.sign_check(x[:5], x[:5], +1)["status"] == "warn"
    assert cleaning.sign_check(x, np.zeros(60), +1)["status"] == "warn"
    return "3 cases"


@check("clean: a clock 2 ms off and a tag that goes back are caught")
def _(out):
    f = build(out)
    cp = out / "pack_clock"
    if cp.exists():
        shutil.rmtree(cp)
    shutil.copytree(f["pack"], cp)
    t = np.load(cp / "t.npy", mmap_mode="r+")
    t[10] += 0.002
    t.flush()
    ev = np.load(cp / "events.npy", mmap_mode="r+")
    k = int(np.flatnonzero(ev[:, 1] == 1)[3])
    ev[k, 1] = 0.0
    ev.flush()
    del t, ev
    res = cleaning.packed_checks(cp, verify_hashes=False)
    assert res["clocks"]["status"] == "FAIL" and res["clocks"]["max_t_vs_tick"] > 1.5e-3, res[
        "clocks"
    ]
    assert res["L2.5"]["status"] == "FAIL" and res["L2.5"]["mismatch_events"] >= 1, res["L2.5"]
    return f"t error {res['clocks']['max_t_vs_tick'] * 1000:.2f} ms; tag mismatch rows {res['L2.5']['mismatch_events']}"


# ----------------------------------------------------------------------------- analysis
@check(
    "analysis: tau of AR(1), ICC, entropy, MI known answers; coverage of 2,000 draws; summary on the pack"
)
def _(out):
    rng = np.random.default_rng(1)
    phi = np.exp(-1 / 7)  # acf(5) = 0.49, acf(10) = 0.24 -> tau = 10 steps
    acf = analysis.ACF(3)
    for _ in range(40):
        x = np.zeros(600)
        for i in range(1, 600):
            x[i] = phi * x[i - 1] + rng.normal()
        acf.add(np.stack([x, np.full(600, 2.0), rng.normal(size=600)], 1))
    a, tau = acf.result()
    assert tau == [10.0, None, 1.0], tau
    epi = np.repeat(np.arange(50), 20)
    assert analysis.icc(np.repeat(rng.normal(size=50), 20), epi)["icc"] > 0.999
    assert analysis.icc(rng.normal(size=1000), epi)["icc"] < 0.15
    assert (
        analysis.entropy_ratio(rng.uniform(size=20000), 20, 0, 1) > 0.995
        and analysis.entropy_ratio(np.ones(10)) == 0.0
    )
    x = rng.normal(size=20000)
    assert analysis.mutual_info(x, rng.normal(size=20000)) < 0.01
    assert abs(analysis.mutual_info(x, x) - np.log(16)) < 0.05
    assert (
        abs(analysis.mutual_info(x, (x > 0).astype(float), is_second_discrete=True) - np.log(2))
        < 0.01
    )
    worlds, _ = WorldSampler().draw_many(2000, seed=4)
    mat, names = worlds_to_matrix(worlds)
    cov = analysis.coverage(mat, names)
    assert cov["mu"]["empty_bins"] == 0 and cov["mu"]["entropy_ratio"] > 0.98, cov[
        "mu"
    ]  # (rejection thins low mu)
    j = names.index("payload_x")
    off = np.abs(mat[:, j]) > 1e-9
    mat[off, j] = np.abs(mat[off, j])  # a planted gap: no off-nominal value below the nominal 0
    gap = analysis.coverage(mat, names)["payload_x"]
    assert gap["empty_bins"] == 10 and gap["ks"] > gap["ks_crit"], gap
    f = build(out)
    v = pack.open_packed(f["pack"], ("train", "val_fit"))
    s = analysis.summary(v, heads=["vx", "payload", "contact_FL", "fall_h05"], mi_rows=5000)
    assert s["labels"]["payload"]["icc"] > 0.999 and s["labels"]["payload"]["tau_steps"] is None
    assert s["mi_rows"] > 0 and set(s["mi_top"]) == {"vx", "payload", "contact_FL", "fall_h05"}
    json.dumps(analysis.round_report(s))
    return f"tau {tau}; MI(x;x) {analysis.mutual_info(x, x):.3f} vs ln 16 {np.log(16):.3f}; summary rows {s['rows']}"


# ----------------------------------------------------------------------------- command-line workflow
def _cli(module, dirs, *args, env=None, expected=0):
    cmd = [sys.executable, "-m", f"deep.data.{module}", "--dirs", ",".join(dirs), *map(str, args)]
    run = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert run.returncode == expected, (cmd, run.stdout, run.stderr)
    return json.loads(run.stdout) if run.stdout else None


@check("split CLI: writes the same split from raw collect folders and refuses an existing output")
def _(out):
    cli_dir = Path(tempfile.mkdtemp(prefix="cli-", dir=out))
    f = build(out / "cli-fixture", planted=False)
    f["cli_dir"] = cli_dir
    gait_family = cli_dir / "gait_family.json"
    gait_family.write_text(json.dumps(FAMILY))
    env = dict(os.environ, GAIT_FAMILY=str(gait_family))
    path = cli_dir / "split.json"
    summary = _cli("split", f["dirs"], "--out", path, "--seed", 0, env=env)
    assert summary["episodes"] == f["sp"]["counts"] and summary["rows"] == len(f["plan"]) * T
    assert summary["split_hash"] == f["sp"]["split_hash"] == split.load_split(path)["split_hash"]
    before = path.read_bytes()
    _cli("split", f["dirs"], "--out", path, "--seed", 1, env=env, expected=1)
    assert path.read_bytes() == before


@check("clean CLI: runs DRAW and D1, records head masks and exits 1 on a structural failure")
def _(out):
    f = build(out / "cli-fixture", planted=False)
    cli_dir = f["cli_dir"]
    split, path = cli_dir / "split.json", cli_dir / "checks.json"
    summary = _cli("clean", f["dirs"], "--split", split, "--out", path)
    before = path.read_bytes()
    report = json.loads(before)
    assert report["verdict"] == summary["verdict"] != "FAIL"
    assert report["DRAW"]["L2.1"]["status"] == report["D1"]["clocks"]["status"] == "pass"
    assert any(m["head"] == "vz" for m in report["masks"])
    assert summary["masks"] == len(report["masks"]) and summary["rows"] == f["man"]["rows"]
    _cli("clean", f["dirs"], "--split", split, "--out", path, expected=1)
    assert path.read_bytes() == before
    part_json = Path(f["dirs"][0]) / "part_001.json"
    hidden = part_json.rename(part_json.with_suffix(".bak"))
    failed = cli_dir / "failed_checks.json"
    try:
        summary = _cli("clean", f["dirs"], "--split", split, "--out", failed, expected=1)
    finally:
        hidden.rename(part_json)
    assert summary["verdict"] == "FAIL"
    assert json.loads(failed.read_text())["DRAW"]["L2.1"]["status"] == "FAIL"
    assert not list(cli_dir.glob(".clean-*"))


@check(
    "pack CLI: the split/clean/pack workflow opens with PackedSource and the test shard is sealed"
)
def _(out):
    from deep.training.sources import PackedSource

    f = build(out / "cli-fixture", planted=False)
    cli_dir = f["cli_dir"]
    split, path = cli_dir / "split.json", cli_dir / "pack"
    assert json.loads((cli_dir / "checks.json").read_text())["verdict"] != "FAIL"
    summary = _cli("pack", f["dirs"], "--split", split, "--out", path)
    src = PackedSource(path, split)
    assert summary["split_hash"] == src.split_id == f["sp"]["split_hash"]
    assert summary["rows"] == src.view.row_count == f["man"]["rows"]
    assert set(src.view.keys) == f["main"]
    test_keys = np.load(path / pack.SEALED / "epi_key_sha256.npy")
    assert (
        set(test_keys) == f["sp"]["test_hashes"] and len(test_keys) == summary["episodes"]["test"]
    )
    manifest = path / "manifest.json"
    assert summary["manifest"] == str(manifest)
    _cli("pack", f["dirs"], "--split", split, "--out", path, expected=1)
    assert summary["manifest_sha256"] == episodes.file_sha256(manifest)


def run(out=None):
    """Run every check; returns [(name, "pass" | "FAIL", note)]."""
    out = Path(out) if out else Path(tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    FIX.clear()
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn(out) or ""))
        except Exception as e:  # noqa: BLE001
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
    return res


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
