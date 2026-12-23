"""Task DP: train + val episodes as memory-mapped .npy arrays with a SHA-256 manifest; test episodes sealed apart.

pack(dirs, split_json, out_dir) reads split.json first, then streams every episode once (folders by name, parts by
name, episodes by number: the same order on every machine) and writes:

  out_dir/            train, val_fit, val_score, val_heldout (the sets job 1 may open)
    seen (N,60) f32, clean (N,60) f32, truth (N,67) f32 (targets.NAMES, NaN = not recorded), act (N,16) f32 (sent),
    t (N,) f32, tick (N,) i32, events (N,4) f32 (dataset.event_tags, full rate), derived (N,3) f32 (fall_h05,
    fall_h10, push_recent relabelled: dataset.labels with the clock and the world),
    epi_offsets (E+1,) i64, epi_key (E,) text, epi_set (E,) i8 (index into split.SETS), epi_driver (E,) i16 (index into
    manifest driver_names), epi_seed (E,) i64 (-1 = none), epi_period (E,) f64 (part json period_s, NaN = none),
    world (E,C) f64 (columns manifest world_names; "driver" = the global driver index, "driver_local" = the folder's),
    manifest.json (SHA-256 per array file, LOADER_VERSION, PACK_VERSION, split hash, names, counts). Written last:
    a folder without it is not a pack.
  out_dir/test_sealed/  the same arrays for the test episodes, keys stored as SHA-256 only (epi_key_sha256), and its
    own manifest. Job 1 never opens it; open_packed never touches it (tests/data/test_s2data.py checks with a patched open).

Excluded episodes (other drivers that share a world group with the held-out driver) are counted, never written.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import split as SP
from deep.data import dataset as DS    # noqa: E402
from deep.s2 import targets as TG    # noqa: E402
from deep.s0 import worlds as W      # noqa: E402

PACK_VERSION = "dp-2026-11-25"
SEALED = "test_sealed"
DERIVED_NAMES = ["fall_h05", "fall_h10", "push_recent"]       # push_recent = the relabelled one (dataset.push_label)
N_FRAME, N_ACT = 60, 16
ROWS = {"seen": ((N_FRAME,), np.float32), "clean": ((N_FRAME,), np.float32), "truth": ((len(TG.NAMES),), np.float32),
        "act": ((N_ACT,), np.float32), "t": ((), np.float32), "tick": ((), np.int32),
        "events": ((len(DS.EVENT_NAMES),), np.float32), "derived": ((len(DERIVED_NAMES),), np.float32)}
SETTINGS = ("delays_always", "actuator", "duration", "seed", "cmd_mode", "budget")   # collect args the checks need
EPIS = {"epi_offsets": np.int64, "epi_set": np.int8, "epi_driver": np.int16, "epi_seed": np.int64,
        "epi_period": np.float64}


def _atomic_json(path, obj):
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _save_npy(path, arr):
    tmp = Path(path).with_name(Path(path).stem + ".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    os.replace(tmp, path)


def world_columns(metas):
    """Packed world columns: worlds.PARAMS order, then the derived / extra columns any folder has, then driver_local."""
    extra = sorted({n for fm in metas for n in fm["world_names"]} - set(W.NAMES))
    return list(W.NAMES) + extra + ["driver_local"]


def derived(truth_ep, t_ep, world):
    """(T, 3) DERIVED_NAMES for one episode: the fall horizons and push_recent with the zero-push fix."""
    return DS.labels(truth_ep, DERIVED_NAMES, t_ep=t_ep, world=world)


def _sources(dirs, sp):
    """(dir, name, folder meta) by folder name; names and fingerprints must match the split's."""
    names = SP.folder_names(dirs)
    out = []
    for d, name in sorted(zip(dirs, names), key=lambda x: x[1]):
        if name not in sp["folders"]:
            raise ValueError(f"{d} (key name {name}) is not in the split; split folders: {sorted(sp['folders'])}")
        fp = SP.fingerprint(d)
        if fp != sp["folders"][name]["fingerprint"]:
            raise ValueError(f"{d}: collect.json / worlds.npz differ from the split's (fingerprint {fp[:12]})")
        out.append((d, name, SP.folder_meta(d)))
    missing = sorted(set(sp["folders"]) - {n for _, n, _ in out})
    if missing:
        raise ValueError(f"split folders not given: {missing}")
    return out


class _Writer:
    """Row and episode arrays of one shard, sized by the first pass, filled episode by episode."""

    def __init__(self, d, n_rows, n_eps, n_world):
        self.d = Path(d)
        self.d.mkdir(parents=True, exist_ok=True)
        self.tmp = {}
        self.arr = {}
        for k, (shape, dt) in ROWS.items():
            self.tmp[k] = self.d / f"{k}.tmp.npy"
            self.arr[k] = np.lib.format.open_memmap(self.tmp[k], mode="w+", dtype=dt, shape=(n_rows,) + shape)
        self.arr["world"] = np.full((n_eps, n_world), np.nan)
        for k, dt in EPIS.items():
            self.arr[k] = np.zeros(n_eps + 1 if k == "epi_offsets" else n_eps, dt)
        self.keys, self.row, self.e = [], 0, 0

    def add(self, ep, set_code, driver_gi, wrow, rows):
        a, b = self.row, self.row + len(ep["t"])
        for k, v in rows.items():
            self.arr[k][a:b] = v
        e = self.e
        self.arr["world"][e] = wrow
        self.arr["epi_set"][e] = set_code
        self.arr["epi_driver"][e] = driver_gi
        self.arr["epi_seed"][e] = -1 if ep["seed"] is None else int(ep["seed"])
        self.arr["epi_period"][e] = float(ep["info"].get("period_s", np.nan))
        self.arr["epi_offsets"][e + 1] = b
        self.keys.append(ep["key"])
        self.row, self.e = b, e + 1

    def close(self, key_name, key_fn):
        """Flush, rename, save episode arrays; returns {file: SHA-256}."""
        files = {}
        for k in ROWS:
            self.arr[k].flush()
            del self.arr[k]
            os.replace(self.tmp[k], self.d / f"{k}.npy")
            files[k] = f"{k}.npy"
        for k in ("world",) + tuple(EPIS):
            _save_npy(self.d / f"{k}.npy", self.arr[k])
            files[k] = f"{k}.npy"
        _save_npy(self.d / f"{key_name}.npy", np.array([key_fn(k) for k in self.keys], dtype=np.str_))
        files[key_name] = f"{key_name}.npy"
        return {k: dict(file=f, sha256=DS.file_sha256(self.d / f)) for k, f in files.items()}


def _push_counts(worlds, names):
    """World-table counts behind the push relabel (test plan L1.11: 512 + 921 on the 32k table)."""
    col = {n: j for j, n in enumerate(names)}
    g = (lambda n: worlds[:, col[n]]) if len(worlds) else (lambda n: np.zeros(0))
    return dict(worlds=int(len(worlds)), push_count_gt0=int((g("push_count") > 0).sum()),
                push_count_gt0_dv_gt0=int(((g("push_count") > 0) & (g("push_dv") > 0)).sum()),
                kicked_start=int((g("start") == 3).sum()))


def pack(dirs, split_json, out_dir, sealed_dir=None):
    """Pack train + val of the split into out_dir and the test episodes into sealed_dir (default out_dir/test_sealed).
    Returns the manifest dict. An existing complete pack is verified and returned, never overwritten."""
    out_dir = Path(out_dir)
    sealed_dir = Path(sealed_dir) if sealed_dir else out_dir / SEALED
    if (out_dir / "manifest.json").exists():
        man = json.load(open(out_dir / "manifest.json"))
        sp = SP.load_split(split_json)
        if man.get("split_hash") != sp["split_hash"] or man.get("loader_version") != DS.LOADER_VERSION:
            raise ValueError(f"{out_dir} holds a pack of another split or loader version: not overwritten")
        verify(out_dir, man)
        return man
    sp = SP.load_split(split_json)
    src = _sources(dirs, sp)
    wcols = world_columns([fm for _, _, fm in src])
    driver_names = sorted({SP.driver_name(fm, int(k)) for _, _, fm in src
                           for k in np.unique(fm["worlds"][:, fm["world_names"].index("driver")])}
                          | {dn for _, _, fm in src for dn in fm["drivers"]})
    dgi = {n: i for i, n in enumerate(driver_names)}
    code = {s: i for i, s in enumerate(SP.SETS)}
    # pass 1: rows and episodes per shard (t and epi only)
    size = {"main": [0, 0], "test": [0, 0]}
    counts = {s: dict(episodes=0, rows=0) for s in SP.SETS + ("test", "excluded")}
    for d, name, fm in src:
        for ep in SP.iter_episodes(d, name, arrays=(), fm=fm):
            s = SP.set_of(sp, ep["key"])
            if s is None:
                raise ValueError(f"{ep['key']} is in no set of the split (data changed after the split?)")
            counts[s]["episodes"] += 1
            counts[s]["rows"] += len(ep["t"])
            if s != "excluded":
                sh = size["test" if s == "test" else "main"]
                sh[0] += len(ep["t"])
                sh[1] += 1
    want = {s: len(v) for s, v in sp["sets"].items()}
    got = {s: counts[s]["episodes"] for s in SP.SETS}
    if want != got or counts["test"]["episodes"] != sp["test"]["n"]:
        raise ValueError(f"episodes per set differ from the split: {got} + test {counts['test']['episodes']} vs "
                         f"{want} + test {sp['test']['n']}")
    main = _Writer(out_dir, *size["main"], len(wcols))
    test = _Writer(sealed_dir, *size["test"], len(wcols))
    phys, all_worlds = {}, []
    # pass 2: arrays
    for d, name, fm in src:
        all_worlds.append(np.stack([fm["worlds"][:, fm["world_names"].index(c)] if c in fm["world_names"]
                                    else np.full(len(fm["worlds"]), np.nan) for c in W.NAMES], 1))
        for ep in SP.iter_episodes(d, name, arrays=("seen", "clean", "sent", "truth"), fm=fm):
            s = SP.set_of(sp, ep["key"])
            if s == "excluded":
                continue
            for i, c in enumerate(ep["phys"]):           # one set of constants per driver name, as dataset.load
                dn = SP.driver_name(fm, i)
                if dn in phys and phys[dn] != c:
                    raise ValueError(f"{ep['key']}: physics constants of driver {dn} differ from an earlier part")
                phys[dn] = c
            tr, t = ep["truth"], ep["t"]
            ev, _ = DS.event_tags(tr, t)
            rows = dict(seen=ep["seen"], clean=ep["clean"], truth=tr, act=ep["sent"], t=t,
                        tick=np.arange(len(t)), events=ev, derived=derived(tr, t, ep["world"]))
            col = {n: j for j, n in enumerate(fm["world_names"])}
            wrow = np.array([fm["worlds"][ep["idx"], col[c]] if c in col else np.nan for c in wcols])
            wrow[wcols.index("driver")] = dgi[ep["driver"]]
            wrow[wcols.index("driver_local")] = ep["driver_idx"]
            if s == "test":
                test.add(ep, -1, dgi[ep["driver"]], wrow, rows)
            else:
                main.add(ep, code[s], dgi[ep["driver"]], wrow, rows)
    for w_, n in ((main, "main"), (test, "test")):
        if w_.row != size[n][0] or w_.e != size[n][1]:
            raise RuntimeError(f"{n}: pass 2 wrote {w_.row} rows / {w_.e} episodes, pass 1 counted {size[n]}")
    common = dict(pack_version=PACK_VERSION, loader_version=DS.LOADER_VERSION, split_hash=sp["split_hash"],
                  split_version=sp["version"], truth_names=list(TG.NAMES), event_names=list(DS.EVENT_NAMES),
                  derived_names=list(DERIVED_NAMES), world_names=wcols, driver_names=driver_names,
                  phys={k: phys[k] for k in sorted(phys)},
                  folders={n: sp["folders"][n]["fingerprint"] for _, n, _ in src},
                  folder_settings={n: {k: fm["args"].get(k) for k in SETTINGS} for _, n, fm in src})
    tfiles = test.close("epi_key_sha256", SP.key_hash)
    tman = dict(common, shard="test_sealed", files=tfiles, rows=size["test"][0], episodes=size["test"][1],
                note="sealed: job 1 never opens this folder; keys are SHA-256 of the split keys")
    _atomic_json(sealed_dir / "manifest.json", tman)
    files = main.close("epi_key", str)
    man = dict(common, shard="main", files=files, rows=size["main"][0], episodes=size["main"][1],
               sets=list(SP.SETS), counts=counts, heldout_driver=sp["heldout_driver"],
               push_counts_all_worlds=_push_counts(np.concatenate(all_worlds) if all_worlds else np.zeros((0, 0)),
                                                   W.NAMES),
               sealed=dict(dir=os.path.relpath(sealed_dir, out_dir),
                           manifest_sha256=DS.file_sha256(sealed_dir / "manifest.json")))
    _atomic_json(out_dir / "manifest.json", man)
    return man


def verify(d, man=None, names=None):
    """Check the SHA-256 of the array files of a shard (all, or names); raises on a mismatch."""
    d = Path(d)
    man = man or json.load(open(d / "manifest.json"))
    bad = []
    for k, f in man["files"].items():
        if names is not None and k not in names:
            continue
        h = DS.file_sha256(d / f["file"])
        if h != f["sha256"]:
            bad.append(f"{f['file']}: {h[:12]} != manifest {f['sha256'][:12]}")
    if bad:
        raise ValueError(f"{d}: files changed since packing: {bad}")
    return True


class PackedView:
    """Light view of a pack over chosen sets: memory maps, nothing copied until asked.
    eps = packed episode indices in the view (pack order). rows(name) copies only the view's rows."""

    def __init__(self, d, man, sets, arrays):
        self.dir, self.manifest, self.sets = Path(d), man, tuple(sets)
        self.a = arrays
        self.offsets = arrays["epi_offsets"]
        self.keys = [str(k) for k in arrays["epi_key"]]
        codes = [SP.SETS.index(s) for s in self.sets]
        self.eps = np.flatnonzero(np.isin(arrays["epi_set"], codes))
        self.world_names = man["world_names"]
        self.driver_names = man["driver_names"]

    def __len__(self):
        return len(self.eps)

    @property
    def n_rows(self):
        return int((self.offsets[self.eps + 1] - self.offsets[self.eps]).sum())

    def folder(self, e):
        """Folder name of packed episode e (the key without its last two parts)."""
        return self.keys[e].rsplit("/", 2)[0]

    def set_of(self, e):
        return SP.SETS[int(self.a["epi_set"][e])]

    def world(self, e):
        return dict(zip(self.world_names, self.a["world"][e]))

    def driver(self, e):
        return self.driver_names[int(self.a["epi_driver"][e])]

    def episode(self, e, names=("seen", "clean", "truth", "act", "t", "tick", "events", "derived")):
        """Packed episode e (an index from eps) as a dict of row slices (memory maps) plus key, set, driver, world."""
        a, b = int(self.offsets[e]), int(self.offsets[e + 1])
        out = {k: self.a[k][a:b] for k in names}
        out.update(e=int(e), key=self.keys[e], set=self.set_of(e), driver=self.driver(e), world=self.world(e),
                   seed=int(self.a["epi_seed"][e]), period=float(self.a["epi_period"][e]), rows=(a, b))
        return out

    def episodes(self, names=("seen", "clean", "truth", "act", "t", "tick", "events", "derived")):
        for e in self.eps:
            yield self.episode(e, names)

    def row_mask(self):
        """(N,) bool over all packed rows: True on the rows of the view's episodes."""
        m = np.zeros(int(self.offsets[-1]), bool)
        for e in self.eps:
            m[self.offsets[e]:self.offsets[e + 1]] = True
        return m

    def rows(self, name):
        """The view's rows of one array, copied (pack order)."""
        parts = [self.a[name][self.offsets[e]:self.offsets[e + 1]] for e in self.eps]
        return np.concatenate(parts) if parts else np.zeros((0,) + self.a[name].shape[1:], self.a[name].dtype)

    def row_episode(self):
        """Packed episode index of each of the view's rows."""
        n = self.offsets[self.eps + 1] - self.offsets[self.eps]
        return np.repeat(self.eps, n)

    def to_data(self):
        """The view as a dataset.Data (epi = packed episode index, phys by global driver index), for code that takes
        dataset.load output."""
        di = {n: i for i, n in enumerate(self.driver_names)}
        phys = {di[k]: v for k, v in self.manifest["phys"].items()}
        return DS.Data(seen=self.rows("seen"), clean=self.rows("clean"), sent=self.rows("act"), truth=self.rows("truth"),
                       t=self.rows("t"), epi=self.row_episode(), worlds=np.asarray(self.a["world"][self.eps]),
                       world_names=list(self.world_names), world_epi=self.eps.copy(), phys=phys,
                       digest=self.manifest["files"]["seen"]["sha256"][:16])


def open_packed(d, sets=SP.SETS, verify_hashes=True):
    """Open a pack over the given sets (any of split.SETS; "test" is refused). Reads only manifest.json and the main
    array files of d, never the sealed folder. verify_hashes: SHA-256 of every mapped file against the manifest."""
    sets = (sets,) if isinstance(sets, str) else tuple(sets)
    bad = [s for s in sets if s not in SP.SETS]
    if bad:
        raise ValueError(f"open_packed opens only {SP.SETS}; asked for {bad} (test stays sealed)")
    d = Path(d)
    man = json.load(open(d / "manifest.json"))
    if man.get("shard") != "main":
        raise ValueError(f"{d} is not a main pack shard ({man.get('shard')})")
    if verify_hashes:
        verify(d, man)
    arrays = {}
    for k, f in man["files"].items():
        p = d / f["file"]
        arrays[k] = np.load(p, mmap_mode="r", allow_pickle=False) if k in ROWS else np.load(p, allow_pickle=False)
    return PackedView(d, man, sets, arrays)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Pack the split and seal the test episodes in a separate shard.")
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    dirs = [d for d in args.dirs.split(",") if d]
    if not dirs:
        parser.error("--dirs needs at least one collect folder")
    try:
        args.out.mkdir(parents=True)
        man = pack(dirs, args.split, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"pack: {exc}\n")
    path = args.out / "manifest.json"
    print(json.dumps(dict(episodes={s: c["episodes"] for s, c in man["counts"].items()}, rows=man["rows"],
                          split_hash=man["split_hash"], manifest=str(path), manifest_sha256=DS.file_sha256(path))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
