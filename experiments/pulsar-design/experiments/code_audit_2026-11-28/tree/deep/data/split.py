"""Task SP: split.json with stable episode keys, world groups, the held-out driver and the test set as hashes only.

Key of an episode: "<folder>/<part>/<idx>"
  folder  the shortest path suffix (1, 2, ... components) that is unique among the given folders
  part    the part file stem (part_003_001)
  idx     the episode number in its folder (the worlds.npz row, the "epi" column of the part)
Nothing depends on the order the folders are given in: folders are taken by name, groups are placed by a hash.

World groups: two episodes are one group if they share a world seed (part json "seed", newer collects) or the same
drawn world row (every worlds.PARAMS column except the driver). A group never crosses sets.

Held-out driver (M19, a rule set from data): among drivers whose gait family has >= 2 drivers in the data, the one
with the median fall rate (sorted by fall rate, then name; the lower middle one when the count is even). Its episodes
form val_heldout. Episodes of other drivers that share a world group with it are excluded (counted, never used).
The rest: 64 / 16 / 20 by episode, grouped; val is then cut in half by group into val_fit and val_score.
Test keys are stored only as SHA-256 hex of the key.
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from deep.data import dataset as DS    # noqa: E402
from deep.s2 import targets as TG    # noqa: E402
from deep.s0 import worlds as W      # noqa: E402

SPLIT_VERSION = "sp-2026-11-25"
FRAC = (0.64, 0.16, 0.20)
SETS = ("train", "val_fit", "val_score", "val_heldout")     # sets job 1 may open; test exists only as hashes
WORLD_COLS = [n for n in W.NAMES if n != "driver"]          # the drawn world, for the world-row identity
HELDOUT_RULE = ("among drivers whose gait family has >= 2 drivers: the median fall rate (sort by fall rate, then "
                "name; index (n - 1) // 2); fall = the first bad step is a fall flag (dataset.first_bad)")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def key_hash(key):
    """How a test key is stored: SHA-256 hex of the key text."""
    return sha(key)


# ----------------------------------------------------------------------------- reading the collect folders
def folder_names(dirs):
    """Shortest path suffix unique among dirs (order-free). Two dirs that resolve to one path are an error."""
    paths = [Path(d).resolve() for d in dirs]
    if len(set(paths)) < len(paths):
        raise ValueError("the same folder is given twice")
    longest = max(len(p.parts) for p in paths)
    for k in range(1, longest):
        names = ["/".join(p.parts[1:][-k:]) for p in paths]
        if len(set(names)) == len(names):
            return names
    return ["/".join(p.parts[1:]) for p in paths]


def fingerprint(d):
    """Folder identity by content: SHA-256 over collect.json and worlds.npz (a moved or renamed folder keeps it)."""
    h = hashlib.sha256()
    for f in ("collect.json", "worlds.npz"):
        h.update(f"{f} {DS.file_sha256(Path(d) / f)}\n".encode())
    return h.hexdigest()


def folder_meta(d):
    """collect.json, the world table and the driver names of one folder."""
    meta = json.load(open(Path(d) / "collect.json"))
    wz = np.load(Path(d) / "worlds.npz")
    args = meta.get("args") if isinstance(meta.get("args"), dict) else {}
    return dict(meta=meta, args=args, worlds=np.asarray(wz["worlds"], np.float64),
                world_names=[str(n) for n in wz["names"]], truth_names=list(meta["truth_names"]),
                drivers=[Path(x).name for x in meta.get("drivers", [])])


def parts(d):
    """[(stem, npz path, json info)] of every part, sorted by name; a part with no json gets an empty info."""
    out = []
    for p in sorted(glob.glob(f"{d}/part_*.npz")):
        p = Path(p)
        j = p.with_suffix(".json")
        out.append((p.stem, p, json.load(open(j)) if j.exists() else {"episodes": [], "phys": []}))
    return out


def truth_cols(truth_names, where=""):
    """Column of each targets.NAMES entry in a part's truth (-1 = not recorded: NaN, as dataset.load)."""
    unknown = [n for n in truth_names if n not in TG.INDEX]
    if unknown:
        raise ValueError(f"{where}: truth columns not in targets.py: {unknown}")
    return [truth_names.index(n) if n in truth_names else -1 for n in TG.NAMES]


def map_truth(v, cols):
    return np.stack([v[:, c] if c >= 0 else np.full(len(v), np.nan, np.float32) for c in cols], 1).astype(np.float32)


def driver_name(fm, k):
    return fm["drivers"][k] if k < len(fm["drivers"]) else f"driver{k}"


def world_id(fm, i):
    """Identity of the drawn world in row i (every worlds.PARAMS column but the driver; missing columns as NaN)."""
    col = {n: j for j, n in enumerate(fm["world_names"])}
    row = np.array([fm["worlds"][i, col[n]] if n in col else np.nan for n in WORLD_COLS], np.float64)
    return hashlib.sha256(row.tobytes()).hexdigest()[:24]


def iter_episodes(d, name, arrays=("seen", "clean", "sent", "truth"), fm=None):
    """Episodes of one folder in key order (parts by name, episodes by number). Each is a dict: key, folder, part,
    idx, world (dict), world_row, driver (name), driver_idx, seed (or None), info (its part json entry), phys (the
    part's per-driver constants), t, epi, and the requested arrays (rows sorted by t as dataset.load; truth mapped to
    targets.NAMES by name)."""
    fm = fm or folder_meta(d)
    cols = truth_cols(fm["truth_names"], d) if "truth" in arrays else None
    for stem, p, info in parts(d):
        z = np.load(p)
        epi, t = z["epi"], z["t"]
        if not len(epi):
            continue
        order = np.lexsort((t, epi))
        epi, t = epi[order], t[order]
        arr = {k: z[k][order] for k in arrays}
        if cols is not None:
            arr["truth"] = map_truth(arr["truth"], cols)
        meta_of = {int(e["episode"]): e for e in info.get("episodes", [])}
        for a, b in DS.episode_slices(epi):
            i = int(epi[a])
            if not 0 <= i < len(fm["worlds"]):
                raise ValueError(f"{p}: episode {i} has no row in worlds.npz ({len(fm['worlds'])} rows)")
            row = fm["worlds"][i]
            w = dict(zip(fm["world_names"], row))
            k = int(w.get("driver", 0))
            e = meta_of.get(i, {})
            yield dict(key=f"{name}/{stem}/{i}", folder=name, part=stem, idx=i, world=w, world_row=row,
                       driver=driver_name(fm, k), driver_idx=k, seed=e.get("seed"), info=e,
                       phys=info.get("phys", []), t=t[a:b], epi=epi[a:b], **{n: v[a:b] for n, v in arr.items()})


# ----------------------------------------------------------------------------- one light pass
def scan(dirs):
    """Episode records (key, driver, seed, world id, steps, fell, blowup) and folder records, folders by name."""
    names = folder_names(dirs)
    recs, folders, seen_fp = [], {}, {}
    for d, name in sorted(zip(dirs, names), key=lambda x: x[1]):
        fm = folder_meta(d)
        fp = fingerprint(d)
        if fp in seen_fp:
            raise ValueError(f"{d} and {seen_fp[fp]} have the same collect.json and worlds.npz (a copied folder)")
        seen_fp[fp] = d
        n = 0
        for ep in iter_episodes(d, name, arrays=("truth",), fm=fm):
            f, is_fall = DS.first_bad(ep["truth"])
            recs.append(dict(key=ep["key"], folder=name, driver=ep["driver"], seed=ep["seed"],
                             world=world_id(fm, ep["idx"]), steps=len(ep["t"]), fell=f is not None and is_fall,
                             blowup=f is not None and not is_fall))
            n += 1
        folders[name] = dict(fingerprint=fp, episodes=n, requested=int(len(fm["worlds"])), drivers=fm["drivers"],
                             collect_seed=fm["args"].get("seed"))
    keys = [r["key"] for r in recs]
    if len(set(keys)) < len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})[:5]
        raise ValueError(f"episodes saved twice (same key): {dup}")
    return recs, folders


def world_groups(recs):
    """Union of episodes that share a world seed or a drawn world row -> group id per record (order-free)."""
    parent = list(range(len(recs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, r in enumerate(recs):
        for tag in ([("seed", int(r["seed"]))] if r["seed"] is not None else []) + [("world", r["world"])]:
            j = first.setdefault(tag, i)
            a, b = root(i), root(j)
            if a != b:
                parent[a] = b
    members = {}
    for i in range(len(recs)):
        members.setdefault(root(i), []).append(recs[i]["key"])
    gid = {}
    for ks in members.values():
        g = sha("group:" + min(ks))[:16]                  # from the smallest key, hashed: no test key in the file
        for k in ks:
            gid[k] = g
    return [gid[r["key"]] for r in recs]


def heldout_driver(stats, family):
    """The M19 rule over stats {driver: (episodes, falls)} and family {driver: family}."""
    missing = sorted(set(stats) - set(family))
    if missing:
        raise ValueError(f"gait_family has no family for drivers {missing} (the family map is the user's)")
    size = {}
    for dname in stats:
        size[family[dname]] = size.get(family[dname], 0) + 1
    cand = sorted((stats[dn][1] / max(stats[dn][0], 1), dn) for dn in stats if size[family[dn]] >= 2)
    if not cand:
        raise ValueError("no gait family has >= 2 drivers: the held-out driver rule has no candidate")
    return cand[(len(cand) - 1) // 2][1]


def _place(gids, sizes, fracs, names, seed, salt):
    """Groups in hash order filled into sets by cumulative episode count (count before the group decides)."""
    order = sorted(gids, key=lambda g: sha(f"{SPLIT_VERSION}:{seed}:{salt}:{g}"))
    edges = np.cumsum(fracs) * sum(sizes[g] for g in gids)
    out, cum = {}, 0
    for g in order:
        k = int(np.searchsorted(edges, cum, side="right"))
        out[g] = names[min(k, len(names) - 1)]
        cum += sizes[g]
    return out


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def build(recs, folders, gait_family, seed=0, frac=FRAC, heldout=None):
    """The split dict from scan() records. heldout: a driver name to use instead of the rule (still checked)."""
    gid = world_groups(recs)
    stats = {}
    for r in recs:
        n, f = stats.get(r["driver"], (0, 0))
        stats[r["driver"]] = (n + 1, f + int(r["fell"]))
    rule_pick = heldout_driver(stats, gait_family)
    hd = heldout or rule_pick
    if hd not in stats:
        raise ValueError(f"held-out driver {hd} has no episodes")
    fams = {gait_family[d] for d in stats}
    left = {gait_family[d] for d in stats if d != hd}
    if left != fams:
        raise ValueError(f"holding out {hd} removes gait family {gait_family[hd]} from train")
    by_group = {}
    for r, g in zip(recs, gid):
        by_group.setdefault(g, []).append(r)
    sets = {s: [] for s in SETS}
    excluded, test = {}, []
    rest = {g: len(rs) for g, rs in by_group.items() if all(r["driver"] != hd for r in rs)}
    for g, rs in by_group.items():
        if g in rest:
            continue
        for r in rs:
            if r["driver"] == hd:
                sets["val_heldout"].append(r["key"])
            else:
                excluded[r["key"]] = f"shares world group {g} with the held-out driver"
    place = _place(sorted(rest), rest, frac, ["train", "val", "test"], seed, "sets")
    val_groups = sorted(g for g, s in place.items() if s == "val")
    half = _place(val_groups, rest, (0.5, 0.5), ["val_fit", "val_score"], seed, "half")
    for g, s in place.items():
        s = half.get(g, s)
        for r in by_group[g]:
            (test if s == "test" else sets[s]).append(r["key"])
    known = {k for s in sets.values() for k in s}
    out = dict(version=SPLIT_VERSION, seed=int(seed), frac=list(frac),
               key_format="<folder>/<part>/<idx>: folder = shortest unique path suffix, part = part file stem, "
                          "idx = episode number in its folder",
               folders=folders, gait_family=dict(sorted(gait_family.items())),
               drivers={d: dict(family=gait_family[d], episodes=n, falls=f, fall_rate=f / max(n, 1))
                        for d, (n, f) in sorted(stats.items())},
               heldout_driver=hd, heldout_rule=HELDOUT_RULE, heldout_rule_pick=rule_pick,
               sets={s: sorted(v) for s, v in sets.items()},
               excluded=dict(sorted(excluded.items())),
               test=dict(n=len(test), sha256=sorted(key_hash(k) for k in test)),
               world_group={r["key"]: g for r, g in zip(recs, gid) if r["key"] in known or r["key"] in excluded},
               world_seed={r["key"]: r["seed"] for r in recs if r["key"] in known or r["key"] in excluded},
               counts={**{s: len(v) for s, v in sets.items()}, "test": len(test), "excluded": len(excluded),
                       "total": len(recs)})
    out["split_hash"] = sha(_canon(out))
    return out


def gait_map(gait_family):
    """The user's {driver name: gait family}: a dict, or the path of a JSON file holding one."""
    if gait_family is None:
        raise ValueError("make_split needs gait_family {driver name: family}: the family map is the user's")
    if isinstance(gait_family, (str, Path)):
        gait_family = json.load(open(gait_family))
    return {str(k): str(v) for k, v in gait_family.items()}


def make_split(dirs, out_json, seed=0, gait_family=None, frac=FRAC, heldout=None):
    """Scan the folders and write split.json (atomic). gait_family: {driver name: family} or a JSON path (the
    user's map, required). Returns the split dict."""
    sp, _ = _make_split(dirs, out_json, seed, gait_family, frac, heldout)
    return sp


def _make_split(dirs, out_json, seed, gait_family, frac=FRAC, heldout=None):
    gait_family = gait_map(gait_family)
    recs, folders = scan(dirs)
    sp = build(recs, folders, gait_family, seed, frac, heldout)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_name(out_json.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(sp, f, indent=1, sort_keys=True)
    os.replace(tmp, out_json)
    return sp, recs


def load_split(path):
    """split.json -> dict; sets as Python sets, test hashes as a set ("test_hashes"); the stored hash is checked."""
    sp = json.load(open(path))
    h = sp.pop("split_hash", None)
    if h != sha(_canon(sp)):
        raise ValueError(f"{path}: split_hash does not match the content (edited by hand?)")
    sp["split_hash"] = h
    sp["set_of"] = {k: s for s, ks in sp["sets"].items() for k in ks}
    sp["test_hashes"] = set(sp["test"]["sha256"])
    return sp


def set_of(sp, key):
    """The set of a key: a SETS name, "test", "excluded", or None (not in this split)."""
    if key in sp["set_of"]:
        return sp["set_of"][key]
    if key_hash(key) in sp["test_hashes"]:
        return "test"
    return "excluded" if key in sp["excluded"] else None


def check_split(sp, recs):
    """Problems (list of text) of a loaded split against scan() records: every key in exactly one place, no world
    group across sets (test included, through the hashes), the held-out driver only in val_heldout, every gait
    family in train."""
    bad = []
    gid = world_groups(recs)
    where, grp = {}, {}
    for r, g in zip(recs, gid):
        s = set_of(sp, r["key"])
        if s is None:
            bad.append(f"{r['key']}: in no set")
            continue
        where[r["key"]] = s
        if s != "excluded":
            grp.setdefault(g, set()).add(s)
        if r["driver"] == sp["heldout_driver"] and s != "val_heldout":
            bad.append(f"{r['key']}: held-out driver episode in {s}")
        if s == "val_heldout" and r["driver"] != sp["heldout_driver"]:
            bad.append(f"{r['key']}: other driver in val_heldout")
    for g, ss in grp.items():
        if len(ss) > 1:
            bad.append(f"world group {g} crosses sets {sorted(ss)}")
    counts = {}
    for ks in sp["sets"].values():
        for k in ks:
            counts[k] = counts.get(k, 0) + 1
    bad += [f"{k}: in {n} sets" for k, n in counts.items() if n > 1]
    in_test = [k for k in counts if key_hash(k) in sp["test_hashes"]]
    bad += [f"{k}: in a set and in test" for k in in_test]
    if len(where) != len(recs):
        bad.append(f"{len(recs) - len(where)} episodes not placed")
    fam_train = {sp["gait_family"][r["driver"]] for r in recs if where.get(r["key"]) == "train"}
    if fam_train != set(sp["gait_family"][d] for d in sp["drivers"]):
        bad.append(f"gait families in train {sorted(fam_train)}, not all")
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build split.json from raw collect folders.",
                                     epilog="GAIT_FAMILY must point to the driver-to-family JSON map.")
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args(argv)
    dirs = [d for d in args.dirs.split(",") if d]
    if not dirs:
        parser.error("--dirs needs at least one collect folder")
    gait_family = os.environ.get("GAIT_FAMILY")
    if not gait_family:
        parser.error("set GAIT_FAMILY to the driver-to-family JSON map")
    if os.path.lexists(args.out):
        parser.exit(1, f"output already exists: {args.out}\n")
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-", dir=args.out.parent) as tmp:
            path = Path(tmp) / "split.json"
            sp, recs = _make_split(dirs, path, args.seed, gait_family)
            os.link(path, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"split: {exc}\n")
    print(json.dumps(dict(episodes=sp["counts"], rows=sum(r["steps"] for r in recs), split_hash=sp["split_hash"],
                          out=str(args.out))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
