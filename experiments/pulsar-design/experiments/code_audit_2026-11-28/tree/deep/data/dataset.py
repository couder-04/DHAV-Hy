"""Phase 2 input: replay the recorded frames into features, truths and episode ids (no simulator).

Features come from sense.py, the same code that runs on the robot, so training sees exactly what deployment sees.
Splits are by EPISODE (64 / 16 / 20), never by sample: neighbouring samples are near copies (Sai's leak).
"""
import glob
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deep.s1 import sense
from deep.s2 import targets as TG

# bump on any change to what the loader makes from the same files (labels, tags, cuts): old caches then miss
LOADER_VERSION = "p1-2026-11-24"


@dataclass
class FeatureConfig:
    n_raw: int = 10
    n_thin: int = 8
    thin_every: int = 5
    fades_s: tuple = (1.0, 3.0)
    use_count: bool = False
    use_mask: bool = True           # 18 inputs: 1 = this F1/F2 row is a real frame (D23)
    fill: str = "random"            # start fill (D23: random Gaussian + mask) | "copies" | "zeros" | "user" (raw_fill)
    use_cmd: bool = True            # code choice 2: a flag, the test decides
    physics: bool = False           # H4 switch
    layers: tuple = ("F1", "F2", "F3")   # layer ablation: keep these
    stride: int = 4                 # keep every 4th step (12.5 Hz) for the feature path
    drop_after_fall: bool = True
    seen: str = "seen"              # "seen" = the robot's view; "clean" = no sensor errors (for checks)

    def n_ch(self):
        return sense.n_channels(self.use_cmd, self.physics)


@dataclass
class Data:
    """Everything loaded from the collect parts, one row per recorded step."""
    seen: np.ndarray
    clean: np.ndarray
    sent: np.ndarray
    truth: np.ndarray
    t: np.ndarray
    epi: np.ndarray
    worlds: np.ndarray              # (episodes, world columns), row e = episode e of its directory
    world_names: list
    world_epi: np.ndarray           # episode id of each worlds row
    phys: dict = field(default_factory=dict)   # driver index -> physics constants
    digest: str = ""


_SHA = {}                   # (path, size, mtime_ns) -> full-file SHA-256, so one process hashes each file once


def file_sha256(path, chunk=1 << 22):
    """SHA-256 of the WHOLE file (the old digest read only the first 1 MiB), memoised by path + size + mtime."""
    st = Path(path).stat()
    key = (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
        _SHA[key] = h.hexdigest()
    return _SHA[key]


def data_files(d):
    """Every file of one collect directory that the loader reads: collect.json, worlds.npz, parts and sidecars."""
    d = Path(d)
    fs = [d / "collect.json", d / "worlds.npz"]
    for p in sorted(glob.glob(f"{d}/part_*.npz")):
        fs += [Path(p), Path(p).with_suffix(".json")]
    return [f for f in fs if f.exists()]


def _plain(v):
    """numpy scalars and arrays -> JSON types, the rest as text (canonical JSON for cache_key)."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def cache_key(dirs, cfg_dict=None):
    """Hex key over the full bytes of every data file, LOADER_VERSION and the canonical JSON of cfg_dict.
    Directory order is part of the key (it sets the episode ids); folder paths are not (moving the data keeps it)."""
    h = hashlib.sha256(f"loader {LOADER_VERSION}\n".encode())
    for di, d in enumerate(dirs):
        for f in data_files(d):
            h.update(f"{di}/{f.name} {file_sha256(f)}\n".encode())
    h.update(json.dumps(cfg_dict or {}, sort_keys=True, separators=(",", ":"), default=_plain).encode())
    return h.hexdigest()


def load(dirs):
    """Load one or more collect output directories (episode ids made unique across directories).
    The data key is taken before reading and checked after: a file changed on disk meanwhile is an error, so
    data.digest always names the bytes that were loaded."""
    key0 = cache_key(dirs)
    parts = {k: [] for k in ("seen", "clean", "sent", "truth", "t", "epi")}
    wrows, wepi, phys = [], [], {}
    names = None
    for di, d in enumerate(dirs):
        meta = json.load(open(Path(d) / "collect.json"))
        old = meta["truth_names"]
        unknown = [n for n in old if n not in TG.INDEX]
        if unknown:
            raise ValueError(f"{d}: truth columns not in targets.py: {unknown}")
        # older collects lack newer truths (e.g. vx_com, added 23 Nov): map by name, the missing ones are NaN
        col_of = [old.index(n) if n in old else -1 for n in TG.NAMES]
        wz = np.load(Path(d) / "worlds.npz")
        names = list(wz["names"])
        wrows.append(wz["worlds"])
        wepi.append(np.arange(len(wz["worlds"])) + di * 10 ** 7)
        for p in sorted(glob.glob(f"{d}/part_*.npz")):
            z = np.load(p)
            for k in parts:
                v = z[k]
                if k == "truth" and len(v):
                    v = np.stack([v[:, c] if c >= 0 else np.full(len(v), np.nan, v.dtype) for c in col_of], axis=1)
                parts[k].append(v + di * 10 ** 7 if k == "epi" else v)
            pj = json.load(open(Path(p).with_suffix(".json")))
            for i, c in enumerate(pj["phys"]):           # one set per driver; a part that disagrees is an error
                if i in phys and phys[i] != c:
                    raise ValueError(f"{p}: physics constants of driver {i} differ from an earlier part: {c} vs {phys[i]}")
                phys[i] = c
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.lexsort((cat["t"], cat["epi"]))
    cat = {k: v[order] for k, v in cat.items()}
    if cache_key(dirs) != key0:
        raise RuntimeError(f"data changed on disk while loading {dirs}: load again")
    return Data(**cat, worlds=np.concatenate(wrows), world_names=names, world_epi=np.concatenate(wepi),
                phys=phys, digest=key0[:16])   # full files + LOADER_VERSION (train.py's cache keys on it)


BLOWUP_MS = 20.0          # a body speed above this is a physics failure, not robot motion (smoke 119321, episode 8)


def _bad(tr):
    """Steps to cut from: a fall, or the simulation blowing up (|v| > 20 m/s or non-finite)."""
    v = tr[:, [TG.INDEX["vx"], TG.INDEX["vy"], TG.INDEX["vz"]]]
    return (tr[:, TG.INDEX["fall"]] > 0.5) | ~np.isfinite(v).all(1) | (np.abs(v) > BLOWUP_MS).any(1)


def episode_slices(epi):
    cut = np.r_[0, np.flatnonzero(np.diff(epi)) + 1, len(epi)]
    return [(int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]


def split(epi_ids, seed=0, frac=(0.64, 0.16, 0.20)):
    """Episode ids -> {"train", "val", "test"} sets. The same seed gives the same split for every run."""
    ids = np.unique(epi_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    a, b = int(frac[0] * len(ids)), int((frac[0] + frac[1]) * len(ids))
    return {"train": set(ids[:a].tolist()), "val": set(ids[a:b].tolist()), "test": set(ids[b:].tolist())}


def _times(truth_ep, t_ep):
    """Episode clock in s: the recorded t, else the running sum of tick_s (0.02 s where it is missing)."""
    if t_ep is not None:
        return np.asarray(t_ep, np.float64)
    dt = truth_ep[:, TG.INDEX["tick_s"]].astype(np.float64)
    dt = np.where(np.isfinite(dt) & (dt > 0), dt, 0.02)
    return np.concatenate([[0.0], np.cumsum(dt[:-1])])[:len(truth_ep)]


def first_bad(truth_ep):
    """(index of the first bad step or None, True if that step is a real fall, False if a blow-up)."""
    bad = np.flatnonzero(_bad(truth_ep))
    if not len(bad):
        return None, False
    return int(bad[0]), bool(truth_ep[bad[0], TG.INDEX["fall"]] > 0.5)


T_EPS = 1e-4              # s: float32 clock slack in the horizon tests (far below one tick, >= 14 ms)


def fall_within(truth_ep, t_ep, horizon):
    """1 if a fall comes within horizon s (t_fall - t <= H), 0 if [t, t + H] was all seen with no fall, NaN if the
    episode ends first (censored). After the fall: NaN. Blow-up episodes (bad step, no fall flag): NaN throughout."""
    t = _times(truth_ep, t_ep)
    y = np.full(len(t), np.nan)
    if not len(t):
        return y
    f, is_fall = first_bad(truth_ep)
    if f is None:
        y[t + horizon <= t[-1] + T_EPS] = 0.0
    elif is_fall:
        y[:f + 1] = (t[f] - t[:f + 1] <= horizon + T_EPS).astype(float)
    return y


PUSH_KICK_S = 0.85        # kicked start: impulse at 0.1 s, push_recent on to 0.7 s; scheduled pushes start >= 1.0 s;
                          # midway, so 0.15 s of clock offset or float32 drift cannot flip a tick either way


def push_label(y, t, world):
    """push_recent without the zero pushes: in a world with push_dv == 0 the scheduled pushes carry no force
    (collect.py world_forces: f = m dv / 0.1), so only the kicked start (start == 3, t < PUSH_KICK_S) stays positive."""
    if not world or "push_dv" not in world or float(world["push_dv"]) != 0.0:
        return y
    keep = (t < PUSH_KICK_S) if int(world.get("start", 0)) == 3 else np.zeros(len(y), bool)
    return np.where(keep | np.isnan(y), y, 0.0)


def labels(truth_ep, guesses, modes=None, t_ep=None, world=None):
    """True values -> training labels for one episode (T, K). modes: {"grip": "M2", ...} (default M1).
    t_ep: the episode's clock (s), for the derived fall heads (else from tick_s); world: its world row (dict), for the
    push_recent fix (else push_recent is the raw truth). Derived heads (targets.DERIVED) are made here."""
    modes = modes or {}
    cols = []
    for g in guesses:
        m = modes.get(g, "M1")
        if g in TG.FALL_HORIZON_S:
            cols.append(fall_within(truth_ep, t_ep, TG.FALL_HORIZON_S[g]))
            continue
        if m == "M1" or g not in TG.LABEL_MODES:
            cols.append(truth_ep[:, TG.INDEX[g]])
        elif m == "M3":
            cols.append(truth_ep[:, TG.INDEX[TG.LABEL_MODES[g]["M3"]]])
        elif m == "M2":                                   # the bound until the first event, then the value
            event = "event_slip" if g == "grip" else "event_saturation"
            seen = np.maximum.accumulate(truth_ep[:, TG.INDEX[event]] > 0.5)
            cols.append(np.where(seen, truth_ep[:, TG.INDEX[g]], truth_ep[:, TG.INDEX[TG.LABEL_MODES[g]["M2"]]]))
        else:
            raise ValueError(m)
        if g.startswith("use_"):
            cols[-1] = use_label(cols[-1])
        if g == "push_recent" and len(truth_ep):
            t = _times(truth_ep, t_ep)
            cols[-1] = push_label(cols[-1], t - t[0], world)
    return np.stack(cols, axis=1)


def episode_labels(data, guesses, modes=None, rows=None):
    """labels() episode by episode with each episode's clock and world, aligned with data rows (N, K).
    rows: a bool mask over data rows; only those rows are returned (labels still use the whole episode)."""
    out = []
    for a, b in episode_slices(data.epi):
        if rows is not None and not rows[a:b].any():
            continue
        y = labels(data.truth[a:b], guesses, modes, data.t[a:b], world_of(data, int(data.epi[a])))
        out.append(y if rows is None else y[rows[a:b]])
    return np.concatenate(out) if out else np.zeros((0, len(guesses)))


EVENT_NAMES = ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]


def event_tags(truth_ep, t_ep):
    """Slice tags at FULL rate for one episode (before any stride): (T, 4) array and EVENT_NAMES.
    slip_seen / sat_seen = 1 from the first tick of the first slip_flag_* / saturated event on; t_to_fall = s to the
    first bad step (fall or blow-up) if the episode falls at all (a fall flag anywhere), NaN if it never falls; < 0
    after that step. A blow-up with no fall flag is not a fall: NaN. Metadata, never an input."""
    t = _times(truth_ep, t_ep)
    ev = np.zeros((len(t), len(EVENT_NAMES)))
    if not len(t):
        return ev, list(EVENT_NAMES)
    slip = (truth_ep[:, [TG.INDEX[f"slip_flag_{w}"] for w in TG.WHEELS]] > 0.5).any(1)
    ev[:, 0] = t - t[0]
    ev[:, 1] = np.maximum.accumulate(slip)
    ev[:, 2] = np.maximum.accumulate(truth_ep[:, TG.INDEX["saturated"]] > 0.5)
    f, _ = first_bad(truth_ep)
    falls = bool((truth_ep[:, TG.INDEX["fall"]] > 0.5).any())   # contract b: the first bad step, if it ever falls
    ev[:, 3] = t[f] - t if f is not None and falls else np.nan
    return ev, list(EVENT_NAMES)


# use = |tau| / limit(qdot). The motor clips tau to the limit, so a real use is <= 1; above that it is the limit
# taken one step after tau, and near no-load speed the limit -> 0 makes the ratio blow up (2.8e6 seen, 23 Nov).
USE_UNDEFINED = 5.0                                  # B: above this the ratio has no meaning -> NaN (left out)
USE_CLIP = 2.0                                       # A: the rest clipped here


def use_label(u):
    u = np.where(u > USE_UNDEFINED, np.nan, u)
    return np.minimum(u, USE_CLIP)


@dataclass
class Bundle:
    """Samples for the feature path."""
    X: np.ndarray                   # (N, features)
    Y: np.ndarray                   # (N, K)
    nxt: np.ndarray                 # (N, 38) next frame's physical part (gyro, gravity, q, qdot), for H5
    act: np.ndarray                 # (N, 16) the action sent at this step (it shapes the next frame)
    has_nxt: np.ndarray             # (N,) bool
    epi: np.ndarray
    t: np.ndarray
    events: np.ndarray              # (N, E) full-rate tags (event_tags, EVENT_NAMES) for "event seen" slices
    guesses: list
    kinds: list
    layer_cols: dict
    event_names: list = None        # names of the events columns (EVENT_NAMES); None in old bundles
    tick: np.ndarray = None         # (N,) step index within the episode


NEXT_COLS = np.r_[3:41]


def fill_stats(data, cfg, ids):
    """Channel mean and std over TRAINING episodes, for the random fill."""
    rows = np.isin(data.epi, list(ids))
    for a, b in episode_slices(data.epi):                 # only the rows that reach training: before the first bad step
        if rows[a]:
            fell = np.flatnonzero(_bad(data.truth[a:b]))
            if len(fell):
                rows[a + fell[0]:b] = False
    frames = (data.seen if cfg.seen == "seen" else data.clean)[rows]
    ch = sense.frame_channels(frames, cfg.use_cmd, cfg.physics)
    return ch.mean(0), np.maximum(ch.std(0), 1e-6)


def _fill(cfg, e, stats, fill):
    """The start fill for episode e. Random fills are seeded by the episode id, so runs repeat exactly."""
    if fill is not None:
        return fill
    if cfg.fill == "user":
        return None                                       # sense.raw_fill
    if cfg.fill == "random":
        if stats is None:
            raise ValueError("random fill needs fill_stats from the training episodes")
        return sense.fill_random(stats[0], stats[1], np.random.default_rng(int(e)))
    return sense.FILLS[cfg.fill]


def features(data, cfg, guesses, ids=None, modes=None, fill=None, stats=None):
    """Build the feature-path samples for the episodes in ids (all if None)."""
    X, Y, NX, AC, HN, EP, TT, EV, TK = [], [], [], [], [], [], [], [], []
    frames_all = data.seen if cfg.seen == "seen" else data.clean
    for a, b in episode_slices(data.epi):
        e = int(data.epi[a])
        if ids is not None and e not in ids:
            continue
        fr, tr = frames_all[a:b], data.truth[a:b]
        phys = data.phys.get(_driver_of(data, e), sense.PHYS)
        ch = sense.frame_channels(fr, cfg.use_cmd, cfg.physics, phys)
        F = sense.history_features(ch, cfg.n_raw, cfg.n_thin, cfg.thin_every, cfg.fades_s, cfg.use_count,
                                   _fill(cfg, e, stats, fill), cfg.use_mask)
        keep = np.arange(0, b - a, cfg.stride)
        if cfg.drop_after_fall:
            fell = np.flatnonzero(_bad(tr))
            if len(fell):
                keep = keep[keep < fell[0]]
        y = labels(tr, guesses, modes, data.t[a:b], world_of(data, e))
        ev, _ = event_tags(tr, data.t[a:b])                 # full rate, then the kept rows
        nxt = np.zeros((b - a, len(NEXT_COLS)))
        nxt[:-1] = fr[1:, NEXT_COLS]
        has = np.ones(b - a, bool)
        has[-1] = False
        has[:-1] &= ~_bad(tr)[1:]                         # the next frame must not be the fall or blow-up frame
        X.append(F[keep].astype(np.float32)); Y.append(y[keep]); NX.append(nxt[keep]); AC.append(data.sent[a:b][keep])
        HN.append(has[keep]); EP.append(np.full(len(keep), e)); TT.append(data.t[a:b][keep]); EV.append(ev[keep])
        TK.append(keep)
    lc = sense.layer_columns(cfg.n_ch(), cfg.n_raw, cfg.n_thin, len(cfg.fades_s), cfg.use_count, cfg.use_mask)
    Xc = np.concatenate(X)
    always = ("count", "mask")
    keep_cols = np.concatenate([lc[k] for k in ("F1", "F2", "F3") + always if k in lc and (k in cfg.layers or k in always)])
    new_cols, start = {}, 0
    for k in ("F1", "F2", "F3") + always:
        if k in lc and (k in cfg.layers or k in always) and len(lc[k]):
            new_cols[k] = np.arange(start, start + len(lc[k]))
            start += len(lc[k])
    return Bundle(X=Xc[:, keep_cols].astype(np.float32), Y=np.concatenate(Y).astype(np.float32),
                  nxt=np.concatenate(NX).astype(np.float32), act=np.concatenate(AC).astype(np.float32),
                  has_nxt=np.concatenate(HN), epi=np.concatenate(EP), t=np.concatenate(TT).astype(np.float32),
                  events=np.concatenate(EV).astype(np.float32), guesses=list(guesses),
                  kinds=[TG.KIND[g] for g in guesses], layer_cols=new_cols, event_names=list(EVENT_NAMES),
                  tick=np.concatenate(TK).astype(np.int64))


def sequences(data, cfg, guesses, ids, modes=None, fill=None, max_len=None, stats=None, with_f12=True, score_stride=0):
    """Sequence path (H3 GRU, fade method C): whole episodes, padded. F1+F2 come from sense.py; the model makes F3."""
    out = []
    frames_all = data.seen if cfg.seen == "seen" else data.clean
    for a, b in episode_slices(data.epi):
        e = int(data.epi[a])
        if e not in ids:
            continue
        fr, tr = frames_all[a:b], data.truth[a:b]
        y = labels(tr, guesses, modes, data.t[a:b], world_of(data, e))   # on the whole episode: no censor at max_len
        ev, _ = event_tags(tr, data.t[a:b])
        if max_len:
            fr, tr, b = fr[:max_len], tr[:max_len], a + min(b - a, max_len)
            y, ev = y[:max_len], ev[:max_len]
        phys = data.phys.get(_driver_of(data, e), sense.PHYS)
        ch = sense.frame_channels(fr, cfg.use_cmd, cfg.physics, phys)
        act = data.sent[a:b].astype(np.float32)
        fell = np.flatnonzero(_bad(tr))
        if cfg.drop_after_fall and len(fell):    # cut BEFORE the history is built: a blow-up frame (NaN, 1e6) reaches
            ch = ch.copy()                       # neither f12 nor the net (NaN in a masked step still poisons backward)
            ch[fell[0]:] = 0.0
            act = act.copy()
            act[fell[0]:] = 0.0
        if with_f12:
            F = sense.history_features(ch, cfg.n_raw, cfg.n_thin, cfg.thin_every, (1.0,), False, _fill(cfg, e, stats, fill))
            f12 = F[:, : cfg.n_ch() * (cfg.n_raw + cfg.n_thin)]
        else:                       # nets.py A-D gather their rows from ch: no f12 (~83 GB at 32k episodes)
            f12 = np.zeros((len(ch), 0), np.float32)
        valid = np.ones(len(fr), bool)
        if cfg.drop_after_fall and len(fell):
            valid[fell[0]:] = False                       # after the cut nothing is scored
        if score_stride:            # score only every stride-th step, as the feature path samples (fair vs H1)
            valid &= np.arange(len(fr)) % score_stride == 0
        nxt = np.zeros((len(fr), len(NEXT_COLS)))
        nxt[:-1] = fr[1:, NEXT_COLS]
        has = valid.copy()
        has[-1] = False
        has[:-1] &= ~_bad(tr)[1:]                         # never a fall or blow-up frame as the next-frame target
        out.append(dict(ch=ch.astype(np.float32), f12=f12.astype(np.float32), y=y.astype(np.float32),
                        nxt=nxt.astype(np.float32), act=act, valid=valid, has_nxt=has,
                        epi=e, t=data.t[a:b], events=ev.astype(np.float32), tick=np.arange(len(fr))))
    return out


def world_of(data, e):
    """The world row (dict) of episode e."""
    r = np.flatnonzero(data.world_epi == e)
    return dict(zip(data.world_names, data.worlds[r[0]])) if len(r) else {}


def _driver_of(data, e):
    w = world_of(data, e)
    return int(w.get("driver", 0))
