"""One trainer for every Stage 2 arm (build contract C, 25 Nov; test plan 20.1 #1, #2, #6; graph v2 E1, N6).

The same for every arm, so the screen compares designs and nothing else:
  sampler     one logical batch = `batch_episodes` (8) whole train episodes. The episode order is a pure function of
              (train keys, seed, update): epoch k is permutation k of the train episodes sorted by key, and the batches
              run on across epochs. Every arm with the same seed sees the same episodes in the same order.
  updates     a fixed number per run (`updates`, or `passes` over the train episodes). No early stopping. The best
              val_fit score is kept as checkpoint/best.pt for the report only; every output uses the last weights.
  micro       micro-batches of 1/2/4/8 episodes with exact accumulation: each micro-batch adds sum(loss) / N, where N is
              the label count of the whole logical batch (known on the host before the update), and every micro-batch
              is padded to the logical batch's longest episode. So the gradient does not depend on the micro size.
  schedule    AdamW; lr warms up linearly over the first `warmup` (5 %) of the updates, then a cosine down to
              `lr_end` (0.05) x lr; the gradient is clipped once per update, after the accumulation.
  precision   fp32 by default, TF32 off. "bf16" = autocast around the forward only; nets.py keeps recurrences,
              averages, log sigma and the heads in float32, and the losses and reductions here are float32.
  host sync   none per batch: loss parts and grad norms are summed on the device and read once per log step.
  checkpoint  atomic, two generations (slot0 / slot1, written in turn), SHA-256 in a sidecar json, full RNG and
              sampler state (the update counter), every `ckpt_every_s` (300 s) and at the end. Resume key = SHA-256
              of (config, code snapshot, data manifest, split, seed, precision): a checkpoint with another key is
              refused, a corrupt one is skipped for the older generation.
  outputs     metrics.jsonl (per log step: loss parts, per-head gain over the prior on a fixed val_fit subset, lr,
              grad norm, updates/s, GPU memory, supervised ticks), checkpoint/, calibration.json, one prediction file
              per scored set at full 50 Hz ({set}_pred.npz, Phase 1 contract (a) keys plus epi_key), DONE.json last.
  calibration c_k = sqrt(mean z^2) per amount head, fitted on val_fit, scored on val_score (and val_heldout).

Data comes from a Source: PackedSource (s2data pack + split.json + clean.filters: the job) or train.py's legacy
collect folders (LegacySource). Inputs per step: the seen frame (60 channels, `frame`) and the features.py groups
(`features: {...}`); fill entries are set to the training mean, so the net's normalisation makes them exactly 0
(zero_after_norm). The test set is never opened: PackedSource opens the pack through open_packed, which refuses it.

Arms: nets.ARCHS, plus "h1" here (the H1 core without H2 / H5 as an episode model on the same sampler: F1 + F2 rows,
their mask and the F3 fades, built on the device from the channel stream; the reference arm H1_noH5).

usage (through train.py): python train.py --pack <pack dir> --split <split.json> --config <run.json> --out <run dir>
"""
import contextlib
import hashlib
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np

import dataset as DS
import features as FE
import sense
import targets as TG

LOG = logging.getLogger("s2.trainer")
HERE = Path(__file__).resolve().parent
TRAIN = dict(updates=None, passes=None, batch_episodes=8, micro=8, lr=1e-3, wd=1e-4, warmup=0.05, lr_end=0.05,
             clip=1.0, seed=0, precision="fp32", log_every=50, fit_subset=64, ckpt_every_s=300.0, ckpt_every=0,
             pred_batch=32, max_len=None, select_heads="default")
NOT_IN_KEY = ("ckpt_every_s", "ckpt_every", "pred_batch", "_kill_at")     # change no weight: left out of the resume key
CODE = ["trainer.py", "nets.py", "guesser.py", "features.py", "dataset.py", "targets.py", "sense.py", "worlds.py",
        "s2data/pack.py", "s2data/split.py", "s2data/clean.py"]
FIT_SUBSET_SEED = 12345        # the val_fit subset for the per-head gain: the same episodes for every arm and seed
SLOTS = ("slot0", "slot1")
PRED_SETS = ("val_score", "val_heldout")


class Killed(RuntimeError):
    """Raised by the `_kill_at` test hook: the run stops as if the process were killed (no final checkpoint)."""


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def code_hash(files=CODE):
    """SHA-256 over the code that shapes a run (file names and bytes)."""
    h = hashlib.sha256()
    for f in files:
        p = HERE / f
        h.update(f.encode())
        h.update(p.read_bytes() if p.exists() else b"<missing>")
    return h.hexdigest()


def train_cfg(cfg):
    tr = {**TRAIN, **cfg.get("train", {})}
    bad = set(cfg.get("train", {})) - set(TRAIN) - {"_kill_at"}
    if bad:
        raise ValueError(f"unknown train keys: {sorted(bad)}")
    if tr["precision"] not in ("fp32", "bf16"):
        raise ValueError(f"precision {tr['precision']!r}: fp32 or bf16")
    if tr["batch_episodes"] % tr["micro"]:
        raise ValueError(f"micro {tr['micro']} must divide batch_episodes {tr['batch_episodes']}")
    return tr


def select_set(spec, guesses):
    """Heads the per-guess selection score averages over. "default": every head a later stage reads (targets.READER
    not empty), minus motor (kept out of ranking until N4, the driver-cap leak, is measured: test plan 20.1 #9)."""
    if spec in (None, "default"):
        return [g for g in guesses if TG.READER.get(g) and g != "motor"]
    miss = [g for g in spec if g not in guesses]
    if miss:
        LOG.warning("select_heads not among this run's guesses, left out: %s", miss)
    return [g for g in guesses if g in spec]


# ----------------------------------------------------------------------------- sources
def hold_last(fr):
    """Non-finite frame entries take the last finite value of that channel (0 before any): causal, what a robot does
    with a dropped reading. The rows stay unsupervised (clean.filters masks them); this only keeps the running
    features (sums, stores, fades) finite after them."""
    fr = np.array(fr, dtype=np.float64)
    bad = ~np.isfinite(fr)
    if not bad.any():
        return fr
    for j in np.flatnonzero(bad.any(0)):
        col = fr[:, j]
        ok = ~bad[:, j]
        idx = np.where(ok, np.arange(len(col)), -1)
        idx = np.maximum.accumulate(idx)
        fr[:, j] = np.where(idx >= 0, col[np.maximum(idx, 0)], 0.0)
    return fr


class PackedSource:
    """Episodes of an s2data pack. Sets: split.SETS (train, val_fit, val_score, val_heldout); test is never opened.
    Supervised rows = clean.filters: before the cut, every frame finite; blow-up episodes leave train (still counted).
    train_frac < 1: the first share of a fixed shuffle of the train keys (nested: 25 % inside 50 %)."""

    def __init__(self, pack_dir, split_json=None, verify_hashes=True, train_frac=1.0, filters=None):
        from s2data import pack as PK, split as SP, clean as CL
        self.view = PK.open_packed(pack_dir, SP.SETS, verify_hashes=verify_hashes)
        man = self.view.manifest
        if split_json is not None:
            sp = SP.load_split(split_json)
            if man.get("split_hash") not in (None, sp["split_hash"]):
                raise ValueError(f"pack {pack_dir} was built from split {man.get('split_hash')}, not "
                                 f"{sp['split_hash']} ({split_json})")
        self.split_id = man.get("split_hash")
        self.data_id = sha_bytes(canon({k: v["sha256"] for k, v in man["files"].items()}).encode())
        fil = filters if filters is not None else CL.filters(self.view)
        self.row_ok, self.train_rows = np.asarray(fil["row_ok"]), np.asarray(fil["train_rows"])
        self.blow = np.asarray(fil["episode_blowup"])
        self.sets = {}
        for s in SP.SETS:
            code = SP.SETS.index(s)
            eps = [int(e) for e in self.view.eps if int(self.view.a["epi_set"][e]) == code]
            if s == "train":
                eps = [e for e in eps if not self.blow[e]]
            self.sets[s] = sorted(eps, key=lambda e: self.view.keys[e])
        self.dropped_blowup = int(sum(self.blow[e] for e in self.view.eps
                                      if self.view.set_of(e) == "train"))
        if train_frac < 1.0:
            ids = list(self.sets["train"])
            np.random.default_rng(1000).shuffle(ids)
            keep = set(ids[:max(1, int(train_frac * len(ids)))])
            self.sets["train"] = [e for e in self.sets["train"] if e in keep]
        self.fit_set = "val_fit"
        self.score_sets = PRED_SETS
        self.stride = 1

    def episode(self, s, e):
        ep = self.view.episode(e, names=("seen", "truth", "act", "t", "tick", "events"))
        a, b = ep["rows"]
        rows = self.train_rows if s == "train" else self.row_ok
        return dict(frames=np.asarray(ep["seen"]), truth=np.asarray(ep["truth"]), t=np.asarray(ep["t"], np.float64),
                    tick=np.asarray(ep["tick"], np.int64), events=np.asarray(ep["events"], np.float32),
                    world=ep["world"], phys=self.view.manifest["phys"].get(ep["driver"], {}), key=ep["key"], epi=e,
                    ok=rows[a:b].copy())


class LegacySource:
    """train.py's collect folders (dataset.load + dataset.split): sets train, val (+ test with final). Supervised rows:
    before the first bad step (drop_after_fall), as the Phase 1 sequence path; val / test scored every `stride` steps
    (the feature path's rows, so compare() joins H1 and the nets); train episodes cut at max_len."""

    def __init__(self, data, sp, fc, final=False):
        self.data, self.fc = data, fc
        self.sets = {s: sorted(int(i) for i in sp[s]) for s in ("train", "val") + (("test",) if final else ())}
        self.slices = {int(data.epi[a]): (a, b) for a, b in DS.episode_slices(data.epi)}
        self.data_id = data.digest
        self.split_id = sha_bytes(canon({s: v for s, v in self.sets.items() if s != "test"}).encode())
        self.fit_set, self.score_sets, self.stride = "val", ("val",) + (("test",) if final else ()), fc.stride
        self.dropped_blowup = 0

    def episode(self, s, e):
        d, (a, b) = self.data, self.slices[e]
        tr, t = d.truth[a:b], d.t[a:b]
        ok = np.ones(b - a, bool)
        f, _ = DS.first_bad(tr)
        if self.fc.drop_after_fall and f is not None:
            ok[f:] = False
        return dict(frames=(d.seen if self.fc.seen == "seen" else d.clean)[a:b], truth=tr, t=np.asarray(t, np.float64),
                    tick=np.arange(b - a, dtype=np.int64), events=DS.event_tags(tr, t)[0].astype(np.float32),
                    world=DS.world_of(d, e), phys=d.phys.get(DS._driver_of(d, e), sense.PHYS), key=str(e), epi=e,
                    ok=ok)

    def inputs(self, ep):
        x = sense.frame_channels(np.asarray(ep["frames"]), self.fc.use_cmd, self.fc.physics, ep["phys"])
        return x, np.zeros(x.shape, bool)


def packed_inputs(cfg):
    """The input builder of a trainer config: the seen frame (60, `frame`) and the features.py groups."""
    fcfg = FE.Config.from_dict(cfg.get("features"))
    use_frame = bool(cfg.get("frame", True))
    use_feat = FE.size(fcfg) > 0
    if not use_frame and not use_feat:
        raise ValueError("no inputs: frame is off and no features group is on")

    def build(ep):
        fr = hold_last(ep["frames"])
        parts, fills = [], []
        if use_frame:
            parts.append(fr)
            fills.append(np.zeros(fr.shape, bool))
        if use_feat:
            v, f = FE.batch(fr, fcfg, ep["phys"] or None)
            parts.append(v)
            fills.append(np.asarray(f, bool))
        return np.concatenate(parts, 1), np.concatenate(fills, 1)
    names = (FE.frame_names() if use_frame else []) + FE.names(fcfg)
    return build, names


# ----------------------------------------------------------------------------- data on the device
class Store:
    """One set's episodes as flat rows plus an index. x (N + 1, C) and y (N + 1, K) float32; the last row is the pad
    row (x = channel mean, so 0 after normalisation; y = NaN, so never a label). resident: the rows live on the compute
    device (train, val_fit: what training reads); else in host RAM, moved chunk by chunk when scored (20.1 #4)."""

    def __init__(self, eps, X, Y, sup, lens, meta, device, with_y=True, resident=True):
        import torch
        self.eps, self.lens = list(eps), np.asarray(lens, np.int64)
        self.off = np.r_[0, np.cumsum(self.lens)].astype(np.int64)
        self.pad_row = int(self.off[-1])
        self.meta = meta                                           # per episode: key, epi, tick, t, events, ok
        self.Y_host, self.sup = Y, sup                             # host labels (NaN off the supervised rows)
        self.device = torch.device(device)
        home = self.device if resident else torch.device("cpu")
        self.x = torch.as_tensor(X).to(home)
        self.y = torch.as_tensor(Y).to(home) if with_y else None
        self.off_t = torch.as_tensor(self.off).to(home)            # the index lives where the rows live
        self.lens_t = torch.as_tensor(self.lens).to(home)

    def __len__(self):
        return len(self.eps)

    def gather(self, members, L):
        """Rows of episodes `members` (host array, or an index tensor where the rows live), padded to L with the pad
        row -> (x, y) on the compute device. With a resident store and an index tensor on the device nothing is
        copied from the host: the batch is built on the device."""
        import torch
        m = torch.as_tensor(np.asarray(members, np.int64)) if not torch.is_tensor(members) else members
        m = m.to(self.x.device)
        ar = torch.arange(L, device=self.x.device)
        it = torch.where(ar.view(1, -1) < self.lens_t[m].view(-1, 1), self.off_t[m].view(-1, 1) + ar.view(1, -1),
                         self.pad_row)
        x, y = self.x[it], (None if self.y is None else self.y[it])
        if self.x.device != self.device:
            x = x.to(self.device)
            y = None if y is None else y.to(self.device)
        return x, y


class Prepared:
    """Everything a run needs from the data, shared by every arm with the same inputs and labels (gpu_worker can
    keep one per device): stores, scalers, label counts, base rates. key = what it depends on."""


def prepare(src, cfg, device="cpu", sets=None, inputs=None):
    """Read the source once: inputs per episode, labels, supervised rows; fit the channel and label scalers on the
    supervised train rows (fill entries left out); fill entries -> channel mean; rows off the supervised mask -> NaN
    labels (and channel mean inputs after the cut, so a blow-up frame never reaches the net)."""
    tr = train_cfg(cfg)
    build, names = inputs if inputs is not None else packed_inputs(cfg)
    guesses = TG.DEFAULT_GUESSES if cfg.get("guesses", "default") == "default" else list(cfg["guesses"])
    modes = cfg.get("modes")
    sets = sets or (("train", src.fit_set) + tuple(s for s in src.score_sets if s != src.fit_set))
    raw = {}
    for s in sets:
        rows = []
        for e in src.sets.get(s, []):
            ep = src.episode(s, e)
            x, fill = build(ep)
            y = DS.labels(ep["truth"], guesses, modes, ep["t"], ep["world"]).astype(np.float32)
            ok = ep["ok"]
            if s == "train" and tr["max_len"]:
                n = int(tr["max_len"])
                x, fill, y, ok = x[:n], fill[:n], y[:n], ok[:n]
                ep = {**ep, "tick": ep["tick"][:n], "t": ep["t"][:n], "events": ep["events"][:n]}
            rows.append((ep, np.asarray(x, np.float32), np.asarray(fill, bool), y, np.asarray(ok, bool)))
        raw[s] = rows
    # guesses with no label on the supervised train rows (older data) are dropped, as train.resolve does
    has = np.zeros(len(guesses), bool)
    for _, _, _, y, ok in raw["train"]:
        has |= np.isfinite(y[ok]).any(0)
    if not has.all():
        LOG.warning("guesses without labels in the training episodes, dropped: %s",
                    [g for g, h in zip(guesses, has) if not h])
    keep = np.flatnonzero(has)
    guesses = [guesses[i] for i in keep]
    kinds = [TG.KIND[g] for g in guesses]
    g_i = [i for i, k in enumerate(kinds) if k == "gauss"]
    b_i = [i for i, k in enumerate(kinds) if k == "bern"]
    C = len(names)
    # scalers, float64 sums over the supervised train rows (chunked by episode)
    sx, sxx, nx = np.zeros(C), np.zeros(C), np.zeros(C)
    K = len(guesses)
    sy, syy, ny = np.zeros(K), np.zeros(K), np.zeros(K)
    for _, x, fill, y, ok in raw["train"]:
        m = ok[:, None] & ~fill & np.isfinite(x)
        xs = np.where(m, x.astype(np.float64), 0.0)
        sx += xs.sum(0)
        sxx += (xs ** 2).sum(0)
        nx += m.sum(0)
        yy = y[:, keep][ok]
        f = np.isfinite(yy)
        yz = np.where(f, yy, 0.0).astype(np.float64)
        sy += yz.sum(0)
        syy += (yz ** 2).sum(0)
        ny += f.sum(0)
    with np.errstate(all="ignore"):
        ch_m = np.nan_to_num(sx / nx)
        ch_s = np.maximum(np.nan_to_num(np.sqrt(np.maximum(sxx / nx - ch_m ** 2, 0)), nan=1.0), FE.EPS)
        y_m = np.nan_to_num(sy / ny)
        y_sd = np.nan_to_num(np.sqrt(np.maximum(syy / ny - y_m ** 2, 0)), nan=1.0)
    ch_s = np.where(nx > 0, ch_s, 1.0)
    y_mean, y_s = np.zeros(K), np.ones(K)
    y_mean[g_i], y_s[g_i] = y_m[g_i], np.maximum(y_sd[g_i], 1e-6)
    base = np.nan_to_num(y_m[b_i], nan=0.5) if b_i else np.zeros(0)   # bern mean = base rate on the train rows
    p = Prepared()
    p.guesses, p.kinds, p.g, p.b, p.names, p.modes = guesses, kinds, g_i, b_i, names, modes
    p.ch_m, p.ch_s, p.y_m, p.y_s, p.base = ch_m.astype(np.float32), ch_s.astype(np.float32), y_mean, y_s, base
    p.stores, p.src, p.stride, p.device = {}, src, src.stride, device
    p.fit_set, p.score_sets = src.fit_set, tuple(src.score_sets)
    p.dropped_blowup = src.dropped_blowup
    p.key = sha_bytes(canon(dict(data=src.data_id, split=src.split_id, features=cfg.get("features"),
                                 frame=cfg.get("frame", True), guesses=guesses, modes=modes,
                                 max_len=tr["max_len"], sets={s: [r[0]["key"] for r in raw[s]] for s in sets},
                                 inputs=names)).encode())
    for s in sets:
        X, Y, lens, sup, meta = [], [], [], [], []
        for ep, x, fill, y, ok in raw[s]:
            x = np.where(fill | ~np.isfinite(x), ch_m[None], x)
            last = np.flatnonzero(ok)
            x[(last[-1] + 1 if len(last) else 0):] = ch_m              # after the cut: the mean (0 after scaling)
            y = y[:, keep]
            y = np.where(ok[:, None], y, np.nan).astype(np.float32)
            X.append(x.astype(np.float32))
            Y.append(y)
            lens.append(len(x))
            sup.append(ok)
            meta.append(dict(key=ep["key"], epi=int(ep["epi"]), tick=ep["tick"], t=ep["t"], events=ep["events"]))
        X.append(ch_m[None].astype(np.float32))                    # the pad row
        Y.append(np.full((1, K), np.nan, np.float32))
        on = s in ("train", src.fit_set)
        st = Store([m["epi"] for m in meta], np.concatenate(X), np.concatenate(Y), sup, lens, meta, device,
                   with_y=on, resident=on)
        Yh = st.Y_host[:-1]
        fg = np.isfinite(Yh[:, g_i]).sum(1) if g_i else np.zeros(len(Yh))
        fb = np.isfinite(Yh[:, b_i]).sum(1) if b_i else np.zeros(len(Yh))
        st.cnt_g = np.add.reduceat(fg, st.off[:-1]) if len(st) else np.zeros(0)
        st.cnt_b = np.add.reduceat(fb, st.off[:-1]) if len(st) else np.zeros(0)
        st.n_sup = np.array([int(o.sum()) for o in sup], np.int64)
        p.stores[s] = st
    LOG.info("prepared %s: %d channels, %d guesses; %s", p.key[:12], C, K,
             {s: (len(st), int(st.lens.sum())) for s, st in p.stores.items()})
    return p


# ----------------------------------------------------------------------------- the reference arm H1 (no H2, no H5)
def _h1_class():
    import torch
    import guesser as GS
    import nets

    class H1Seq(nets.Base):
        """H1 core as an episode model: per step, F1 (10 newest frames) + F2 (8 thin rows, ages 10-45) of the
        normalised channels (zero before the start: zero_after_norm), their 18-entry mask, and F3 = bias-corrected
        fades of the channels (extra["fades_s"], default 1 and 3 s) -> MLP (c.hidden) -> heads. Streams like nets.py."""

        def __init__(self, c, n_f12, s=None):
            super().__init__(c, n_f12, tuple(c.hidden)[-1])
            ages = sense.ages(c.n_raw, c.n_thin, c.extra.get("thin_every", 5))
            self.register_buffer("row_age", torch.tensor(ages, dtype=torch.float32))
            self.fades = tuple(float(f) for f in c.extra.get("fades_s", (1.0, 3.0)))
            self.depth = max(ages) + 1
            n_in = len(ages) * c.n_ch + len(self.fades) * c.n_ch + len(ages)
            self.net = GS.mlp((n_in,) + tuple(c.hidden), c.act, last_act=True)

        def trunk(self, x):
            B, T, C = x.shape
            rows = nets.gather_rows(x, self.row_age).reshape(B, T, -1)
            f3 = nets.slow_fades(x, self.fades, scan=self.scan).to(x.dtype)
            t = torch.arange(T, device=x.device, dtype=torch.float32).view(T, 1)
            mask = (self.row_age.view(1, -1) <= t).to(x.dtype).unsqueeze(0).expand(B, T, -1)
            return self.net(torch.cat([rows, f3, mask], -1))

        def zero_state(self, B, ref):
            return {"buf": ref.new_zeros(B, self.depth, self.c.n_ch), "fade": None}

        def trunk_step(self, x, st, t):
            B = x.shape[0]
            buf, rows = nets.ring_rows(st["buf"], x, self.row_age, t)
            fade, f3 = nets.fades_step(st["fade"], x, t, self.fades)
            mask = (self.row_age <= t).to(x.dtype).view(1, -1).expand(B, -1)
            h = self.net(torch.cat([rows.flatten(1).to(x.dtype), f3.to(x.dtype), mask], -1))
            return h, {"buf": buf, "fade": fade}
    return H1Seq


def arms():
    """Every arm the trainer builds: nets.ARCHS and the reference arm h1."""
    import nets
    return list(nets.ARCHS) + ["h1"]


def build_model(prep, cfg):
    import torch
    import guesser as GS
    import nets
    net = dict(cfg.get("net", {}))
    arch = cfg.get("arch") or net.pop("seq_arch", None)
    net.pop("seq_arch", None)
    if arch not in arms():
        raise ValueError(f"arch {arch!r}: one of {arms()}")
    extra = {**net.pop("extra", {}), "arch": arch, "thin_every": net.pop("thin_every", 5)}
    if "fades_s" in net:
        extra["fades_s"] = list(net.pop("fades_s"))
    for k in ("h2_filters", "h5_summary", "temporal"):
        if net.get(k):
            raise ValueError(f"net.{k} = {net[k]}: not an arm option in the trainer (H2 / H5 / legacy GRU path)")
        net.pop(k, None)
    floor = [TG.SIGMA_FLOOR[g] for g in prep.guesses if TG.KIND[g] == "gauss"]
    c = GS.Cfg(n_in=0, n_ch=len(prep.names), kinds=list(prep.kinds), slices={}, sigma_floor=floor, extra=extra, **net)
    model = _h1_class()(c, 0) if arch == "h1" else nets.build(c, 0)
    dev = prep.device
    model = model.to(dev)
    model.ch_m.copy_(torch.as_tensor(prep.ch_m))
    model.ch_s.copy_(torch.as_tensor(prep.ch_s))
    model.sc.y_m.copy_(torch.as_tensor(prep.y_m, dtype=torch.float32))
    model.sc.y_s.copy_(torch.as_tensor(prep.y_s, dtype=torch.float32))
    model.base_rate = prep.base
    pos_weight = torch.tensor(np.clip((1 - prep.base) / np.maximum(prep.base, 1e-3), 1, 50), dtype=torch.float32)
    GS.set_logit_shift(model, -torch.log(pos_weight))       # weighted BCE learns logit(p) + log w
    return model, c, pos_weight.to(dev)


# ----------------------------------------------------------------------------- sampler and schedule
class Sampler:
    """Batches of `batch` positions into the train episode list: epoch k = permutation k (seeded by (seed, k)) of the
    list sorted by key; batches run on across epochs. Stateless apart from the update counter."""

    def __init__(self, n, seed, batch):
        if n < 1:
            raise ValueError("no train episodes")
        self.n, self.seed, self.batch = n, int(seed), int(batch)
        self._orders = {}

    def order(self, k):
        if k not in self._orders:
            if len(self._orders) > 4:
                self._orders.clear()
            self._orders[k] = np.random.default_rng([self.seed, k]).permutation(self.n)
        return self._orders[k]

    def batch_at(self, u):
        pos = np.arange(u * self.batch, (u + 1) * self.batch)
        return np.array([self.order(int(q // self.n))[q % self.n] for q in pos], np.int64)

    def receipt(self, updates, keys):
        """SHA-256 of the ordered episode keys of every update: equal across arms means the same training stream."""
        h = hashlib.sha256()
        for u in range(updates):
            h.update(("|".join(keys[i] for i in self.batch_at(u)) + "\n").encode())
        return h.hexdigest()


def lr_at(u, U, lr, warmup=0.05, end=0.05):
    """Linear warm-up over round(warmup U) updates (>= 1), then a cosine from lr to end x lr."""
    W = max(1, int(round(warmup * U)))
    if u < W:
        return lr * (u + 1) / W
    q = (u - W) / max(1, U - W)
    return lr * (end + (1 - end) * 0.5 * (1 + math.cos(math.pi * q)))


def n_updates(tr, n_train):
    if tr["updates"]:
        return int(tr["updates"])
    if tr["passes"]:
        return int(math.ceil(tr["passes"] * n_train / tr["batch_episodes"]))
    raise ValueError("train needs `updates` (or `passes`): the budget is fixed, the same for every arm")


# ----------------------------------------------------------------------------- loss (exact accumulation)
def loss_sums(model, o, y, pos_weight):
    """(sum of amount NLL entries, sum of weighted yes/no CE entries), float32, NaN labels left out. The caller
    divides by the logical batch's counts, so micro-batches add up to the full-batch loss."""
    import torch
    import torch.nn.functional as F
    import guesser as GS
    zero = torch.zeros((), device=y.device)
    ns = cs = zero
    if model.g:
        nll, _ = GS._gauss_nll(model, o, y)
        ns = nll.float().sum()
    if model.b:
        yb = y[..., model.b]
        ok = torch.isfinite(yb)
        ce = F.binary_cross_entropy_with_logits(o["logit"].float(), torch.where(ok, yb, torch.zeros_like(yb)),
                                                pos_weight=pos_weight, reduction="none")
        cs = torch.where(ok, ce, torch.zeros_like(ce)).sum()
    return ns, cs


def accumulate(model, store, mem, micro, pos_weight, precision="fp32", mem_dev=None):
    """Backward of one logical batch (store episodes `mem`, host array) in micro-batches of `micro` episodes, each
    padded to the batch's longest episode and divided by the batch's label counts (host numbers): the summed gradient
    is the full-batch gradient. mem_dev: the same indices already on the device (fit passes its row of the batch
    table, so no host copy per batch). Returns the (amount, yes/no) loss parts as device tensors (no host read)."""
    L = int(store.lens[mem].max())
    Ng, Nb = max(float(store.cnt_g[mem].sum()), 1.0), max(float(store.cnt_b[mem].sum()), 1.0)
    src = mem if mem_dev is None else mem_dev
    tn = tc = 0.0
    for i in range(0, len(mem), micro):
        x, y = store.gather(src[i:i + micro], L)
        with _autocast(store.x.device, precision):
            o = model(None, x)
        ns, cs = loss_sums(model, o, y, pos_weight)
        ln, lc = ns / Ng, cs / Nb
        (ln + lc).backward()
        tn, tc = tn + ln.detach(), tc + lc.detach()
    return tn, tc


def _autocast(device, precision):
    import torch
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=precision == "bf16")


def head_eval(model, store, members, precision, chunk=8):
    """Per-head (sum, count) of GS.head_losses over the given store episodes, on the device (no host read)."""
    import torch
    import guesser as GS
    s = n = None
    model.eval()
    with torch.no_grad():
        for i in range(0, len(members), chunk):
            mb = np.asarray(members[i:i + chunk], np.int64)
            x, y = store.gather(mb, int(store.lens[mb].max()))
            with _autocast(store.x.device, precision):
                o = model(None, x)
            a, b = GS.head_losses(model, o, y)
            s, n = (a, b) if s is None else (s + a, n + b)
    model.train()
    return s, n


# ----------------------------------------------------------------------------- checkpoints
def _atomic_torch(obj, path):
    import torch
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=float)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(ck_dir, slot, state, key):
    """state -> ck_dir/<slot>.pt (atomic), then its sidecar <slot>.json with the SHA-256 and the resume key. A kill
    between the two leaves a sidecar that no longer matches: that generation is skipped, the other one is used."""
    ck_dir = Path(ck_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    p = ck_dir / f"{slot}.pt"
    _atomic_torch(state, p)
    _atomic_json(ck_dir / f"{slot}.json", dict(file=p.name, sha256=sha_file(p), update=int(state["update"]),
                                               resume_key=key, time=time.time()))


def load_checkpoint(ck_dir, key):
    """The newest valid generation as (state, slot, rejected), or (None, None, rejected) when there is none.
    rejected: [(slot, reason)] for generations skipped as corrupt. Raises if a valid generation has another resume
    key (this folder belongs to another config) or if every generation present is corrupt."""
    import torch
    ck_dir = Path(ck_dir)
    found, rejected = [], []
    for slot in SLOTS:
        side, p = ck_dir / f"{slot}.json", ck_dir / f"{slot}.pt"
        if not side.exists() and not p.exists():
            continue
        try:
            meta = json.load(open(side))
        except (OSError, ValueError) as e:
            rejected.append((slot, f"sidecar unreadable: {e}"))
            continue
        if not p.exists():
            rejected.append((slot, "checkpoint file missing"))
            continue
        h = sha_file(p)
        if h != meta.get("sha256"):
            rejected.append((slot, f"SHA-256 {h[:12]} != sidecar {str(meta.get('sha256'))[:12]}"))
            continue
        if meta.get("resume_key") != key:
            raise ValueError(f"{p}: resume key {str(meta.get('resume_key'))[:12]} != this run's {key[:12]} "
                             f"(another config, code, data, split, seed or precision): use a fresh --out")
        found.append((int(meta["update"]), slot, p))
    if rejected:
        LOG.warning("checkpoint generations rejected: %s", rejected)
    if not found:
        if rejected:
            raise RuntimeError(f"{ck_dir}: every checkpoint generation is corrupt: {rejected}")
        return None, None, rejected
    u, slot, p = max(found)
    state = torch.load(p, map_location="cpu", weights_only=False)
    if state.get("resume_key") != key or int(state["update"]) != u:
        raise RuntimeError(f"{p}: content does not match its sidecar")
    return state, slot, rejected


def _rng_state():
    import torch
    st = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng(st):
    import torch
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def resume_key(cfg, prep, tr):
    """SHA-256 of (config, code snapshot, data manifest, split, seed, precision). Test hooks and the checkpoint
    timing are left out: they change no weight."""
    c = {k: v for k, v in cfg.items() if k != "train"}
    c["train"] = {k: v for k, v in tr.items() if k not in NOT_IN_KEY}
    return sha_bytes(canon(dict(config=c, code=code_hash(), data=prep.src.data_id, split=prep.src.split_id,
                                prep=prep.key, seed=tr["seed"], precision=tr["precision"])).encode())


# ----------------------------------------------------------------------------- the fit
def fit(prep, cfg, out):
    """Train one run to its fixed budget, resuming from out/checkpoint if a valid generation is there.
    Returns (model, info). The model holds the LAST weights, calibrated (c_k fitted on the fit set)."""
    import torch
    import guesser as GS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr = train_cfg(cfg)
    dev = prep.device
    if torch.device(dev).type == "cuda":                         # the fp32 reference: no TF32 anywhere
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(tr["seed"])
    model, c, pos_weight = build_model(prep, cfg)
    train = prep.stores["train"]
    keys = [m["key"] for m in train.meta]
    U = n_updates(tr, len(train))
    Bt, micro = tr["batch_episodes"], tr["micro"]
    sampler = Sampler(len(train), tr["seed"], Bt)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["wd"])
    key = resume_key(cfg, prep, tr)
    heads = [prep.guesses[i] for i in model.g] + [prep.guesses[i] for i in model.b]
    sel = select_set(tr["select_heads"], prep.guesses)
    in_sel = np.array([h in sel for h in heads], bool)
    fit_store = prep.stores[prep.fit_set]
    fit_members = np.arange(len(fit_store))
    if len(fit_members) > tr["fit_subset"]:
        fit_members = np.sort(np.random.default_rng(FIT_SUBSET_SEED).choice(len(fit_members), tr["fit_subset"],
                                                                            replace=False))
    yfit = np.concatenate([fit_store.Y_host[fit_store.off[i]:fit_store.off[i + 1]] for i in fit_members]) \
        if len(fit_members) else np.zeros((0, len(prep.guesses)), np.float32)
    with np.errstate(all="ignore"):
        prior = GS.prior_losses(model, yfit) if len(yfit) else np.full(len(heads), np.nan)
    ck_dir = out / "checkpoint"
    zero = lambda: torch.zeros((), device=dev)                    # noqa: E731
    acc = dict(nll=zero(), ce=zero(), gn=zero())
    u, ticks, entries, best, resumed, n_logged = 0, 0, 0, dict(update=None, score=None), [], 0
    state, slot, rejected = load_checkpoint(ck_dir, key)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        _set_rng(state["rng"])
        u, ticks, entries, best = int(state["update"]), int(state["ticks"]), int(state["entries"]), state["best"]
        acc = {k: v.to(dev) for k, v in state["acc"].items()}
        resumed = list(state.get("resumed", [])) + [u]
        LOG.info("resumed from %s at update %d of %d", slot, u, U)
    _trim_metrics(out / "metrics.jsonl", u)
    n_saves = 0 if state is None else int(state.get("n_saves", 0))
    t_ck = t_log = time.time()
    u_log = u
    t_start = time.time() - (float(state["elapsed"]) if state is not None else 0.0)
    kill_at = cfg.get("train", {}).get("_kill_at")

    def snapshot(update):
        return dict(update=update, model=model.state_dict(), opt=opt.state_dict(), rng=_rng_state(),
                    sampler=dict(seed=tr["seed"], n=len(train), batch=Bt, update=update), ticks=ticks,
                    entries=entries, best=best, acc={k: v.detach().cpu() for k, v in acc.items()},
                    resumed=resumed, n_saves=n_saves + 1, elapsed=time.time() - t_start, resume_key=key)

    # the whole batch table (U x batch episode indices) goes to the device once: no host copy per update
    table = torch.as_tensor(np.stack([sampler.batch_at(q) for q in range(U)])).to(train.x.device)
    model.train()
    while u < U:
        if kill_at is not None and u == int(kill_at):
            raise Killed(f"test hook: killed before update {u}")
        mem, mem_dev = sampler.batch_at(u), table[u]
        for g in opt.param_groups:
            g["lr"] = lr_at(u, U, tr["lr"], tr["warmup"], tr["lr_end"])
        opt.zero_grad(set_to_none=True)
        ln, lc = accumulate(model, train, mem, micro, pos_weight, tr["precision"], mem_dev)
        acc["nll"] = acc["nll"] + ln
        acc["ce"] = acc["ce"] + lc
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr["clip"])
        opt.step()
        acc["gn"] = acc["gn"] + gn.detach()
        ticks += int(train.n_sup[mem].sum())
        entries += int(train.cnt_g[mem].sum() + train.cnt_b[mem].sum())
        u += 1
        if u % tr["log_every"] == 0 or u == U:
            rec = _log_step(model, fit_store, fit_members, prior, heads, in_sel, acc, u, U, u_log, t_log, tr,
                            ticks, entries, t_start, dev)
            if rec["val_fit_score"] is not None and (best["score"] is None or rec["val_fit_score"] < best["score"]):
                best = dict(update=u, score=rec["val_fit_score"])
                ck_dir.mkdir(parents=True, exist_ok=True)
                _atomic_torch(dict(update=u, score=best["score"], model=model.state_dict(), cfg=c.todict()),
                              ck_dir / "best.pt")
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if not np.isfinite(rec["loss"]):
                raise FloatingPointError(f"loss not finite at update {u}: a dead run")
            acc = dict(nll=zero(), ce=zero(), gn=zero())
            t_log, u_log, n_logged = time.time(), u, n_logged + 1
        due = (tr["ckpt_every"] and u % tr["ckpt_every"] == 0) or time.time() - t_ck >= tr["ckpt_every_s"]
        if due or u == U:
            save_checkpoint(ck_dir, SLOTS[n_saves % 2], snapshot(u), key)
            n_saves += 1
            t_ck = time.time()
    model.eval()
    info = dict(updates=U, ticks=ticks, label_entries=entries, batch_episodes=Bt, micro=micro, best_val_fit=best,
                resumed=resumed, rejected_checkpoints=rejected, resume_key=key, heads=heads, select_heads=sel,
                sampler=sampler.receipt(U, keys), n_train=len(train), cfg=c, elapsed_s=time.time() - t_start,
                precision=tr["precision"], seed=tr["seed"], dropped_blowup_train=prep.dropped_blowup)
    info["calibration"] = calibrate(model, prep, tr["precision"], tr["pred_batch"])
    return model, info


def _trim_metrics(path, upto):
    """Keep only the metrics lines of updates <= upto (a resumed run rewrites the rest; no duplicate lines)."""
    if not path.exists():
        return
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    keep = [ln for ln in lines if json.loads(ln)["update"] <= upto]
    if len(keep) != len(lines) or upto == 0:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(ln + "\n" for ln in keep))
        os.replace(tmp, path)


def _log_step(model, store, members, prior, heads, in_sel, acc, u, U, u_log, t_log, tr, ticks, entries, t_start,
              dev):
    """One metrics.jsonl record. The only host read of the interval: one stacked tensor."""
    import torch
    parts = [acc["nll"], acc["ce"], acc["gn"]]
    if len(members):
        s, n = head_eval(model, store, members, tr["precision"])
        parts += [s.float(), n.float()]
    v = torch.cat([p.reshape(-1).float() for p in parts]).cpu().numpy()
    k = max(u - u_log, 1)
    nll, ce, gn = v[0] / k, v[1] / k, v[2] / k
    gain, score = {}, None
    if len(members):
        H = len(heads)
        per = v[3:3 + H] / np.maximum(v[3 + H:3 + 2 * H], 1)
        g = per - prior
        gain = {h: (None if not np.isfinite(x) else round(float(x), 5)) for h, x in zip(heads, g)}
        use = np.isfinite(prior) & in_sel
        if use.any():
            score = float(np.mean(g[use])) if np.isfinite(g[use]).all() else float("inf")
    dt = max(time.time() - t_log, 1e-9)
    mem = None
    if torch.device(dev).type == "cuda":
        mem = round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1)
    return dict(update=u, of=U, lr=lr_at(u - 1, U, tr["lr"], tr["warmup"], tr["lr_end"]), loss=float(nll + ce),
                nll=float(nll), ce=float(ce), grad_norm=float(gn), head_gain=gain,
                val_fit_score=(None if score is None or not np.isfinite(score) else score),
                updates_per_s=round(k / dt, 3), gpu_mem_mb=mem, ticks=ticks, label_entries=entries,
                elapsed_s=round(time.time() - t_start, 3))


# ----------------------------------------------------------------------------- predictions and calibration
def predict(model, store, precision="fp32", chunk=32, stride=1, calib=True):
    """Per-episode outputs in real units on the supervised rows (every `stride`-th tick): dict of host arrays,
    rows in store order. calib=False: sigma without c_k (for fitting it)."""
    import torch
    import guesser as GS
    saved = None
    if not calib:
        saved = model.sc.calib.clone()
        model.sc.calib.fill_(1.0)
    out = {k: [] for k in ("mu", "sigma", "p", "Y", "epi", "tick", "t", "events", "key")}
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(store), chunk):
                mb = np.arange(i, min(i + chunk, len(store)))
                L = int(store.lens[mb].max())
                x, _ = store.gather(mb, L)
                with _autocast(store.x.device, precision):
                    o = model(None, x)
                o = GS.to_units(model, {k: (v.float() if torch.is_tensor(v) else v) for k, v in o.items()})
                res = {k: o[k].cpu().numpy() for k in ("mu", "sigma", "p")}     # one read per chunk, not per episode
                for j, e in enumerate(mb):
                    m = store.meta[e]
                    n = int(store.lens[e])
                    keep = np.asarray(store.sup[e], bool) & (np.asarray(m["tick"]) % stride == 0)
                    for k in ("mu", "sigma", "p"):
                        out[k].append(res[k][j, :n][keep])
                    out["Y"].append(store.Y_host[store.off[e]:store.off[e + 1]][keep])
                    out["epi"].append(np.full(int(keep.sum()), m["epi"], np.int64))
                    out["tick"].append(np.asarray(m["tick"], np.int64)[keep])
                    out["t"].append(np.asarray(m["t"], np.float64)[keep])
                    out["events"].append(np.asarray(m["events"], np.float32)[keep])
                    out["key"].append(np.full(int(keep.sum()), m["key"], dtype=object))
    finally:
        if saved is not None:
            model.sc.calib.copy_(saved)
    K = store.Y_host.shape[1]
    shapes = dict(mu=len(model.g), sigma=len(model.g), p=len(model.b), Y=K, events=len(DS.EVENT_NAMES))
    res = {}
    for k, v in out.items():
        if v:
            res[k] = np.concatenate(v)
        else:
            res[k] = np.zeros((0, shapes[k]) if k in shapes else (0,), np.int64 if k in ("epi", "tick") else
                              (object if k == "key" else np.float32))
    return res


def calib_stats(Y, mu, sigma, g):
    """Per amount head: mean z^2, share with |z| <= 1 and <= 1.96, and rows."""
    out = []
    for j, k in enumerate(g):
        y = Y[:, k].astype(np.float64)
        f = np.isfinite(y)
        z = (y[f] - mu[f, j]) / np.maximum(sigma[f, j], 1e-12)
        out.append(dict(rows=int(f.sum()), mean_z2=float(np.mean(z ** 2)) if f.any() else None,
                        cover_1s=float(np.mean(np.abs(z) <= 1)) if f.any() else None,
                        cover_95=float(np.mean(np.abs(z) <= 1.959964)) if f.any() else None))
    return out


def calibrate(model, prep, precision="fp32", chunk=32):
    """c_k = sqrt(mean z^2) per amount head on the fit set (val_fit), floor 1e-6, NaN -> 1; then scored on the score
    sets (val_score, val_heldout) before and after. Yes/no heads: mean p vs the rate, on the same sets."""
    import torch
    fs = prep.stores[prep.fit_set]
    pf = predict(model, fs, precision, chunk, 1, calib=False)
    g = model.g
    ck = []
    for j, k in enumerate(g):
        y = pf["Y"][:, k].astype(np.float64)
        f = np.isfinite(y)
        z = (y[f] - pf["mu"][f, j]) / np.maximum(pf["sigma"][f, j], 1e-12)
        ck.append(float(np.sqrt(np.mean(z ** 2))) if f.any() else 1.0)
    ck = np.maximum(np.nan_to_num(np.asarray(ck, np.float64), nan=1.0), 1e-6)
    cal = np.ones(len(prep.kinds))
    cal[g] = ck
    model.sc.calib.copy_(torch.as_tensor(cal, dtype=torch.float32))
    heads_g = [prep.guesses[k] for k in g]
    rep = dict(fit_set=prep.fit_set, c_k=dict(zip(heads_g, ck.tolist())), sets={})
    for s in prep.score_sets:
        st = prep.stores.get(s)
        if st is None or not len(st):
            continue
        before = predict(model, st, precision, chunk, 1, calib=False)
        after = predict(model, st, precision, chunk, 1, calib=True)
        bern = {}
        for j, k in enumerate(model.b):
            y = after["Y"][:, k]
            f = np.isfinite(y)
            bern[prep.guesses[k]] = dict(rows=int(f.sum()), mean_p=float(after["p"][f, j].mean()) if f.any() else None,
                                         rate=float(y[f].mean()) if f.any() else None)
        rep["sets"][s] = dict(before=dict(zip(heads_g, calib_stats(before["Y"], before["mu"], before["sigma"], g))),
                              after=dict(zip(heads_g, calib_stats(after["Y"], after["mu"], after["sigma"], g))),
                              bern=bern)
    return rep


def write_pred(path, pr, guesses, kinds):
    """Contract (a): epi, tick, t, guesses, kinds, Y, mu, sigma, p, events, event_names; plus epi_key (val keys)."""
    np.savez_compressed(path, epi=pr["epi"].astype(np.int64), tick=pr["tick"].astype(np.int64),
                        t=pr["t"].astype(np.float64), guesses=np.array(guesses, dtype=str),
                        kinds=np.array(kinds, dtype=str), Y=pr["Y"].astype(np.float32),
                        mu=pr["mu"].astype(np.float32), sigma=pr["sigma"].astype(np.float32),
                        p=pr["p"].astype(np.float32), events=pr["events"].astype(np.float32),
                        event_names=np.array(DS.EVENT_NAMES, dtype=str),
                        epi_key=np.array([str(k) for k in pr["key"]], dtype=str))


def model_record(model, c, prep, cfg, info):
    """The reusable model file: weights (scalers, c_k and logit_shift inside), cfg, inputs, guesses, label modes."""
    import guesser as GS
    return dict(state_dict=model.state_dict(), cfg=c.todict(), arch=c.extra["arch"], inputs=prep.names,
                features=cfg.get("features"), frame=cfg.get("frame", True), guesses=prep.guesses, kinds=prep.kinds,
                modes=prep.modes, head_order=info["heads"], select_heads=info["select_heads"],
                calib=info["calibration"]["c_k"], n_params=GS.n_params(model), update=info["updates"],
                resume_key=info["resume_key"])


# ----------------------------------------------------------------------------- one run, end to end
def done_ok(out, key=None):
    """DONE.json present, every file it lists present with its SHA-256, and (if given) the same resume key."""
    p = Path(out) / "DONE.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    if key is not None and d.get("resume_key") != key:
        raise ValueError(f"{p}: finished with resume key {str(d.get('resume_key'))[:12]}, this run is {key[:12]}: "
                         f"use a fresh --out")
    for name, h in d.get("files", {}).items():
        f = Path(out) / name
        if not f.exists() or sha_file(f) != h:
            return None
    return d


def run(src, cfg, out, device="cpu", prep=None):
    """prepare (unless given) -> fit -> calibration -> prediction files -> DONE.json (written last). A run already
    DONE with the same resume key and intact files is skipped (returns its DONE record)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr = train_cfg(cfg)
    prep = prep or prepare(src, cfg, device)
    key = resume_key(cfg, prep, tr)
    d = done_ok(out, key)
    if d is not None:
        LOG.info("%s already DONE (%s): skipped", out, key[:12])
        return d
    model, info = fit(prep, cfg, out)
    files = {}
    _atomic_json(out / "calibration.json", info["calibration"])
    files["calibration.json"] = sha_file(out / "calibration.json")
    rec = model_record(model, info["cfg"], prep, cfg, info)
    _atomic_torch(rec, out / "checkpoint" / "final.pt")
    files["checkpoint/final.pt"] = sha_file(out / "checkpoint" / "final.pt")
    sets = {}
    import experiments as XP
    for s in prep.score_sets:
        st = prep.stores.get(s)
        if st is None or not len(st):
            sets[s] = dict(episodes=0, rows=0, file=None)
            continue
        pr = predict(model, st, tr["precision"], tr["pred_batch"], prep.stride)
        name = f"{s}_pred.npz"
        write_pred(out / name, pr, prep.guesses, prep.kinds)
        XP.load_pred(out, s)                                       # the comparator's own checks, before DONE
        files[name] = sha_file(out / name)
        sets[s] = dict(episodes=len(st), rows=int(len(pr["epi"])), file=name)
    files["metrics.jsonl"] = sha_file(out / "metrics.jsonl")
    done = dict(status="DONE", name=cfg.get("name"), arch=info["cfg"].extra["arch"], resume_key=key,
                updates=info["updates"], batch_episodes=info["batch_episodes"], micro=info["micro"],
                ticks=info["ticks"], label_entries=info["label_entries"], sampler=info["sampler"],
                n_train=info["n_train"], n_params=rec["n_params"], seed=info["seed"], precision=info["precision"],
                best_val_fit=info["best_val_fit"], c_k=info["calibration"]["c_k"], resumed=info["resumed"],
                rejected_checkpoints=info["rejected_checkpoints"], sets=sets, files=files, inputs=len(prep.names),
                guesses=prep.guesses, select_heads=info["select_heads"],
                dropped_blowup_train=info["dropped_blowup_train"], elapsed_s=info["elapsed_s"],
                data=prep.src.data_id, split=prep.src.split_id)
    _atomic_json(out / "DONE.json", done)
    return done




def train_run(config, data_view, out_dir, device="cpu", stream=None):
    """Contract C entry for s2job: data_view is a trainer source (PackedSource / LegacySource) or a Prepared.
    Returns the run dir; DONE.json status is lower-case 'done' for the job's checks."""
    import torch
    prep = data_view if isinstance(data_view, Prepared) else None
    src = None if prep is not None else data_view
    if src is not None and not hasattr(src, "fit_set") and hasattr(src, "dir"):
        src = PackedSource(src.dir)                      # s2job hands an s2data PackedView: wrap it as a trainer source
    ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
    with ctx:
        d = run(src, config, out_dir, device, prep=prep)
    p = Path(out_dir) / "DONE.json"
    if p.exists():
        d = json.load(open(p))
        d["status"] = "done"
        _atomic_json(p, d)
    return Path(out_dir)
