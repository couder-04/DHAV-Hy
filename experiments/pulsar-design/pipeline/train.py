"""Phase 2 of Stage 2: one run = one config -> a checkpoint, validation predictions and the report.

Never run on the laptop: training runs where the user has OK'd it (Kaggle / PARAM).

usage: python train.py --data <collect dir>[,<dir>...] --config <run.json> --out <run dir> [--device cpu] [--final]
       python train.py --pack <pack dir> --split <split.json> --config <run.json> --out <run dir> [--device cuda]

--pack (job 1, build contract C): the run goes to trainer.run on the s2data pack (same sampler, fixed updates,
checkpoints with a resume key, val_score / val_heldout predictions at 50 Hz, DONE.json). The test shard is never
opened; --final is refused there (the final training is job 2).
--data (Phase 1 collect folders): the feature path (H1, rivals) as before; nets.py arms (net.seq_arch) train through
trainer.fit on the same folders (LegacySource), scored on the feature path's rows.

The test split stays shut unless --final (test plan 15.1 L0): without it no test bundle is built and no test label is
read (guard included); the run writes val_pred.npz and report.json (validation). --final (frozen picks only) adds
test_pred.npz and report_test.json. Prediction files (contract a): epi, tick, t, guesses, kinds (config order),
Y (N, K), mu, sigma (N, Kg), p (N, Kb, honest), events (N, E) and event_names.

The checkpoint holds everything needed to reuse it (s2-h1c):
  weights, input and target scalers, c_k, logit_shift (state dict), feature config, guesses, label modes, sigma floors,
  selection heads
"""
import argparse
import fcntl
import json
import logging
import os
import pickle
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import dataset as DS
import evaluate as EV
import fades as FD
import sense
import targets as TG
import trainer as TRN

LOG = logging.getLogger("s2.train")
DEFAULT_TRAIN = dict(epochs=100, batch=1024, lr=1e-3, wd=1e-4, patience=10, seed=0, seq_batch=8, max_len=600,
                     select="per_guess",      # per_guess (DECIDED 23 Nov): mean over heads of loss - prior loss;
                                              # pooled: old total
                     select_heads="default",  # heads in the per-guess score: "default" (select_set) or a list of names
                     max_len_eval=None)       # sequence path: val/test episodes uncut, so rows match the feature path
SPLITS = ("train", "val")                     # what a run opens; "test" only with --final


RETIRED = {"A": "fade method A (theory T*) was deleted on 25 Nov (test plan 20.1 #11)",
           "C": "fade method C (learned fades, legacy SequenceGuesser) was deleted on 25 Nov (test plan 20.1 #11)"}


def resolve(cfg, data, sp):
    """Fill in what a config leaves to the data: guesses, and the fades for method B (the bank)."""
    fc = DS.FeatureConfig(**cfg.get("features", {}))
    guesses = TG.DEFAULT_GUESSES if cfg.get("guesses", "default") == "default" else cfg["guesses"]
    method, info = cfg.get("fade_method", "fixed"), {}
    if method in RETIRED:
        raise ValueError(RETIRED[method])
    if cfg.get("net", {}).get("temporal"):
        raise ValueError("net.temporal (legacy SequenceGuesser GRU / EMA path) was deleted on 25 Nov: "
                         "use a nets.py arm (net.seq_arch) or a trainer config (--pack)")
    if method == "B":
        fc.fades_s = sense.FADE_BANK_S
    # a guess with no label in training (older data) is dropped; labels per episode (own clock and world), on the
    # rows training sees (before the first bad step): a blow-up in one episode must not hide another's fall labels
    tr = train_rows(data, sp["train"], fc.drop_after_fall)
    labelled = np.isfinite(DS.episode_labels(data, list(guesses), cfg.get("modes"), rows=tr)).any(0)
    if not labelled.all():
        LOG.warning("guesses without labels in the training episodes, dropped: %s",
                    [g for g, ok in zip(guesses, labelled) if not ok])
        guesses = [g for g, ok in zip(guesses, labelled) if ok]
    return fc, list(guesses), info


def train_rows(data, ids, cut=True):
    """Bool mask over data rows: episodes in ids, and (cut) only the steps before each episode's first bad step."""
    rows = np.isin(data.epi, list(ids))
    if cut:
        for a, b in DS.episode_slices(data.epi):
            if rows[a]:
                f, _ = DS.first_bad(data.truth[a:b])
                if f is not None:
                    rows[a + f:b] = False
    return rows


def train_prior(data, sp, guesses, modes=None, cut=True):
    """(mean, sd) per gauss head over the rows training saw (no blow-up step), labels per episode (M2 never crosses
    an episode): the train-mean predictor the report's NLL gain is measured against."""
    gg = [g for g in guesses if TG.KIND[g] == "gauss"]
    if not gg:
        return {}
    Y = DS.episode_labels(data, gg, modes, rows=train_rows(data, sp["train"], cut))
    with np.errstate(all="ignore"):
        return {g: (float(np.nanmean(Y[:, k])), float(np.nanstd(Y[:, k]))) for k, g in enumerate(gg)}


select_set = TRN.select_set     # one rule for the feature path and the trainer


def features(data, fc, guesses, ids, modes, stats, dirs=None):
    """DS.features, shared through a disk cache when S2_FEATURE_CACHE is set: runs that differ only in seed
    (or model) build each split once; the first run builds under a lock, the others wait and load it.
    Key = DS.cache_key: full-file hashes of the data, LOADER_VERSION and everything that shapes the bundle."""
    root = os.environ.get("S2_FEATURE_CACHE")
    if not root or dirs is None:
        return DS.features(data, fc, guesses, ids, modes, stats=stats)
    if DS.cache_key(dirs)[:16] != data.digest:           # the key must name the bytes this run loaded
        raise RuntimeError(f"data on disk changed since it was loaded ({data.digest}): the cache key would lie")
    key = DS.cache_key(dirs, {"fc": asdict(fc), "guesses": list(guesses), "modes": modes,
                              "use": [DS.USE_UNDEFINED, DS.USE_CLIP], "ids": sorted(int(i) for i in ids),
                              "stats": None if stats is None else [np.asarray(s, np.float64).tolist() for s in stats]})
    path = Path(root) / f"{key[:24]}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            LOG.info("features from cache %s", path.name)
            return pickle.load(open(path, "rb"))
        b = DS.features(data, fc, guesses, ids, modes, stats=stats)
        tmp = path.with_suffix(".tmp")
        pickle.dump(b, open(tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        tmp.rename(path)
        LOG.info("features built and cached %s", path.name)
        return b


def train_nn(cfg, fc, guesses, data, sp, out, device, final=False, dirs=None):
    """Returns ({split: (pred, bundle, layer tests)} for val (+ test with final), n_params, history).
    nets.py arms (net.seq_arch) go to train_seq (the shared trainer); the rest is the H1 feature path."""
    import torch
    import guesser as GS
    if cfg.get("net", {}).get("seq_arch"):
        return train_seq(cfg, fc, guesses, data, sp, out, device, final)
    tr = {**DEFAULT_TRAIN, **cfg.get("train", {})}
    torch.manual_seed(tr["seed"])
    modes, net = cfg.get("modes"), cfg.get("net", {})
    kinds = [TG.KIND[g] for g in guesses]
    floor = [TG.SIGMA_FLOOR[g] for g, k in zip(guesses, kinds) if k == "gauss"]   # physical units (contract e)
    splits = ("val", "test") if final else ("val",)
    stats = DS.fill_stats(data, fc, sp["train"]) if fc.fill == "random" else None
    B = {s: features(data, fc, guesses, sp[s], modes, stats, dirs) for s in ("train",) + splits}
    bt, bv = B["train"], B["val"]
    c = GS.Cfg(n_in=bt.X.shape[1], n_ch=fc.n_ch(), kinds=kinds,
               slices={k: (int(v[0]), int(v[-1]) + 1) for k, v in bt.layer_cols.items()},
               n_raw=fc.n_raw, n_thin=fc.n_thin, sigma_floor=floor, **net)
    model = GS.Guesser(c).to(device)
    model.sc.fit(bt.X, bt.Y, bt.nxt, bt.act, kinds, has_nxt=bt.has_nxt)
    tensors = lambda bb: [torch.tensor(a).to(device) for a in (bb.X, bb.Y, bb.nxt, bb.has_nxt, bb.act)]
    T, V = tensors(bt), tensors(bv)
    Yb = bt.Y[:, [i for i, k in enumerate(kinds) if k == "bern"]]
    base = np.nan_to_num(np.nanmean(Yb, 0), nan=0.5) if Yb.size else np.zeros(0)   # a head without train labels
    pos_weight = torch.tensor(np.clip((1 - base) / np.maximum(base, 1e-3), 1, 50), dtype=torch.float32).to(device)
    model.base_rate = base
    GS.set_logit_shift(model, -torch.log(pos_weight))   # weighted BCE learns logit(p) + log w: p = sigmoid(lg - log w)
    head_names = [guesses[i] for i in model.g] + [guesses[i] for i in model.b]      # head_losses order: g then b
    sel = select_set(tr["select_heads"], guesses)
    in_sel = np.array([h in sel for h in head_names], bool)
    LOG.info("selection heads (%d of %d): %s", len(sel), len(guesses), sel)
    prior = GS.prior_losses(model, bv.Y)                # per-head loss of the train-mean predictor on validation
    if tr["select"] == "per_guess" and not (np.isfinite(prior) & in_sel).any():
        raise ValueError(f"no selection head with validation labels: {sel}")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["wd"])
    # absolute threshold: the per-guess score is negative once heads beat the prior (a relative one would misjudge it)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4, threshold=1e-4, threshold_mode="abs")
    best, best_state, wait, hist = np.inf, None, 0, []

    def run_batches(train):
        model.train(train)
        count = 0
        hs = hc = None                                  # per-head loss sums and counts (validation only)
        X, Y, NX, HN, A = T if train else V
        order = torch.randperm(len(X), device=device) if train else torch.arange(len(X), device=device)
        total = torch.zeros((), device=device)          # summed on the GPU: float(l) per batch would stall it
        for i in range(0, len(X), tr["batch"]):
            j = order[i:i + tr["batch"]]
            with torch.set_grad_enabled(train):
                o = model(X[j], A[j])
                l, _ = GS.loss(model, o, Y[j], NX[j], HN[j], pos_weight)
                if not train:
                    s, n = GS.head_losses(model, o, Y[j])   # yes/no on the honest p (the logit_shift buffer)
                    hs, hc = (s, n) if hs is None else (hs + s, hc + n)
            if train:
                opt.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total, count = total + l.detach() * len(j), count + len(j)
        per_head = None if hs is None else (hs / hc.clamp_min(1)).cpu().numpy()
        return float(total) / max(count, 1), per_head

    open(out / "train_log.jsonl", "w").close()         # this run's epochs only, not a rerun's old lines
    t0 = time.time()
    for ep in range(tr["epochs"]):
        lt, _ = run_batches(True)
        lv, per_head = run_batches(False)
        gain = per_head - prior                         # < 0: the head beats the train mean on validation
        use = np.isfinite(prior) & in_sel               # selection heads with validation labels must give a finite loss
        if tr["select"] != "per_guess":
            score = lv
        elif not np.isfinite(gain[use]).all():
            score = np.inf                                # a head failed this epoch: never keep it
        else:
            score = float(np.mean(gain[use]))
        sched.step(score if np.isfinite(score) else 1e9)
        hist.append({"epoch": ep, "train": lt, "val": lv, "score": score, "lr": opt.param_groups[0]["lr"],
                     "s": time.time() - t0, "head_gain": [round(float(x), 4) for x in gain]})
        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(hist[-1]) + "\n")
        LOG.info("epoch %d train %.4f val %.4f score %.4f lr %.2e", ep, lt, lv, score, opt.param_groups[0]["lr"])
        if np.isfinite(score) and score < best - 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= tr["patience"]:
                break
    if best_state is None:
        raise RuntimeError("no finite validation score in any epoch: nothing to keep")
    model.load_state_dict(best_state)
    model.eval()
    # c_k = sqrt(mean z^2) on validation episodes, then sigma <- c_k sigma (s2-h1m step 4)
    pv = _predict_nn(model, bv.X, bv.act, device)
    g = [i for i, k in enumerate(kinds) if k == "gauss"]
    z = (bv.Y[:, g] - pv["mu"]) / np.maximum(pv["sigma"], 1e-9)
    with np.errstate(all="ignore"):
        ck = np.nan_to_num(np.sqrt(np.nanmean(z ** 2, 0)), nan=1.0)   # no finite validation residual: leave sigma
    ck = np.maximum(ck, 1e-6)                           # a perfect fit gives 0; to_units then holds sigma at the floor
    calib = np.ones(len(kinds))
    calib[g] = ck
    model.sc.calib.copy_(torch.tensor(calib, dtype=torch.float32))
    ckpt = {"state_dict": model.state_dict(), "cfg": c.todict(), "features": asdict(fc), "guesses": guesses,
            "fill_stats": None if stats is None else [stats[0].tolist(), stats[1].tolist()],   # for sense.set_fill_stats
            "modes": modes, "n_params": GS.n_params(model), "history": hist, "calib": ck.tolist(),
            "head_order": head_names, "select": tr["select"], "select_heads": sel}   # p shift: sc.logit_shift
    torch.save(ckpt, out / "checkpoint.pt")
    res = {}
    for s in splits:                                    # predictions after c_k; p honest inside to_units
        bb = B[s]
        pred = _predict_nn(model, bb.X, bb.act, device)
        extra = {}
        model.cpu()
        fn = lambda X: _predict_nn(model, X, bb.act, "cpu")
        extra["permutation"] = EV.permutation(fn, bb)
        if c.arch == "mlp":
            extra["memory"] = EV.memory(model, bb, fc.n_ch(), fc.n_raw, fc.n_thin, fc.fades_s)
            if cfg.get("fade_method") == "B":
                W1 = model.core.trunk[0].weight.detach().numpy()
                extra["t_eff"] = FD.t_eff_from_bank(W1, fc.n_ch(), fc.n_raw, fc.n_thin)
        model.to(device)
        res[s] = (pred, bb, extra)
    return res, GS.n_params(model), hist


def train_seq(cfg, fc, guesses, data, sp, out, device, final=False):
    """nets.py arms on the Phase 1 collect folders, through the shared trainer (trainer.fit): logical batch
    `seq_batch` episodes, updates = epochs x ceil(train episodes / seq_batch) (no early stopping), warm-up + cosine,
    train episodes cut at max_len, c_k on val. Inputs: sense.frame_channels (fc.use_cmd, fc.physics). Scored on the
    feature path's rows (every fc.stride-th step before the cut), so compare() joins H1 and the nets."""
    import torch
    import guesser as GS
    tr = {**DEFAULT_TRAIN, **cfg.get("train", {})}
    src = TRN.LegacySource(data, sp, fc, final)
    per_pass = int(np.ceil(len(src.sets["train"]) / tr["seq_batch"]))
    net = {k: v for k, v in cfg.get("net", {}).items() if k not in ("seq_arch", "h2_filters", "h5_summary")}
    for k in ("h2_filters", "h5_summary"):
        if cfg.get("net", {}).get(k):
            raise ValueError(f"net.{k}: the nets.py arms have no H2 / H5")
    tcfg = {"name": cfg.get("name"), "arch": cfg["net"]["seq_arch"], "guesses": list(guesses),
            "modes": cfg.get("modes"),
            "net": {**net, "n_raw": fc.n_raw, "n_thin": fc.n_thin, "thin_every": fc.thin_every},
            "train": {"updates": tr["epochs"] * per_pass, "batch_episodes": tr["seq_batch"], "micro": tr["seq_batch"],
                      "lr": tr["lr"], "wd": tr["wd"], "seed": tr["seed"], "log_every": per_pass,
                      "max_len": tr["max_len"], "select_heads": tr["select_heads"], "fit_subset": len(src.sets["val"])}}
    names = [f"ch{i}" for i in range(fc.n_ch())]
    prep = TRN.prepare(src, tcfg, device, inputs=(src.inputs, names))
    if prep.guesses != list(guesses):
        raise ValueError(f"guesses changed in the trainer: {prep.guesses} vs {list(guesses)}")
    open(out / "train_log.jsonl", "w").close()
    for f in ("metrics.jsonl", "DONE.json"):            # a fresh run: no resume across train.py calls
        if (out / f).exists():
            (out / f).unlink()
    model, info = TRN.fit(prep, tcfg, out)
    hist = []
    for ln in open(out / "metrics.jsonl"):
        r = json.loads(ln)
        hist.append({"epoch": r["update"] / per_pass, "train": r["loss"], "val": r["val_fit_score"],
                     "score": r["val_fit_score"], "lr": r["lr"], "s": r["elapsed_s"],
                     "head_gain": [r["head_gain"].get(h) for h in info["heads"]]})
    with open(out / "train_log.jsonl", "a") as f:
        for h in hist:
            f.write(json.dumps(h) + "\n")
    c = info["cfg"]
    ck = [info["calibration"]["c_k"][guesses[i]] for i in model.g]
    torch.save({"state_dict": model.state_dict(), "cfg": c.todict(), "features": asdict(fc), "guesses": list(guesses),
                "fill_stats": None, "modes": cfg.get("modes"), "n_params": GS.n_params(model), "history": hist,
                "calib": ck, "head_order": info["heads"], "select": "per_guess", "select_heads": info["select_heads"],
                "trainer": {k: info[k] for k in ("updates", "ticks", "label_entries", "sampler", "resume_key")}},
               out / "checkpoint.pt")
    res = {}
    kinds = [TG.KIND[g] for g in guesses]
    for s in src.score_sets:
        pr = TRN.predict(model, prep.stores[s], "fp32", 32, fc.stride)
        n = len(pr["epi"])
        bb = DS.Bundle(X=np.zeros((n, 0), np.float32), Y=pr["Y"], nxt=np.zeros((n, len(DS.NEXT_COLS)), np.float32),
                       act=np.zeros((n, 16), np.float32), has_nxt=np.zeros(n, bool), epi=pr["epi"],
                       t=pr["t"].astype(np.float32), events=pr["events"], guesses=list(guesses), kinds=kinds,
                       layer_cols={}, event_names=list(DS.EVENT_NAMES), tick=pr["tick"])
        res[s] = ({k: pr[k] for k in ("mu", "sigma", "p")}, bb, {})
    return res, GS.n_params(model), hist


def _predict_nn(model, X, A, device, batch=8192):
    import torch
    outs = []
    for i in range(0, len(X), batch):
        o = model.predict(torch.tensor(X[i:i + batch]).to(device), torch.tensor(A[i:i + batch]).to(device))
        outs.append({k: v.cpu().numpy() for k, v in o.items() if v is not None})
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def write_pred(path, pred, bundle):
    """One split's predictions in contract (a) form: rows keyed by (epi, tick), heads named, kinds in config order."""
    np.savez_compressed(path, epi=np.asarray(bundle.epi, np.int64), tick=np.asarray(bundle.tick, np.int64),
                        t=np.asarray(bundle.t, np.float64), guesses=np.array(bundle.guesses, dtype=str),
                        kinds=np.array(bundle.kinds, dtype=str), Y=bundle.Y, mu=pred["mu"], sigma=pred["sigma"],
                        p=pred["p"], events=np.asarray(bundle.events, np.float32),
                        event_names=np.array(bundle.event_names or [], dtype=str))


def guard(data, sp, cfg, limit=50.0, splits=SPLITS):
    """Log what the use_* rules touched, and warn on any amount label far outside the training spread.
    Reads labels of `splits` only: the test split is not opened before --final."""
    rows = np.isin(data.epi, list(set().union(*(sp[s] for s in splits))))
    truth, epi = data.truth[rows], data.epi[rows]
    for j in TG.JOINTS:
        u = truth[:, TG.INDEX[f"use_{j}"]]
        f = np.isfinite(u)
        if not f.any():
            continue
        LOG.info("use_%s: %d labels, > %g -> NaN %.3f %%, clipped to %g %.3f %%, raw max %.3g", j, f.sum(),
                 DS.USE_UNDEFINED, 100 * np.mean(u[f] > DS.USE_UNDEFINED), DS.USE_CLIP,
                 100 * np.mean((u[f] > DS.USE_CLIP) & (u[f] <= DS.USE_UNDEFINED)), u[f].max())
    gs = [g for g in TG.DEFAULT_GUESSES if TG.KIND[g] == "gauss"]
    tr = np.isin(epi, list(sp["train"]))
    Y = DS.episode_labels(data, gs, cfg.get("modes"), rows=rows)   # per episode: M2 never crosses an episode
    m, s = np.nanmean(Y[tr], 0), np.maximum(np.nanstd(Y[tr], 0), 1e-6)
    for split in splits:
        z = np.abs((Y[np.isin(epi, list(sp[split]))] - m) / s)
        bad = [(g, int(np.sum(z[:, k] > limit)), float(np.nanmax(z[:, k]))) for k, g in enumerate(gs)
               if np.isfinite(z[:, k]).any() and np.nanmax(z[:, k]) > limit]
        if bad:
            LOG.warning("guard %s: labels beyond %g train sd: %s", split, limit,
                        ", ".join(f"{g} n={n} max={x:.3g}" for g, n, x in bad))
        else:
            LOG.info("guard %s: no amount label beyond %g train sd", split, limit)
    return Y, rows                                      # for tests: the labels it checked, on data rows `rows`


def train_rival(cfg, fc, guesses, data, sp, final=False, dirs=None):
    import rivals as RV
    modes = cfg.get("modes")
    splits = ("val", "test") if final else ("val",)
    stats = DS.fill_stats(data, fc, sp["train"]) if fc.fill == "random" else None
    B = {s: features(data, fc, guesses, sp[s], modes, stats, dirs) for s in ("train",) + splits}
    kinds = [TG.KIND[g] for g in guesses]
    model = (RV.Ridge() if cfg["model"] == "ridge" else RV.Trees()).fit(B["train"].X, B["train"].Y, B["val"].X,
                                                                       B["val"].Y, kinds, epi_v=B["val"].epi)
    floor = np.array([TG.SIGMA_FLOOR[g] for g, k in zip(guesses, kinds) if k == "gauss"])

    def predict(X, val=False):                           # the same physical sigma floor as the NN (contract e)
        o = model.predict(X, val=val)
        o["sigma"] = np.maximum(o["sigma"], floor)
        return o
    # val: the trees' spread is cross-fitted by validation episode (never scored on rows it was fitted on)
    res = {s: (predict(B[s].X, val=s == "val"), B[s], {"permutation": EV.permutation(predict, B[s])}) for s in splits}
    return res, model.n_params(), []


def main(argv=None):
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="Phase 1 collect folders, comma separated")
    src.add_argument("--pack", help="s2data pack folder (job 1): the run goes to trainer.run")
    ap.add_argument("--split", help="split.json the pack was built from (checked against the pack manifest)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--final", action="store_true", help="open the test split: test_pred.npz + report_test.json")
    ap.add_argument("--no-plots", action="store_true", help="skip the figures (tests)")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stale = [f for f in ("test_pred.npz", "report_test.json") if (out / f).exists()]
    if stale and not a.final:                           # a non-final rerun must not sit next to an old run's test files
        raise SystemExit(f"{out} holds {stale} from an earlier --final run: use a fresh --out")
    root = logging.getLogger()                          # per call (not basicConfig), so tests can run main() twice
    handlers = [logging.FileHandler(out / "run.log"), logging.StreamHandler()]
    for h in handlers:
        h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        root.addHandler(h)
    root.setLevel(logging.INFO)
    try:
        if a.pack:
            _run_pack(a, cfg, out)
        else:
            _run(a, cfg, out)
    finally:
        for h in handlers:
            root.removeHandler(h)
            h.close()


def _run_pack(a, cfg, out):
    """Job 1: one trainer run on the pack. The test shard is not opened; --final is job 2's."""
    if a.final:
        raise SystemExit("--final with --pack: the sealed test shard is for the final training (job 2), not job 1")
    LOG.info("run %s (trainer) config %s", cfg.get("name"), json.dumps(cfg))
    src = TRN.PackedSource(a.pack, a.split, train_frac=cfg.get("train_frac", 1.0))
    done = TRN.run(src, cfg, out, a.device)
    print(json.dumps({"run": cfg.get("name"), "out": str(out), "updates": done["updates"], "ticks": done["ticks"],
                      "sets": done["sets"]}))


def _run(a, cfg, out):
    LOG.info("run %s config %s final %s", cfg.get("name"), json.dumps(cfg), a.final)
    dirs = a.data.split(",")
    data = DS.load(dirs)
    sp = DS.split(data.epi, seed=cfg.get("split_seed", 0))
    if cfg.get("train_frac", 1.0) < 1.0:              # learning curve: nested subsets (25 % inside 50 %), same val/test
        ids = np.array(sorted(sp["train"]))
        np.random.default_rng(cfg.get("split_seed", 0) + 1000).shuffle(ids)
        sp["train"] = set(ids[:max(1, int(cfg["train_frac"] * len(ids)))].tolist())
    LOG.info("data %s: %d steps, %d episodes (train %d / val %d / test %d)", data.digest, len(data.epi),
             len(np.unique(data.epi)), len(sp["train"]), len(sp["val"]), len(sp["test"]))
    guard(data, sp, cfg, splits=SPLITS + (("test",) if a.final else ()))
    fc, guesses, info = resolve(cfg, data, sp)
    LOG.info("features %s; %d guesses; fades %s", asdict(fc), len(guesses), info.get("fades_s", fc.fades_s))
    t0 = time.time()
    if cfg.get("model", "nn") == "nn":
        res, n_params, history = train_nn(cfg, fc, guesses, data, sp, out, a.device, a.final, dirs)
    else:
        res, n_params, history = train_rival(cfg, fc, guesses, data, sp, a.final, dirs)
    prior = train_prior(data, sp, guesses, cfg.get("modes"), fc.drop_after_fall)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = ""
    stamp = Path(__file__).resolve().parents[2] / "COMMIT"   # code copied without .git (git archive) carries it here
    if not commit and stamp.exists():
        commit = stamp.read_text().strip()
    run = {"name": cfg.get("name"), "config": cfg, "features": asdict(fc), "fades": info,
           "n_params": n_params, "data_digest": data.digest, "git_commit": commit,
           "split_seed": cfg.get("split_seed", 0), "train_s": time.time() - t0, "final": a.final}
    import experiments as XP
    for s, (pred, bundle, _) in res.items():            # predictions first: a failing diagnostic cannot lose them
        write_pred(out / f"{s}_pred.npz", pred, bundle)
        XP.load_pred(out, s)                            # the comparator's own checks: a bad file fails here, not later
    reps = {}
    for s, (pred, bundle, extra) in res.items():
        rep = EV.report(pred, bundle, data, prior)
        rep["split"], rep["run"], rep["layer_tests"] = s, run, extra
        EV.save(rep, out / ("report.json" if s == "val" else f"report_{s}.json"))
        reps[s] = rep
    figs = []
    if not a.no_plots:
        import plots
        figs = plots.run(reps["val"], history, out)
    LOG.info("report %s; %d figures; %.0f s", out / "report.json", len(figs), time.time() - t0)
    print(json.dumps({"run": cfg.get("name"), "n_params": n_params, "out": str(out), "splits": list(res)}))


if __name__ == "__main__":
    main()
