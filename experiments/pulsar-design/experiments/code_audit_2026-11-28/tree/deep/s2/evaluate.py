"""Score a trained guesser on UNSEEN episodes: the full metric set, slices, the layer tests and the win rule.

report()        every guess: metrics.continuous / metrics.binary with episode-bootstrap error bars, by slice
mixing / joint  error covariance, partial correlations, MI, Mahalanobis (s2-payload thread)
permutation()   layer test 2: shuffle one layer across test samples, the NLL rise per guess (no retraining)
memory()        layer test 3: mean |d mu_k / d x| per frame age and per fade (no retraining)
compare()       the win rule: per head NLL gain, R2 (gauss) and log-loss (bern) of A - B; A wins at > 2 SE
                (paired episode-block bootstrap)
"""
import json

import numpy as np

from deep.s2 import metrics as M
from deep.s2 import targets as TG
from deep.data import dataset as DS
from deep.s1 import sense


def slice_masks(data, bundle):
    """Per-sample masks for the report slices (world family, sensor errors, speed, events seen so far)."""
    w = {e: DS.world_of(data, e) for e in np.unique(bundle.epi)}
    get = lambda k: np.array([w[e].get(k, np.nan) for e in bundle.epi])
    errors, soil, slope, mu = get("errors_on"), get("soil_on"), np.abs(get("slope_deg")), get("surf_mu")
    vx = np.abs(bundle.Y[:, bundle.guesses.index("vx")]) if "vx" in bundle.guesses else np.full(len(bundle.epi), np.nan)
    # events: full-rate tags by name (dataset.EVENT_NAMES); old bundles had slip, saturation in columns 0, 1
    names = list(getattr(bundle, "event_names", None) or ["slip_seen", "sat_seen"])
    col = lambda n: bundle.events[:, names.index(n)] if n in names else np.full(len(bundle.epi), np.nan)
    seen_slip = np.zeros(len(bundle.epi), bool)
    seen_sat = np.zeros(len(bundle.epi), bool)
    for e in np.unique(bundle.epi):
        s = np.flatnonzero(bundle.epi == e)
        seen_slip[s] = np.maximum.accumulate(col("slip_seen")[s] > 0.5)
        seen_sat[s] = np.maximum.accumulate(col("sat_seen")[s] > 0.5)
    ttf = col("t_to_fall")                               # NaN = never falls; < 0 after the first bad step
    age = col("t_since_start") if "t_since_start" in names else np.asarray(bundle.t, float)
    near_fall = np.isfinite(ttf) & (ttf >= 0) & (ttf <= 1.0)
    # "no fall within 1 s" only where that second was seen: a fall more than 1 s away, or no fall and >= 1 s of the
    # episode still to come (the last kept row bounds the end); censored ends and old bundles go in neither slice
    left = np.zeros(len(bundle.epi))
    for e in np.unique(bundle.epi):
        s = bundle.epi == e
        left[s] = age[s].max() - age[s]
    far_fall = (np.isfinite(ttf) & (ttf > 1.0)) | (np.isnan(ttf) & ("t_to_fall" in names) & (left >= 1.0))
    return {
        "age_0_1": age < 1, "age_1_3": (age >= 1) & (age < 3), "age_3_6": (age >= 3) & (age < 6), "age_6_12": age >= 6,
        "fall_within_1s": near_fall, "fall_not_within_1s": far_fall,
        "all": np.ones(len(bundle.epi), bool),
        "errors_on": errors > 0.5, "errors_off": errors < 0.5,
        "hard_ground": soil < 0.5, "soft_ground": soil > 0.5,
        "slope_lt5": slope < 5, "slope_5_15": (slope >= 5) & (slope < 15), "slope_ge15": slope >= 15,
        "mu_lt0.2": mu < 0.2, "mu_0.2_0.6": (mu >= 0.2) & (mu < 0.6), "mu_ge0.6": mu >= 0.6,
        "speed_lt2": vx < 2, "speed_2_5": (vx >= 2) & (vx < 5), "speed_ge5": vx >= 5,
        "first_second": age < 1.0, "after_first_second": age >= 1.0,     # where raw_fill matters
        "slip_seen": seen_slip, "slip_not_seen": ~seen_slip,
        "saturation_seen": seen_sat, "saturation_not_seen": ~seen_sat,
    }


def report(pred, bundle, data, prior, B=200):
    """pred: {"mu": (N, Kg), "sigma": (N, Kg), "p": (N, Kb)} in real units on bundle's samples."""
    g = [i for i, k in enumerate(bundle.kinds) if k == "gauss"]
    b = [i for i, k in enumerate(bundle.kinds) if k == "bern"]
    masks = slice_masks(data, bundle)
    out = {"episodes": int(len(np.unique(bundle.epi))), "samples": int(len(bundle.epi)), "guesses": {}}
    for j, k in enumerate(g):
        name, y, mu, sg = bundle.guesses[k], bundle.Y[:, k], pred["mu"][:, j], pred["sigma"][:, j]
        res = {"kind": "gauss", "reader": TG.READER[name], "slices": {}}
        for sname, m in masks.items():
            if m.sum() < 50:
                continue
            res["slices"][sname] = M.continuous(y[m], mu[m], sg[m], prior.get(name))
        res["r2_boot"] = M.bootstrap(lambda i: M.r2(y[i], mu[i]), bundle.epi, B)
        jump = 0.1 * np.nanstd(y)
        eps = max(0.1 * np.nanstd(y), res["slices"].get("all", {}).get("rmse") or 0.0)   # "all" absent below 50 rows
        res["settle"] = M.settle_time(y, mu, bundle.t, bundle.epi, eps, jump)
        res["lag"] = M.lag(y, mu, bundle.epi)
        out["guesses"][name] = res
    for j, k in enumerate(b):
        name, y, p = bundle.guesses[k], bundle.Y[:, k], pred["p"][:, j]
        res = {"kind": "bern", "reader": TG.READER[name], "slices": {}}
        for sname, m in masks.items():
            if m.sum() < 50:
                continue
            res["slices"][sname] = M.binary(y[m], p[m])
        res["auc_boot"] = M.bootstrap(lambda i: _auc(y[i], p[i]), bundle.epi, B)
        res["prauc_boot"] = M.bootstrap(lambda i: _prauc(y[i], p[i]), bundle.epi, B)
        res["detection"] = M.detection_delay(y, p, bundle.t, bundle.epi)
        out["guesses"][name] = res
    if g:
        E = pred["mu"] - bundle.Y[:, g]
        names = [bundle.guesses[k] for k in g]
        world_cols = ["slope_deg", "surf_mu", "payload_kg", "kt", "voltage", "surf_c_r", "surf_sink_m"]
        W = np.array([[DS.world_of(data, e).get(c, np.nan) for c in world_cols] for e in bundle.epi])
        n_ok = int(np.all(np.isfinite(E), 1).sum())
        full = int((np.all(np.isfinite(E), 1) & np.all(np.isfinite(W), 1)).sum())
        out["mixing"] = M.mixing(E, W, names, world_cols) if full >= 50 else None   # the slices' 50-row rule
        # error_cov needs a K x K covariance: >= 2 heads (np.cov of one column is a scalar) and > K full rows
        out["joint"] = {"model_sigma": M.mahalanobis(E, pred["sigma"]) if n_ok else None,
                        "error_cov": M.mahalanobis(E) if len(g) >= 2 and n_ok > len(g) else None}
    return out


def _auc(y, p):
    r = M.binary(y, p)
    return r.get("roc_auc")


def _prauc(y, p):
    r = M.binary(y, p)
    return r.get("pr_auc")


def nll_per_guess(pred, bundle):
    g = [i for i, k in enumerate(bundle.kinds) if k == "gauss"]
    b = [i for i, k in enumerate(bundle.kinds) if k == "bern"]
    out = {}
    for j, k in enumerate(g):
        y, mu, sg = bundle.Y[:, k], pred["mu"][:, j], np.maximum(pred["sigma"][:, j], 1e-9)
        m = np.isfinite(y)
        out[bundle.guesses[k]] = float(np.mean(0.5 * ((y[m] - mu[m]) / sg[m]) ** 2 + np.log(sg[m])))
    for j, k in enumerate(b):
        m = np.isfinite(bundle.Y[:, k])                 # NaN = unknown (censored), never a negative
        y, p = bundle.Y[m, k] > 0.5, np.clip(pred["p"][m, j], 1e-7, 1 - 1e-7)
        out[bundle.guesses[k]] = float(-np.mean(y * np.log(p) + (~y) * np.log(1 - p))) if m.any() else float("nan")
    return out


def permutation(predict_fn, bundle, seed=0):
    """Layer test 2: shuffle one layer's columns across samples; the NLL rise per guess (big = the guess uses it)."""
    rng = np.random.default_rng(seed)
    base = nll_per_guess(predict_fn(bundle.X), bundle)
    out = {}
    for layer, cols in bundle.layer_cols.items():
        X = bundle.X.copy()
        X[:, cols] = X[rng.permutation(len(X))][:, cols]
        nll = nll_per_guess(predict_fn(X), bundle)
        out[layer] = {k: nll[k] - base[k] for k in base}
    return out


def memory(model, bundle, n_ch, n_raw=10, n_thin=8, fades_s=(1.0, 3.0), n=4096, seed=0):
    """Layer test 3: g_k(age) = mean |d mu_k / d x_age| over a sample, one value per F1/F2 row and per fade."""
    import torch
    rng = np.random.default_rng(seed)
    s = rng.choice(len(bundle.X), min(n, len(bundle.X)), replace=False)
    x = torch.tensor(bundle.X[s], requires_grad=True)
    o = model(x)
    rows = []
    for name in ("F1", "F2", "F3"):
        if name in bundle.layer_cols:
            cols = bundle.layer_cols[name]
            rows += [(name, i, cols[i * n_ch:(i + 1) * n_ch]) for i in range(len(cols) // n_ch)]
    ages = sense.ages(n_raw, n_thin)
    labels = []
    for name, i, _ in rows:
        if name == "F1":
            labels.append(f"age {ages[i]}")
        elif name == "F2":
            labels.append(f"age {ages[n_raw + i]}")
        else:
            labels.append(f"fade {fades_s[i]:g} s")
    g = [k for k, kind in enumerate(bundle.kinds) if kind == "gauss"]
    out = {"rows": labels, "profile": {}}
    for j, k in enumerate(g):
        grad, = torch.autograd.grad(o["mu"][:, j].sum(), x, retain_graph=True)
        a = grad.abs().mean(0).numpy()
        out["profile"][bundle.guesses[k]] = [float(a[c].sum()) for _, _, c in rows]
    return out


SCORES = ("nll_gain", "r2", "logloss")     # every score: positive = A better


def compare(pred_a, pred_b, bundle, B=200, seed=0):
    """The win rule on the SAME rows: per head, A - B with a paired episode-block bootstrap; verdict at 2 SE.

    gauss: nll_gain = mean NLL_B - mean NLL_A (= gain_A - gain_B, the prior cancels), r2 = R2_A - R2_B
    bern:  logloss  = mean logloss_B - mean logloss_A
    pred_*: {"mu", "sigma": (N, Kg), "p": (N, Kb)} in bundle.kinds order; bundle needs Y, guesses, kinds, epi.
    A score is skipped (and listed) when a pred lacks its key. A non-finite prediction on a row with a truth raises.
    """
    g = [i for i, k in enumerate(bundle.kinds) if k == "gauss"]
    b = [i for i, k in enumerate(bundle.kinds) if k == "bern"]
    has = lambda key: key in pred_a and key in pred_b
    epi = np.asarray(bundle.epi)
    ids, e_of = np.unique(epi, return_inverse=True)
    rng = np.random.default_rng(seed)                  # same draws as M.bootstrap: whole episodes, with replacement
    C = np.stack([np.bincount(rng.choice(len(ids), len(ids), replace=True), minlength=len(ids)) for _ in range(B)]) \
        if B else np.zeros((0, len(ids)))
    per, skipped = {}, []
    for j, k in enumerate(g):
        name, y = bundle.guesses[k], np.asarray(bundle.Y[:, k], float)
        m = np.isfinite(y)
        ma, mb = _col(pred_a, "mu", j, m, name), _col(pred_b, "mu", j, m, name)
        res = {"kind": "gauss", "rows": int(m.sum()), "episodes": int(len(np.unique(epi[m])))}
        if has("sigma"):
            sa, sb = _col(pred_a, "sigma", j, m, name), _col(pred_b, "sigma", j, m, name)
            if (sa[m] <= 0).any() or (sb[m] <= 0).any():
                raise ValueError(f"{name}: sigma <= 0")
            na = 0.5 * ((y - ma) / np.where(m, sa, 1)) ** 2 + np.log(np.where(m, sa, 1))   # + 0.5 ln 2pi cancels
            nb = 0.5 * ((y - mb) / np.where(m, sb, 1)) ** 2 + np.log(np.where(m, sb, 1))
            res["nll_gain"] = _mean_diff(nb, na, m, e_of, len(ids), C, const=0.5 * np.log(2 * np.pi))
        else:
            skipped.append((name, "nll_gain"))
        res["r2"] = _r2_diff(y, ma, mb, m, e_of, len(ids), C)
        per[name] = res
    if has("p"):
        for j, k in enumerate(b):
            name, y = bundle.guesses[k], np.asarray(bundle.Y[:, k], float)
            m = np.isfinite(y)
            pa, pb = _col(pred_a, "p", j, m, name), _col(pred_b, "p", j, m, name)
            if ((pa[m] < 0) | (pa[m] > 1) | (pb[m] < 0) | (pb[m] > 1)).any():
                raise ValueError(f"{name}: p outside [0, 1]")
            yy = y > 0.5
            ll = lambda p: -np.log(np.where(yy, np.clip(p, 1e-7, 1 - 1e-7), 1 - np.clip(p, 1e-7, 1 - 1e-7)))
            res = {"kind": "bern", "rows": int(m.sum()), "episodes": int(len(np.unique(epi[m])))}
            res["logloss"] = _mean_diff(ll(pb), ll(pa), m, e_of, len(ids), C)
            per[name] = res
    else:
        skipped += [(bundle.guesses[k], "logloss") for k in b]
    tallies = {s: {v: sum(r[s]["verdict"] == v for r in per.values() if s in r) for v in ("A", "tie", "B")}
               for s in SCORES}
    legacy = {n: r["r2"] for n, r in per.items() if "r2" in r}          # plots.compare draws R2 per gauss head
    return {"per_head": per, "tallies": tallies, "skipped": skipped, "bootstrap": {"B": int(B), "seed": seed},
            "per_guess": legacy, "tally": tallies["r2"]}


def _col(pred, key, j, m, name):
    v = np.asarray(pred[key][:, j], float)
    if not np.isfinite(v[m]).all():
        raise ValueError(f"{name}: non-finite {key} on {int((~np.isfinite(v[m])).sum())} rows with a truth")
    return v


def _verdict(est, se):
    if est is None or se is None:
        return "tie"
    return "A" if est > 2 * se + 1e-12 else "B" if est < -2 * se - 1e-12 else "tie"


def _boot(est, vals, n_epi, rows):
    vals = vals[np.isfinite(vals)]
    # one episode: every resample holds the same episode, SE = 0 by construction, not evidence -> no SE, a tie
    if est is None or not np.isfinite(est) or not len(vals) or n_epi < 2:
        return {"est": None if est is None or not np.isfinite(est) else float(est), "se": None, "lo": None,
                "hi": None, "episodes": n_epi, "rows": rows, "verdict": "tie"}
    se = float(vals.std())
    return {"est": float(est), "se": se, "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)),
            "episodes": n_epi, "rows": rows, "verdict": _verdict(float(est), se)}


def _mean_diff(lb, la, m, e_of, n_ids, C, const=0.0):
    """mean over rows of (lb - la) with episode-block resampling (count-weighted episode sums = exact resample).
    const is added to the reported per-run means a, b only (0.5 ln 2pi for the Gaussian NLL; it cancels in lb - la)."""
    d = np.where(m, lb - la, 0.0)
    S, n = np.bincount(e_of, d, n_ids), np.bincount(e_of, m.astype(float), n_ids)
    est = S.sum() / n.sum() if n.sum() else None
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = (C @ S) / (C @ n)
    out = _boot(est, vals, int((n > 0).sum()), int(n.sum()))
    out["a"], out["b"] = [float(np.where(m, x, 0).sum() / n.sum() + const) if n.sum() else None for x in (la, lb)]
    return out


def _r2_diff(y, ma, mb, m, e_of, n_ids, C):
    """R2_A - R2_B from episode sums of y, y^2 and both squared errors (y centred first); R2 is None if var <= 1e-12."""
    yc = np.where(m, y - (y[m].mean() if m.any() else 0.0), 0.0)
    w = m.astype(float)
    sums = [np.bincount(e_of, v, n_ids) for v in (w, yc, yc ** 2, np.where(m, (ma - y) ** 2, 0), np.where(m, (mb - y) ** 2, 0))]
    T = np.stack(sums)                                  # (5, episodes)

    def r2s(t):                                         # t: (5, ...) -> R2_A, R2_B (NaN where var too small)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = t[2] / t[0] - (t[1] / t[0]) ** 2
            ok = var > 1e-12
            return np.where(ok, 1 - t[3] / t[0] / var, np.nan), np.where(ok, 1 - t[4] / t[0] / var, np.nan)

    ra, rb = r2s(T.sum(1))
    est = float(ra - rb) if np.isfinite(ra - rb) else None
    va, vb = r2s(T @ C.T)
    out = _boot(est, va - vb, int((sums[0] > 0).sum()), int(sums[0].sum()))
    out["a"], out["b"] = [float(r) if np.isfinite(r) else None for r in (ra, rb)]
    return out


def save(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
