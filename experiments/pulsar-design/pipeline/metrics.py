"""The full metric set for a guesser (thread on s2-payload, 23 Nov). numpy / scipy / sklearn only.

Every number is meant to be reported with n episodes and an episode-bootstrap error bar (bootstrap()).
"""
import numpy as np
from scipy import stats

Z68, Z95 = 1.0, 1.959964


def roc_auc_score(y, p):
    """ROC-AUC = P(p of a random yes > p of a random no), by ranks (Mann-Whitney); ties count half."""
    y = np.asarray(y, bool)
    r = stats.rankdata(p)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision_score(y, p):
    """PR-AUC as average precision: mean, over the yes cases, of the precision at that case's rank."""
    y = np.asarray(y, bool)[np.argsort(-np.asarray(p), kind="stable")]
    hits = np.cumsum(y)
    return float(np.mean(hits[y] / (np.flatnonzero(y) + 1)))


def mutual_info(x, y, bins=20):
    """Mutual information (nats) from a 2-D histogram on quantile bins."""
    qx = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    qy = np.unique(np.quantile(y, np.linspace(0, 1, bins + 1)))
    if len(qx) < 3 or len(qy) < 3:
        return 0.0
    h, _, _ = np.histogram2d(x, y, bins=[qx, qy])
    pxy = h / h.sum()
    px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
    m = pxy > 0
    return float(np.sum(pxy[m] * np.log(pxy[m] / (px @ py)[m])))


def _ok(*a):
    m = np.ones(len(a[0]), bool)
    for v in a:
        m &= np.isfinite(v)
    return m


# ----------------------------------------------------------------------------- amounts
def continuous(y, mu, sigma, prior=None):
    """Accuracy and belief quality of one amount guess. prior = (mean, std) of the training labels."""
    m = _ok(y, mu, sigma)
    y, mu, sigma = y[m], mu[m], np.maximum(sigma[m], 1e-9)
    if len(y) < 3:
        return {"n": int(len(y))}
    e = mu - y
    var = y.var()
    z = e / sigma
    ae = np.abs(e)
    out = {
        "n": int(len(y)), "rmse": float(np.sqrt((e ** 2).mean())), "mae": float(ae.mean()), "bias": float(e.mean()),
        "r2": float(1 - (e ** 2).mean() / var) if var > 1e-12 else None,
        "pearson": float(np.corrcoef(y, mu)[0, 1]) if var > 1e-12 and mu.std() > 1e-12 else None,
        "spearman": float(stats.spearmanr(y, mu)[0]) if var > 1e-12 and mu.std() > 1e-12 else None,
        "err_p50": float(np.percentile(ae, 50)), "err_p90": float(np.percentile(ae, 90)),
        "err_p99": float(np.percentile(ae, 99)), "err_max": float(ae.max()),
        "nll": float(np.mean(0.5 * z ** 2 + np.log(sigma) + 0.5 * np.log(2 * np.pi))),
        "z_mean": float(z.mean()), "z_var": float(z.var()),
        "cover_1sigma": float(np.mean(np.abs(z) <= Z68)), "cover_2sigma": float(np.mean(np.abs(z) <= Z95)),
        "crps": float(np.mean(crps_gauss(y, mu, sigma))), "sharpness": float(sigma.mean()),
        "calib_c": float(np.sqrt(np.mean(z ** 2))),
        "kl_z_vs_normal": kl_hist_vs_normal(z),
        "wasserstein_mu_vs_y": float(stats.wasserstein_distance(mu, y)),
        "calibration_curve": calibration_curve(z),
    }
    if prior is not None:
        m0, s0 = prior
        s0 = max(s0, 1e-9)
        kl = np.log(s0 / sigma) + (sigma ** 2 + (mu - m0) ** 2) / (2 * s0 ** 2) - 0.5
        out["kl_posterior_vs_prior"] = float(kl.mean())          # information gained, nats per sample
    return out


def crps_gauss(y, mu, sigma):
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def calibration_curve(z, levels=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Share of truths inside the central interval of each nominal level (honest = the level)."""
    return {f"{q:.1f}": float(np.mean(np.abs(z) <= stats.norm.ppf(0.5 + q / 2))) for q in levels}


def kl_hist_vs_normal(z, bins=40, lim=6.0):
    """KL(histogram of z || N(0, 1)) on [-lim, lim]: 0 when the spreads are honest."""
    z = np.clip(z, -lim, lim)
    h, edges = np.histogram(z, bins=bins, range=(-lim, lim))
    p = h / max(h.sum(), 1)
    q = np.diff(stats.norm.cdf(edges))
    q = q / q.sum()
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / np.maximum(q[m], 1e-12))))


# ----------------------------------------------------------------------------- yes/no
def binary(y, p, threshold=0.5, bins=10):
    m = _ok(y, p)
    y, p = y[m] > 0.5, np.clip(p[m], 1e-7, 1 - 1e-7)
    if len(y) < 3:
        return {"n": int(len(y))}
    hat = p >= threshold
    tp, fp = int(np.sum(hat & y)), int(np.sum(hat & ~y))
    fn, tn = int(np.sum(~hat & y)), int(np.sum(~hat & ~y))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    both = y.any() and (~y).any()
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = sum(abs(p[which == i].mean() - y[which == i].mean()) * np.mean(which == i)
              for i in range(bins) if np.any(which == i))
    return {
        "n": int(len(y)), "base_rate": float(y.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": float((tp + tn) / len(y)), "precision": prec, "recall": rec,
        "f1": (2 * prec * rec / (prec + rec)) if prec and rec else None,
        "false_alarm": fp / (fp + tn) if fp + tn else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "brier": float(np.mean((p - y) ** 2)),
        "logloss": float(-np.mean(y * np.log(p) + (~y) * np.log(1 - p))), "ece": float(ece),
    }


# ----------------------------------------------------------------------------- mixing
def mixing(E, T, names, truth_names, max_n=200000, seed=0):
    """Do the errors of one guess move with the truth of another? (s2-payload: slope and grip mixing into payload)

    E: (N, K) errors mu - y of the amount guesses; T: (N, J) true values to test against.
    Returns error covariance and correlation, truth correlation, partial correlations and mutual information.
    """
    m = np.all(np.isfinite(E), 1) & np.all(np.isfinite(T), 1)
    E, T = E[m], T[m]
    if len(E) > max_n:
        sel = np.random.default_rng(seed).choice(len(E), max_n, replace=False)
        E, T = E[sel], T[sel]
    out = {"n": int(len(E)), "names": names, "truth_names": truth_names,
           "error_cov": np.cov(E, rowvar=False).tolist(), "error_corr": _corr(E).tolist(),
           "truth_corr": _corr(T).tolist()}
    pc, mi = {}, {}
    for k, n in enumerate(names):
        pc[n], mi[n] = {}, {}
        for j, tn in enumerate(truth_names):
            pc[n][tn] = partial_corr(E[:, k], T[:, j], np.delete(T, j, axis=1))
            mi[n][tn] = mutual_info(T[:, j], E[:, k])
    out["partial_corr_error_vs_truth"], out["mutual_info_error_vs_truth"] = pc, mi
    return out


def _corr(A):
    s = A.std(0)
    s[s < 1e-12] = np.inf
    Z = (A - A.mean(0)) / s
    return (Z.T @ Z) / len(A)


def partial_corr(a, b, C):
    """corr(a, b) after removing what the other columns C explain linearly from both."""
    C1 = np.c_[np.ones(len(a)), C]
    ra = a - C1 @ np.linalg.lstsq(C1, a, rcond=None)[0]
    rb = b - C1 @ np.linalg.lstsq(C1, b, rcond=None)[0]
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- distances
def mahalanobis(E, S=None):
    """Joint check: d^2 = e' S^-1 e ~ chi^2_K when the errors are Gaussian with covariance S.

    S None: the empirical error covariance (shape check); or pass per-sample sigmas (N, K) for the model's own.
    """
    m = np.all(np.isfinite(E), 1)
    E = E[m]
    K = E.shape[1]
    if S is None:
        Sinv = np.linalg.pinv(np.cov(E, rowvar=False))
        d2 = np.einsum("ni,ij,nj->n", E, Sinv, E)
    else:
        d2 = np.sum((E / np.maximum(S[m], 1e-9)) ** 2, 1)
    q68, q95 = stats.chi2.ppf(0.68, K), stats.chi2.ppf(0.95, K)
    return {"K": K, "mean_d2": float(d2.mean()), "expected_mean": K,
            "inside_68": float(np.mean(d2 <= q68)), "inside_95": float(np.mean(d2 <= q95))}


def shift(Xa, Xb, bins=30, max_cols=2000):
    """Feature shift between two sets (e.g. clean train vs errors-on test): JS and KL per column, binned."""
    js, kl = [], []
    for j in range(min(Xa.shape[1], max_cols)):
        a, b = Xa[:, j], Xb[:, j]
        lo, hi = np.nanpercentile(np.r_[a, b], [0.5, 99.5])
        if hi - lo < 1e-12:
            continue
        pa, _ = np.histogram(a, bins, (lo, hi))
        pb, _ = np.histogram(b, bins, (lo, hi))
        pa, pb = (pa + 1e-6) / (pa.sum() + 1e-6 * bins), (pb + 1e-6) / (pb.sum() + 1e-6 * bins)
        mm = 0.5 * (pa + pb)
        js.append(0.5 * np.sum(pa * np.log(pa / mm)) + 0.5 * np.sum(pb * np.log(pb / mm)))
        kl.append(np.sum(pb * np.log(pb / pa)))
    js, kl = np.array(js), np.array(kl)
    return {"js_mean": float(js.mean()), "js_max": float(js.max()), "kl_mean": float(kl.mean()),
            "kl_max": float(kl.max()), "columns": int(len(js))}


# ----------------------------------------------------------------------------- over time
def settle_time(y, mu, t, epi, eps, jump):
    """After the truth jumps by more than `jump` (a grip patch, say), seconds until |mu - y| < eps again."""
    times = []
    for e in np.unique(epi):
        s = epi == e
        ye, me, te = y[s], mu[s], t[s]
        for i in np.flatnonzero(np.abs(np.diff(ye)) > jump) + 1:
            ok = np.flatnonzero(np.abs(me[i:] - ye[i:]) < eps)
            times.append(float(te[i + ok[0]] - te[i]) if len(ok) else np.nan)
    times = np.array(times)
    return {"changes": int(len(times)), "settled": int(np.sum(np.isfinite(times))),
            "median_s": float(np.nanmedian(times)) if np.isfinite(times).any() else None,
            "p90_s": float(np.nanpercentile(times, 90)) if np.isfinite(times).any() else None}


def detection_delay(y, p, t, epi, threshold=0.5):
    """For yes/no events: seconds from the event's start until p first crosses the threshold (misses counted)."""
    d, miss = [], 0
    for e in np.unique(epi):
        s = epi == e
        ye, pe, te = y[s] > 0.5, p[s], t[s]
        starts = np.flatnonzero(ye & ~np.r_[False, ye[:-1]])
        for i in starts:
            end = i + np.argmax(~ye[i:]) if (~ye[i:]).any() else len(ye)
            hit = np.flatnonzero(pe[i:end] >= threshold)
            if len(hit):
                d.append(float(te[i + hit[0]] - te[i]))
            else:
                miss += 1
    return {"events": len(d) + miss, "missed": miss, "median_s": float(np.median(d)) if d else None}


def lag(y, mu, epi, max_lag=25):
    """Ticks by which the guess trails the truth (peak of the cross-correlation of changes)."""
    best = []
    for e in np.unique(epi):
        s = (epi == e) & np.isfinite(y) & np.isfinite(mu)     # labels may be NaN (undefined use_*)
        dy, dm = np.diff(y[s]), np.diff(mu[s])
        if len(dy) < 2 * max_lag or dy.std() < 1e-12 or dm.std() < 1e-12:
            continue
        cc = [np.corrcoef(dy[: len(dy) - k], dm[k:])[0, 1] for k in range(max_lag)]
        if np.all(np.isnan(cc)):
            continue
        best.append(int(np.nanargmax(cc)))
    return {"episodes": len(best), "median_ticks": float(np.median(best)) if best else None}


# ----------------------------------------------------------------------------- error bars
def bootstrap(fn, epi, B=200, seed=0):
    """Resample whole EPISODES with replacement; fn(index array) -> number. Returns estimate, SE, 95 % CI."""
    ids = np.unique(epi)
    rows = {e: np.flatnonzero(epi == e) for e in ids}
    rng = np.random.default_rng(seed)
    est = fn(np.arange(len(epi)))
    vals = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids), replace=True)
        v = fn(np.concatenate([rows[e] for e in pick]))
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    if not len(vals) or est is None:
        return {"est": est, "se": None, "lo": None, "hi": None, "episodes": int(len(ids))}
    return {"est": float(est), "se": float(vals.std()), "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "episodes": int(len(ids))}


def r2(y, mu):
    m = _ok(y, mu)
    y, mu = y[m], mu[m]
    v = y.var()
    return float(1 - ((mu - y) ** 2).mean() / v) if v > 1e-12 else None


def r2_se_formula(r2_value, n):
    """SE(R^2) ~ sqrt(4 R^2 (1 - R^2)^2 / n), n = number of episodes (s2-test)."""
    return float(np.sqrt(4 * r2_value * (1 - r2_value) ** 2 / n))
