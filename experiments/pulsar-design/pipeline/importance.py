"""How much each feature group tells about each guess, over the prior (build contract B: report and theory cards).

Two numbers per (group, guess), both in nats per scored row, on one split (val_fit in the job), CPU only:
  ridge  NLL(prior) - NLL(ridge on the group's columns). Gauss: N(ridge mean, residual sd). Yes/no: the ridge score
         through a 2-number logistic fit (Platt). Prior: the fit rows' mean and sd, or their base rate.
  mi     I(ridge score; label), plug-in on a B x B histogram (quantile bins) with the Miller-Madow correction.
         By data processing it is a lower bound on I(group; label), up to the estimator's bias.
Cross-fitted by EPISODE: the episodes are dealt into `folds` folds; each fold is scored by a model fitted on the
others, so every row is scored once and never by a model that saw it.
With `base` (a group name), every other group is fitted on base + group, and its numbers are the gain over the base
model (ridge: NLL(base) - NLL(base + group); mi: difference of the two MIs).

Rows are read in chunks (X may be a memmap): the ridge needs only X'X and X'y per fold (rows with a NaN label are
taken out per guess by subtracting their part), then one pass scores the rows.
"""
import csv
import json
from pathlib import Path

import numpy as np

LN2PI = float(np.log(2 * np.pi))
P_CLIP = 1e-6


class _Moments:
    """Sums over rows of one fold: n, sum x, x'x over ALL rows, and per guess the part of the rows with no label."""

    def __init__(self, D, K):
        self.n, self.sx, self.xx = 0, np.zeros(D), np.zeros((D, D))
        self.ny, self.sy, self.syy, self.xy = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros((D, K))
        self.miss = {}                                   # guess -> [n, sum x, x'x] over its rows with no label

    def add(self, X, Y):
        ok = np.isfinite(Y)
        Y0 = np.where(ok, Y, 0.0)
        self.n += len(X)
        self.sx += X.sum(0)
        self.xx += X.T @ X
        self.ny += ok.sum(0)
        self.sy += Y0.sum(0)
        self.syy += (Y0 * Y0).sum(0)
        self.xy += X.T @ Y0
        bad = ~ok
        cols = np.flatnonzero(bad.any(0))
        seen = {}
        for k in cols:                                   # guesses with the same missing rows share one product
            key = np.packbits(bad[:, k]).tobytes()
            if key not in seen:
                Xm = X[bad[:, k]]
                seen[key] = (len(Xm), Xm.sum(0), Xm.T @ Xm)
            m = self.miss.setdefault(int(k), [0, 0.0, 0.0])
            nm, sm, xm = seen[key]
            m[0] += nm
            m[1] = m[1] + sm
            m[2] = m[2] + xm

    def __iadd__(self, o):
        self.n += o.n
        self.sx = self.sx + o.sx
        self.xx = self.xx + o.xx
        self.ny, self.sy, self.syy, self.xy = self.ny + o.ny, self.sy + o.sy, self.syy + o.syy, self.xy + o.xy
        for k, (n, s, x) in o.miss.items():
            m = self.miss.setdefault(k, [0, 0.0, 0.0])
            m[0] += n
            m[1] = m[1] + s
            m[2] = m[2] + x
        return self

    def guess(self, k):
        """n, mean x, cov x, cov(x, y), mean y, var y over the rows where guess k has a label."""
        n, sx, xx = self.n, self.sx, self.xx
        if k in self.miss:
            nm, sm, xm = self.miss[k]
            n, sx, xx = n - nm, sx - sm, xx - xm
        n = max(n, 1)
        mx, my = sx / n, self.sy[k] / max(self.ny[k], 1)
        cxx = xx / n - np.outer(mx, mx)
        cxy = self.xy[:, k] / n - mx * my
        vy = max(self.syy[k] / max(self.ny[k], 1) - my * my, 0.0)
        return int(self.ny[k]), mx, cxx, cxy, my, vy


def _ridge(n, mx, cxx, cxy, my, vy, lam):
    """Ridge on standardised columns: (R + lam I) beta = r. Returns w (raw units), intercept, in-sample residual var."""
    sd = np.sqrt(np.maximum(np.diag(cxx), 0.0))
    dead = sd <= 1e-12 * (1 + np.abs(mx))                  # a constant column carries nothing
    sd = np.where(dead, 1.0, sd)
    R = cxx / np.outer(sd, sd)
    r = cxy / sd
    R[dead, :] = 0.0
    R[:, dead] = 0.0
    r = np.where(dead, 0.0, r)
    beta = np.linalg.solve(R + lam * np.eye(len(R)), r) if len(R) else np.zeros(0)
    w = beta / sd
    res = vy - 2 * w @ cxy + w @ cxx @ w
    return w, my - mx @ w, max(res, 1e-12 * max(vy, 1e-300), 1e-300)


def _platt(s, y, iters=50, l2=1e-4):
    """p = sigmoid(alpha s + beta) by damped Newton on the fit rows (s standardised inside)."""
    if len(s) == 0 or y.min() == y.max():
        return 0.0, 0.0, 0.0, 1.0
    m, d = s.mean(), max(s.std(), 1e-12)
    z = (s - m) / d
    A = np.stack([z, np.ones_like(z)], 1)
    th = np.array([0.0, np.log(np.clip(y.mean(), P_CLIP, 1 - P_CLIP) / np.clip(1 - y.mean(), P_CLIP, 1))])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ th, -50, 50)))
        g = A.T @ (p - y) + l2 * th * len(z)
        H = (A * (p * (1 - p))[:, None]).T @ A + l2 * len(z) * np.eye(2)
        step = np.linalg.solve(H, g)
        th = th - step
        if np.abs(step).max() < 1e-10:
            break
    return th[0], th[1], m, d


def _edges(v, bins):
    if len(v) == 0:
        return np.zeros(0)
    return np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1]))


def _mi(counts):
    """Plug-in MI (nats) of a joint count table with the Miller-Madow correction on each entropy."""
    N = counts.sum()
    if N < 2:
        return float("nan")

    def H(c):
        c = c[c > 0]
        return float(-(c / N * np.log(c / N)).sum() + (len(c) - 1) / (2 * N))
    return H(counts.sum(1)) + H(counts.sum(0)) - H(counts.ravel())


def folds_of(epi_ids, folds=2, seed=0):
    """Episode id -> fold, dealt after a seeded shuffle (independent of row order)."""
    u = np.unique(np.asarray(epi_ids))
    perm = np.random.default_rng(seed).permutation(len(u))
    return dict(zip(u.tolist(), (np.argsort(perm) % folds).tolist()))


def importance(X, Y, kinds, epi, groups, ids=None, rows=None, guesses=None, base=None, with_all=True, lam=1e-2,
               bins=16, folds=2, chunk=1 << 15, max_fit_rows=200_000, seed=0):
    """Per group and guess: ridge and MI gain over the prior (or over `base`), cross-fitted by episode.

    X (N, D) features (array or memmap), Y (N, K) labels (NaN = no label), kinds K x "gauss" | "bern", epi (N,).
    groups: {name: column indices}. ids: episodes to use (e.g. val_fit); rows: optional bool mask (e.g. pre-cut rows).
    Returns a dict (see to_rows for the flat table).
    """
    N, K = len(epi), Y.shape[1]
    kinds = list(kinds)
    guesses = list(guesses) if guesses is not None else [f"y{k}" for k in range(K)]
    use = np.ones(N, bool) if rows is None else np.asarray(rows, bool).copy()
    epi = np.asarray(epi)
    if ids is not None:
        use &= np.isin(epi, np.fromiter(ids, dtype=epi.dtype))
    idx = np.flatnonzero(use)
    fmap = folds_of(epi[idx], folds, seed)
    fold = np.array([fmap[e] for e in epi[idx].tolist()], dtype=np.int64)
    if len(set(fold.tolist())) < 2:
        raise ValueError("importance needs episodes in at least 2 folds")
    rng = np.random.default_rng(seed + 1)
    groups = {g: np.asarray(c, dtype=np.int64) for g, c in groups.items()}
    if with_all:
        groups["all"] = np.unique(np.concatenate(list(groups.values())))
    order = ([base] if base else []) + [g for g in groups if g != base]
    bern = np.array([k == "bern" for k in kinds])

    def chunks():
        for s in range(0, len(idx), chunk):
            yield idx[s:s + chunk], fold[s:s + chunk]

    out = {"guesses": guesses, "kinds": kinds, "base": base, "groups": {}, "rows": {}, "episodes": int(len(fmap)),
           "config": dict(lam=lam, bins=bins, folds=folds, chunk=chunk, max_fit_rows=max_fit_rows, seed=seed)}
    keep = {}
    for g in order:
        cols = np.unique(np.concatenate([groups[base], groups[g]])) if base and g != base else groups[g]
        D = len(cols)
        mom = [_Moments(D, K) for _ in range(folds)]
        for r, f in chunks():                            # pass 1: moments per fold
            Xc = np.asarray(X[r][:, cols], dtype=np.float64)
            Yc = np.asarray(Y[r], dtype=np.float64)
            for q in range(folds):
                m = f == q
                if m.any():
                    mom[q].add(Xc[m], Yc[m])
        fits = []
        for q in range(folds):                           # fit on the other folds
            fm = _Moments(D, K)
            for o in range(folds):
                if o != q:
                    fm += mom[o]
            W, a, s2, prior = np.zeros((D, K)), np.zeros(K), np.ones(K), np.zeros((K, 2))
            for k in range(K):
                n, mx, cxx, cxy, my, vy = fm.guess(k)
                W[:, k], a[k], s2[k] = _ridge(n, mx, cxx, cxy, my, vy, lam)
                prior[k] = (my, max(vy, 1e-300)) if not bern[k] else (np.clip(my, P_CLIP, 1 - P_CLIP), 0.0)
            # Platt and bin edges from a sample of the fit rows
            fit_rows = idx[fold != q]
            if len(fit_rows) > max_fit_rows:
                fit_rows = np.sort(rng.choice(fit_rows, max_fit_rows, replace=False))
            Xs = np.asarray(X[fit_rows][:, cols], dtype=np.float64)
            Ys = np.asarray(Y[fit_rows], dtype=np.float64)
            S = Xs @ W + a
            platt, ex, ey = [], [], []
            for k in range(K):
                ok = np.isfinite(Ys[:, k])
                platt.append(_platt(S[ok, k], Ys[ok, k]) if bern[k] else None)
                ex.append(_edges(S[ok, k], bins))
                ey.append(_edges(Ys[ok, k], bins) if not bern[k] else np.array([0.5]))
            fits.append(dict(W=W, a=a, s2=s2, prior=prior, platt=platt, ex=ex, ey=ey))
        nll_p, nll_m, cnt = np.zeros(K), np.zeros(K), np.zeros(K)
        hist = np.zeros((K, bins, bins))
        for r, f in chunks():                            # pass 2: score every row with its fold's model
            Xc = np.asarray(X[r][:, cols], dtype=np.float64)
            Yc = np.asarray(Y[r], dtype=np.float64)
            for q in range(folds):
                m = f == q
                if not m.any():
                    continue
                F = fits[q]
                S, Yq = Xc[m] @ F["W"] + F["a"], Yc[m]
                for k in range(K):
                    ok = np.isfinite(Yq[:, k])
                    if not ok.any():
                        continue
                    y, s = Yq[ok, k], S[ok, k]
                    if bern[k]:
                        al, be, mu_s, sd_s = F["platt"][k]
                        p = 1 / (1 + np.exp(-np.clip(al * (s - mu_s) / sd_s + be, -50, 50)))
                        p = np.clip(p, P_CLIP, 1 - P_CLIP)
                        p0 = F["prior"][k, 0]
                        nll_m[k] += -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
                        nll_p[k] += -(y * np.log(p0) + (1 - y) * np.log(1 - p0)).sum()
                    else:
                        my, vy = F["prior"][k]
                        nll_m[k] += (0.5 * (LN2PI + np.log(F["s2"][k])) + 0.5 * (y - s) ** 2 / F["s2"][k]).sum()
                        nll_p[k] += (0.5 * (LN2PI + np.log(vy)) + 0.5 * (y - my) ** 2 / vy).sum()
                    cnt[k] += ok.sum()
                    bx = np.digitize(s, F["ex"][k])
                    by = np.digitize(y, F["ey"][k])
                    np.add.at(hist[k], (bx, by), 1)
        n = np.maximum(cnt, 1)
        ridge = (nll_p - nll_m) / n
        mi = np.array([_mi(hist[k]) for k in range(K)])
        keep[g] = (nll_m, mi)
        if base and g != base:
            ridge = (keep[base][0] - nll_m) / n
            mi = mi - keep[base][1]
        out["groups"][g] = {"cols": int(D), "own_cols": int(len(groups[g])),
                            "ridge": dict(zip(guesses, ridge.tolist())), "mi": dict(zip(guesses, mi.tolist()))}
        out["rows"] = dict(zip(guesses, cnt.astype(int).tolist()))
    return out


def to_rows(res):
    """Flat table: one row per (group, guess)."""
    rows = []
    for g, v in res["groups"].items():
        for k, kind in zip(res["guesses"], res["kinds"]):
            rows.append(dict(group=g, guess=k, kind=kind, ridge_nats=v["ridge"][k], mi_nats=v["mi"][k],
                             rows=res["rows"][k], episodes=res["episodes"], cols=v["cols"],
                             over="base " + res["base"] if res["base"] and g != res["base"] else "prior"))
    return rows


def save(res, path):
    """importance.json and importance.csv next to each other."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(p.with_suffix(".json"), "w"), indent=1)
    rows = to_rows(res)
    with open(p.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p.with_suffix(".json"), p.with_suffix(".csv")
