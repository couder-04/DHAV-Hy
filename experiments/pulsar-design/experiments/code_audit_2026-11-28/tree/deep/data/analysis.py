"""Data analysis for the S2 report (numpy only): distributions, entropy, coverage, autocorrelation time, ICC, and
feature-target mutual information. The maths follows experiments/s2_data_quality_32k/analyse.py.

Definitions:
  u-space   u = F(x), the law's CDF; a perfect draw gives u ~ U(0, 1)
  entropy   H of a histogram / log(bins): 1 = flat
  ICC       var(episode means) / var(all rows): 1 = the label only changes between episodes
  tau       first lag where the pooled within-episode autocorrelation drops below 1/e (50 Hz steps);
            None = constant inside every episode, 999 = still above 1/e at the longest lag (5 s)
  MI        plug-in mutual information on quantile bins, nats, with the Miller-Madow bias correction; mi_null is the
            same with the label rolled by half the rows (pairing broken, marginals and episode structure kept)
"""
import numpy as np

from .pack import DERIVED_NAMES
from deep.data import dataset as DS    # noqa: E402
from deep.s1 import sense            # noqa: E402
from deep.s2 import targets as TG    # noqa: E402
from deep.s0 import worlds as W      # noqa: E402

STRIDE = 4                                   # the training feature path keeps every 4th step
LAGS = np.array([1, 2, 5, 10, 25, 50, 100, 250])
CHANNELS = ([f"cmd_{a}" for a in ("vx", "vy", "wz")] + [f"gyro_{a}" for a in "xyz"] + [f"grav_{a}" for a in "xyz"]
            + [f"q_{j}" for j in TG.JOINTS] + [f"qdot_{j}" for j in TG.JOINTS] + [f"act_{j}" for j in TG.JOINTS]
            + ["pose_h", "pose_pitch", "pose_roll"])
assert len(CHANNELS) == sense.FRAME


def r(x, s=4):
    """Round for a compact JSON (significant digits); non-finite -> None."""
    if isinstance(x, dict):
        return {k: r(v, s) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, s) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return float(f"{x:.{s}g}") if np.isfinite(x) else None
    if isinstance(x, np.ndarray):
        return r(x.tolist(), s)
    return x


# ----------------------------------------------------------------------------- one variable
def entropy_ratio(x, bins=20, lo=None, hi=None):
    """Histogram entropy / log(bins) of the finite values (1 = flat over [lo, hi]); None with no values."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    lo = x.min() if lo is None else lo
    hi = x.max() if hi is None else hi
    if hi <= lo:
        return 0.0
    h = np.histogram(np.clip(x, lo, hi), np.linspace(lo, hi, bins + 1))[0]
    p = h[h > 0] / h.sum()
    return float(-(p * np.log(p)).sum() / np.log(bins))


def distribution(x, kind="gauss", bins=40):
    """Summary of one label or channel: NaN share, quantiles, mean, sd; gauss: kurtosis, share beyond 6 MAD, share at
    the mode, a 40-bin histogram over the 0.1-99.9 % range; bern: positive rate."""
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    d = dict(kind=kind, n=int(len(x)), nan_share=float(1 - ok.mean()) if len(x) else None)
    xs = x[ok]
    if not len(xs):
        return d
    qs = np.quantile(xs, [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1])
    sd = xs.std()
    d.update(n_finite=int(len(xs)), mean=xs.mean(), sd=sd, q=qs.tolist())
    if kind == "bern":
        d["pos_rate"] = float((xs > 0.5).mean())
        return d
    mad = np.median(np.abs(xs - qs[5])) + 1e-12
    d.update(kurtosis=((xs - xs.mean()) ** 4).mean() / (sd ** 4 + 1e-30) - 3,
             share_beyond_6mad=float((np.abs(xs - qs[5]) > 6 * 1.4826 * mad).mean()),
             share_at_mode=float(np.max(np.unique(np.round(xs, 6), return_counts=True)[1]) / len(xs)),
             entropy_ratio=entropy_ratio(xs, bins, qs[1], qs[9]))
    if qs[9] > qs[1]:
        d["hist40"] = np.histogram(np.clip(xs, qs[1], qs[9]), np.linspace(qs[1], qs[9], bins + 1))[0].tolist()
        d["hist_range"] = [qs[1], qs[9]]
    return d


def icc(x, epi):
    """ICC of x over rows with episode labels epi (finite rows only): between-episode variance / total variance.
    Also the number of episodes whose value moves inside the episode and the number of distinct episode means."""
    x, epi = np.asarray(x, np.float64), np.asarray(epi)
    ok = np.isfinite(x)
    x, epi = x[ok], epi[ok]
    if len(x) < 2:
        return dict(icc=None, n=int(len(x)))
    _, inv = np.unique(epi, return_inverse=True)
    cnt = np.bincount(inv)
    m_e = np.bincount(inv, x) / cnt
    var = x.var()
    between = (cnt * (m_e - x.mean()) ** 2).sum() / cnt.sum()
    within = np.bincount(inv, (x - m_e[inv]) ** 2)
    return dict(icc=float(between / var) if var > 1e-30 else None, n=int(len(x)), episodes=int(len(cnt)),
                episodes_varying=int((within > 1e-12).sum()),
                episodes_distinct_mean=int(len(np.unique(np.round(m_e, 5)))))


class ACF:
    """Pooled within-episode autocorrelation of K channels at LAGS (50 Hz steps), episode means removed."""

    def __init__(self, k, lags=LAGS):
        self.lags = np.asarray(lags)
        self.num = np.zeros((len(self.lags), k))
        self.den = np.zeros(k)

    def add(self, x):
        """x (T, K) of one episode (rows before the cut); NaN and |x| >= 1e5 rows count as 0 after centring."""
        x = np.asarray(x, np.float64)
        x = np.where(np.isfinite(x) & (np.abs(x) < 1e5), x, np.nan)
        if len(x) < 2:
            return
        with np.errstate(all="ignore"):
            m = np.nanmean(x, 0)
        xc = np.nan_to_num(x - m)
        self.den += (xc ** 2).sum(0)
        for li, L in enumerate(self.lags):
            if L < len(x):
                self.num[li] += (xc[:-L] * xc[L:]).sum(0)

    def result(self):
        """(acf (L, K), tau per channel: first lag below 1/e, None if constant, 999 if never below)."""
        with np.errstate(all="ignore"):
            acf = np.where(self.den > 0, self.num / np.where(self.den > 0, self.den, 1), np.nan)
        tau = []
        for k in range(len(self.den)):
            if self.den[k] == 0:
                tau.append(None)
                continue
            below = np.flatnonzero(acf[:, k] < np.exp(-1))
            tau.append(float(self.lags[below[0]]) if len(below) else 999.0)
        return acf, tau


# ----------------------------------------------------------------------------- the world table
def to_unit(p, x):
    """The law's CDF for drawn values (inverse of worlds._from_unit); None for laws without one here."""
    if p.law == "uniform":
        return (x - p.lo) / (p.hi - p.lo)
    if p.law == "loguniform":
        return (np.log(x) - np.log(p.lo)) / (np.log(p.hi) - np.log(p.lo))
    return None


def coverage(world, names, min_n=20, bins=20):
    """Per worlds.PARAMS entry: share off nominal; for uniform / log-uniform laws the u-space histogram of the off-nominal
    values (bins, empty bins, KS distance and its 5 % critical value, entropy ratio); for counts the value counts."""
    world = np.asarray(world, np.float64)
    col = {n: j for j, n in enumerate(names)}
    out = {}
    for p in W.PARAMS:
        if p.name not in col:
            out[p.name] = dict(missing=True)
            continue
        x = world[:, col[p.name]]
        x = x[np.isfinite(x)]
        off = np.abs(x - p.nominal) > 1e-9
        c = dict(law=p.law, n=int(len(x)), n_off=int(off.sum()), share_off_nominal=float(off.mean()) if len(x) else None)
        u = to_unit(p, x[off]) if off.any() else None
        if u is not None and len(u) >= min_n:
            us = np.sort(np.clip(u, 0, 1))
            hc = np.histogram(us, np.linspace(0, 1, bins + 1))[0]
            c.update(hist=hc.tolist(), empty_bins=int((hc == 0).sum()), min_bin=int(hc.min()),
                     ks=float(np.max(np.abs(us - (np.arange(1, len(us) + 1) - 0.5) / len(us)))),
                     ks_crit=1.36 / np.sqrt(len(us)), entropy_ratio=entropy_ratio(us, bins, 0.0, 1.0))
        elif p.law in ("int", "poisson", "bernoulli"):
            vals, cnt = np.unique(x, return_counts=True)
            c.update(values=vals.tolist(), counts=cnt.tolist())
        else:
            c["insufficient"] = True
        out[p.name] = c
    return out


def command_entropy(cmd, lo=W.CMD_LO, hi=W.CMD_HI, bins=40):
    """Entropy ratio of each command axis over its box (cmd: (N, 3) seen command rows)."""
    return [entropy_ratio(cmd[:, i], bins, lo[i], hi[i]) for i in range(3)]


# ----------------------------------------------------------------------------- feature vs target
def _qbins(x, bins):
    """Quantile bin index 0..b-1 of each value (ties kept in one bin)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right"), len(edges) + 1


def mutual_info(x, y, bins=16, y_discrete=False):
    """MI(x; y) in nats on finite pairs: x in quantile bins; y in quantile bins, or as its classes if y_discrete.
    Miller-Madow correction: + (cells - rows_x - cols_y + 1) / (2 n) subtracted from the plug-in value; floored at 0."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 2 * bins:
        return None
    bx, kx = _qbins(x, bins)
    if y_discrete:
        _, by = np.unique(np.round(y), return_inverse=True)
        ky = int(by.max()) + 1
    else:
        by, ky = _qbins(y, bins)
    joint = np.bincount(bx * ky + by, minlength=kx * ky).reshape(kx, ky).astype(np.float64)
    pxy = joint / n
    px, py = pxy.sum(1, keepdims=True), pxy.sum(0, keepdims=True)
    nz = pxy > 0
    mi = float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum())
    cells, rx, cy = int(nz.sum()), int((px > 0).sum()), int((py > 0).sum())
    return max(0.0, mi - (cells - rx - cy + 1) / (2 * n))


def head_label(ep, head):
    """The training label of one head on a packed episode (derived heads from the derived array, use_* by its rule)."""
    if head in ("fall_h05", "fall_h10", "push_recent"):
        return np.asarray(ep["derived"][:, DERIVED_NAMES.index(head)], np.float64)
    y = np.asarray(ep["truth"][:, TG.INDEX[head]], np.float64)
    return DS.use_label(y) if head.startswith("use_") else y


def training_rows(ep, stride=STRIDE):
    """Indices of an episode's training rows: every stride-th step before the first bad step."""
    f, _ = DS.first_bad(np.asarray(ep["truth"]))
    n = len(ep["t"]) if f is None else f
    return np.arange(0, n, stride)


def feature_target_mi(view, heads, channels=None, stride=STRIDE, max_rows=200_000, bins=16, seed=0, frames="seen"):
    """MI between each frame channel (seen frames by default) and each head's label on the training rows of the view
    (stride-4 rows before the cut; at most max_rows, whole episodes picked at random with seed). Returns
    {head: {channel: dict(mi, mi_null)}, "_rows": n, "_episodes": n}."""
    ch = list(range(sense.FRAME)) if channels is None else list(channels)
    rng = np.random.default_rng(seed)
    order = rng.permutation(view.eps)
    X, Y, n, used = [], [], 0, 0
    for e in order:
        ep = view.episode(e, names=(frames, "truth", "derived", "t"))
        k = training_rows(ep, stride)
        if not len(k):
            continue
        X.append(np.asarray(ep[frames][k][:, ch], np.float64))
        Y.append(np.stack([head_label(ep, h)[k] for h in heads], 1))
        n += len(k)
        used += 1
        if n >= max_rows:
            break
    if not X:
        return {"_rows": 0, "_episodes": 0}
    X, Y = np.concatenate(X), np.concatenate(Y)
    out = {"_rows": int(len(X)), "_episodes": used}
    for j, h in enumerate(heads):
        disc = TG.KIND.get(h) == "bern"
        yr = np.roll(Y[:, j], len(Y) // 2)
        out[h] = {CHANNELS[c]: dict(mi=mutual_info(X[:, i], Y[:, j], bins, disc),
                                    mi_null=mutual_info(X[:, i], yr, bins, disc)) for i, c in enumerate(ch)}
    return out


# ----------------------------------------------------------------------------- the report block
def summary(view, heads=None, mi_rows=100_000, mi_heads=None, seed=0):
    """Everything the report reads, over the view's training rows: label distributions, ICC and tau per label,
    command entropy, world coverage, and feature-target MI (top 5 channels per head)."""
    heads = list(heads or (TG.DEFAULT_GUESSES + TG.FALL_HEADS))
    gauss = [h for h in heads if TG.KIND[h] == "gauss"]
    acf = ACF(len(gauss))
    lab = {h: [] for h in heads}
    epi, cmd = [], []
    for ep in view.episodes(names=("seen", "truth", "derived", "t")):
        k = training_rows(ep)
        f, _ = DS.first_bad(np.asarray(ep["truth"]))
        cut = len(ep["t"]) if f is None else f
        for h in heads:
            lab[h].append(head_label(ep, h)[k])
        epi.append(np.full(len(k), ep["e"]))
        cmd.append(np.asarray(ep["seen"][k, 0:3], np.float64))
        if gauss and cut > 1:
            acf.add(np.stack([head_label(ep, h)[:cut] for h in gauss], 1))
    epi = np.concatenate(epi) if epi else np.zeros(0, int)
    acf_m, tau = acf.result()
    res = dict(rows=int(len(epi)), episodes=len(view), stride=STRIDE, lags=LAGS.tolist(), labels={})
    for h in heads:
        y = np.concatenate(lab[h]) if lab[h] else np.zeros(0)
        d = distribution(y, TG.KIND[h])
        if TG.KIND[h] == "gauss":
            d.update(icc(y, epi))
            gi = gauss.index(h)
            d.update(acf=acf_m[:, gi].tolist(), tau_steps=tau[gi])
        res["labels"][h] = d
    cmd = np.concatenate(cmd) if cmd else np.zeros((0, 3))
    res["command_entropy"] = command_entropy(cmd)
    res["coverage"] = coverage(np.asarray(view.a["world"][view.eps]), view.world_names)
    mi = feature_target_mi(view, list(mi_heads or heads), max_rows=mi_rows, seed=seed)
    top = {}
    for h, per in mi.items():
        if h.startswith("_"):
            continue
        ranked = sorted(((v["mi"] - (v["mi_null"] or 0.0), c, v) for c, v in per.items() if v["mi"] is not None),
                        reverse=True)[:5]
        top[h] = [dict(channel=c, mi=v["mi"], mi_null=v["mi_null"]) for _, c, v in ranked]
    res["mi_top"] = top
    res["mi_rows"] = mi.get("_rows", 0)
    return res
