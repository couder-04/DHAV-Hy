"""Corrections on the per-episode table (after the Codex review of analyse.py, 24 Nov), numpy only:
    python post.py quality.episodes.npz post.json
1. effective off-nominal share of the sensing/timing settings = errors_on AND drawn value != table nominal
   (analyse.py compared grav_lag_s and rounding with 0, so an unpicked 0.0005 counted as "off");
2. expected shares from the design (E[k] = 8 for k ~ U{0..16}, pool 63), not from the saved mean;
3. the ideal entropy of a "share p off nominal + uniform over 20 bins" mixture: h(p) + p log 20;
4. gait: nearest-centroid driver accuracy with a random episode split stratified by driver, scaling fit on train;
5. fall logistic regression on EFFECTIVE settings (sensor settings count only when errors_on), stable sigmoid,
   episode-bootstrap 95 % intervals (200 resamples)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import worlds as W  # noqa: E402

GATED = ["drop_p", "loop_rate", "smoothing", "gyro_bias", "grav_bias", "joint_zero", "play", "flex", "grav_lag_s", "rounding"]


def main():
    z = np.load(sys.argv[1])
    Wm, names = z["worlds"], [str(n) for n in z["world_names"]]
    fell, G, drv = z["fell"].astype(bool), z["gait"], z["drv"].astype(int)
    c = {n: i for i, n in enumerate(names)}
    E = len(Wm)
    on = Wm[:, c["errors_on"]] > 0.5
    P = {p.name: p for p in W.PARAMS}
    out = {}
    pool = len([p for p in W.PARAMS if p.law != "bernoulli" and p.name != "driver" and p.name not in W.DELAYS]) + 3
    p_design = 8 / pool
    out["p_pick_design"] = p_design
    out["p_both_design"] = 80 / (pool * (pool - 1))
    out["errors_on_share"] = float(on.mean())
    eff = {}
    for n in GATED:
        off = np.abs(Wm[:, c[n]] - P[n].nominal) > 1e-9
        eff[n] = dict(drawn_off=float(off.mean()), effective_off=float((off & on).mean()), n_effective=int((off & on).sum()),
                      expected_effective=p_design * p_design)
    out["effective"] = eff
    # ideal mixture entropy for each share p
    out["mixture_entropy_ideal"] = {f"{p:.3f}": float(-(p * np.log(p) + (1 - p) * np.log(1 - p)) + p * np.log(20))
                                    for p in (p_design, 0.8 * p_design, 0.75 * p_design)}
    # gait, random stratified split
    rng = np.random.default_rng(0)
    ok = np.isfinite(G).all(1)
    idx = np.flatnonzero(ok)
    tr = np.zeros(E, bool)
    for k in np.unique(drv):
        m = idx[drv[idx] == k]
        tr[rng.choice(m, len(m) // 2, replace=False)] = True
    te = ok & ~tr
    mu, sd = G[tr].mean(0), G[tr].std(0) + 1e-9
    Z = (G - mu) / sd
    K = int(drv.max()) + 1
    cent = np.array([Z[tr & (drv == k)].mean(0) for k in range(K)])
    pred = np.argmin(((Z[te][:, None, :] - cent[None]) ** 2).sum(-1), 1)
    conf = np.zeros((K, K), int)
    for a, b in zip(drv[te], pred):
        conf[a, b] += 1
    out["gait"] = dict(accuracy=float((pred == drv[te]).mean()), n_test=int(te.sum()), confusion=conf.tolist(),
                       within_over_between=float(np.mean([np.sqrt(((Z[tr & (drv == k)] - cent[k]) ** 2).sum(1)).mean() for k in range(K)])
                                                 / np.mean([np.sqrt(((cent[a] - cent[b]) ** 2).sum()) for a in range(K) for b in range(a + 1, K)])))
    # logistic regression on effective settings
    feats, fn = [], []
    for k in range(1, K):
        feats.append((drv == k).astype(float)); fn.append(f"driver {k}")
    for n in W.DELAYS:
        x = Wm[:, c[n]]
        if x.std() > 0:
            feats.append((x - x.mean()) / x.std()); fn.append(f"{n} (per sd)")
    for p in W.PARAMS:
        if p.name in ("driver", "probe_on") or p.name in W.DELAYS:
            continue
        o = np.abs(Wm[:, c[p.name]] - p.nominal) > 1e-9
        if p.name in GATED:
            o = o & on
        if o.sum() >= 100:
            feats.append(o.astype(float)); fn.append(f"{p.name} off")
    X = np.column_stack([np.ones(E)] + feats)
    y = fell.astype(float)

    def fit(Xs, ys):
        b = np.zeros(Xs.shape[1])
        for it in range(50):
            eta = np.clip(Xs @ b, -30, 30)
            pr = 0.5 * (1 + np.tanh(eta / 2))                  # stable sigmoid
            wv = pr * (1 - pr) + 1e-9
            H = Xs.T @ (Xs * wv[:, None]) + 1e-3 * np.eye(Xs.shape[1])
            st = np.linalg.solve(H, Xs.T @ (ys - pr) - 1e-3 * b)
            b += st
            if np.abs(st).max() < 1e-8:
                return b, it + 1
        return b, 50
    beta, iters = fit(X, y)
    boots = []
    for _ in range(200):
        s = rng.integers(0, E, E)
        boots.append(fit(X[s], y[s])[0])
    boots = np.array(boots)
    lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
    out["logit"] = dict(names=["intercept"] + fn, beta=beta.tolist(), lo=lo.tolist(), hi=hi.tolist(), iters=iters)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("post ok", json.dumps({k: out[k] for k in ("p_pick_design", "errors_on_share")}), "gait acc", out["gait"]["accuracy"])


if __name__ == "__main__":
    main()
