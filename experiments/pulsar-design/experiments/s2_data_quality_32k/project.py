"""Learning-curve projection from round 1c (old 2k data, 3 data sizes), per guess and pooled (numpy only).
    python project.py ../s2_round1c_analysis/summary.json quality.json projection.json
Pooled loss (DISCUSSION_LOG 23 Nov):  L(N) = L_inf + a N^-alpha, alpha = 0.45, L_inf = 1.39, N = training episodes.
Per guess (R2 for amounts, AUC for yes/no): m(N) = m_inf - b N^-alpha with the same alpha (3 points are too few to
fit alpha per guess); m_inf and b by least squares on the 25 / 50 / 100 % points (327 / 654 / 1309 train episodes).
A guess whose metric does not rise with N (b <= 0, or < 0.02 from 25 % to 100 %) is "flat"; one whose limit m_inf < 0.1
is "weak": more of the same data is not expected to help either way. The limit is capped at 1.
"""
import json
import sys

import numpy as np

ALPHA, L_INF = 0.45, 1.39
N_OLD = np.array([327.0, 654.0, 1309.0])            # 64 % of 2046 episodes x 0.25 / 0.5 / 1


def main():
    s = json.load(open(sys.argv[1]))
    q = json.load(open(sys.argv[2]))
    E = q["n_episodes"]
    n_train = 0.64 * E
    a = (2.263 - L_INF) * N_OLD[0] ** ALPHA
    pooled = {int(n): L_INF + a * n ** -ALPHA for n in (1309, n_train, 2 * n_train, 4 * n_train)}
    out = dict(n_train_new=n_train, alpha=ALPHA, pooled_a=a, pooled=pooled, per_guess={})
    x = N_OLD ** -ALPHA
    A = np.c_[np.ones(3), -x]
    for g, d in s["per_guess"].items():
        y = np.array([d.get("curve_25"), d.get("curve_50"), d.get("full_layered")], dtype=float)
        if not np.isfinite(y).all():
            continue
        (m_inf, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = float(np.abs(A @ [m_inf, b] - y).max())
        flat = b <= 0 or (y[2] - y[0]) < 0.02
        weak = bool(m_inf < 0.1)                      # even infinite data of this kind stays near the mean
        m_inf = min(float(m_inf), 1.0)                # R2 / AUC cannot pass 1 (fixed alpha overshoots)
        out["per_guess"][g] = dict(metric=d["metric"], old=y.tolist(), m_inf=float(m_inf), b=float(b), fit_resid=resid,
                                   flat=bool(flat), weak=weak,
                                   at_new=min(1.0, float(m_inf - b * n_train ** -ALPHA)) if not flat else float(y[2]),
                                   at_2x=min(1.0, float(m_inf - b * (2 * n_train) ** -ALPHA)) if not flat else float(y[2]),
                                   seqC=d.get("full_seqC"))
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    for g, d in out["per_guess"].items():
        print(f"{g:16s} old {d['old'][0]:.2f} {d['old'][1]:.2f} {d['old'][2]:.2f}  -> new {d['at_new']:.2f}  "
              f"2x {d['at_2x']:.2f}  limit {d['m_inf']:.2f}  {'FLAT' if d['flat'] else ''}{' WEAK' if d['weak'] else ''}")
    print("pooled", {k: round(v, 3) for k, v in pooled.items()})


if __name__ == "__main__":
    main()
