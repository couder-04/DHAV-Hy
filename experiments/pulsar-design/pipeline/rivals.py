"""Classical rivals on the same features (s2-h1v): ridge (linear) and gradient-boosted trees.

Both give a mean and a spread per amount guess (so NLL and coverage compare fairly) and a p per yes/no guess.
Both fit yes/no heads class-balanced, which learns logit(p) + log w with w = (1 - pi) / pi; predict() returns the
honest p = sigmoid(logit - log w), as the guesser does (contract a).
Ridge spread: one number per guess (validation residual std). Trees spread: a second tree fitted on |residual|,
sigma = sqrt(pi / 2) * E|r| for a Gaussian. The spread tree learns from validation rows, so on validation it is
CROSS-FITTED by episode (CROSS_FOLDS folds: each episode's spread comes from a tree fitted on the other folds);
predict(X, val=True) returns those out-of-fold spreads, predict(X) the tree fitted on all validation rows.
train.py applies targets.SIGMA_FLOOR on top of both rivals' sigma.
"""
import numpy as np

LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
CROSS_FOLDS = 5
SIG_MIN = 1e-9            # sigma must stay > 0 (a perfect fit gives 0); train.py's physical floor is the real bound


def balance_log_w(p1):
    """log w of a class-balanced fit, w = (1 - pi) / pi (pi = the positive rate it was fitted on)."""
    p1 = float(np.clip(p1, 1e-6, 1 - 1e-6))
    return float(np.log((1 - p1) / p1))


def honest(p, log_w):
    """p of a class-balanced fit -> honest p: sigmoid(logit(p) - log w)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return 1 / (1 + np.exp(-np.clip(np.log(p) - np.log(1 - p) - log_w, -30, 30)))


class LogisticRegression:
    """Class-balanced, L2-regularised logistic regression by Newton steps (numpy; inputs already scaled)."""

    def __init__(self, lam=1.0, iters=15, max_n=50000, seed=0):
        self.lam, self.iters, self.max_n, self.seed = lam, iters, max_n, seed

    def fit(self, X, y):
        if len(X) > self.max_n:
            s = np.random.default_rng(self.seed).choice(len(X), self.max_n, replace=False)
            X, y = X[s], y[s]
        A = np.c_[np.ones(len(X)), X]
        y = y.astype(float)
        p1 = y.mean()
        wt = np.where(y > 0.5, 0.5 / max(p1, 1e-6), 0.5 / max(1 - p1, 1e-6))      # balanced classes
        self.shift = -balance_log_w(p1)                     # undo the balance at predict: honest p
        self.coef_ = np.zeros(A.shape[1])
        reg = self.lam * np.eye(A.shape[1])
        reg[0, 0] = 0.0
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(A @ self.coef_, -30, 30)))
            g = A.T @ (wt * (p - y)) + reg @ self.coef_
            H = (A * (wt * p * (1 - p))[:, None]).T @ A + reg
            step = np.linalg.solve(H + 1e-8 * np.eye(len(H)), g)
            self.coef_ -= step
            if np.max(np.abs(step)) < 1e-6:
                break
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(X)), X] @ self.coef_ + self.shift, -30, 30)))
        return np.c_[1 - p, p]


class Ridge:
    def fit(self, X, Y, Xv, Yv, kinds, max_n=300000, seed=0, epi_v=None):
        rng = np.random.default_rng(seed)
        if len(X) > max_n:
            s = rng.choice(len(X), max_n, replace=False)
            X, Y = X[s], Y[s]
        self.m, self.s = X.mean(0), np.maximum(X.std(0), 1e-9)
        A, Av = self._a(X), self._a(Xv)
        self.kinds, self.coef, self.sig, self.clf = kinds, {}, {}, {}
        G = A.T @ A
        for k, kind in enumerate(kinds):
            y, yv = Y[:, k], Yv[:, k]
            ok, okv = np.isfinite(y), np.isfinite(yv)
            if kind == "bern":
                c = LogisticRegression()
                c.fit(A[ok][:, 1:], y[ok] > 0.5)
                self.clf[k] = c
                continue
            Gk = G if ok.all() else A[ok].T @ A[ok]
            best = None
            for lam in LAMBDAS:
                w = np.linalg.solve(Gk + lam * np.eye(A.shape[1]), A[ok].T @ y[ok])
                if not okv.any():                         # no validation label: lambda 1, spread from training
                    if lam == 1.0:
                        best = (float(np.mean((A[ok] @ w - y[ok]) ** 2)), w)
                    continue
                err = np.mean((Av[okv] @ w - yv[okv]) ** 2)
                if best is None or err < best[0]:
                    best = (err, w)
            self.coef[k], self.sig[k] = best[1], max(float(np.sqrt(best[0])), SIG_MIN)
        return self

    def _a(self, X):
        return np.c_[np.ones(len(X)), (X - self.m) / self.s]

    def predict(self, X, val=False):                       # val: same as not (one spread number per guess)
        A = self._a(X)
        g = [k for k, kind in enumerate(self.kinds) if kind == "gauss"]
        b = [k for k, kind in enumerate(self.kinds) if kind == "bern"]
        mu = np.stack([A @ self.coef[k] for k in g], 1) if g else np.zeros((len(X), 0))
        sig = np.tile([self.sig[k] for k in g], (len(X), 1)) if g else np.zeros((len(X), 0))
        p = np.stack([self.clf[k].predict_proba(A[:, 1:])[:, 1] for k in b], 1) if b else np.zeros((len(X), 0))
        return {"mu": mu, "sigma": sig, "p": p}

    def n_params(self):
        return int(sum(len(c) for c in self.coef.values()) + sum(c.coef_.size for c in self.clf.values()))


class Trees:
    """Needs scikit-learn (pyproject.toml, scikit-learn==1.8.0, added 23 Nov with the user's OK). Offline rival only:
    it can never ship, the submission is one TorchScript policy."""

    def fit(self, X, Y, Xv, Yv, kinds, max_n=200000, seed=0, epi_v=None):
        from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
        rng = np.random.default_rng(seed)
        if len(X) > max_n:
            s = rng.choice(len(X), max_n, replace=False)
            X, Y = X[s], Y[s]
        self.kinds, self.mean, self.spread, self.clf, self.log_w = kinds, {}, {}, {}, {}
        self.Xv, self.oof = Xv, {}                          # out-of-fold spread on the validation rows
        epi_v = np.zeros(len(Xv), np.int64) if epi_v is None else np.asarray(epi_v)
        spread = lambda Xf, rf: HistGradientBoostingRegressor(max_iter=200, early_stopping=True,
                                                               random_state=seed).fit(Xf, rf)
        for k, kind in enumerate(kinds):
            y, yv = Y[:, k], Yv[:, k]
            ok, okv = np.isfinite(y), np.isfinite(yv)
            if kind == "bern":
                c = HistGradientBoostingClassifier(max_iter=300, early_stopping=True, class_weight="balanced",
                                                   random_state=seed)
                c.fit(X[ok], y[ok] > 0.5)
                self.clf[k] = c
                self.log_w[k] = balance_log_w(np.mean(y[ok] > 0.5))   # sklearn "balanced": w = n_0 / n_1
                continue
            m = HistGradientBoostingRegressor(max_iter=300, early_stopping=True, random_state=seed).fit(X[ok], y[ok])
            if not okv.any():                               # no validation label: one spread from training residuals
                s = _Const(float(np.mean(np.abs(m.predict(X[ok]) - y[ok]))))
                self.mean[k], self.spread[k], self.oof[k] = m, s, s.predict(Xv)
                continue
            r = np.abs(m.predict(Xv[okv]) - yv[okv])
            s = spread(Xv[okv], r)
            self.mean[k], self.spread[k] = m, s
            oof = s.predict(Xv)                             # rows with no label here are never scored: all-val tree
            eps = np.unique(epi_v[okv])
            if len(eps) >= 2:
                fold = {e: i % min(CROSS_FOLDS, len(eps)) for i, e in
                        enumerate(np.random.default_rng(seed).permutation(eps))}
                fv = np.array([fold.get(e, -1) for e in epi_v])
                for f in range(min(CROSS_FOLDS, len(eps))):
                    fit_rows = okv & (fv != f) & (fv >= 0)
                    oof[fv == f] = spread(Xv[fit_rows], np.abs(m.predict(Xv[fit_rows]) - yv[fit_rows])).predict(Xv[fv == f])
            self.oof[k] = oof
        return self

    def predict(self, X, val=False):
        """val=True: X must be the validation rows given to fit; the spread is then the out-of-fold one."""
        g = [k for k, kind in enumerate(self.kinds) if kind == "gauss"]
        b = [k for k, kind in enumerate(self.kinds) if kind == "bern"]
        if val and not (X.shape == self.Xv.shape and np.array_equal(X, self.Xv)):
            raise ValueError("predict(val=True) needs the validation rows the trees were fitted with")
        mu = np.stack([self.mean[k].predict(X) for k in g], 1) if g else np.zeros((len(X), 0))
        spr = (lambda k: self.oof[k]) if val else (lambda k: self.spread[k].predict(X))
        sig = np.stack([np.sqrt(np.pi / 2) * np.maximum(spr(k), 1e-6) for k in g], 1) if g else np.zeros((len(X), 0))
        p = np.stack([honest(self.clf[k].predict_proba(X)[:, 1], self.log_w[k]) for k in b], 1) if b \
            else np.zeros((len(X), 0))
        return {"mu": mu, "sigma": sig, "p": p}

    def n_params(self):
        return None                                        # trees: no weight count; size = nodes, reported apart


class _Const:
    """A spread 'model' that is one number (a head with no validation label)."""

    def __init__(self, v):
        self.v = max(v, SIG_MIN)

    def predict(self, X):
        return np.full(len(X), self.v)
