"""Comparator check (test plan 15.2, L1.1; contract g): known gains and planted faults on two fake runs.

usage: python -m tests.s2.test_compare [scratch dir]      run() -> [(name, status, note)]; exit 1 on any FAIL
Two runs with the heads in a different (interleaved) order and the rows shuffled; same correct means.
A: sigma 1, p 0.9 on the true class.  B: sigma 2, p 0.1 on the true class.
So gain_A - gain_B = ln 2 for every gauss head, logloss_B - logloss_A = ln 9 for every bern head, R2 equal.
Then four planted faults in B (missing tick, duplicate key, changed truth, NaN prediction) must each raise.
"""
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from deep.training import experiments as X     # noqa: E402

HEADS = [("vx", "gauss"), ("slip_FL", "bern"), ("grip", "gauss"), ("fall_h05", "bern"), ("payload", "gauss")]
ORDER_B = [3, 2, 0, 4, 1]          # B lists the same heads interleaved: fall_h05, grip, vx, payload, slip_FL


def fake_truth(n_epi=12, n_tick=25, seed=0):
    rng = np.random.default_rng(seed)
    epi = np.repeat(np.arange(100, 100 + n_epi), n_tick)
    tick = np.tile(np.arange(0, 4 * n_tick, 4), n_epi)        # stride-4 ticks
    Y = np.empty((len(epi), len(HEADS)))
    for j, (_, kind) in enumerate(HEADS):
        Y[:, j] = rng.normal(0, 1 + j, len(epi)) if kind == "gauss" else (rng.random(len(epi)) < 0.3)
    Y[epi == 101, 3] = np.nan                                    # a censored bern head on one episode
    Y[:7, 0] = np.nan                                            # a few missing gauss truths
    return epi, tick, Y


def write_run(d, epi, tick, Y, heads_idx, sigma, p_true, rows=None):
    """One fake run dir with val_pred.npz in contract (a) form; heads in the order heads_idx, rows in `rows` order."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    rows = np.arange(len(epi)) if rows is None else rows
    names, kinds = [HEADS[j][0] for j in heads_idx], [HEADS[j][1] for j in heads_idx]
    Yr = Y[rows][:, heads_idx]
    g = [i for i, k in enumerate(kinds) if k == "gauss"]
    b = [i for i, k in enumerate(kinds) if k == "bern"]
    mu = np.nan_to_num(Yr[:, g], nan=0.0)                       # correct mean; finite where the truth is missing
    yb = np.nan_to_num(Yr[:, b], nan=0.0) > 0.5
    p = np.where(yb, p_true, 1 - p_true)
    z = dict(epi=epi[rows], tick=tick[rows], t=tick[rows] * 0.02, guesses=np.array(names), kinds=np.array(kinds),
             Y=Yr, mu=mu, sigma=np.full_like(mu, sigma), p=p, events=np.zeros((len(rows), 4)),
             event_names=np.array(["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]))
    np.savez_compressed(d / "val_pred.npz", **z)
    return d


def edit(src, dst, fn):
    """Copy run src to dst with fn(dict of arrays) applied (a planted fault)."""
    z = dict(np.load(Path(src) / "val_pred.npz"))
    fn(z)
    Path(dst).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(dst) / "val_pred.npz", **z)
    return dst


def run(out=None):
    out = Path(out or tempfile.mkdtemp())
    results = []

    def check(name, fn):
        try:
            results.append((name, "pass", fn() or ""))
        except Exception as e:                     # noqa: BLE001
            results.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))

    epi, tick, Y = fake_truth()
    shuffled = np.random.default_rng(1).permutation(len(epi))
    ra = write_run(out / "run_A", epi, tick, Y, list(range(len(HEADS))), 1.0, 0.9)
    rb = write_run(out / "run_B", epi, tick, Y, ORDER_B, 2.0, 0.1, rows=shuffled)

    def known_gains():
        res = X.compare(ra, rb, bootstrap_count=50)
        per = res["per_head"]
        assert set(per) == {h for h, _ in HEADS}, sorted(per)
        for h, kind in HEADS:
            if kind == "gauss":
                s, r = per[h]["nll_gain"], per[h]["r2"]
                assert abs(s["est"] - np.log(2)) < 1e-6 and s["verdict"] == "A", (h, s)
                assert abs(r["est"]) < 1e-9 and r["verdict"] == "tie", (h, r)
            else:
                s = per[h]["logloss"]
                assert abs(s["est"] - np.log(9)) < 1e-6 and s["verdict"] == "A", (h, s)
        assert per["vx"]["nll_gain"]["rows"] == len(epi) - 7 and per["fall_h05"]["logloss"]["episodes"] == 11
        assert res["tallies"]["nll_gain"]["A"] == 3 and res["tallies"]["logloss"]["A"] == 2
        back = X.compare(rb, ra, bootstrap_count=50)["per_head"]                 # swapped: same size, sign flips, B wins
        assert abs(back["grip"]["nll_gain"]["est"] + np.log(2)) < 1e-6 and back["grip"]["nll_gain"]["verdict"] == "B"
        assert abs(back["slip_FL"]["logloss"]["est"] + np.log(9)) < 1e-6
        return f"gain diff {per['vx']['nll_gain']['est']:.9f} (ln 2 = {np.log(2):.9f}), " \
               f"logloss diff {per['slip_FL']['logloss']['est']:.9f} (ln 9 = {np.log(9):.9f})"
    check("compare: interleaved heads, shuffled rows; sigma 1 vs 2 -> ln 2, p 0.9 vs 0.1 -> ln 9", known_gains)

    def noisy_paired():                                            # a real difference with spread: bootstrap SE > 0
        rng = np.random.default_rng(3)
        ya = Y.copy()
        za = write_run(out / "noisy_A", epi, tick, ya, list(range(len(HEADS))), 1.0, 0.9)
        zb = edit(za, out / "noisy_B", lambda z: z.__setitem__("mu", z["mu"] + rng.normal(0, 0.5, z["mu"].shape)))
        s = X.compare(za, zb, bootstrap_count=100)["per_head"]["vx"]
        assert s["r2"]["est"] > 0 and s["r2"]["se"] > 0 and s["nll_gain"]["se"] > 0, s
        same = X.compare(za, za, bootstrap_count=20)["per_head"]["vx"]
        assert same["nll_gain"]["est"] == 0 and same["nll_gain"]["verdict"] == "tie"
        return f"vx R2 diff {s['r2']['est']:.3f} +- {s['r2']['se']:.3f}; self-compare tie"
    check("compare: noisy B gives a positive R2 diff with SE > 0; self-compare is a tie", noisy_paired)

    def head_only_in_one():
        zb = out / "fewer_B"
        write_run(zb, epi, tick, Y, [3, 2, 0], 2.0, 0.1, rows=shuffled)
        res = X.compare(ra, zb, bootstrap_count=10)
        assert set(res["per_head"]) == {"fall_h05", "grip", "vx"} and res["heads_only_a"] == ["slip_FL", "payload"]
        return "extra heads listed, not scored"
    check("compare: heads only in A are listed and skipped", head_only_in_one)

    def must_raise(tag, fn, word):
        def body():
            bad = edit(rb, out / f"fault_{tag}", fn)
            try:
                X.compare(ra, bad, bootstrap_count=10)
            except ValueError as e:
                assert word in str(e), f"raised for another reason: {e}"
                return f"raised: {e}"
            raise AssertionError("no error")
        return body

    def drop_row(z):
        for k in ("epi", "tick", "t", "Y", "mu", "sigma", "p", "events"):
            z[k] = z[k][1:]

    def dup_key(z):
        z["epi"][1], z["tick"][1] = z["epi"][0], z["tick"][0]

    def change_truth(z):
        g = list(z["guesses"]).index("grip")
        z["Y"][5, g] += 1e-3

    def nan_pred(z):
        z["mu"][3, 1] = np.nan

    def bad_kind(z):
        z["kinds"] = np.array(["gauss" if k == "bern" and n == "slip_FL" else k for n, k in zip(z["guesses"], z["kinds"])])

    def missing_key(z):
        del z["sigma"]

    for tag, fn, word in (("missing_tick", drop_row, "rows differ"), ("duplicate_key", dup_key, "duplicate"),
                          ("changed_truth", change_truth, "truth differs"), ("nan_prediction", nan_pred, "non-finite"),
                          ("missing_file_key", missing_key, "missing keys")):
        check(f"compare: planted fault '{tag}' raises", must_raise(tag, fn, word))
    check("compare: B file with wrong shapes for its kinds raises", must_raise("bad_kind", bad_kind, "shape"))

    # fix round (rev_codex P1-10, P1-11, P1-17; rev_agy F4, F11)
    def drop(key):
        return lambda z: z.pop(key)

    def inf_truth(z):
        z["Y"][4, list(z["guesses"]).index("vx")] = np.inf

    for tag, fn, word in (("missing_t", drop("t"), "missing keys"), ("missing_events", drop("events"), "missing keys"),
                          ("missing_event_names", drop("event_names"), "missing keys"),
                          ("inf_truth", inf_truth, "infinite truths")):
        check(f"compare: planted fault '{tag}' raises", must_raise(tag, fn, word))

    def no_alias():                                               # (0, 0) and (2^62, 0) must stay two rows
        def one(d, e0):
            d = Path(d)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "val_pred.npz", epi=np.array([e0, 0]), tick=np.array([0, 3]), t=np.zeros(2),
                                guesses=np.array(["vx"]), kinds=np.array(["gauss"]), Y=np.zeros((2, 1)),
                                mu=np.zeros((2, 1)), sigma=np.ones((2, 1)), p=np.zeros((2, 0)), events=np.zeros((2, 0)),
                                event_names=np.array([], dtype=str))
            return d
        try:
            X.compare(one(out / "alias_A", 0), one(out / "alias_B", 2 ** 62), bootstrap_count=5)
        except ValueError as e:
            assert "rows differ" in str(e), e
            return "rows differ"
        raise AssertionError("(2^62, 0) joined to (0, 0)")
    check("compare: (epi, tick) keys never alias through int64 overflow", no_alias)

    def aligned_sigma():                                           # per-row, per-head sigma: B = A reordered
        rng = np.random.default_rng(5)
        za = write_run(out / "sig_A", epi, tick, Y, list(range(len(HEADS))), 1.0, 0.9)
        z = dict(np.load(za / "val_pred.npz"))
        z["sigma"] = rng.uniform(0.5, 3.0, z["sigma"].shape)
        z["mu"] = z["mu"] + rng.normal(0, 0.3, z["mu"].shape)
        z["p"] = rng.uniform(0.05, 0.95, z["p"].shape)
        np.savez_compressed(za / "val_pred.npz", **z)
        rows = np.random.default_rng(6).permutation(len(epi))
        names, kinds = list(z["guesses"]), list(z["kinds"])
        zb = {k: z[k][rows] for k in ("epi", "tick", "t", "Y", "events")}
        g_names, b_names = [n for n, k in zip(names, kinds) if k == "gauss"], [n for n, k in zip(names, kinds) if k == "bern"]
        new = [names[j] for j in ORDER_B]
        new_k = [kinds[j] for j in ORDER_B]
        zb["Y"] = zb["Y"][:, ORDER_B]
        gi = [g_names.index(n) for n, k in zip(new, new_k) if k == "gauss"]
        bi = [b_names.index(n) for n, k in zip(new, new_k) if k == "bern"]
        zb.update(guesses=np.array(new), kinds=np.array(new_k), mu=z["mu"][rows][:, gi], sigma=z["sigma"][rows][:, gi],
                  p=z["p"][rows][:, bi], event_names=z["event_names"])
        (out / "sig_B").mkdir(exist_ok=True)
        np.savez_compressed(out / "sig_B" / "val_pred.npz", **zb)
        per = X.compare(za, out / "sig_B", bootstrap_count=20)["per_head"]
        for h, r in per.items():
            for sc in ("nll_gain", "r2", "logloss"):
                if sc in r and r[sc]["est"] is not None:
                    assert abs(r[sc]["est"]) < 1e-9, (h, sc, r[sc]["est"])
        return "same predictions, rows shuffled, heads interleaved, varying sigma: every diff 0"
    check("compare: per-row sigma, mu and p are aligned by row and by head name", aligned_sigma)

    def block_se():                                               # 2 episodes, diff +1 / -1: block SE 0.707, row 0.07
        from deep.s2 import evaluation
        from types import SimpleNamespace
        n = 100
        e = np.repeat([0, 1], n)
        bun = SimpleNamespace(Y=np.zeros((2 * n, 1)), guesses=["vx"], kinds=["gauss"], epi=e)
        pa = {"mu": np.zeros((2 * n, 1)), "sigma": np.ones((2 * n, 1)), "p": np.zeros((2 * n, 0))}
        pb = {"mu": np.zeros((2 * n, 1)), "sigma": np.exp(np.where(e == 0, 1.0, -1.0))[:, None], "p": np.zeros((2 * n, 0))}
        s = evaluation.compare_predictions(pa, pb, bun, draw_count=4000, seed=0)["per_head"]["vx"]["nll_gain"]
        assert abs(s["est"]) < 1e-12 and 0.6 < s["se"] < 0.8, s
        one = SimpleNamespace(Y=np.zeros((n, 1)), guesses=["vx"], kinds=["gauss"], epi=np.zeros(n, int))
        r = evaluation.compare_predictions({k: v[:n] for k, v in pa.items()}, {k: v[n:] for k, v in pb.items()}, one, draw_count=50)
        r = r["per_head"]["vx"]["nll_gain"]
        assert r["se"] is None and r["verdict"] == "tie", r          # one episode: no SE, never a win
        assert abs(r["a"] - 0.5 * np.log(2 * np.pi)) < 1e-9 and abs(r["b"] - (0.5 * np.log(2 * np.pi) - 1)) < 1e-9, r
        return f"block SE {s['se']:.3f} (sqrt 0.5 = 0.707); one episode -> tie; a, b are true Gaussian NLLs"
    check("compare: episode-block SE (not row), one episode is a tie, a/b include 0.5 ln 2pi", block_se)
    return results


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else None)
    for name, status, msg in res:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in res)))
