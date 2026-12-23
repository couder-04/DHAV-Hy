"""Checks for features.py, importance.py and the sense.py roll / fill changes (build contract B).

Streaming == numpy batch == torch batch for every group (1e-6); causality per group; evidence stores = weighted mean
of the readings, unchanged on quiet ticks, counted by event; atan2 roll exact at 20 deg pitch; zero_after_norm fill;
age with no cap; importance known answers (ridge gain 0.5 ln 5, noise ~ 0, NaN rows, chunking, episode cross-fit).

usage: python tests/test_features.py            (or: import test_features; test_features.run())
Tiny synthetic frames only: no data, no training, no simulator.
"""
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features as F    # noqa: E402
import importance as IM  # noqa: E402
import sense            # noqa: E402

CHECKS = []
ALL_ON = {g: True for g in F.GROUPS}
TOL = 1e-6


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def gravity(th, ph):
    """Body-frame "down" for ZYX pitch th and roll ph (level: (0, 0, -1)): (sin th, -sin ph cos th, -cos ph cos th).
    In sense.py's signs: pitch = -asin(g_x) = -th, roll = atan2(g_y, -g_z) = -ph."""
    th, ph = np.asarray(th, dtype=float), np.asarray(ph, dtype=float)
    return np.stack([np.sin(th), -np.sin(ph) * np.cos(th), -np.cos(ph) * np.cos(th)], -1)


def episode(T=160, seed=0):
    """Synthetic frames with quiet stances, slip bursts (one wheel off the others) and saturation bursts."""
    rng = np.random.default_rng(seed)
    fr = np.zeros((T, 60))
    fr[:, 0:3] = rng.normal(0, 1, 3)
    fr[:, 9:25] = rng.normal(0, 0.05, (T, 16))
    fr[:, 41:57] = rng.normal(0, 0.6, (T, 16))
    fr[:, 6:9] = gravity(rng.normal(0, 0.1, T), rng.normal(0, 0.1, T))
    quiet = rng.random(T) < 0.5
    fr[:, 3:6] = np.where(quiet[:, None], 0.01, rng.normal(0, 0.5, (T, 3))) * 0.25
    qd = np.where(quiet[:, None], rng.normal(0, 0.05, (T, 16)), rng.normal(0, 2, (T, 16)))
    w = 20 + rng.normal(0, 0.5, T)
    qd[:, sense.WHEEL] = w[:, None]
    slip = (np.arange(T) // 7) % 3 == 1                                  # bursts of 7 ticks
    qd[slip, sense.WHEEL[0]] += rng.uniform(5, 15, slip.sum())
    sat = (np.arange(T) // 5) % 4 == 2
    fr[sat, 41 + np.array(sense.WHEEL)[:, None]] = 9.0                  # 0.5 x (45 - 20) > 14 (1 - 20/45)
    fr[:, 25:41] = qd * 0.05
    fr[:, 57:60] = rng.normal(0, 0.1, 3)
    return fr


def maxd(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max()) if a.size else 0.0


@check("streaming == numpy batch == torch batch, every group alone and all on, 2 episodes on one Stream (1e-6)")
def check_parity():
    import torch
    notes = []
    for g in F.GROUPS + ("all",):
        for mode, keep in (("event", 1.0), ("frame", 0.9)):
            if g not in ("stores", "events", "all") and mode == "frame":
                continue
            cfg = F.Config.from_dict({**({g: True} if g != "all" else ALL_ON), "store_mode": mode, "peak_keep": keep})
            s = F.Stream(cfg)
            worst = 0.0
            for seed, T in ((1, 170), (2, 90)):                       # the second episode reuses s: reset() clears it
                fr = episode(T, seed)
                vb, fb = F.batch(fr, cfg)
                s.reset()
                vs, fs = map(np.stack, zip(*(s.step(f) for f in fr)))
                vt, ft = F.batch_torch(torch.tensor(fr)[None], cfg)
                assert vb.shape == (T, F.size(cfg)) == vs.shape and len(F.names(cfg)) == F.size(cfg), g
                assert np.array_equal(fb, fs) and np.array_equal(fb, ft[0].numpy()), f"{g}: fill masks differ"
                worst = max(worst, maxd(vb, vs), maxd(vb, vt[0].numpy()))
            assert worst < TOL, (g, mode, worst)
            notes.append(f"{g}/{mode} {worst:.1e}")
    return "max |diff|: " + ", ".join(notes)


@check("batch over B episodes with one phys dict each == one by one; streaming (B, 60) == batch; float32 torch close")
def _():
    import torch
    cfg = F.Config.from_dict(ALL_ON)
    phys = [dict(sense.PHYS), dict(sense.PHYS, kd_calf=0.05, kd_wheel=0.9), dict(sense.PHYS, kp_hip=30.0)]
    frs = [episode(120, s) for s in (3, 4, 5)]
    vt, _ = F.batch_torch(torch.tensor(np.stack(frs)), cfg, phys)
    s = F.Stream(cfg, phys)
    vs = np.stack([s.step(np.stack([f[t] for f in frs]))[0] for t in range(120)], 1)
    worst = 0.0
    for i, (fr, p) in enumerate(zip(frs, phys)):
        v1, _ = F.batch(fr, cfg, p)
        worst = max(worst, maxd(v1, vt[i].numpy()), maxd(v1, vs[i]))
    assert worst < TOL, worst
    assert maxd(*[F.batch(frs[0], cfg, p)[0] for p in phys[:2]]) > 1e-3, "driver constants have no effect"
    v32, _ = F.batch_torch(torch.tensor(np.stack(frs)), cfg, phys, dtype=torch.float32)
    rel = (np.abs(v32.double().numpy() - vt.numpy()) / (1 + np.abs(vt.numpy()))).max()
    return f"per-member phys: max |diff| {worst:.1e}; float32 torch rel diff {rel:.1e} (float64 is the reference)"


@check("causality: frames after t changed -> every group up to t unchanged (numpy and torch)")
def _():
    import torch
    cfg = F.Config.from_dict(ALL_ON)
    fr = episode(150, 7)
    for t0 in (0, 3, 49, 120):
        alt = fr.copy()
        alt[t0 + 1:] = episode(150, 8)[t0 + 1:] * 3 + 1
        a, _ = F.batch(fr, cfg)
        b, _ = F.batch(alt, cfg)
        ta, _ = F.batch_torch(torch.tensor(np.stack([fr, alt])), cfg)
        for g, cols in F.columns(cfg).items():
            assert maxd(a[:t0 + 1, cols], b[:t0 + 1, cols]) == 0.0, (g, t0)
            assert maxd(ta[0, :t0 + 1, cols].numpy(), ta[1, :t0 + 1, cols].numpy()) == 0.0, (g, t0)
        assert maxd(a[t0 + 1:], b[t0 + 1:]) > 0, "the change did nothing"
    return "prefix outputs identical (exactly 0 difference) at t = 0, 3, 49, 120"


@check("stores: b/P = weighted mean of the evidence readings (prior = P0 readings of y0); quiet ticks change nothing")
def _():
    fr = episode(200, 11)
    K = F.consts(None)
    for mode in ("frame", "event"):
        cfg = F.Config.from_dict(dict(stores=True, store_mode=mode, store_p0=1.0, store_y0=(0.2, 0.5, 3.0)))
        v, _ = F.batch(fr, cfg)
        fp = F.frame_parts(fr, K, cfg, F.NP, lead=1)
        cols = F.columns(cfg)["stores"]
        for i, s in enumerate(F.STORES):
            P, b, mean, inv, cnt = (v[:, cols[5 * i + j]] for j in range(5))
            g, y = fp["gate"][s], fp["read"][s]
            assert 0 < g.sum() < len(g), f"{s}: the synthetic episode must have evidence and quiet ticks"
            ev = np.cumsum(np.r_[g[0], g[1:] * (1 - g[:-1])])        # event number of each tick
            for t in range(len(g)):
                if mode == "frame":
                    ww = g[:t + 1]
                else:
                    ww = np.zeros(t + 1)
                    for e in np.unique(ev[:t + 1][g[:t + 1] > 0]):    # each event's readings share weight 1
                        m = (ev[:t + 1] == e) & (g[:t + 1] > 0)
                        ww[m] = 1.0 / m.sum()
                want = (1.0 * cfg.store_y0[i] + (ww * y[:t + 1]).sum()) / (1.0 + ww.sum())
                assert abs(mean[t] - want) < TOL and abs(b[t] / P[t] - mean[t]) < 1e-12, (mode, s, t)
                assert abs(inv[t] - 1 / np.sqrt(P[t])) < 1e-12
            quiet = np.flatnonzero(g[1:] == 0) + 1
            for j in range(5):
                assert maxd(v[quiet, cols[5 * i + j]], v[quiet - 1, cols[5 * i + j]]) == 0.0, (mode, s, F.STORE_OUT[j])
    # a tiny prior weight: b/P is the plain weighted mean (frame mode = np.average over the evidence frames)
    cfg = F.Config.from_dict(dict(stores=True, store_mode="frame", store_p0=1e-9))
    v, _ = F.batch(fr, cfg)
    fp = F.frame_parts(fr, K, cfg, F.NP, lead=1)
    g, y = fp["gate"]["grip"], fp["read"]["grip"]
    t = len(g) - 1
    assert abs(v[t, 2] - np.average(y, weights=g)) < TOL
    return f"checked every tick, 3 stores x 2 modes; final grip mean {v[t, 2]:.4f} over {int(g.sum())} slip frames"


@check("counts are by EVENT, not by frame: 3 events of 1, 4 and 9 frames give 3 (stores, events)")
def _():
    T = 60
    fr = episode(T, 21)
    w = np.full(T, 20.0)
    fr[:, 25 + np.array(sense.WHEEL)] = w[:, None] * 0.05
    fr[:, 41 + np.array(sense.WHEEL)] = 4.0                           # 0.5 x (20 - 20) = 0: no saturation
    on = np.zeros(T, bool)
    on[[5]] = True
    on[20:24] = True
    on[40:49] = True
    fr[on, 25 + sense.WHEEL[1]] = (20 + 10) * 0.05                       # one wheel off by 0.86 m/s
    for mode in ("frame", "event"):
        cfg = F.Config.from_dict(dict(stores=True, events=True, store_mode=mode))
        v, _ = F.batch(fr, cfg)
        n = F.names(cfg)
        cnt_s, cnt_e = v[:, n.index("store_grip_count")], v[:, n.index("event_slip_count")]
        assert cnt_s[-1] == 3 and cnt_e[-1] == 3 and cnt_s[23] == 2 and cnt_s[19] == 1, (mode, cnt_s[[19, 23, -1]])
        P = v[:, n.index("store_grip_P")]
        assert P[-1] == (1 + 3 if mode == "event" else 1 + 14), (mode, P[-1])
        since = v[:, n.index("event_slip_since")]
        assert abs(since[23]) < 1e-12 and abs(since[30] - 7 * F.DT) < 1e-12 and abs(since[4] - 5 * F.DT) < 1e-12
    return "count 3 in both modes; P = 1 + 3 (event mode) vs 1 + 14 (frame mode); time since last event exact"


@check("roll by atan2 is exact at 20 deg pitch (asin was off by 0.61 deg); sense.py and phys_plus agree")
def _():
    th, ph = np.radians(20.0), np.radians(10.0)
    g = gravity(th, ph)
    old = np.degrees(np.arcsin(g[1]))
    new = np.degrees(sense.roll_atan2(g))
    lvl = np.degrees(sense.roll_atan2(gravity(0.0, ph)))
    assert abs(abs(new) - 10.0) < 1e-12 and abs(new - lvl) < 1e-12, (new, lvl)
    assert abs(abs(old) - 9.39) < 0.01, old
    fr = np.zeros((2, 60))
    fr[:, 6:9] = g
    pc = sense.physics_channels(fr)
    v, _ = F.batch(fr, F.Config(phys_plus=True))
    n = F.names(F.Config(phys_plus=True))
    assert abs(np.degrees(pc[0, -1]) - new) < 1e-12 and abs(np.degrees(v[0, n.index("roll")]) - new) < 1e-12
    assert abs(v[0, n.index("pitch")] - pc[0, -2]) < 1e-12 and abs(abs(np.degrees(pc[0, -2])) - 20) < 1e-12
    gs = gravity(np.radians(np.linspace(-60, 60, 25)), np.radians(np.linspace(-30, 30, 25)))
    assert maxd(-np.degrees(sense.roll_atan2(gs)), np.linspace(-30, 30, 25)) < 1e-9        # exact from -60 to 60 pitch
    return f"roll {abs(new):.6f} deg at pitch 20 (asin gave {abs(old):.2f}); pitch unchanged"


@check("phys_plus: knee torque, wheel force and rim speed = sense.physics_channels; 16 torques by the PD law")
def _():
    fr = episode(80, 31)
    cfg = F.Config(phys_plus=True, clip_legs=False)
    v, _ = F.batch(fr, cfg)
    pc = sense.physics_channels(fr)
    n = F.names(cfg)
    knee = [n.index(f"tau_{l}_calf") for l in ("FL", "FR", "RL", "RR")]
    fw = [n.index(f"f_wheel_{w}") for w in ("FL", "FR", "RL", "RR")]
    rim = [n.index(f"rim_{w}") for w in ("FL", "FR", "RL", "RR")]
    assert maxd(v[:, knee], pc[:, :4]) < 1e-9 and maxd(v[:, fw], pc[:, 4:8]) < 1e-9
    assert maxd(v[:, rim], pc[:, 8:12]) < 1e-9
    hip = n.index("tau_FR_hip")
    want = 40.0 * (0.125 * fr[:, 41 + 4] - fr[:, 9 + 4]) - 1.0 * fr[:, 25 + 4] / 0.05
    assert maxd(v[:, hip], want) < 1e-9
    vc, _ = F.batch(fr * np.r_[np.ones(41), np.full(16, 50.0), np.ones(3)], F.Config(phys_plus=True))
    assert np.abs(vc[:, [n.index(f"tau_{l}_calf") for l in ("FL",)]]).max() <= 80.0 + 1e-9
    return "H4 columns reproduced to 1e-9; hip uses scale 0.125 (deploy.yaml); clip at effort 40 / 40 / 80"


@check("thin_filter: 5-box ending at the sampled frame (ramp gives t - a - 2), nulls a 10 Hz sine; mask + fill")
def _():
    T = 70
    fr = np.tile(np.arange(T, dtype=float)[:, None], (1, 60))
    cfg = F.Config(thin_filter=True)
    v, fill = F.batch(fr, cfg)
    ages = F.thin_ages(cfg)
    for j, a in enumerate(ages):
        col = j * 60
        for t in range(T):
            if t - a >= 4:
                assert abs(v[t, col] - (t - a - 2)) < 1e-9
            elif t - a >= 0:
                assert abs(v[t, col] - (t - a) / 2) < 1e-9            # partial box: mean of frames 0 .. t - a
            else:
                assert v[t, col] == 0 and fill[t, col] and v[t, 8 * 60 + j] == 0
    sine = np.tile(np.sin(2 * np.pi * 10 * np.arange(T) * F.DT + 0.3)[:, None], (1, 60))
    vs, _ = F.batch(sine, cfg)
    assert np.abs(vs[50:, :480]).max() < 1e-9
    return "ramp exact; 10 Hz sine averages to 0 (box null); fill rows 0 with mask 0"


@check("delay_lags: EMA of a_(t-k) x d(qdot)_t pooled per leg, option C start, equals a direct loop")
def _():
    fr = episode(90, 41)
    cfg = F.Config(delay_lags=True, lag_k=3, lag_fade_s=0.5)
    v, _ = F.batch(fr, cfg)
    qd, a = fr[:, 25:41] / 0.05, fr[:, 41:57]
    al = np.exp(-F.DT / 0.5)
    s = np.zeros(16)
    for t in range(90):
        x = []
        for k in range(4):
            ak = a[t - k] if t - k >= 0 else np.zeros(16)
            dq = qd[t] - qd[t - 1] if t > 0 else np.zeros(16)
            x.append((ak * dq).reshape(4, 4).mean(1))
        s = al * s + (1 - al) * np.concatenate(x)
        assert maxd(v[t], s / (1 - al ** (t + 1))) < 1e-9, t
    return f"{v.shape[1]} channels (4 legs x 4 lags)"


@check("zero_after_norm: fill entries exactly 0 after normalise (numpy, torch); sense fill_mean rows exactly 0")
def _():
    import torch
    cfg = F.Config(thin_filter=True, age=True)
    fr = episode(60, 51)
    v, fill = F.batch(fr, cfg)
    m, s = F.fit_norm(v, fill)
    Z = F.normalise(v, m, s, fill)
    Zt = F.normalise(torch.tensor(v), torch.tensor(m), torch.tensor(s), torch.tensor(fill))
    assert fill.any() and np.all(Z[fill] == 0.0) and torch.all(Zt[torch.tensor(fill)] == 0.0)
    real = v[:, 0][~fill[:, 0]]
    assert abs(m[0] - real.mean()) < 1e-12, "the scaler must leave the fill entries out"
    x = np.random.default_rng(0).normal(3, 2, (40, 6))
    mean, std = x.mean(0), x.std(0)
    H = sense.history_features(x, fill=sense.fill_mean(mean), use_mask=True)
    hf = F.history_fill(40, 6, use_mask=True)
    rows = H[:, :6 * 18]
    zz = (rows - np.tile(mean, 18)) / np.tile(std, 18)
    assert np.all(zz[hf[:, :6 * 18]] == 0.0), "fill_mean rows are not exactly 0 after scaling"
    assert np.array_equal(~hf[:, :6 * 18:6].astype(bool), H[:, -18:].astype(bool)), "fill mask != sense mask"
    old = dict(sense.FILL_STATS)
    try:
        sense.FILL_STATS["mean"] = None
        try:
            sense.FILLS["zero_after_norm"](x[0], 5)
        except ValueError:
            pass
        else:
            raise AssertionError("zero_after_norm without stats must raise, not fill zeros")
        sense.set_fill_stats(mean, std, seed=0)
        b = sense.FILLS["zero_after_norm"](x[0], 5)
        assert np.array_equal(b[:-1], np.tile(mean, (4, 1))) and np.array_equal(b[-1], x[0])
    finally:
        sense.FILL_STATS.update(old)
    return f"{int(fill.sum())} fill entries -> 0.0 exactly; mask of history_fill = sense mask"


@check("age: t and log(1 + t) with no cap (t = 100 s at tick 5,000); config errors; groups independent")
def _():
    fr = np.zeros((5001, 60))
    fr[:, 8] = -1
    v, _ = F.batch(fr, F.Config(age=True))
    assert abs(v[-1, 0] - 100.0) < 1e-9 and abs(v[-1, 1] - np.log1p(100.0)) < 1e-12 and v[0, 0] == 0
    for bad in ({"nope": 1}, {"fill": "copies"}, {"store_mode": "x"}, {"store_p0": 0.0}):
        try:
            F.Config.from_dict(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    fr = episode(80, 61)
    full, _ = F.batch(fr, ALL_ON)
    cols = F.columns(F.Config.from_dict(ALL_ON))
    for g in F.GROUPS:
        alone, _ = F.batch(fr, {g: True})
        assert maxd(alone, full[:, cols[g]]) == 0.0, g
    assert F.batch(fr, {})[0].shape == (80, 0)
    sizes = {g: len(c) for g, c in cols.items()}
    return f"sizes {sizes}, total {F.size(F.Config.from_dict(ALL_ON))}"


# ----------------------------------------------------------------------------- importance
def _imp_data(E=80, T=50, seed=0):
    rng = np.random.default_rng(seed)
    N = E * T
    epi = np.repeat(np.arange(E) + 1000, T)
    sig = rng.normal(size=(N, 3))
    noise = rng.normal(size=(N, 4))
    ep_const = np.repeat(rng.normal(size=(E, 6)), T, 0)              # constant per episode: an id-like code
    X = np.concatenate([sig, noise, ep_const], 1)
    y_g = sig @ np.array([0.6, 0.0, 0.8]) + rng.normal(0, 0.5, N)      # var(signal) = 1, noise sd 0.5
    y_b = (rng.random(N) < 1 / (1 + np.exp(-3 * sig[:, 1]))).astype(float)
    y_e = np.repeat(rng.normal(size=E), T)                            # an episode constant, unrelated to X
    Y = np.stack([y_g, y_b, y_e], 1)
    groups = {"signal": [0, 1, 2], "noise": [3, 4, 5, 6], "episode_code": list(range(7, 13))}
    return X, Y, epi, groups


@check("importance: ridge gain 0.5 ln 5 on a known signal, ~0 on noise; MI > 0 only on signal; episode cross-fit")
def _():
    X, Y, epi, groups = _imp_data()
    res = IM.importance(X, Y, ["gauss", "bern", "gauss"], epi, groups, guesses=["g", "b", "e"], chunk=333)
    G = res["groups"]
    want = 0.5 * np.log(5.0)
    assert abs(G["signal"]["ridge"]["g"] - want) < 0.05, G["signal"]["ridge"]
    assert abs(G["noise"]["ridge"]["g"]) < 0.01 and abs(G["noise"]["ridge"]["b"]) < 0.01
    assert G["signal"]["ridge"]["b"] > 0.15 and G["signal"]["mi"]["g"] > 0.5 and G["signal"]["mi"]["b"] > 0.1
    assert abs(G["noise"]["mi"]["g"]) < 0.02
    assert G["episode_code"]["ridge"]["e"] < 0.02, "an episode code must not 'predict' an episode constant"
    rows = IM.to_rows(res)
    assert len(rows) == 4 * 3 and {r["group"] for r in rows} == {"signal", "noise", "episode_code", "all"}
    return (f"signal ridge {G['signal']['ridge']['g']:.3f} (0.5 ln 5 = {want:.3f}), MI {G['signal']['mi']['g']:.3f}; "
            f"noise {G['noise']['ridge']['g']:+.4f}; "
            f"episode code on episode constant {G['episode_code']['ridge']['e']:+.3f}")


@check("importance: chunk size changes nothing; NaN labels = rows left out; ids pick episodes; base gives 0 for a copy")
def _():
    X, Y, epi, groups = _imp_data(seed=1)
    kinds = ["gauss", "bern", "gauss"]
    a = IM.importance(X, Y, kinds, epi, groups, chunk=10_000)
    b = IM.importance(X, Y, kinds, epi, groups, chunk=77)
    for g in a["groups"]:
        for k in a["guesses"]:
            assert abs(a["groups"][g]["ridge"][k] - b["groups"][g]["ridge"][k]) < 1e-9, (g, k)
            assert abs(a["groups"][g]["mi"][k] - b["groups"][g]["mi"][k]) < 1e-9, (g, k)
    Yn = Y.copy()
    drop = np.random.default_rng(2).random(len(Y)) < 0.2
    Yn[drop, 0] = np.nan
    c = IM.importance(X, Yn, kinds, epi, {"signal": groups["signal"]}, with_all=False)
    d = IM.importance(X[~drop], Y[~drop][:, :1], kinds[:1], epi[~drop], {"signal": groups["signal"]}, with_all=False)
    assert abs(c["groups"]["signal"]["ridge"]["y0"] - d["groups"]["signal"]["ridge"]["y0"]) < 1e-9
    assert c["rows"]["y0"] == int((~drop).sum())
    ids = set(range(1000, 1040))
    e = IM.importance(X, Y, kinds, epi, groups, ids=ids)
    assert e["episodes"] == 40 and e["rows"]["y0"] == 40 * 50
    f = IM.importance(np.concatenate([X, X[:, :3]], 1), Y, kinds, epi,
                      {"signal": [0, 1, 2], "copy": [13, 14, 15]}, base="signal", with_all=False)
    assert abs(f["groups"]["copy"]["ridge"]["y0"]) < 1e-3, f["groups"]["copy"]["ridge"]  # ridge shares weight on copies
    return (f"chunk 10,000 vs 77 equal to 1e-9; NaN rows = dropped rows; 40 of 80 episodes by ids; "
            f"copy over base {f['groups']['copy']['ridge']['y0']:+.1e}")


@check("importance on features.py groups: stores and phys_plus columns run end to end (synthetic frames)")
def _():
    cfg = F.Config.from_dict(ALL_ON)
    eps = [episode(60, s) for s in range(30)]
    X = np.concatenate([F.batch(e, cfg)[0] for e in eps])
    epi = np.repeat(np.arange(30), 60)
    y = X[:, F.names(cfg).index("store_grip_mean")] + np.random.default_rng(0).normal(0, 0.01, len(X))
    res = IM.importance(X, y[:, None], ["gauss"], epi, F.columns(cfg))
    best = max(res["groups"], key=lambda g: res["groups"][g]["ridge"]["y0"])
    assert best in ("stores", "all"), best
    return f"best group for a store-made label: {best} ({res['groups'][best]['ridge']['y0']:.2f} nats)"


def run(out=None):
    """Run every check; returns [(name, status, note)]."""
    res = []
    for name, fn in CHECKS:
        try:
            res.append((name, "pass", fn() or ""))
        except Exception as e:                                # noqa: BLE001 - report every failure, keep going
            res.append((name, "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
    return res


if __name__ == "__main__":
    results = run()
    for name, status, msg in results:
        print(f"[{status}] {name}" + (f"\n       {msg}" if msg else ""))
    sys.exit(int(any(s == "FAIL" for _, s, _ in results)))
