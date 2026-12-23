"""Data quality of the Stage 2 collection (numpy only, no simulation, no training). Runs on a compute node:
    python analyse.py OUT.json DIR [DIR ...]
Streams every part file once, keeps a stride-4 sample of the steps before the cut (the training rows), and writes one
compact JSON with the answers to the five questions (coverage, entropy, behaviour, falls, "good enough").

Definitions (also on the report page):
  cut            first bad step as dataset._bad: fall flag (tilt > 1 rad or height < 0.12 m) or blow-up (|v| > 20 m/s)
  usable seconds t at the cut (whole episode if no cut): what Stage 2 training sees
  off-nominal    world value != its nominal (|diff| > 1e-9); for params with a budget this is "picked and drawn"
  effective      the value after collect.timing_on: errors_on = 0 sets list 4/4 (except the delays) back to nominal
  u-space        u = F(x) the law's CDF; a perfect draw gives u ~ U(0, 1)
  ICC            var(episode means) / var(all rows): 1 = the label only changes between episodes
  tau            first lag where the pooled within-episode autocorrelation drops below 1/e (50 Hz steps)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[2] / "pipeline"
sys.path.insert(0, str(PIPE))
import worlds as W  # noqa: E402
import targets as TG  # noqa: E402
import dataset as DS  # noqa: E402

STRIDE = 4                                     # the training feature path keeps every 4th step (dataset.FeatureConfig)
LAGS = np.array([1, 2, 5, 10, 25, 50, 100, 250])
TIMING_KEYS = ["drop_p", "loop_rate", "smoothing", "gyro_bias", "grav_bias", "joint_zero", "play", "flex"]
GAUSS = [n for n in TG.NAMES if TG.KIND[n] == "gauss"]
BERN = [n for n in TG.NAMES if TG.KIND[n] == "bern"]


def r(x, s=4):
    """Round for a compact JSON (significant digits)."""
    if isinstance(x, dict):
        return {k: r(v, s) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, s) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not np.isfinite(x):
            return None
        return float(f"{x:.{s}g}")
    if isinstance(x, np.ndarray):
        return r(x.tolist(), s)
    return x


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def auc(score, y):
    """Mann-Whitney AUC (ties averaged): P(score of a positive row > score of a negative row)."""
    from scipy.stats import rankdata
    ok = np.isfinite(score)
    score, y = score[ok], y[ok].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def to_unit(p, x):
    """The law's CDF (inverse of worlds._from_unit) for drawn values."""
    if p.law == "uniform":
        return (x - p.lo) / (p.hi - p.lo)
    if p.law == "loguniform":
        return (np.log(x) - np.log(p.lo)) / (np.log(p.hi) - np.log(p.lo))
    return None


def main():
    out_path, dirs = sys.argv[1], [d for d in sys.argv[2:] if glob.glob(f"{d}/part_*.npz")]
    tn = None
    WROWS, EP = [], []                         # world rows, per-episode records
    SAMP, SAMP_EXTRA, SAMP_EPI = [], [], []
    acf_num = np.zeros((len(LAGS), len(GAUSS)))
    acf_den = np.zeros(len(GAUSS))
    cmd_hist = {}                              # driver -> (3, 40) counts on the command box
    cmd_edges = [np.linspace(W.CMD_LO[i], W.CMD_HI[i], 41) for i in range(3)]
    pre_fall = []                              # fallen episodes: tilt / gyro in the last 2 s before the cut (100 steps)
    folders, ranges = [], None
    for di, d in enumerate(dirs):
        meta = json.load(open(Path(d) / "collect.json"))
        tn = tn or meta["truth_names"]
        assert meta["truth_names"] == tn
        col = {n: tn.index(n) for n in tn}
        wz = np.load(Path(d) / "worlds.npz")
        wnames = list(wz["names"])
        wmat = wz["worlds"]
        jsons = {}
        for j in sorted(glob.glob(f"{d}/part_*.json")):
            info = json.load(open(j))
            ranges = ranges or info["driver_ranges"]
            for e in info["episodes"]:
                jsons[e["episode"]] = e
        n_saved = 0
        for p in sorted(glob.glob(f"{d}/part_*.npz")):
            z = np.load(p)
            tr_all, t_all, epi_all = z["truth"], z["t"], z["epi"]
            if not len(t_all):
                continue
            seen_all, clean_all = z["seen"], z["clean"]
            order = np.lexsort((t_all, epi_all))
            tr_all, t_all, epi_all = tr_all[order], t_all[order], epi_all[order]
            seen_all, clean_all = seen_all[order], clean_all[order]
            for a, b in DS.episode_slices(epi_all):
                eid = int(epi_all[a])
                tr, t, seen, clean = tr_all[a:b], t_all[a:b], seen_all[a:b], clean_all[a:b]
                wrow = wmat[eid]
                wd = dict(zip(wnames, wrow))
                js = jsons.get(eid, {})
                period = float(js.get("period_s", np.median(np.diff(t)) if len(t) > 1 else 0.02))
                bad = np.flatnonzero(DS._bad(tr))
                cut = int(bad[0]) if len(bad) else len(t)
                blow = bool(len(bad)) and tr[cut, col["fall"]] < 0.5
                usable = float(t[cut]) if len(bad) else float(t[-1] + period)
                pre = slice(0, cut)
                g = clean[:, 6:9]
                tilt = np.arccos(np.clip(-g[:, 2] / (np.linalg.norm(g, axis=1) + 1e-9), -1, 1))
                gs = seen[:, 6:9]
                tilt_seen = np.arccos(np.clip(-gs[:, 2] / (np.linalg.norm(gs, axis=1) + 1e-9), -1, 1))
                gyro_seen = np.linalg.norm(seen[:, 3:6], axis=1)
                # gait vector (clean frames, steps from 1 s to the cut): leg angle spread, wheel speed, duty, thigh freq
                gm = (t >= 1.0) & (np.arange(len(t)) < cut)
                gait = np.full(12 + 4 + 4 + 2, np.nan)
                if gm.sum() >= 100:
                    q, dq = clean[gm, 9:25], clean[gm, 25:41]
                    legs = [i for i in range(16) if i % 4 != 3]
                    gait[:12] = q[:, legs].std(0)
                    gait[12:16] = np.abs(dq[:, [3, 7, 11, 15]]).mean(0)
                    gait[16:20] = tr[gm][:, [col[f"contact_{w}"] for w in TG.WHEELS]].mean(0)
                    x = q[:, 1] - q[:, 1].mean()                 # FL thigh
                    f = np.fft.rfftfreq(len(x), period)
                    pw = np.abs(np.fft.rfft(x)) ** 2
                    gait[20] = f[1:][np.argmax(pw[1:])] if len(pw) > 1 else np.nan
                    gait[21] = float(np.nanmean(tr[gm, col["vx"]]))
                rec = dict(gid=di * 10 ** 7 + eid, folder=di, eid=eid, steps=len(t), cut=cut, period=period,
                           fell=bool(len(bad)), blowup=blow, usable=usable, t_end=float(t[-1] + period),
                           t_tilt=js.get("t_tilt"), t_low=js.get("t_low_clearance"),
                           warned=bool(any(v > 0 for v in js.get("mj_warnings", {}).values())),
                           leg_hit_pre=float(np.nanmax(tr[pre, col["leg_hit"]])) if cut else 0.0,
                           leg_hit_any=float(np.nanmax(tr[:, col["leg_hit"]])),
                           n_slip=int(np.nansum(tr[pre, col["event_slip"]] > 0.5)),
                           n_sat=int(np.nansum(tr[pre, col["saturated"]] > 0.5)),
                           push_seen=float(np.nanmax(tr[pre, col["push_recent"]])) if cut else 0.0,
                           drop_seen=float(np.nanmax(tr[pre, col["drop_recent"]])) if cut else 0.0,
                           tick=float(np.nanmedian(tr[:, col["tick_s"]])),
                           cmd_delay=float(np.nanmedian(tr[:, col["cmd_delay_ms"]])),
                           obs_delay=float(np.nanmedian(tr[:, col["obs_delay_ms"]])),
                           grip_lab_sd=float(np.nanstd(tr[pre, col["grip"]])) if cut else 0.0,
                           errors_seen=float(np.abs(seen - clean).max()) > 1e-6,
                           gait=gait.tolist())
                EP.append(rec)
                WROWS.append(wrow)
                n_saved += 1
                drv = int(wd["driver"])
                h = cmd_hist.setdefault(drv, np.zeros((3, 40)))
                for i in range(3):
                    h[i] += np.histogram(seen[pre, i], cmd_edges[i])[0]
                if len(bad):                                       # last 2 s before the cut, 50 Hz
                    k0 = max(0, cut - 100)
                    seg = np.full((100, 3), np.nan, np.float32)
                    seg[100 - (cut - k0):] = np.stack([tilt_seen[k0:cut], gyro_seen[k0:cut], tr[k0:cut, col["vz"]]], 1)
                    pre_fall.append(seg)
                # stride-4 training rows before the cut
                keep = np.arange(0, cut, STRIDE)
                if len(keep):
                    ttf = (t[cut] - t[keep]) if len(bad) else np.full(len(keep), np.inf)
                    SAMP.append(tr[keep].astype(np.float32))
                    SAMP_EXTRA.append(np.stack([ttf, tilt_seen[keep], gyro_seen[keep], t[keep], tilt[keep]], 1).astype(np.float32))
                    SAMP_EPI.append(np.full(len(keep), di * 10 ** 7 + eid, np.int64))
                # 50 Hz within-episode autocorrelation of the amounts, before the cut
                if cut > LAGS.max() // 5:
                    x = tr[:cut][:, [col[n] for n in GAUSS]].astype(np.float64)
                    x = np.where(np.isfinite(x) & (np.abs(x) < 1e5), x, np.nan)
                    with np.errstate(all="ignore"):
                        m = np.nanmean(x, 0)
                    xc = np.nan_to_num(x - m)
                    acf_den += (xc ** 2).sum(0)
                    for li, L in enumerate(LAGS):
                        if L < cut:
                            acf_num[li] += (xc[:-L] * xc[L:]).sum(0)
        folders.append(dict(dir=d, saved=n_saved, asked=meta["args"]["episodes"], seed=meta["args"]["seed"],
                            report=meta["report"]))
        print(f"{d}: {n_saved} episodes", flush=True)

    wnames_all = wnames
    Wm = np.asarray(WROWS)
    wc = {n: i for i, n in enumerate(wnames_all)}
    E = len(EP)
    S = np.concatenate(SAMP)
    SX = np.concatenate(SAMP_EXTRA)
    SE = np.concatenate(SAMP_EPI)
    col = {n: tn.index(n) for n in tn}
    fell = np.array([e["fell"] for e in EP])
    usable = np.array([e["usable"] for e in EP])
    t_end = np.array([e["t_end"] for e in EP])
    cut_t = np.where(fell, usable, np.nan)
    drv = Wm[:, wc["driver"]].astype(int)
    kh = Wm[:, wc["k_hard"]].astype(int)
    ND = int(drv.max()) + 1
    res = dict(n_episodes=E, n_folders=len(folders), folders=folders, n_sample_rows=int(len(S)), stride=STRIDE)

    # ------------------------------------------------------------------ Q1 coverage per parameter
    budget_pool = [p.name for p in W.PARAMS if p.law != "bernoulli" and p.name != "driver" and p.name not in W.DELAYS] \
        + list(W.SWITCHES)
    Ek = kh.mean()
    p_pick = Ek / len(budget_pool)
    eff = {}
    errs_on = Wm[:, wc["errors_on"]] > 0.5
    for p in W.PARAMS:
        x = Wm[:, wc[p.name]].copy()
        if p.name in TIMING_KEYS:
            x = np.where(errs_on, x, p.nominal)
        if p.name in ("grav_lag_s", "rounding"):
            x = np.where(errs_on, x, 0.0)
        eff[p.name] = x
    cov = {}
    for p in W.PARAMS:
        x = Wm[:, wc[p.name]]
        off = np.abs(x - p.nominal) > 1e-9
        c = dict(law=p.law, lo=p.lo, hi=p.hi, nominal=p.nominal, status=p.status,
                 share_off_nominal=off.mean(), n_off=int(off.sum()),
                 share_off_effective=(np.abs(eff[p.name] - (0.0 if p.name in ("grav_lag_s", "rounding") else p.nominal)) > 1e-9).mean()
                 if p.name in TIMING_KEYS + ["grav_lag_s", "rounding"] else off.mean())
        # expected off-nominal share under the budget law
        if p.name in W.DELAYS:
            exp = 1.0
        elif p.name == "driver":
            exp = None
        elif p.name == "probe_on":
            exp = 0.0
        elif p.law == "bernoulli":
            exp = p_pick
        elif p.law == "int":
            exp = p_pick * (1 - 1 / (p.hi - p.lo + 1)) if p.lo <= p.nominal <= p.hi else p_pick
        elif p.law == "poisson":
            exp = p_pick * (1 - np.exp(-2.0))
        elif p.name == "payload_kg":
            exp = p_pick * 0.8
        else:
            exp = p_pick
        c["expected_off"] = exp
        xs = x[off]
        u = to_unit(p, xs) if len(xs) else None
        if u is not None and len(u) >= 20:
            us = np.sort(u)
            ks = float(np.max(np.abs(us - (np.arange(1, len(us) + 1) - 0.5) / len(us))))
            hc = np.histogram(u, np.linspace(0, 1, 21))[0]
            pr = hc / hc.sum()
            H = -(pr[pr > 0] * np.log(pr[pr > 0])).sum()
            c.update(ks=ks, ks_crit=1.36 / np.sqrt(len(us)), hist20=hc.tolist(), min_bin=int(hc.min()),
                     empty_bins=int((hc == 0).sum()), entropy_ratio=H / np.log(20), u_min=us[0], u_max=us[-1])
            # mixture entropy including the atom at nominal, vs spreading the same mass over 20 bins
            pm = np.r_[1 - off.mean(), off.mean() * pr]
            Hm = -(pm[pm > 0] * np.log(pm[pm > 0])).sum()
            c.update(mix_entropy=Hm, mix_entropy_max=np.log(21))
        elif p.law in ("int", "poisson", "bernoulli") and p.name != "driver":
            vals, cnt = np.unique(x, return_counts=True)
            c.update(values=vals.tolist(), counts=cnt.tolist())
        cov[p.name] = c
    vals, cnt = np.unique(drv, return_counts=True)
    cov["driver"].update(values=vals.tolist(), counts=cnt.tolist())
    res["p_pick"] = p_pick
    res["pool_size"] = len(budget_pool)
    res["coverage"] = cov
    kv = np.bincount(kh, minlength=17)
    expk = E / 17
    res["k_hard"] = dict(counts=kv.tolist(), mean=Ek, chi2=float(((kv - expk) ** 2 / expk).sum()), dof=16)
    # number of world settings actually off nominal per world (budget k counts picks that may land on nominal)
    n_off_world = np.zeros(E)
    for p in W.PARAMS:
        if p.name in W.DELAYS or p.name in ("driver", "probe_on"):
            continue
        n_off_world += np.abs(Wm[:, wc[p.name]] - p.nominal) > 1e-9
    res["k_vs_off"] = dict(mean_off=n_off_world.mean(), mean_k=Ek, corr=float(np.corrcoef(n_off_world, kh)[0, 1]))
    # rejection
    drawn = sum(f["report"]["drawn"] for f in folders)
    kept = sum(f["report"]["kept"] for f in folders)
    fb = {}
    for f in folders:
        for k, v in f["report"]["failed_by_check"].items():
            fb[k] = fb.get(k, 0) + v
    th, ph = np.radians(np.abs(Wm[:, wc["slope_deg"]])), np.radians(np.abs(Wm[:, wc["side_deg"]]))
    tan_tot = np.hypot(np.tan(th), np.tan(ph))
    mu_low = Wm[:, wc["surf_mu"]] * (1 - Wm[:, wc["patch_depth"]] * (Wm[:, wc["patch_count"]] > 0))
    res["rejection"] = dict(drawn=drawn, kept=kept, rate=1 - kept / drawn, failed_by_check=fb,
                            kept_min_margin=float((mu_low - tan_tot).min()),
                            kept_slope_gt15_and_mu_lt05=int(((np.degrees(th) > 15) & (mu_low < 0.5)).sum()),
                            kept_slope_gt15=int((np.degrees(th) > 15).sum()),
                            kept_mu_lt02=int((mu_low < 0.2).sum()))
    # parent/child effects actually present in a world (drawn values; pushes and drops also as seen before the cut)
    g = lambda n: Wm[:, wc[n]]  # noqa: E731
    act = {
        "pushes (count>0 & dv>0)": (g("push_count") > 0) & (g("push_dv") > 0),
        "kicked start (start=3)": g("start") == 3,
        "stairs (count>0 & riser>0)": (g("step_count") > 0) & (g("step_m") > 0),
        "obstacles (count>0 & height>0)": (g("obstacle_count") > 0) & (g("obstacle_m") > 0),
        "waves (count>0 & height>0)": (g("wave_count") > 0) & (g("wave_m") > 0),
        "grip patches (count>0 & depth>0)": (g("patch_count") > 0) & (g("patch_depth") > 0),
        "deck drop (on & > 5 cm)": (g("drop_on") > 0.5) & (g("drop_m") > 0.05),
        "deck drop (on, any)": g("drop_on") > 0.5,
        "soil on": g("soil_on") > 0.5,
        "grass (soil on & grass>0)": (g("soil_on") > 0.5) & (g("grass") > 0),
        "turf bumps (soil & grass & turf>0)": (g("soil_on") > 0.5) & (g("grass") > 0) & (g("turf_bump_m") > 0),
        "sticky (stick force > 0)": g("surf_stick_n") > 0,
        "sensor errors on": errs_on,
        "errors on & any bias/zero/play/flex": errs_on & ((g("gyro_bias") > 0) | (g("grav_bias") > 0) | (g("joint_zero") > 0)
                                                          | (g("play") > 0) | (g("flex") > 0)),
        "loop rate changed (effective)": np.abs(eff["loop_rate"]) > 1e-9,
        "action smoothing (effective)": eff["smoothing"] > 0,
        "frame drops (effective)": eff["drop_p"] > 0,
        "bumps (> 0)": g("bump_m") > 0,
        "payload != 0": g("payload_kg") != 0,
        "payload > 5 kg": g("payload_kg") > 5,
        "slope |deg| > 10": np.abs(g("slope_deg")) > 10,
        "mu < 0.3 (surface)": g("surf_mu") < 0.3,
        "motor kt*V < 0.8": g("kt") * g("voltage") < 0.8,
    }
    seen_push = np.array([e["push_seen"] for e in EP]) > 0.5
    seen_drop = np.array([e["drop_seen"] for e in EP]) > 0.5
    eff_tick = np.abs(np.array([e["tick"] for e in EP]) - 0.02) > 1e-6
    res["active"] = {k: dict(share=v.mean(), n=int(v.sum()), fell=fell[v].mean() if v.any() else None,
                             usable_med=float(np.median(usable[v])) if v.any() else None) for k, v in act.items()}
    res["active_seen"] = dict(push_before_cut=dict(n=int(seen_push.sum()), share=seen_push.mean()),
                              drop_before_cut=dict(n=int(seen_drop.sum()), share=seen_drop.mean()),
                              tick_changed=dict(n=int(eff_tick.sum()), share=eff_tick.mean()))
    EK2 = (kh * (kh - 1)).mean()
    res["pair_formula"] = dict(E_k=Ek, E_kk1=EK2, p_both=EK2 / (len(budget_pool) * (len(budget_pool) - 1)))

    # pairwise coverage on key settings: episodes with both off nominal, and 5x5 cells (u-space) with >= 3 episodes
    keyp = ["mu", "c_r", "softness_s", "air_cda", "soil_on", "slope_deg", "side_deg", "bump_m", "step_m", "payload_kg",
            "joint_friction", "kp", "kt", "voltage", "battery_r", "wheel_gain", "push_dv", "cmd_delay_ms", "obs_delay_ms",
            "jitter_ms"]
    P = {p.name: p for p in W.PARAMS}
    U = {}
    for n in keyp:
        p, x = P[n], Wm[:, wc[n]]
        off = (np.abs(x - p.nominal) > 1e-9) if n not in W.DELAYS else np.ones(E, bool)
        u = to_unit(p, x) if p.law in ("uniform", "loguniform") else x
        U[n] = (off, np.clip(np.nan_to_num(u), 0, 0.999999))
    both = np.zeros((len(keyp), len(keyp)), int)
    cells = np.zeros((len(keyp), len(keyp)), int)
    for i, a in enumerate(keyp):
        for j, b in enumerate(keyp):
            m = U[a][0] & U[b][0]
            both[i, j] = m.sum()
            if i != j and m.sum():
                if a == "soil_on" or b == "soil_on":
                    cells[i, j] = -1
                    continue
                ia, ib = (U[a][1][m] * 5).astype(int), (U[b][1][m] * 5).astype(int)
                hc = np.bincount(ia * 5 + ib, minlength=25)
                cells[i, j] = int((hc >= 3).sum())
    res["pairs"] = dict(names=keyp, both_off=both.tolist(), cells_ge3_of25=cells.tolist())

    # ------------------------------------------------------------------ Q2 commands, gait, labels
    res["driver_ranges"] = ranges
    cmdres = {}
    for dv, h in sorted(cmd_hist.items()):
        lo, hi = np.array(ranges[dv][0]), np.array(ranges[dv][1])
        lo, hi = np.maximum(W.CMD_LO, lo), np.minimum(W.CMD_HI, hi)
        axes = []
        for i in range(3):
            ed = cmd_edges[i]
            cen = (ed[:-1] + ed[1:]) / 2
            inr = (cen >= lo[i]) & (cen <= hi[i])
            hh = h[i]
            zero_bin = np.argmin(np.abs(cen))
            pr = hh[inr] / max(hh[inr].sum(), 1)
            Hh = -(pr[pr > 0] * np.log(pr[pr > 0])).sum()
            axes.append(dict(lo=lo[i], hi=hi[i], hist=hh.tolist(), share_out_of_range=1 - hh[inr].sum() / max(hh.sum(), 1),
                             share_zero_bin=hh[zero_bin] / max(hh.sum(), 1), entropy_ratio=Hh / np.log(max(inr.sum(), 2))))
        cmdres[dv] = axes
    res["commands"] = dict(edges=[e.tolist() for e in cmd_edges], per_driver=cmdres)
    G = np.array([e["gait"] for e in EP])
    okg = np.isfinite(G).all(1)
    Gz = (G[okg] - G[okg].mean(0)) / (G[okg].std(0) + 1e-9)
    dg = drv[okg]
    tr_m = (np.arange(okg.sum()) % 2) == 0
    cents = np.array([Gz[tr_m & (dg == k)].mean(0) for k in range(ND)])
    pred = np.argmin(((Gz[~tr_m, None, :] - cents[None]) ** 2).sum(-1), 1)
    within = np.mean([np.sqrt(((Gz[dg == k] - Gz[dg == k].mean(0)) ** 2).sum(1)).mean() for k in range(ND)])
    between = np.mean([np.sqrt(((cents[a] - cents[b]) ** 2).sum()) for a in range(ND) for b in range(a + 1, ND)])
    gn = [f"q_sd_{TG.JOINTS[i]}" for i in range(16) if i % 4 != 3] + [f"wheel_speed_{w}" for w in TG.WHEELS] \
        + [f"duty_{w}" for w in TG.WHEELS] + ["thigh_freq_hz", "vx_mean"]
    res["gait"] = dict(names=gn, n=int(okg.sum()), centroid_accuracy=float((pred == dg[~tr_m]).mean()),
                       within_dist=within, between_dist=between,
                       per_driver={k: dict(mean=G[okg][dg == k].mean(0).tolist(), sd=G[okg][dg == k].std(0).tolist(),
                                           n=int((dg == k).sum())) for k in range(ND)})
    # labels per guess (the stride-4 training rows)
    lab = {}
    epi_u, epi_inv = np.unique(SE, return_inverse=True)
    for n in tn:
        x = S[:, col[n]].astype(np.float64)
        raw_nan = ~np.isfinite(x)
        d = dict(kind=TG.KIND[n], nan_share=raw_nan.mean())
        if n.startswith("use_"):
            d.update(share_gt5=(x > 5).mean(), share_2_5=((x > 2) & (x <= 5)).mean(), share_1_2=((x > 1) & (x <= 2)).mean(),
                     max=np.nanmax(x))
            x = DS.use_label(x)
            d["nan_share_after_rule"] = (~np.isfinite(x)).mean()
        ok = np.isfinite(x)
        xs = x[ok]
        if not len(xs):
            lab[n] = d
            continue
        qs = np.quantile(xs, [0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1])
        sd = xs.std()
        d.update(n=int(ok.sum()), mean=xs.mean(), sd=sd, q=qs.tolist())
        if TG.KIND[n] == "bern" or n in ("fall", "leg_hit", "probe_active") or n.startswith("event_"):
            d["pos_rate"] = (xs > 0.5).mean()
            d["episodes_with_pos"] = int(len(np.unique(SE[ok][xs > 0.5])))
        else:
            mad = np.median(np.abs(xs - qs[5])) + 1e-12
            d.update(kurtosis=((xs - xs.mean()) ** 4).mean() / (sd ** 4 + 1e-30) - 3, share_beyond_6mad=(np.abs(xs - qs[5]) > 6 * 1.4826 * mad).mean(),
                     share_at_mode=float(np.max(np.unique(np.round(xs, 6), return_counts=True)[1]) / len(xs)))
            lo_, hi_ = qs[1], qs[9]
            if hi_ > lo_:
                d["hist40"] = np.histogram(np.clip(xs, lo_, hi_), np.linspace(lo_, hi_, 41))[0].tolist()
                d["hist_range"] = [lo_, hi_]
            # within vs between episodes (ICC)
            inv = epi_inv[ok]
            cnt = np.bincount(inv, minlength=len(epi_u))
            sm = np.bincount(inv, xs, minlength=len(epi_u))
            m_e = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0)
            between_v = (cnt * (m_e - xs.mean()) ** 2).sum() / cnt.sum()
            d["icc"] = between_v / (sd ** 2 + 1e-30)
            d["episodes_varying"] = int((np.bincount(inv, (xs - m_e[inv]) ** 2, minlength=len(epi_u)) > 1e-12).sum())
            d["episodes_distinct_mean"] = int(len(np.unique(np.round(m_e[cnt > 0], 5))))
        if n in GAUSS:
            gi = GAUSS.index(n)
            acf = acf_num[:, gi] / (acf_den[gi] + 1e-30) if acf_den[gi] > 0 else np.full(len(LAGS), np.nan)
            d["acf"] = acf.tolist()
            below = np.flatnonzero(acf < np.exp(-1))
            # None: constant inside every episode; 999: still correlated at the longest lag (5 s)
            d["tau_steps"] = None if acf_den[gi] == 0 else (float(LAGS[below[0]]) if len(below) else 999.0)
        lab[n] = d
    res["labels"] = lab
    res["acf_lags"] = LAGS.tolist()
    # label range coverage for the world-derived guesses: episodes per decile of the intended range
    lrange = {"grip": (0.04, 1.6), "payload": (-1, 20), "payload_z": (-0.03, 0.21), "motor": (0.49, 1.155),
              "rolling": (0.0, 0.34), "sinkage": (0.0, 0.05), "stickiness": (0.0, 9.0), "air_drag": (0, 0.25),
              "battery_r": (0.02, 0.05), "cmd_delay_ms": (0, 60), "obs_delay_ms": (0, 40), "tick_s": (0.014, 0.026),
              "slope": (-25, 25), "side_slope": (-8, 8), "bus_sag": (0.5, 1.0)}
    lr = {}
    for n, (a, b) in lrange.items():
        x = S[:, col[n]]
        ok = np.isfinite(x)
        e_mean = np.bincount(epi_inv[ok], x[ok], minlength=len(epi_u)) / np.maximum(np.bincount(epi_inv[ok], minlength=len(epi_u)), 1)
        ed = np.linspace(a, b, 11)
        lr[n] = dict(range=[a, b], episodes_per_decile=np.histogram(np.clip(e_mean, a, b), ed)[0].tolist(),
                     rows_per_decile=np.histogram(np.clip(x[ok], a, b), ed)[0].tolist())
    res["label_range"] = lr

    # ------------------------------------------------------------------ Q3 behaviour, falls
    fb = {}
    names_drv = [Path(dd).name for dd in json.load(open(Path(dirs[0]) / "collect.json"))["drivers"]]
    res["drivers"] = names_drv
    for k in range(ND):
        m = drv == k
        fb[names_drv[k]] = dict(n=int(m.sum()), fell=fell[m].mean(), ci=wilson(fell[m].sum(), m.sum()),
                                t_fall_med=float(np.nanmedian(cut_t[m])) if fell[m].any() else None,
                                usable_med=float(np.median(usable[m])), usable_mean=float(usable[m].mean()),
                                leg_hit_pre=float(np.mean([EP[i]["leg_hit_pre"] for i in np.flatnonzero(m)])))
    fk = {int(k): dict(n=int((kh == k).sum()), fell=fell[kh == k].mean()) for k in range(17)}
    tt = np.array([e["t_tilt"] if e["t_tilt"] is not None else np.nan for e in EP])
    tl = np.array([e["t_low"] if e["t_low"] is not None else np.nan for e in EP])
    res["falls"] = dict(rate=fell.mean(), n=int(fell.sum()), t_fall_q=np.nanquantile(cut_t, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
                        t_fall_hist=np.histogram(cut_t[fell], np.linspace(0, 12, 25))[0].tolist(),
                        blowup=int(np.sum([e["blowup"] for e in EP])),
                        tilt_cause=int(np.isfinite(tt).sum()), low_only=int((~np.isfinite(tt) & np.isfinite(tl)).sum()),
                        warned=int(np.sum([e["warned"] for e in EP])),
                        leg_hit_pre_eps=int(np.sum([e["leg_hit_pre"] > 0 for e in EP])),
                        leg_hit_any_eps=int(np.sum([e["leg_hit_any"] > 0 for e in EP])),
                        first_second=int((cut_t < 1.0).sum()), by_driver=fb, by_k=fk,
                        by_start={int(s): dict(n=int((g("start") == s).sum()), fell=fell[g("start") == s].mean(),
                                               fell_1s=(cut_t[g("start") == s] < 1.0).mean()) for s in range(4)})
    # delays (realised, from the labels): fall rate by quintile
    dl = {}
    for n, x in (("cmd_delay_ms", np.array([e["cmd_delay"] for e in EP])), ("obs_delay_ms", np.array([e["obs_delay"] for e in EP])),
                 ("jitter_ms", g("jitter_ms"))):
        ed = np.quantile(x, np.linspace(0, 1, 6))
        b = np.clip(np.searchsorted(ed, x, "right") - 1, 0, 4)
        if n == "obs_delay_ms":
            ux = np.unique(np.round(x, 1))
            dl[n] = {str(v): dict(n=int((np.round(x, 1) == v).sum()), fell=fell[np.round(x, 1) == v].mean()) for v in ux if (np.round(x, 1) == v).sum() > 50}
        else:
            dl[n] = dict(edges=ed.tolist(), fell=[fell[b == i].mean() for i in range(5)], n=[int((b == i).sum()) for i in range(5)])
    res["falls"]["by_delay"] = dl
    # each world parameter: fall rate off vs at nominal; continuous: by quintile of the drawn value
    fp = {}
    for p in W.PARAMS:
        if p.name in ("driver", "probe_on"):
            continue
        x = Wm[:, wc[p.name]]
        off = np.abs(x - p.nominal) > 1e-9
        if p.name in W.DELAYS:
            continue
        d = dict(n_off=int(off.sum()), fell_off=fell[off].mean() if off.any() else None, fell_nom=fell[~off].mean(),
                 ci_off=wilson(fell[off].sum(), off.sum()), usable_off=float(np.median(usable[off])) if off.any() else None)
        if off.sum() >= 200 and p.law in ("uniform", "loguniform"):
            ed = np.quantile(x[off], np.linspace(0, 1, 6))
            b = np.clip(np.searchsorted(ed, x[off], "right") - 1, 0, 4)
            d["quintile_edges"] = ed.tolist()
            d["fell_quintile"] = [fell[off][b == i].mean() for i in range(5)]
        fp[p.name] = d
    res["falls"]["by_param"] = fp
    # logistic regression: fall ~ driver + delays + off-nominal indicators (IRLS, small ridge)
    feats, fnames = [], []
    for k in range(1, ND):
        feats.append((drv == k).astype(float)); fnames.append(f"driver={names_drv[k]}")
    for n, x in (("cmd_delay_ms", np.array([e["cmd_delay"] for e in EP])), ("obs_delay_ms", np.array([e["obs_delay"] for e in EP])),
                 ("jitter_ms", g("jitter_ms"))):
        feats.append((x - x.mean()) / x.std()); fnames.append(f"{n} (per sd)")
    for p in W.PARAMS:
        if p.name in ("driver", "probe_on") or p.name in W.DELAYS:
            continue
        o = (np.abs(Wm[:, wc[p.name]] - p.nominal) > 1e-9).astype(float)
        if o.sum() >= 100:
            feats.append(o); fnames.append(f"{p.name} off")
    X = np.column_stack([np.ones(E)] + feats)
    y = fell.astype(float)
    beta = np.zeros(X.shape[1])
    for _ in range(30):
        eta = X @ beta
        pr = 1 / (1 + np.exp(-eta))
        wv = pr * (1 - pr) + 1e-9
        Hm = X.T @ (X * wv[:, None]) + 1e-3 * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, X.T @ (y - pr) - 1e-3 * beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(Hm)))
    res["falls"]["logit"] = dict(names=["intercept"] + fnames, beta=beta.tolist(), se=se.tolist())
    # usable seconds
    res["usable"] = dict(hist=np.histogram(usable, np.linspace(0, 12.5, 26))[0].tolist(), mean=usable.mean(),
                         median=float(np.median(usable)), total_h=usable.sum() / 3600, recorded_h=t_end.sum() / 3600,
                         post_fall_h=(t_end - usable)[fell].sum() / 3600, share_lt2=(usable < 2).mean(), share_full=(~fell).mean())
    # evidence seconds per slow constant
    nsat = np.array([e["n_sat"] for e in EP]); nslip = np.array([e["n_slip"] for e in EP])
    per = np.array([e["period"] for e in EP])
    evid = {
        "motor (kt or voltage off)": ((np.abs(g("kt") - 1) > 1e-9) | (np.abs(g("voltage") - 1) > 1e-9), nsat),
        "grip (mu off, soil on or patches)": ((np.abs(g("mu") - 0.8) > 1e-9) | (g("soil_on") > 0.5) | act["grip patches (count>0 & depth>0)"], nslip),
        "payload (!= 0)": (g("payload_kg") != 0, None),
        "battery_r (off 0.02)": (np.abs(g("battery_r") - 0.02) > 1e-9, nsat),
        "cmd_delay (always drawn)": (np.ones(E, bool), None),
        "obs_delay > 0": (np.array([e["obs_delay"] for e in EP]) > 0, None),
        "sinkage (soil on)": (g("soil_on") > 0.5, None),
        "stickiness (force > 0)": (g("surf_stick_n") > 0, None),
        "rolling (c_r off or soil)": ((np.abs(g("c_r") - 0.116) > 1e-9) | (g("soil_on") > 0.5), None),
        "air drag (> 0)": (g("air_cda") > 0, None),
    }
    ev = {}
    for k, (m, cnt) in evid.items():
        d = dict(n=int(m.sum()), share=m.mean(), usable_med=float(np.median(usable[m])) if m.any() else None,
                 usable_q10=float(np.quantile(usable[m], 0.1)) if m.any() else None,
                 share_lt2=(usable[m] < 2).mean() if m.any() else None, share_lt4=(usable[m] < 4).mean() if m.any() else None,
                 hours=usable[m].sum() / 3600, fell=fell[m].mean() if m.any() else None)
        if cnt is not None and m.any():
            d["event_s_med"] = float(np.median(cnt[m] * per[m]))
            d["share_no_event"] = (cnt[m] == 0).mean()
        ev[k] = d
    res["evidence"] = ev

    # ------------------------------------------------------------------ Q4 fall precursors
    ttf, tilt_s, gyro_s = SX[:, 0], SX[:, 1], SX[:, 2]
    fq = {}
    for H in (0.25, 0.5, 1.0):
        pos = ttf <= H
        neg_all = ~pos
        d = dict(pos_rows=int(pos.sum()), pos_share=pos.mean(),
                 auc_tilt=auc(tilt_s.astype(np.float64), pos), auc_gyro=auc(gyro_s.astype(np.float64), pos))
        zt = (tilt_s - tilt_s[neg_all].mean()) / (tilt_s[neg_all].std() + 1e-9)
        zg = (gyro_s - gyro_s[neg_all].mean()) / (gyro_s[neg_all].std() + 1e-9)
        d["auc_sum"] = auc((zt + zg).astype(np.float64), pos)
        # hard negatives only: rows of episodes that fall later (> 2 s ahead)
        hn = np.isfinite(ttf) & (ttf > 2.0)
        m = pos | hn
        d["auc_tilt_vs_later_fallers"] = auc(tilt_s[m].astype(np.float64), pos[m])
        fq[str(H)] = d
    PF = np.stack(pre_fall) if pre_fall else np.zeros((0, 100, 3))
    nonfall_rows = ~np.isfinite(ttf)
    res["precursor"] = dict(by_horizon=fq,
                            tilt_med_by_lead=np.nanmedian(PF[:, :, 0], 0).tolist() if len(PF) else [],
                            tilt_q90_by_lead=np.nanquantile(PF[:, :, 0], 0.9, axis=0).tolist() if len(PF) else [],
                            gyro_med_by_lead=np.nanmedian(PF[:, :, 1], 0).tolist() if len(PF) else [],
                            nonfall_tilt_q=np.quantile(tilt_s[nonfall_rows], [0.5, 0.9, 0.99, 0.999]).tolist(),
                            nonfall_gyro_q=np.quantile(gyro_s[nonfall_rows], [0.5, 0.9, 0.99, 0.999]).tolist(),
                            n_fallen=int(len(PF)))
    json.dump(r(res), open(out_path, "w"), separators=(",", ":"))
    np.savez_compressed(Path(out_path).with_suffix(".episodes.npz"), worlds=Wm, world_names=np.array(wnames_all),
                        fell=fell, usable=usable, gait=G, drv=drv)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
