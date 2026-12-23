"""Tasks DRAW and D1: data checks, filters and head masks (numpy only, no simulation, no training).

checks(src, ...) dispatches on src:
  a list of collect folders -> raw_checks (task DRAW): L2.1 validate, N2 world accounting, N3 prefix fingerprints,
                               L2.4 NaN/Inf scan before the cut, and (with the split) the split re-built from the data
  a pack folder or a view   -> packed_checks (task D1): L2.2 labels vs world table, L2.3 ICC per label, L2.4 again,
                               L2.5 tags at full rate, clocks within 1 ms, L2.6 physical signs, L2.7 coverage and push
                               counts, the filters and the head masks
Every check is a dict with "status": pass | warn (reported apart, blocks nothing) | FAIL, plus its numbers.

Filters (the rows training may use):
  cut       rows from the first bad step on (dataset._bad: fall flag or blow-up) are never used
  blow-up   episodes whose first bad step is a blow-up (no fall flag) leave training whole; they stay in accounting
  masked    rows before the cut with a non-finite frame (seen, clean or act) are masked one by one
Head masks: a head whose label breaks its world rule (L2.2), has non-finite (inf) values before the cut, is never
finite on the training rows, is constant there (gauss) or has no positive there (bern) gets a masks.json entry
{scope: HEAD, head, task, check, reason}.
"""
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import _PIPE  # noqa: F401
from . import analysis as AN
from . import pack as PK
from . import split as SP
import collect          # noqa: E402  (timing_on: which drawn timing values a world really used)
import dataset as DS    # noqa: E402
import targets as TG    # noqa: E402
import worlds as W      # noqa: E402

PREFIX = 50                         # N3: ticks in a prefix fingerprint (1 s)
USABLE_MIN = 0.95                   # N2: usable share per driver x delay-quartile cell, else reported apart
CLOCK_TOL_S = 1e-3                  # clocks within 1 ms
POLICY_DT = 0.02                    # nominal period; tick_s = POLICY_DT (1 + loop_rate) when the part json has none
SIGN_MIN_N = 10                     # L2.6: fewer episodes with variation -> warn (insufficient)
COVER_MIN_OFF = 200                 # L2.7: empty u-space bins FAIL only with at least this many off-nominal worlds
SETTING_KEYS = ("duration", "cmd_mode", "budget", "delays_always", "actuator")
HEADS = list(TG.DEFAULT_GUESSES) + list(TG.FALL_HEADS)
# labels that are world constants by design; one that moves inside episodes needs a rule (test plan L2.3, OPEN R8)
CONSTANTS = ["grip", "payload", "payload_z", "motor", "rolling", "stickiness", "air_drag", "cmd_delay_ms",
             "obs_delay_ms", "tick_s", "battery_r", "sinkage", "bus_sag"]
SIGNS = {   # L2.6: (name, x from the world, y from the episode rows, expected sign of Spearman rho)
    "payload -> knee use": ("payload_kg", "knee_use", +1),
    "grip -> slip rate": ("surf_mu", "slip_rate", -1),
    "motor -> saturated share": ("motor", "sat_share", -1),
}


def _st(ok, warn=False):
    return "pass" if ok and not warn else ("warn" if ok else "FAIL")


def _sha_rows(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a, np.float32).tobytes())
    return h.hexdigest()


def _cut(tr):
    f, is_fall = DS.first_bad(tr)
    return (len(tr) if f is None else f), f is not None and not is_fall, f is not None and is_fall


# ----------------------------------------------------------------------------- DRAW: raw folders
def raw_checks(dirs, split_json=None, count=None, prefix=PREFIX):
    """L2.1, N2, N3 and L2.4 on the collect folders, in one pass over every part (folders by name)."""
    sp = SP.load_split(split_json) if split_json else None
    names = SP.folder_names(dirs)
    l21, ref, seeds, total = [], None, {}, 0
    missing_cols = {}
    acc = []                                    # N2: one record per requested world row
    fps = {}                                    # N3: fingerprint -> [keys]
    nf = dict(frames_nonfinite_rows=0, truth_inf_rows=0, episodes_with_nonfinite_frames=0)
    nan_cnt, n_pre = np.zeros(len(TG.NAMES)), 0
    short = 0
    for d, name in sorted(zip(dirs, names), key=lambda x: x[1]):
        fm = SP.folder_meta(d)
        sig = (tuple(fm["drivers"]),) + tuple(fm["args"].get(k) for k in SETTING_KEYS)
        ref = ref or (sig, d)
        if sig != ref[0]:
            l21.append(f"{d}: settings differ from {ref[1]}: {sig} vs {ref[0]}")
        unknown = [n for n in fm["truth_names"] if n not in TG.INDEX]
        if unknown:
            l21.append(f"{d}: truth columns not in targets.py: {unknown}")
            continue
        miss = [n for n in TG.NAMES if n not in fm["truth_names"]]
        if miss:
            missing_cols[name] = miss
        cols = SP.truth_cols(fm["truth_names"], d)
        saved, dropped = {}, {}
        for p in sorted(glob.glob(f"{d}/part_*.npz")):
            p = Path(p)
            j = p.with_suffix(".json")
            if not j.exists():
                l21.append(f"{p}: no json")
                continue
            info = json.load(open(j))
            ok_ids = {e["episode"] for e in info["episodes"] if "error" not in e}
            for e in info["episodes"]:
                if "error" in e:
                    dropped[int(e["episode"])] = e["error"]
                elif "seed" in e:
                    if e["seed"] in seeds:
                        l21.append(f"{d}: world seed {e['seed']} also in {seeds[e['seed']]} (duplicate world)")
                    seeds[e["seed"]] = f"{name}#{e['episode']}"
            z = np.load(p)
            arr = {k: z[k] for k in ("seen", "clean", "sent", "truth", "t", "epi")}
            n = len(arr["t"])
            want = {"seen": (n, 60), "clean": (n, 60), "sent": (n, 16), "truth": (n, len(fm["truth_names"])),
                    "epi": (n,)}
            bad_shape = [f"{k} {arr[k].shape} want {s}" for k, s in want.items() if arr[k].shape != s]
            if bad_shape:
                l21.append(f"{p}: shapes {bad_shape}")
                continue
            ids = set(np.unique(arr["epi"]).tolist())
            if ids - ok_ids:
                l21.append(f"{p}: frames for episodes not in its json: {sorted(ids - ok_ids)[:5]}")
            twice = ids & set(saved)
            if twice:
                l21.append(f"{p}: episodes saved twice: {sorted(twice)[:5]}")
            for e in ids:
                if (np.diff(arr["t"][arr["epi"] == e]) <= 0).any():
                    l21.append(f"{p}: episode {e} frames out of order")
            order = np.lexsort((arr["t"], arr["epi"]))
            arr = {k: v[order] for k, v in arr.items()}
            truth = SP.map_truth(arr["truth"], cols)
            for a, b in DS.episode_slices(arr["epi"]):
                i = int(arr["epi"][a])
                if not 0 <= i < len(fm["worlds"]):
                    l21.append(f"{p}: episode {i} has no row in worlds.npz")
                    continue
                key = f"{name}/{p.stem}/{i}"
                tr = truth[a:b]
                cut, blow, _ = _cut(tr)
                saved[i] = dict(key=key, blowup=blow)
                fr = [arr[k][a:b][:cut] for k in ("seen", "clean", "sent")]
                bad_rows = ~np.all([np.isfinite(x).all(1) for x in fr], 0) if cut else np.zeros(0, bool)
                nf["frames_nonfinite_rows"] += int(bad_rows.sum())
                nf["episodes_with_nonfinite_frames"] += int(bad_rows.any())
                nf["truth_inf_rows"] += int(np.isinf(tr[:cut]).any(1).sum())
                nan_cnt += np.isnan(tr[:cut]).sum(0)
                n_pre += cut
                k = min(prefix, b - a)
                short += k < prefix
                fp = _sha_rows(arr["seen"][a:a + k], arr["clean"][a:a + k], arr["sent"][a:a + k])
                fps.setdefault(fp, []).append(key)
        # N2: every requested world row joined to its outcome
        wc = {n: j for j, n in enumerate(fm["world_names"])}
        for i in range(len(fm["worlds"])):
            row = fm["worlds"][i]
            out = ("blowup" if saved[i]["blowup"] else "usable") if i in saved else \
                ("dropped" if i in dropped else "missing")
            acc.append(dict(folder=name, idx=i, driver=SP.driver_name(fm, int(row[wc["driver"]])),
                            cmd_delay=float(row[wc["cmd_delay_ms"]]) if "cmd_delay_ms" in wc else np.nan,
                            outcome=out, error=dropped.get(i)))
        total += len(saved)
    if count is not None and total < count:
        l21.append(f"only {total} episodes, expected {count}")
    res = {}
    split_problems = []
    if sp is not None:
        for d, name in zip(dirs, names):
            if name not in sp["folders"]:
                split_problems.append(f"{name}: not in the split")
            elif SP.fingerprint(d) != sp["folders"][name]["fingerprint"]:
                split_problems.append(f"{name}: fingerprint differs from the split's")
        recs, folders = SP.scan(dirs)
        split_problems += SP.check_split(sp, recs)
        for name, f in folders.items():
            if name in sp["folders"] and sp["folders"][name]["episodes"] != f["episodes"]:
                split_problems.append(f"{name}: {f['episodes']} episodes, split has {sp['folders'][name]['episodes']}")
        res["split_rebuild"] = _rebuild(sp, recs, folders, dirs)
    res["L2.1"] = dict(status=_st(not l21 and not split_problems), problems=l21[:40] + split_problems[:40],
                       n_problems=len(l21) + len(split_problems), episodes=total, folders=len(dirs),
                       distinct_world_seeds=len(seeds), missing_truth_columns=missing_cols,
                       verdict="VALID" if not l21 and not split_problems else "INVALID")
    res["N2"] = accounting(acc)
    res["N3"] = prefix_copies(fps, sp, short)
    nan_share = {n: float(nan_cnt[j] / max(n_pre, 1)) for j, n in enumerate(TG.NAMES) if nan_cnt[j]}
    res["L2.4"] = dict(status=_st(nf["frames_nonfinite_rows"] == 0 and nf["truth_inf_rows"] == 0),
                       rows_before_cut=int(n_pre), label_nan_share=nan_share, **nf)
    return res


def _rebuild(sp, recs, folders, dirs):
    """The split built again from the data, with the folder records in reversed order and the folder list reversed:
    the same split_hash means keys and sets do not depend on folder order (N3)."""
    hd = sp["heldout_driver"] if sp["heldout_driver"] != sp["heldout_rule_pick"] else None
    names_rev = SP.folder_names(list(dirs)[::-1])[::-1]
    same_names = names_rev == SP.folder_names(dirs)
    rev = sorted(recs, key=lambda r: r["folder"], reverse=True)
    sp2 = SP.build(rev, folders, sp["gait_family"], sp["seed"], tuple(sp["frac"]), hd)
    ok = sp2["split_hash"] == sp["split_hash"] and same_names
    return dict(status=_st(ok), same_names=same_names, split_hash=sp["split_hash"], rebuilt_hash=sp2["split_hash"])


def accounting(acc):
    """N2 from per-world records: outcome counts per folder and per driver x cmd-delay quartile cell."""
    out = {}
    for r in acc:
        out[r["outcome"]] = out.get(r["outcome"], 0) + 1
    delay = np.array([r["cmd_delay"] for r in acc], np.float64)
    fin = np.isfinite(delay)
    edges = np.quantile(delay[fin], [0.25, 0.5, 0.75]) if fin.any() else np.zeros(3)
    q = np.where(fin, np.searchsorted(edges, np.nan_to_num(delay), side="right"), -1)
    cells = {}
    for r, qi in zip(acc, q):
        c = cells.setdefault(f"{r['driver']}|q{int(qi) + 1 if qi >= 0 else '?'}", dict(n=0, usable=0))
        c["n"] += 1
        c["usable"] += r["outcome"] == "usable"
    for c in cells.values():
        c["share"] = c["usable"] / c["n"]
    apart = sorted(k for k, c in cells.items() if c["share"] < USABLE_MIN)
    per_folder = {}
    for r in acc:
        f = per_folder.setdefault(r["folder"], dict(requested=0))
        f["requested"] += 1
        f[r["outcome"]] = f.get(r["outcome"], 0) + 1
    errors = {}
    for r in acc:
        if r["error"]:
            k = str(r["error"]).split(":")[0][:60]
            errors[k] = errors.get(k, 0) + 1
    return dict(status=_st(True, bool(apart)), requested=len(acc), outcomes=out, delay_quartile_edges=edges.tolist(),
                cells=cells, reported_apart=apart, per_folder=per_folder, drop_reasons=errors)


def prefix_copies(fps, sp=None, short=0):
    """N3 from {fingerprint: [keys]}: groups of identical prefixes; FAIL when one group spans two sets (test via hashes).
    Test keys are shown as test:<hash prefix> only."""
    groups = []
    for fp, keys in fps.items():
        if len(keys) < 2:
            continue
        where = [SP.set_of(sp, k) if sp else None for k in keys]
        shown = [f"test:{SP.key_hash(k)[:12]}" if s == "test" else k for k, s in zip(keys, where)]
        groups.append(dict(keys=sorted(shown), sets=sorted({s for s in where if s and s != "excluded"}),
                           fingerprint=fp[:16]))
    cross = [g for g in groups if len(g["sets"]) > 1]
    return dict(status=_st(not cross, bool(groups)), groups=groups[:40], n_groups=len(groups), cross_split=len(cross),
                short_episodes=int(short), prefix_ticks=PREFIX, checked_sets=sp is not None)


# ----------------------------------------------------------------------------- D1: the pack
def _eff(w, settings):
    """World values as the episode used them (collect.timing_on with the folder's delays_always)."""
    return collect.timing_on(w, bool((settings or {}).get("delays_always")))


def _surf(w):
    if all(k in w and np.isfinite(w[k]) for k in ("surf_mu", "surf_c_r", "surf_stick_n")):
        return dict(mu=w["surf_mu"], c_r=w["surf_c_r"], stick_n=w["surf_stick_n"])
    s = W.surface(w)
    return dict(mu=s["mu"], c_r=s["c_r"], stick_n=s["stick_n"])


def world_rules(w, we, period):
    """L2.2: expected value of each world-fixed label from the world row (collect.py truths), or None."""
    s = _surf(w)
    obs_k = int(round(we["obs_delay_ms"] / 1000 / period))
    return {"payload": w["payload_kg"], "payload_z": w["payload_z"] if w["payload_kg"] > 0 else 0.0,
            "motor": w["kt"] * w["voltage"], "battery_r": w["battery_r"], "air_drag": w["air_cda"],
            "rolling": s["c_r"], "stickiness": s["stick_n"], "tick_s": period,
            "cmd_delay_ms": we["cmd_delay_ms"] + we["jitter_ms"] / 2, "obs_delay_ms": 1000 * obs_k * period}


def _tol(x):
    return 1e-5 * np.maximum(1.0, np.abs(x)) + 1e-6          # float32 storage


def _grip_err(tr, w):
    """Grip rule: the first row is the surface mu; every row is mu, or mu (1 +- depth) inside a patch."""
    s = _surf(w)["mu"]
    g = tr[:, TG.INDEX["grip"]].astype(np.float64)
    allowed = np.array([s] + ([s * (1 + w["patch_depth"]), s * (1 - w["patch_depth"])] if w["patch_count"] > 0 else []))
    err = np.min(np.abs(g[:, None] - allowed[None]), 1)
    err[0] = abs(g[0] - s)
    return float(np.nanmax(err)) if len(err) else 0.0, s


def _spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, int(len(x))
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]), int(len(x))


def sign_check(x, y, want):
    """L2.6 for one pair over episodes: Spearman rho with the expected sign. FAIL on the wrong sign; warn when
    |z| = |rho| sqrt(n - 1) < 2 or fewer than SIGN_MIN_N episodes vary."""
    rho, n = _spearman(x, y)
    if rho is None or n < SIGN_MIN_N:
        return dict(status="warn", rho=rho, n=n, expected=want, note="insufficient variation")
    z = rho * np.sqrt(n - 1)
    return dict(status=_st(np.sign(rho) == want, abs(z) < 2), rho=rho, n=n, z=float(z), expected=want)


def packed_checks(src, rules=None, expect_push=None, sets=SP.SETS, verify_hashes=True):
    """D1 on a pack (folder or PackedView): every check above plus the filters and the head masks.
    rules: {label: rule text} for labels that move inside episodes (L2.3, the user's R8 choice).
    expect_push: (push_count>0 & push_dv>0, kicked starts) over all world rows, e.g. (512, 921) on the 32k table."""
    view = src if isinstance(src, PK.PackedView) else PK.open_packed(src, sets, verify_hashes)
    man = view.manifest
    settings = man.get("folder_settings", {})
    E = int(len(view.offsets) - 1)
    l22 = {}                                    # label -> dict(episodes, bad, max_err, worst)
    clk = dict(max_t_vs_tick=0.0, max_dt_vs_tick=0.0, max_tag_vs_t=0.0, max_period_vs_tick=0.0, worst=None)
    tags = dict(mismatch_events=0, mismatch_derived=0, nonbinary=0, nonmonotone=0, rows=0, nonfinite_age=0)
    nf = dict(frames_nonfinite_rows=0, truth_inf_rows=0)
    inf_heads = {}
    gauss = [n for n in TG.NAMES if TG.KIND[n] == "gauss"]
    icc_rows, icc_epi = [], []
    sign_tab = {k: ([], []) for k in SIGNS}
    push = dict(episodes_raw_push=0, episodes_relabelled_push=0, episodes_zero_force_push_label=0)
    cut_at = np.full(E, -1, np.int64)
    blow = np.zeros(E, bool)
    fell = np.zeros(E, bool)
    nonfinite_row = np.zeros(int(view.offsets[-1]), bool)
    for ep in view.episodes():
        e = ep["e"]
        tr = np.asarray(ep["truth"])
        t = np.asarray(ep["t"], np.float64)
        T = len(t)
        cut, bl, fl = _cut(tr)
        blow[e], fell[e] = bl, fl
        cut_at[e] = cut if cut < T else -1
        a0 = ep["rows"][0]
        fr_ok = np.isfinite(ep["seen"]).all(1) & np.isfinite(ep["clean"]).all(1) & np.isfinite(ep["act"]).all(1)
        bad = ~fr_ok[:cut]
        nonfinite_row[a0:a0 + cut] = bad
        nf["frames_nonfinite_rows"] += int(bad.sum())
        infr = np.isinf(tr[:cut])
        nf["truth_inf_rows"] += int(infr.any(1).sum())
        for j in np.flatnonzero(infr.any(0)):
            inf_heads[TG.NAMES[j]] = inf_heads.get(TG.NAMES[j], 0) + 1
        # L2.2 labels vs the world table
        w = ep["world"]
        we = _eff(w, settings.get(view.folder(e)))
        period = ep["period"] if np.isfinite(ep["period"]) else POLICY_DT * (1 + we["loop_rate"])
        pre = tr[:max(cut, 1)]
        for lab, want in world_rules(w, we, period).items():
            x = pre[:, TG.INDEX[lab]].astype(np.float64)
            if not np.isfinite(x).any():
                continue                                     # not recorded in this folder
            err = float(np.nanmax(np.abs(x - want)))
            d = l22.setdefault(lab, dict(episodes=0, bad=0, max_err=0.0, worst=None))
            d["episodes"] += 1
            if err > _tol(want):
                d["bad"] += 1
            if err > d["max_err"]:
                d["max_err"], d["worst"] = err, ep["key"]
        if np.isfinite(pre[:, TG.INDEX["grip"]]).any():
            err, s = _grip_err(pre, w)
            d = l22.setdefault("grip", dict(episodes=0, bad=0, max_err=0.0, worst=None))
            d["episodes"] += 1
            d["bad"] += int(err > _tol(s))
            if err > d["max_err"]:
                d["max_err"], d["worst"] = err, ep["key"]
        # clocks (label age vs frame age): recorded t vs the running sum of tick_s, the age tag, the period
        if T:
            tk = DS._times(tr, None)
            m = [float(np.max(np.abs((t - t[0]) - tk))),
                 float(np.max(np.abs(np.diff(t) - tr[:-1, TG.INDEX["tick_s"]]))) if T > 1 else 0.0,
                 float(np.max(np.abs(np.asarray(ep["events"][:, 0], np.float64) - (t - t[0])))),
                 float(np.nanmax(np.abs(tr[:, TG.INDEX["tick_s"]] - period)))]
            for k, v in zip(("max_t_vs_tick", "max_dt_vs_tick", "max_tag_vs_t", "max_period_vs_tick"), m):
                if v > clk[k]:
                    clk[k] = v
                    if v > CLOCK_TOL_S:
                        clk["worst"] = (ep["key"], k)
        # L2.5 tags at full rate, and the derived labels, against a fresh computation
        ev = np.asarray(ep["events"], np.float64)
        ev2, _ = DS.event_tags(tr, t)
        tags["rows"] += T
        tags["mismatch_events"] += int((~np.isclose(ev, ev2, atol=1e-5, equal_nan=True)).any(1).sum())
        der = np.asarray(ep["derived"], np.float64)
        der2 = PK.derived(tr, ep["t"], w)
        tags["mismatch_derived"] += int((~np.isclose(der, der2, atol=1e-6, equal_nan=True)).any(1).sum())
        tags["nonfinite_age"] += int((~np.isfinite(ev[:, 0])).sum())
        for c in (1, 2):
            tags["nonbinary"] += int((~np.isin(ev[:, c], (0.0, 1.0))).sum())
            tags["nonmonotone"] += int((np.diff(ev[:, c]) < 0).sum())
        # L2.3 ICC rows (stride-4 training rows)
        k = np.arange(0, cut, AN.STRIDE)
        icc_rows.append(tr[k][:, [TG.INDEX[n] for n in gauss]])
        icc_epi.append(np.full(len(k), e))
        # L2.6 physical signs, per episode over the rows before the cut
        if cut >= 10:
            knee = DS.use_label(pre[:, [TG.INDEX[f"use_{l}_calf"] for l in TG.WHEELS]].astype(np.float64))
            ys = dict(knee_use=float(np.nanmean(knee)) if np.isfinite(knee).any() else np.nan,
                      slip_rate=float((pre[:, [TG.INDEX[f"slip_flag_{x}"] for x in TG.WHEELS]] > 0.5).any(1).mean()),
                      sat_share=float((pre[:, TG.INDEX["saturated"]] > 0.5).mean()))
            xs = dict(payload_kg=w["payload_kg"], surf_mu=_surf(w)["mu"], motor=w["kt"] * w["voltage"])
            for name, (xn, yn, _) in SIGNS.items():
                sign_tab[name][0].append(xs[xn])
                sign_tab[name][1].append(ys[yn])
        # push labels: raw vs relabelled
        raw_p = tr[:cut, TG.INDEX["push_recent"]] > 0.5
        rel_p = der[:cut, PK.DERIVED_NAMES.index("push_recent")] > 0.5
        push["episodes_raw_push"] += int(raw_p.any())
        push["episodes_relabelled_push"] += int(rel_p.any())
        push["episodes_zero_force_push_label"] += int(raw_p.any() and not rel_p.any())
    res = {}
    bad22 = sorted(k for k, d in l22.items() if d["bad"])
    res["L2.2"] = dict(status=_st(not bad22), labels=l22, failed=bad22)
    # L2.3
    Y = np.concatenate(icc_rows) if icc_rows else np.zeros((0, len(gauss)))
    ep_ix = np.concatenate(icc_epi) if icc_epi else np.zeros(0, int)
    table = {}
    for j, n in enumerate(gauss):
        y = DS.use_label(Y[:, j].astype(np.float64)) if n.startswith("use_") else Y[:, j]
        table[n] = AN.icc(y, ep_ix)
    rules = rules or {}
    moving = sorted(n for n in CONSTANTS if n in table and (table[n].get("episodes_varying") or 0) > 0)
    no_rule = [n for n in moving if n not in rules]
    res["L2.3"] = dict(status=_st(True, bool(no_rule)), icc=table, moving_constants=moving, rules=rules,
                       no_rule=no_rule)
    res["L2.4"] = dict(status=_st(nf["frames_nonfinite_rows"] == 0 and nf["truth_inf_rows"] == 0),
                       inf_labels=inf_heads, **nf)
    res["L2.5"] = dict(status=_st(all(tags[k] == 0 for k in ("mismatch_events", "mismatch_derived", "nonbinary",
                                                                "nonmonotone", "nonfinite_age"))), **tags)
    res["clocks"] = dict(status=_st(max(clk[k] for k in clk if k.startswith("max")) <= CLOCK_TOL_S),
                         tol_s=CLOCK_TOL_S, **clk)
    signs = {name: sign_check(xs, ys, SIGNS[name][2]) for name, (xs, ys) in sign_tab.items()}
    st = [s["status"] for s in signs.values()]
    res["L2.6"] = dict(status="FAIL" if "FAIL" in st else ("warn" if "warn" in st else "pass"), signs=signs)
    cov = AN.coverage(np.asarray(view.a["world"][view.eps]), view.world_names)
    empty = sorted(k for k, c in cov.items() if c.get("empty_bins") and c["n_off"] >= COVER_MIN_OFF)
    thin = sorted(k for k, c in cov.items() if c.get("empty_bins") and c["n_off"] < COVER_MIN_OFF)
    pc = dict(man.get("push_counts_all_worlds", {}))
    push_ok = True
    if expect_push is not None:
        push_ok = (pc.get("push_count_gt0_dv_gt0"), pc.get("kicked_start")) == tuple(expect_push)
    res["L2.7"] = dict(status=_st(not empty and push_ok, bool(thin)), empty_bins=empty, empty_bins_few_samples=thin,
                       push_counts_all_worlds=pc, expect_push=list(expect_push) if expect_push else None,
                       push_labels=push, coverage=cov)
    fil = filters(view, cut_at=cut_at, blow=blow, nonfinite_row=nonfinite_row)
    res["filters"] = dict(status="pass", **fil["counts"])
    res["masks"] = head_masks(view, res, fil)
    res["_filters"] = fil
    res["fell_episodes"] = int(fell[view.eps].sum())
    return res


def filters(view, cut_at=None, blow=None, nonfinite_row=None):
    """Row and episode filters over the whole pack (all packed rows, pack order):
    row_ok       before the episode's cut and every frame finite
    train_rows   row_ok, in a train episode, not a blow-up episode
    episode_blowup, episode_cut (-1 = no cut). Counts are over the view's episodes."""
    E = int(len(view.offsets) - 1)
    N = int(view.offsets[-1])
    if cut_at is None:
        cut_at, blow, nonfinite_row = np.full(E, -1, np.int64), np.zeros(E, bool), np.zeros(N, bool)
        for ep in view.episodes(names=("seen", "clean", "act", "truth", "t")):
            e, a0 = ep["e"], ep["rows"][0]
            cut, bl, _ = _cut(np.asarray(ep["truth"]))
            blow[e] = bl
            cut_at[e] = cut if cut < len(ep["t"]) else -1
            ok = np.isfinite(ep["seen"]).all(1) & np.isfinite(ep["clean"]).all(1) & np.isfinite(ep["act"]).all(1)
            nonfinite_row[a0:a0 + cut] = ~ok[:cut]
    row_ok = np.zeros(N, bool)
    for e in view.eps:
        a, b = int(view.offsets[e]), int(view.offsets[e + 1])
        end = b if cut_at[e] < 0 else a + int(cut_at[e])
        row_ok[a:end] = True
    row_ok &= ~nonfinite_row
    train_ep = np.zeros(E, bool)
    train_ep[view.eps] = np.asarray(view.a["epi_set"])[view.eps] == SP.SETS.index("train")
    keep_ep = train_ep & ~blow
    ep_of_row = np.repeat(np.arange(E), np.diff(view.offsets))
    train_rows = row_ok & keep_ep[ep_of_row]
    sel = np.zeros(E, bool)
    sel[view.eps] = True
    in_view = sel[ep_of_row]
    counts = dict(rows_view=int(in_view.sum()), rows_ok=int(row_ok.sum()),
                  rows_cut=int((in_view & ~row_ok & ~nonfinite_row).sum()),
                  rows_nonfinite_masked=int(nonfinite_row[in_view].sum()),
                  episodes_view=int(sel.sum()), episodes_cut=int((cut_at[sel] >= 0).sum()),
                  episodes_blowup=int(blow[sel].sum()), episodes_blowup_train=int((blow & train_ep).sum()),
                  train_rows=int(train_rows.sum()), train_episodes_kept=int(keep_ep.sum()))
    return dict(row_ok=row_ok, train_rows=train_rows, episode_blowup=blow, episode_cut=cut_at, counts=counts)


def head_masks(view, res, fil, heads=HEADS):
    """masks.json entries for heads that fail a data check (scope HEAD, task D1)."""
    out = []

    def add(h, check, reason):
        out.append(dict(scope="HEAD", head=h, task="D1", check=check, reason=reason))

    for h in res["L2.2"]["failed"]:
        if h in heads:
            d = res["L2.2"]["labels"][h]
            add(h, "L2.2", f"label differs from its world rule in {d['bad']} of {d['episodes']} episodes "
                           f"(max error {d['max_err']:.3g}, e.g. {d['worst']})")
    for h in res["L2.4"]["inf_labels"]:
        if h in heads:
            add(h, "L2.4", f"inf before the cut in {res['L2.4']['inf_labels'][h]} episodes")
    tr = fil["train_rows"]
    stats = {h: [0, 0, 0.0, 0.0] for h in heads}        # finite, positive, sum, sum of squares
    for e in view.eps:
        a, b = int(view.offsets[e]), int(view.offsets[e + 1])
        m = tr[a:b]
        if not m.any():
            continue
        ep = view.episode(e, names=("truth", "derived", "t"))
        for h in heads:
            y = AN.head_label(ep, h)[m]
            y = y[np.isfinite(y)]
            s = stats[h]
            s[0] += len(y)
            s[1] += int((y > 0.5).sum())
            s[2] += float(y.sum())
            s[3] += float((y ** 2).sum())
    for h, (n, pos, s1, s2) in stats.items():
        if n == 0:
            add(h, "train_rows", "never finite on the training rows (not recorded?)")
        elif TG.KIND[h] == "bern" and pos == 0:
            add(h, "train_rows", f"no positive on {n} training rows")
        elif TG.KIND[h] == "gauss" and s2 / n - (s1 / n) ** 2 <= 1e-12 * max(1.0, (s1 / n) ** 2):
            add(h, "train_rows", f"constant on {n} training rows")
    return out


def checks(src, **kw):
    """Raw checks for a list of collect folders, packed checks for a pack folder or a PackedView."""
    if isinstance(src, PK.PackedView) or (isinstance(src, (str, Path)) and (Path(src) / "manifest.json").exists()):
        return packed_checks(src, **kw)
    if isinstance(src, (str, Path)):
        src = [src]
    return raw_checks(list(src), **kw)


def verdict(res):
    """FAIL if any check FAILs, else warn if any warns, else pass."""
    st = [v["status"] for k, v in res.items() if isinstance(v, dict) and "status" in v]
    return "FAIL" if "FAIL" in st else ("warn" if "warn" in st else "pass")


def write(res, out_dir):
    """checks.json (numbers, rounded), masks.json (head mask entries) and filters.npz (row and episode filters)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fil = res.get("_filters")
    body = {k: v for k, v in res.items() if k not in ("_filters",)}
    body["verdict"] = verdict(res)
    PK._atomic_json(out_dir / "checks.json", AN.r(body))
    PK._atomic_json(out_dir / "masks.json", res.get("masks", []))
    if fil is not None:
        np.savez_compressed(out_dir / "filters.npz", **{k: v for k, v in fil.items() if k != "counts"})
    return out_dir
