"""Hand-made blind estimators (hybrid_gait/superspeed router, 23 Nov) as baselines the learned guesser must beat.

speed   v_leg = R q'_wheel + L1 cos(q_th) q'_th + L2 cos(q_th + q_cf)(q'_th + q'_cf), max over the 4 legs, then an
        exponential average (alpha 0.04, about 0.5 s). Wheel speed alone saturates near 3.4 m/s; the leg terms add the
        stance sweep. Its author reports it reads low at speed (5.55 when the body does 6.3 m/s).
payload knee torque from the PD law on the previous action, mean |tau| over the 4 knees, averaged while standing
        still; mapped to kg by a straight line fitted on the training episodes (author: 6.8 / 8.7 / 10-10.8 N m at
        0 / 5 / 10 kg on the dark fast network).

Both read only the robot's frame (what it sees), like the guesser. Scored on the same validation episodes and
samples (split seed 0, every 4th step, cut at the first fall) so the numbers sit next to the guesser's report.json;
the test split only with --final (test plan 15.1 L0: test opened once, for frozen picks), next to report_test.json.

usage: python baselines.py --data <dir>[,<dir>...] [--out baselines.json] [--final]
"""
import argparse
import json

import numpy as np

import dataset as DS
import sense
import targets as TG

R, L1, L2 = 0.086, 0.25, 0.221                               # wheel radius, thigh and calf length (m)
Q0_THIGH = np.array([0.65, 0.65, 0.87, 0.87])                # default pose (rad): FL, FR, RL, RR
Q0_CALF = np.array([-1.44, -1.44, -1.37528, -1.37528])
HIP, THIGH, CALF, WHEEL = [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]
ALPHA = 0.04


def ema(x, alpha=ALPHA):
    out, s = np.empty_like(x), x[0]
    for i, v in enumerate(x):
        s = s + alpha * (v - s)
        out[i] = s
    return out


def leg_speed(frames):
    """(T, 60) frames of one episode -> (T,) speed estimate (m/s), already averaged."""
    q, qd = frames[:, 9:25], frames[:, 25:41] / 0.05
    th, cf = q[:, THIGH] + Q0_THIGH, q[:, CALF] + Q0_CALF
    v = R * qd[:, WHEEL] + L1 * np.cos(th) * qd[:, THIGH] + L2 * np.cos(th + cf) * (qd[:, THIGH] + qd[:, CALF])
    return ema(v.max(1))


def knee_load(frames, phys):
    """(T,) mean |knee torque| (N m), averaged only over standing steps (|cmd| < 0.05 and slow legs); NaN before."""
    tau = np.abs(sense.physics_channels(frames, phys)[:, :4]).mean(1)
    still = (np.abs(frames[:, 0:3]).max(1) < 0.05) & (np.abs(frames[:, 25:41] / 0.05).max(1) < 0.5)
    out, s = np.full(len(frames), np.nan), np.nan
    for i in range(len(frames)):
        if still[i]:
            s = tau[i] if np.isnan(s) else s + ALPHA * (tau[i] - s)
        out[i] = s
    return out


def samples(data, ids, stride=4):
    """Per episode in ids: kept rows (every stride-th step, before the first bad step), as in dataset.features."""
    for a, b in DS.episode_slices(data.epi):
        e = int(data.epi[a])
        if e not in ids:
            continue
        keep = np.arange(0, b - a, stride)
        fell = np.flatnonzero(DS._bad(data.truth[a:b]))
        if len(fell):
            keep = keep[keep < fell[0]]
        yield e, a, b, keep


def r2(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 3:
        return None
    y, p = y[ok], p[ok]
    return float(1 - np.sum((y - p) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))


def run(data, seed=0, final=False):
    sp = DS.split(data.epi, seed=seed)
    split = "test" if final else "val"                       # no test labels are read without final
    out = {}
    def collect(ids):
        rows = {"speed": [], "load": [], "vx": [], "vx_com": [], "payload": []}
        for e, a, b, keep in samples(data, ids):
            fr = data.seen[a:b].astype(np.float64)
            phys = data.phys.get(DS._driver_of(data, e), sense.PHYS)
            rows["speed"].append(leg_speed(fr)[keep])
            rows["load"].append(knee_load(fr, phys)[keep])
            for g in ("vx", "vx_com", "payload"):
                rows[g].append(data.truth[a:b][keep, TG.INDEX[g]])
        return {k: np.concatenate(v) for k, v in rows.items()}
    tr, te = collect(sp["train"]), collect(sp[split])
    for g in ("vx", "vx_com"):
        ok = np.isfinite(tr["speed"]) & np.isfinite(tr[g])
        if ok.sum() < 10:
            out[f"{g}_from_leg_speed"] = {"r2": None, "samples": 0, "note": "no labels (older data)"}
            continue
        k, c = np.polyfit(tr["speed"][ok], tr[g][ok], 1)                # raw formula, then a line fitted on train
        out[f"{g}_from_leg_speed"] = {"r2_raw": r2(te[g], te["speed"]), "r2": r2(te[g], k * te["speed"] + c),
                                      "bias_raw_m_s": float(np.nanmean(te["speed"] - te[g])), "k": float(k),
                                      "c_m_s": float(c), "samples": int(np.isfinite(te[g]).sum())}
    ok = np.isfinite(tr["load"]) & np.isfinite(tr["payload"])
    if ok.sum() > 10:
        k, c = np.polyfit(tr["load"][ok], tr["payload"][ok], 1)          # payload_kg = k * tau + c
        p = k * te["load"] + c
        out["payload_from_knee_load"] = {"r2": r2(te["payload"], p), "kg_per_Nm": float(k), "offset_kg": float(c),
                                         "covered": float(np.isfinite(te["load"]).mean()),
                                         "samples": int((np.isfinite(te["load"]) & np.isfinite(te["payload"])).sum())}
    out["split"] = {k: len(v) for k, v in sp.items()}
    out["scored_split"] = split
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--final", action="store_true", help="score the test split (frozen picks only)")
    a = ap.parse_args()
    res = run(DS.load(a.data.split(",")), final=a.final)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
