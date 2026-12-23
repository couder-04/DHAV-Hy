"""Figures and numbers for the stage 2 report (E10, E13), from the saved reports and the raw E13 data.

No simulation, no training: numpy statistics and matplotlib only.
usage: python stage2_report_figs.py <E13 parts dir (has trial/ and trial_2e/)> <E10 parts dir (trial/)> <out dir>
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import stage2a_identify as s2

E13, E10, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
RES = os.path.join(os.path.dirname(__file__), "..", "results", "stage2")
os.makedirs(OUT, exist_ok=True)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "lines.linewidth": 2, "savefig.dpi": 130, "savefig.bbox": "tight"})
numbers = {}


def load(d):
    parts = sorted(glob.glob(f"{d}/part_*.npz"))
    fr = np.concatenate([np.load(p)["frames"] for p in parts]); tr = np.concatenate([np.load(p)["truth"] for p in parts])
    ep = np.concatenate([np.load(p)["epi"] for p in parts])
    return fr, tr, ep


def per_episode(ep):
    cut = np.r_[0, np.flatnonzero(np.diff(ep)) + 1, len(ep)]
    return list(zip(cut[:-1], cut[1:]))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


fr, tr, ep = load(f"{E13}/trial"); fr2, tr2, ep2 = load(f"{E13}/trial_2e"); fr10, tr10, ep10 = load(f"{E10}/trial")
C = {k: j for j, k in enumerate(s2.TRUE)}
C10 = {k: j for j, k in enumerate(s2.TRUE[:tr10.shape[1]])}
eps = per_episode(ep)
numbers["E13_steps"], numbers["E13_episodes"] = int(len(ep)), len(eps)

# 1. world draws: what the 400 episodes covered
first = np.array([s for s, _ in eps])
cmd_vx = fr[first, 0]
draws = {"slope (deg)": tr[first, C["slope"]], "payload (kg)": tr[first, C["payload"]], "grip scale": tr[first, C["grip"]],
         "motor strength": tr[first, C["motor"]], "forward command (m/s)": cmd_vx}
fig, ax = plt.subplots(1, 5, figsize=(13, 2.4))
for a, (k, v) in zip(ax, draws.items()):
    a.hist(v, bins=20, color=SERIES[0], edgecolor=SURF, linewidth=1); a.set_title(k, fontsize=10); a.set_yticks([])
save(fig, "f01_world_draws")
numbers["draw_ranges"] = {k: [round(float(v.min()), 2), round(float(v.max()), 2)] for k, v in draws.items()}

# 2. did the driver follow the command? achieved speed over the last 3 s against the command
ach = np.array([np.median(tr[s + 150:e, C["vx"]]) for s, e in eps])
fig, a = plt.subplots(figsize=(5.2, 4))
a.scatter(cmd_vx, ach, s=10, color=SERIES[0], alpha=0.7, linewidths=0)
a.plot([0, 6.5], [0, 6.5], color=INK2, linewidth=1, linestyle="--"); a.text(5.0, 5.6, "speed = command", color=INK2, fontsize=9)
a.set_xlabel("forward command (m/s)"); a.set_ylabel("achieved speed, last 3 s (m/s)")
save(fig, "f02_speed_vs_command")
hi = cmd_vx > 5.5
numbers["achieved_at_cmd_gt_5p5"] = round(float(np.median(ach[hi])), 2) if hi.any() else None
numbers["achieved_max"] = round(float(ach.max()), 2)

# 3. the slope fix: gravity reading against slope, E10 (floor not tilted) and E13 (tilted)
def gx_slope(f, t, e, col):
    pe = per_episode(e)
    return np.array([f[a:b, 6].mean() for a, b in pe]), np.array([t[a, col["slope"]] for a, _ in pe])
g10, s10 = gx_slope(fr10, tr10, ep10, C10); g13, s13 = gx_slope(fr, tr, ep, C)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, g, sl, name in ((ax[0], g10, s10, "E10: slope never applied"), (ax[1], g13, s13, "E13: floor tilted")):
    a.scatter(sl, g, s=10, color=SERIES[0], alpha=0.7, linewidths=0)
    a.set_title(f"{name}  (correlation {np.corrcoef(sl, g)[0, 1]:.2f})", fontsize=10); a.set_xlabel("slope (deg)")
ax[0].set_ylabel("episode mean of gravity reading x")
save(fig, "f03_slope_fix")
numbers["slope_corr"] = {"E10": round(float(np.corrcoef(s10, g10)[0, 1]), 3), "E13": round(float(np.corrcoef(s13, g13)[0, 1]), 3)}
slope_fit = np.polyfit(s13, g13, 1)
numbers["gx_per_deg"], numbers["gx_lean"] = round(float(slope_fit[0]), 4), round(float(slope_fit[1]), 3)
numbers["gx_per_deg_expected"] = round(float(-np.sin(np.radians(1))), 4)

# 4-7. fit results from the reports
r13 = json.load(open(f"{RES}/stage2a_report_E13_400.json"))["runs"]; r10 = json.load(open(f"{RES}/stage2a_report_E10_400.json"))["runs"]
SHOW = ["vx", "vy", "vz", "height", "slope", "slip_FL", "slip_RR", "u_FL_calf", "u_RR_thigh", "payload", "grip",
        "c_FL", "c_RR", "push_recent", "motor"]
LABEL = {"vx": "forward speed", "vy": "sideways speed", "vz": "vertical speed", "height": "height", "slope": "slope",
         "slip_FL": "slip, front-left", "slip_RR": "slip, rear-right", "u_FL_calf": "torque use, FL calf",
         "u_RR_thigh": "torque use, RR thigh", "payload": "payload", "grip": "grip", "c_FL": "contact, front-left",
         "c_RR": "contact, rear-right", "push_recent": "pushed in last 0.5 s", "motor": "motor strength"}
SET = ["L6_nocmd", "L25_nocmd", "L50_nocmd", "L6_cmd", "L25_cmd", "L50_cmd"]
r2 = lambda r, k: (r[k]["r2"] if k in r and r[k]["r2"] is not None else np.nan)  # E10 has no push_recent
M = np.array([[r2(r13[s], k) for s in SET] for k in SHOW])
fig, a = plt.subplots(figsize=(7.5, 6.2))
im = a.imshow(np.clip(M, 0, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color=SURF if M[i, j] > 0.6 else INK)
a.set_xticks(range(len(SET)), ["6 frames", "25", "50", "6 + cmd", "25 + cmd", "50 + cmd"], rotation=0)
a.set_yticks(range(len(SHOW)), [LABEL[k] for k in SHOW]); a.grid(False)
fig.colorbar(im, ax=a, shrink=0.6, label="R² (below 0 shown as 0)")
save(fig, "f04_r2_heatmap")

fig, a = plt.subplots(figsize=(7, 5.4))
y = np.arange(len(SHOW))[::-1]
for yi, k in zip(y, SHOW):
    a.plot([r2(r10["L50_nocmd"], k), r2(r13["L50_nocmd"], k)], [yi, yi], color=GRID, linewidth=3, zorder=1)
a.scatter([r2(r10["L50_nocmd"], k) for k in SHOW], y, color=SERIES[1], s=40, zorder=2, label="E10 (slope not applied)")
a.scatter([r2(r13["L50_nocmd"], k) for k in SHOW], y, color=SERIES[0], s=40, zorder=3, label="E13 (fixed)")
a.set_yticks(y, [LABEL[k] for k in SHOW]); a.set_xlabel("R² on held-out episodes (50 frames, no command)")
a.axvline(0, color=INK2, linewidth=1); a.legend(loc="lower left", frameon=False, fontsize=9)
save(fig, "f05_e10_vs_e13")

KEY = ["vx", "height", "slope", "payload", "grip", "vy"]
fig, a = plt.subplots(figsize=(6.5, 4))
for c, k in zip(SERIES, KEY):
    v = [r2(r13[s], k) for s in ("L6_nocmd", "L25_nocmd", "L50_nocmd")]
    a.plot([6, 25, 50], v, color=c, marker="o", markersize=7, label=LABEL[k])
    a.text(51.5, v[-1], LABEL[k], color=INK, fontsize=8, va="center")
a.set_xticks([6, 25, 50]); a.set_xlabel("history length (frames)"); a.set_ylabel("R²"); a.set_xlim(4, 66)
a.legend(frameon=False, fontsize=8, loc="lower right")
save(fig, "f06_history_length")

cov = np.array([r13["L50_nocmd"][k]["inside_1_spread"] for k in SHOW])
fig, a = plt.subplots(figsize=(7, 5.2))
a.axvspan(0.58, 0.78, color="#e7f1fb", zorder=0, label="honest band for 80 episodes")
a.axvline(0.68, color=INK2, linewidth=1, linestyle="--")
a.scatter(cov, y, color=[SERIES[0] if 0.58 <= c <= 0.78 else SERIES[1] for c in cov], s=40, zorder=3)
a.set_yticks(y, [LABEL[k] for k in SHOW]); a.set_xlabel("share of truths inside one spread (68 % if honest)")
a.set_xlim(0.3, 1.0); a.legend(loc="lower right", frameon=False, fontsize=9)
save(fig, "f07_coverage")
numbers["over_sure"] = [LABEL[k] for k, c in zip(SHOW, cov) if c < 0.58]
numbers["over_wide"] = [LABEL[k] for k, c in zip(SHOW, cov) if c > 0.78]

# 8. 2b: hand formulas vs the network, slope formula with the right sign
b = json.load(open(f"{RES}/stage2b_report_E13_400.json"))
test = set(np.random.default_rng(0).choice(np.unique(ep), len(np.unique(ep)) // 5, replace=False))
te = np.array([e in test for e in ep])
def r2v(g, t): return float(1 - ((g - t) ** 2).mean() / t.var())
pitch = -np.degrees(np.arcsin(np.clip(fr[:, 6], -1, 1)))                     # uphill tips gravity x negative
numbers["slope_formula_r2_signfixed"] = round(r2v(pitch[te], tr[te, C["slope"]]), 3)
A = np.c_[np.ones((~te).sum()), pitch[~te]]; cfit = np.linalg.lstsq(A, tr[~te, C["slope"]], rcond=None)[0]
numbers["slope_formula_r2_signfixed_lean_removed"] = round(r2v(cfit[0] + cfit[1] * pitch[te], tr[te, C["slope"]]), 3)
rows = [("forward speed", b["vx_from_wheels"]["r2"], r2(r13["L50_nocmd"], "vx")),
        ("slope", numbers["slope_formula_r2_signfixed_lean_removed"], r2(r13["L50_nocmd"], "slope")),
        ("payload", b["payload_from_knee_torque"]["r2"], r2(r13["L50_nocmd"], "payload"))]
fig, a = plt.subplots(figsize=(6.5, 3))
yy = np.arange(len(rows))[::-1]
a.barh(yy + 0.18, [r[1] for r in rows], height=0.34, color=SERIES[1], label="hand physics formula")
a.barh(yy - 0.18, [r[2] for r in rows], height=0.34, color=SERIES[0], label="learned guesser")
a.set_yticks(yy, [r[0] for r in rows]); a.set_xlabel("R² on held-out episodes"); a.set_xlim(-0.05, 1.05)
a.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "f08_physics_vs_network")
numbers["grip_bound_corr"] = round(b["grip_lower_bound"]["corr_with_grip_scale"], 3)

# 9. why payload is hard: knee effort per episode against payload, coloured by slope
KN = [2, 6, 10, 14]
q, qd, aa = fr[:, 9:25], fr[:, 25:41] / 0.05, fr[:, 41:57]
tau = np.abs(40 * (0.25 * aa[:, KN] - q[:, KN]) - 1.0 * qd[:, KN]).mean(1)
pe_tau = np.array([tau[s + 50:e].mean() for s, e in eps]); pe_pay = tr[first, C["payload"]]; pe_sl = tr[first, C["slope"]]
fig, a = plt.subplots(figsize=(6, 4))
sc = a.scatter(pe_pay, pe_tau, c=pe_sl, cmap="RdBu_r", vmin=-10, vmax=10, s=14, linewidths=0)
fig.colorbar(sc, ax=a, label="slope (deg)"); a.set_xlabel("payload (kg)"); a.set_ylabel("mean knee effort per episode (N·m)")
save(fig, "f09_payload_effort")
numbers["corr_effort_payload"] = round(float(np.corrcoef(pe_pay, pe_tau)[0, 1]), 3)
numbers["corr_effort_slope"] = round(float(np.corrcoef(pe_sl, pe_tau)[0, 1]), 3)
numbers["corr_effort_cmd"] = round(float(np.corrcoef(cmd_vx, pe_tau)[0, 1]), 3)

# 10. 2c: the three designs, error relative to the spread of the truth, 3 seeds
c13 = json.load(open(f"{RES}/stage2c_report_E13_400.json"))["variants"]
VK = ["vx", "vy", "height", "slope", "payload", "grip", "slip_FL", "u_FL_calf"]
sd = {k: float(tr[:, C[k]].std()) for k in VK}
fig, a = plt.subplots(figsize=(8, 3.8))
w = 0.26
for i, (vn, lab) in enumerate((("V0_plain50", "plain 50 frames"), ("V1_layered", "layered"), ("V2_layered_physics", "layered + physics"))):
    m = [c13[vn]["truths"][k]["rmse_mean"] / sd[k] for k in VK]; e = [c13[vn]["truths"][k]["rmse_spread"] / sd[k] for k in VK]
    a.bar(np.arange(len(VK)) + (i - 1) * w, m, width=w - 0.03, yerr=e, color=SERIES[i], label=lab, capsize=2,
          error_kw={"ecolor": INK2, "elinewidth": 1})
a.set_xticks(range(len(VK)), [LABEL[k] for k in VK], rotation=25, ha="right")
a.set_ylabel("error ÷ spread of the truth\n(lower is better)"); a.legend(frameon=False, fontsize=9)
save(fig, "f10_designs")
numbers["designs_better"] = {vn: len(v["better_than_V0"]) for vn, v in c13.items()}

# 11. 2e: what real-robot problems do
fit2e = json.load(open(f"{RES}/stage2e_fit_E13_400.json"))["runs"]["L50_nocmd"]; cross = json.load(open(f"{RES}/stage2e_cross_E13_400.json"))["truths"]
EK = ["vx", "vy", "vz", "height", "slope", "slip_FL", "u_FL_calf", "payload", "grip"]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
x = np.arange(len(EK))
ax[0].bar(x - 0.2, [r2(r13["L50_nocmd"], k) for k in EK], 0.38, color=SERIES[0], label="clean")
ax[0].bar(x + 0.2, [r2(fit2e, k) for k in EK], 0.38, color=SERIES[1], label="real-robot problems (trained with them)")
ax[0].set_xticks(x, [LABEL[k] for k in EK], rotation=30, ha="right"); ax[0].set_ylabel("R²"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("how much can still be guessed", fontsize=10)
ax[1].axhspan(0.58, 0.78, color="#e7f1fb", zorder=0)
for i, (vals, lab) in enumerate(((lambda k: r13["L50_nocmd"][k]["inside_1_spread"], "clean"),
                                  (lambda k: cross[k]["inside_1_spread"], "trained clean, tested with problems"),
                                  (lambda k: fit2e[k]["inside_1_spread"], "trained with problems"))):
    ax[1].plot(x, [vals(k) for k in EK], color=SERIES[i], marker="o", markersize=7, linewidth=0 if i == 1 else 1.2, label=lab)
ax[1].set_xticks(x, [LABEL[k] for k in EK], rotation=30, ha="right"); ax[1].set_ylabel("inside one spread")
ax[1].set_title("is the 'how sure' number honest? (band = honest)", fontsize=10); ax[1].legend(frameon=False, fontsize=8)
save(fig, "f11_real_robot")

# 12. contacts and pushes from the raw data
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
cont = [float(tr[:, C[c]].mean()) for c in ("c_FL", "c_FR", "c_RL", "c_RR")]
ax[0].bar(range(4), cont, color=SERIES[0]); ax[0].set_xticks(range(4), ["FL", "FR", "RL", "RR"]); ax[0].set_ylim(0, 1)
ax[0].set_ylabel("share of steps on the ground"); ax[0].set_title("wheel contact (driver lifts wheels half the time)", fontsize=10)
pr = tr[:, C["push_recent"]]; px, py = tr[:, C["push_x"]], tr[:, C["push_y"]]
on = (np.abs(px) + np.abs(py)) > 0; starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
traj = []
for i in starts:
    if i - 10 >= 0 and i + 40 < len(ep) and ep[i - 10] == ep[i + 40]:
        axis = 0 if abs(px[i]) > 0 else 1; sgn = np.sign(px[i] if axis == 0 else py[i])
        v = tr[i - 10:i + 40, C["vx"] if axis == 0 else C["vy"]] * sgn; traj.append(v - v[:10].mean())
traj = np.array(traj); t = (np.arange(-10, 40)) * 0.02
mu, lo, hi = traj.mean(0), np.percentile(traj, 25, 0), np.percentile(traj, 75, 0)
ax[1].fill_between(t, lo, hi, color="#cde2fb", label="middle half of pushes"); ax[1].plot(t, mu, color=SERIES[0], label="average")
ax[1].axvspan(0, 0.2, color="#f0efec", zorder=0); ax[1].text(0.01, ax[1].get_ylim()[1] * 0.9, "push on", fontsize=8, color=INK2)
ax[1].set_xlabel("time from push start (s)"); ax[1].set_ylabel("body speed along the push (m/s)")
ax[1].set_title(f"pushes move the robot ({len(traj)} pushes)", fontsize=10); ax[1].legend(frameon=False, fontsize=8)
save(fig, "f12_contact_push")
numbers["contact_share"] = [round(c, 3) for c in cont]
numbers["push_dv_peak"] = round(float(mu.max()), 3); numbers["push_count"] = int(len(traj))

json.dump(numbers, open(f"{OUT}/numbers.json", "w"), indent=1)
print(json.dumps(numbers, indent=1))

# 13. the speed split is the slope: achieved speed against command, coloured by slope
sl_ep = tr[first, C["slope"]]
fig, a = plt.subplots(figsize=(6.2, 4.2))
sc = a.scatter(cmd_vx, ach, c=sl_ep, cmap="RdBu_r", vmin=-10, vmax=10, s=12, linewidths=0)
a.plot([0, 6.5], [0, 6.5], color=INK2, linewidth=1, linestyle="--")
fig.colorbar(sc, ax=a, label="slope (deg): red uphill, blue downhill")
a.set_xlabel("forward command (m/s)"); a.set_ylabel("achieved speed, last 3 s (m/s)")
save(fig, "f13_speed_by_slope")
hi4 = cmd_vx > 4.0
follow, stuck = hi4 & (ach > 0.8 * cmd_vx), hi4 & (ach > 1.0) & (ach < 3.6)
numbers["fast_cmd_groups"] = {"commands_over_4": int(hi4.sum()), "follow": int(follow.sum()), "stuck_near_3": int(stuck.sum()),
                              "slope_follow_mean": round(float(sl_ep[follow].mean()), 2), "slope_stuck_mean": round(float(sl_ep[stuck].mean()), 2)}

# 14. falls of the driver policy, by push type, clean and with real-robot problems
def falls(f, t, e):
    pe = per_episode(e)
    fell = np.array([f[s:b, 8].max() > 0.0 for s, b in pe])            # gravity z above 0: past 90 degrees
    pushed = np.array([t[s:b, C["push_recent"]].max() > 0 for s, b in pe])
    side = np.array([np.abs(t[s:b, C["push_y"]]).max() > 0 for s, b in pe])
    return {"no push": (fell[~pushed].sum(), (~pushed).sum()), "front/back push": (fell[pushed & ~side].sum(), (pushed & ~side).sum()),
            "side push": (fell[pushed & side].sum(), (pushed & side).sum())}
fc, fp = falls(fr, tr, ep), falls(fr2, tr2, ep2)
fig, a = plt.subplots(figsize=(6.5, 3.4))
cats = list(fc)
a.bar(np.arange(3) - 0.2, [100 * fc[c][0] / fc[c][1] for c in cats], 0.38, color=SERIES[0], label="clean")
a.bar(np.arange(3) + 0.2, [100 * fp[c][0] / fp[c][1] for c in cats], 0.38, color=SERIES[1], label="real-robot problems")
for i, c in enumerate(cats):
    a.text(i - 0.2, 100 * fc[c][0] / fc[c][1] + 1, f"{fc[c][0]}/{fc[c][1]}", ha="center", fontsize=8, color=INK2)
    a.text(i + 0.2, 100 * fp[c][0] / fp[c][1] + 1, f"{fp[c][0]}/{fp[c][1]}", ha="center", fontsize=8, color=INK2)
a.set_xticks(range(3), cats); a.set_ylabel("episodes that fell (%)"); a.legend(frameon=False, fontsize=9)
save(fig, "f14_driver_falls")
numbers["falls_clean"] = {k: [int(v[0]), int(v[1])] for k, v in fc.items()}
numbers["falls_problems"] = {k: [int(v[0]), int(v[1])] for k, v in fp.items()}
json.dump(numbers, open(f"{OUT}/numbers.json", "w"), indent=1)
print("extra figures done", numbers["fast_cmd_groups"], numbers["falls_clean"], numbers["falls_problems"])
