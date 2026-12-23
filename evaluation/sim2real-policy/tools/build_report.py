#!/usr/bin/env python3
"""Build report/report.tex (+ figures) from results/<model>/{metrics,torque_attribution,real_bench}.json and compile it with pdflatex.

    python tools/build_report.py            # needs matplotlib, pdflatex, and (for factor names/levels) the envsuite clone in ./environments
"""
import json, re, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "environments"))
RES, REP = ROOT / "results", ROOT / "report"
(REP / "figs").mkdir(parents=True, exist_ok=True)
MODELS = ["r10k_it399", "r10j_it499", "c4_r0", "r10e_it499", "d1_r0", "r10b_it400"]
TT = lambda s: r"\texttt{" + s.replace("_", r"\_") + "}"
COLORS = {"r10k_it399": "#1b6ca8", "r10j_it499": "#2a9d8f", "c4_r0": "#e76f51", "r10e_it499": "#8d6cab", "d1_r0": "#c9a227", "r10b_it400": "#6c757d"}


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#").replace("^", r"\^{}")


def is_skip(name):
    return "stairs" in name or name == "stress_drop"


# ------------------------------------------------------------------ data
M = {n: json.loads((RES / n / "metrics.json").read_text()) for n in MODELS}
TA = {n: json.loads((RES / n / "torque_attribution.json").read_text()) for n in MODELS}
REAL = {}
for n in MODELS:
    p = RES / n / "real_bench.json"
    if p.exists():
        REAL[n] = json.loads(p.read_text())
from envsuite.factors import FACTORS  # noqa: E402
FAC = {f.name: f for f in FACTORS}
FAC_ORDER = [f.name for f in FACTORS if f.group != "adversarial"]


def gate_rows(n):
    rows = [r for r in M[n]["gate_reasons"] if not r["stairs"] and not r["scenario"].startswith("dash_standing")]
    return rows


def case_text(scn, case):
    def num(tok):  # p2_75 / m0_07 -> number
        sgn = -1 if tok[0] == "m" else 1
        a, b = tok[1:].split("_")
        return sgn * float(a + "." + b)
    try:
        if scn == "cmd_sweep_flat":
            t = re.findall(r"(vx|vy|wz)([pm]\d+_\d+)", case)
            d = {k: num(v) for k, v in t}
            parts = [f"{k} {d[k]:g}" for k in ("vx", "vy", "wz") if d.get(k)]
            return "(" + ", ".join(parts) + ")" if parts else "(stand still)"
        if scn.startswith("terrain_sweep"):
            return f"{num(case[2:]):g}"
        if scn == "stress_payload_mass":
            return f"{num(case.split('mass_')[1]):g} kg"
        if scn == "stress_payload_com":
            t = case.replace("payload_com_", "").split("_")
            xyz = [num(t[i] + "_" + t[i + 1]) for i in (0, 2, 4)]
            return "(" + ", ".join(f"{v:g}" for v in xyz) + ")"
        if scn == "stress_voltage":
            return f"{num(case.split('voltage_')[1]):g}x"
        if scn == "stress_obstacle":
            return f"{num(case.split('obstacle_')[1]):g} m"
    except Exception:
        pass
    return case


SCN_TEXT = {
    "cmd_sweep_flat": ("Flat-ground command sweep", "forward / sideways / turning commands (listed as the commanded vx, vy m/s and yaw rad/s)"),
    "terrain_sweep_flat": ("Straight driving on flat ground", "commanded forward speed in m/s"),
    "terrain_sweep_uneven": ("Straight driving on uneven ground", "commanded forward speed in m/s"),
    "stress_payload_mass": ("10 kg payload on top", "payload mass"),
    "stress_payload_com": ("10 kg payload placed off-centre", "payload position offset (x forward, y left, z up) in m"),
    "stress_voltage": ("Lower battery voltage", "voltage as a fraction of nominal"),
    "stress_obstacle": ("Obstacle on the path", "obstacle height"),
    "stress_kt": ("Weaker motor torque constant", "factor"), "stress_kp": ("Softer leg gains", "factor"),
    "turn_at_speed": ("Turning at speed", ""), "composite_60s": ("60 s mixed drive", ""),
    "stress_slope": ("Slope", ""), "stress_push": ("Sideways push", ""), "stress_friction": ("Slippery ground", ""),
}


def joints_for(n, scn, case):
    t = TA[n].get(scn, {}).get(case)
    if not t:
        return []
    c = Counter()
    for e in t:
        for j in e["joints"]:
            c[j[0].split("_", 1)[1].replace("_joint", "")] += 1
    return [k for k, _ in c.most_common()]


def failure_table(n):
    """list of (scenario title, n cases, cases text, motors text)"""
    g = defaultdict(list)
    for r in gate_rows(n):
        g[(r["kind"], r["scenario"])].append(r["case"])
    out = []
    for (kind, scn), cases in g.items():
        title = SCN_TEXT.get(scn, (scn, ""))[0]
        ct = ", ".join(case_text(scn, c) for c in cases)
        mot = Counter()
        for c in cases:
            for j in joints_for(n, scn, c):
                mot[j] += 1
        motor = ", ".join(f"{k} ({v})" for k, v in mot.most_common()) if "torque" in kind else "-"
        out.append((title, kind, len(cases), ct, motor))
    return out


# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
LAB = {n: n.replace("_", r"\_") for n in MODELS}


def fig_domains():
    doms = ["speed", "tracking", "controllability", "stability", "efficiency", "self_collision", "robustness"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    w = 0.13
    for i, n in enumerate(MODELS):
        ax.bar([k + (i - 2.5) * w for k in range(len(doms))], [M[n]["domains"][d] for d in doms], w, label=n, color=COLORS[n])
    ax.set_xticks(range(len(doms))); ax.set_xticklabels([d.replace("_", "\n") for d in doms]); ax.set_ylim(0, 1.05); ax.set_ylabel("score (0 to 1)")
    ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(); fig.savefig(REP / "figs/domains.pdf"); plt.close(fig)


def fig_tracking():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for n in MODELS:
        flat = json.loads((RES / n / "suite_results.json").read_text())["scenarios"]["terrain_sweep_flat"]["points"]
        pts = {}
        for seed in flat:
            for p in seed:
                pts.setdefault(p["cmd"][0], []).append(p["mean_vx_mps"])
        xs = sorted(pts); axs[0].plot(xs, [sum(pts[x]) / len(pts[x]) for x in xs], "-o", ms=2.5, lw=1.2, color=COLORS[n], label=n)
        yaw = {}
        for p in M[n]["cmd_sweep"]:
            if p["cmd"][0] == 0 and p["cmd"][1] == 0 and p["cmd"][2] > 0:
                yaw.setdefault(p["cmd"][2], []).append(abs(p["mean_wz"]))
        ys = sorted(yaw); axs[1].plot(ys, [sum(yaw[y]) / len(yaw[y]) for y in ys], "-o", ms=2.5, lw=1.2, color=COLORS[n])
    axs[0].plot([0, 3.5], [0, 3.5], "k:", lw=0.8); axs[1].plot([0, 1.5], [0, 1.5], "k:", lw=0.8)
    axs[0].set_xlabel("commanded forward speed (m/s)"); axs[0].set_ylabel("achieved speed (m/s)"); axs[0].set_title("Forward speed, flat ground", fontsize=9)
    axs[1].set_xlabel("commanded turn rate (rad/s)"); axs[1].set_ylabel("achieved turn rate (rad/s)"); axs[1].set_title("Turning on the spot", fontsize=9)
    axs[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(REP / "figs/tracking.pdf"); plt.close(fig)


def fig_heat():
    import numpy as np
    have = [n for n in MODELS if n in REAL]
    if not have:
        return False
    A = np.full((len(FAC_ORDER), len(MODELS)), np.nan)
    for j, n in enumerate(MODELS):
        if n in REAL:
            for i, f in enumerate(FAC_ORDER):
                fr = REAL[n]["sweep"]["factors"].get(f)
                if fr: A[i, j] = fr["margin"]["passed_levels"]
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    im = ax.imshow(A, cmap="RdYlGn", vmin=0, vmax=4, aspect="auto")
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(FAC_ORDER))); ax.set_yticklabels([f.replace("_", " ") for f in FAC_ORDER], fontsize=7.5)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if not np.isnan(A[i, j]): ax.text(j, i, int(A[i, j]), ha="center", va="center", fontsize=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02); cb.set_label("levels passed (of 4)")
    fig.tight_layout(); fig.savefig(REP / "figs/heat.pdf"); plt.close(fig)
    return True


fig_domains(); fig_tracking(); HEAT = fig_heat()

# ------------------------------------------------------------------ training coverage of the sim2real factors
# code: 2 = trained over (almost) the whole benchmark range, 1 = trained over part of it, 0 = not trained
STD, BM, R10E, FULL = "c4_r0", "d1_r0", "r10e_it499", "full"
COV = {  # factor: (c4_r0, d1_r0, r10e, r10b/j/k) as (code, short text)
    "supply_voltage": [(1, "0.85-1.05x")] * 4,
    "torque_constant": [(1, "0.9-1.1x")] * 4,
    "leg_kp": [(1, "0.9-1.1x")] * 3 + [(1, "0.9-1.1x + per-joint 0.88-1.12x")],
    "strength_mismatch": [(0, "no"), (0, "no"), (0, "no"), (1, "per-joint 0.88-1.12x")],
    "joint_friction": [(0, "no"), (1, "0.05-0.8 N.m"), (1, "0.05-0.8 N.m"), (1, "0.05-0.8 N.m")],
    "battery_sag": [(0, "no")] * 4,
    "backlash": [(0, "no")] * 3 + [(1, "to 0.01 rad")],
    "joint_compliance": [(0, "no")] * 3 + [(1, "to 0.001 rad/N.m")],
    "thermal_derating": [(0, "no")] * 3 + [(2, "torque 0.6-1.0x")],
    "cmd_delay_leg": [(0, "no")] * 4, "cmd_delay_wheel": [(0, "no")] * 4,
    "obs_delay": [(0, "no"), (1, "0-20 ms"), (1, "0-20 ms"), (1, "0-20 ms")],
    "cmd_jitter": [(0, "no")] * 4, "frame_drop": [(0, "no")] * 4,
    "action_filter": [(0, "no")] * 3 + [(1, "alpha to 0.4")],
    "control_rate_jitter": [(0, "no")] * 4,
    "gyro_bias": [(0, "no"), (0, "no"), (2, "to 0.04 rad/s"), (2, "to 0.04 rad/s")],
    "gravity_bias": [(0, "no"), (0, "no"), (2, "to 0.04"), (2, "to 0.04")],
    "encoder_offset": [(1, "+-0.015 rad"), (1, "+-0.015 rad"), (2, "+-0.04 rad"), (2, "+-0.04 rad")],
    "encoder_quant": [(0, "no")] * 3 + [(1, "0.003 rad")],
    "air_drag": [(0, "no")] * 3 + [(1, "to 1.0")],
    "trunk_mass_error": [(2, "-7%..+43% payload")] * 4,
    "trunk_com_error": [(2, "+-7 cm (z to 14 cm)")] * 4,
    "cable_drag": [(0, "no")] * 3 + [(1, "to 6 N")],
    "cable_tug": [(0, "no")] * 3 + [(1, "to 4 N")],
    "wheel_slip": [(2, "friction 0.1-1.5")] + [(2, "friction 0.04-1.5")] * 3,
    "rolling_resistance": [(0, "no")] + [(2, "randomised")] * 3,
    "tyre_softness": [(0, "no")] * 4, "sim_timestep": [(0, "no")] * 4, "solver_iterations": [(0, "no")] * 4,
}
COLIDX = {"c4_r0": 0, "d1_r0": 1, "r10e_it499": 2, "r10b_it400": 3, "r10j_it499": 3, "r10k_it399": 3}


def lv(f, n):
    """passed levels of factor f for model n, or None"""
    if n not in REAL:
        return None
    fr = REAL[n]["sweep"]["factors"].get(f)
    return None if fr is None else fr["margin"]["passed_levels"]


def real_summary(n):
    if n not in REAL:
        return None
    sw, g = REAL[n]["sweep"], REAL[n]["gates"]
    pl = [sw["factors"][f]["margin"]["passed_levels"] for f in FAC_ORDER if f in sw["factors"]]
    return dict(baseline=sw["nominal_rate"], failing_nominal=g["baseline"].get("failing_scenarios", []), n=len(pl),
                ok2=sum(1 for v in pl if v >= 2), full=sum(1 for v in pl if v >= 4), weak=g["margin"]["weak_factors"],
                scored=sw.get("scored_scenarios", []), parity=g.get("parity", {}).get("pass"))


# ------------------------------------------------------------------ prose
TRAIN = {
    "c4_r0": dict(
        chain=r"\texttt{rma4\_stability\_2000} $\rightarrow$ \texttt{c1\_selfcoll} (1500 it.) $\rightarrow$ \texttt{c2\_strong} (800 it.) $\rightarrow$ \texttt{c4\_lateral} (1000 it.)",
        text=r"""Starting from an earlier stable walking/driving policy, three stages added safety and agility. Stage 1 added a self-collision sensor with a cost and an early-termination rule, and a
mix of sideways and turning commands. Stage 2 made leg-crossing a hard error: a self-collision penalty (weight 6), a minimum left-right foot separation of 0.28~m rewarded strongly, and the episode ends
if legs cross closer than 0.15~m. Stage 3 tripled the sideways-velocity reward and raised exploration (entropy 0.006). Randomisation was the standard set: friction 0.1--1.5, random pushes up to 1.0~m/s,
payload mass $-7\%$ to $+43\%$ with centre-of-mass offsets up to 7~cm (14~cm high), motor gain/voltage/torque-constant $\pm$10\%, encoder offset $\pm$0.015~rad. It was \emph{not} trained with
observation delay, joint friction, sensor biases, drag, cable forces, backlash, action filtering or thermal derating."""),
    "d1_r0": dict(
        chain=r"\texttt{c4\_lateral} $\rightarrow$ \texttt{d1\_full\_dr} (1500 it.)",
        text=r"""The same recipe as \texttt{c4\_r0}, continued for 1500 iterations with the \emph{full benchmark randomisation} switched on: friction 0.04--1.5, pushes up to 1.2~m/s, joint friction
(0.05--0.8~N$\cdot$m), joint damping $\times$0.5--2, rotor inertia (armature) $\pm$20\%, link mass $\pm$10\%, leg damping gain $\pm$25\%, wheel rolling resistance, wheel radius $\pm$2\%, and an
observation delay of 0--1 control steps (up to 20~ms). Sensor biases, drag, cable forces and the other actuator effects were still not included."""),
    "r10b_it400": dict(
        chain=r"\texttt{c4\_lateral} $\rightarrow$ \texttt{r10a} (300 it.) $\rightarrow$ \texttt{r10b} (400 it.; planned 1800, stopped at 400)",
        text=r"""The first model trained with the complete ``RMA10'' factor set: everything in \texttt{d1\_r0} plus gait rewards (diagonal legs in phase, the two diagonal pairs in opposition, balanced wheel torque) active from
1.2~m/s, a penalty for heading drift on straight commands, a torque-margin penalty (stay below 65\% of available torque), 12\% stairs terrain and 10\% obstacle terrain, gyro and gravity-vector bias up to 0.04,
encoder offset up to 0.04~rad, per-joint strength mismatch ($\pm$12\%), action filtering (up to 0.4), air drag (up to 1.0), cable drag (up to 6~N) and tug (up to 4~N), thermal derating (torque down to 60\%), and encoder
backlash (0.01~rad), compliance and quantisation. It was stopped early, at iteration 400, and used a \emph{weaker} self-collision weight (2 instead of 6) and none of the no-crossing margins of \texttt{d1\_r0}; this is why it is the only model with leg contacts and falls."""),
    "r10e_it499": dict(
        chain=r"\texttt{d1\_full\_dr} $\rightarrow$ \texttt{r10e} (500 it.)",
        text=r"""\texttt{d1\_r0}'s settings (including the strong self-collision and no-crossing rules) continued for 500 iterations with three additions: a heading-drift penalty on straight commands, a torque-margin penalty
(weight 0.5, below 65\% of available torque), and constant sensor biases (gyro, gravity vector, encoder offset up to 0.04). It deliberately did \emph{not} include the actuator and drag realism (drag, cable forces, action filter,
thermal derating, strength mismatch, backlash), and stairs were left out. It was trained to find out which additions help and which hurt."""),
    "r10j_it499": dict(
        chain=r"\texttt{d1\_full\_dr} $\rightarrow$ \texttt{r10e} (500) $\rightarrow$ \texttt{r10f} (500) $\rightarrow$ \texttt{r10h} (600) $\rightarrow$ \texttt{r10j} (500 it.)",
        text=r"""Built step by step on \texttt{r10e}: \texttt{r10f} added the complete realism group (air drag, cable drag and tug, per-joint strength mismatch, action filter, thermal derating, backlash/compliance/quantisation) and a stronger
torque margin (below 60\%, weight 0.8); \texttt{r10h} added a \emph{relative} low-speed tracking penalty (error beyond 4\% of the command at 0.15--1.6~m/s, weight 6), which raised the maximum reliable speed;
\texttt{r10j} added trot-pattern rewards from 1.5~m/s (penalise energy outside the diagonal-trot motion pattern, reward leg swing, weight 2 and 0.5). Stairs were not trained; obstacles (4--10~cm) and rough terrain were."""),
    "r10k_it399": dict(
        chain=r"\texttt{d1\_full\_dr} $\rightarrow$ \texttt{r10e} (500) $\rightarrow$ \texttt{r10f} (500) $\rightarrow$ \texttt{r10h} (600) $\rightarrow$ \texttt{r10j} (500) $\rightarrow$ \texttt{r10k} (400 it.)",
        text=r"""Identical to \texttt{r10j\_it499} except for a much sharper heading-drift penalty (weight 3 instead of 1.5, ten times steeper in the accumulated heading error) and more straight forward commands (25\% of the command
mix instead of 15\%). Every sim2real factor from the full list above was active. Stairs were not trained."""),
}

LIMITS = {
    "r10k_it399": [
        r"Wheel motors exceed 80\% of their available torque for more than 0.1~s when driving fast on uneven ground (commands from 2.75~m/s up), over a 10~cm obstacle, and with an off-centre 10~kg payload (one placement).",
        r"Forward speed falls behind the command at high speed: about 9\% under at a 2.5~m/s command and about 13\% under at 3.0~m/s. It tracks 0.25~m/s as 0.23~m/s (the lowest of the full-factor models together with \texttt{r10e}); the maximum reliable speed (within 10\% error from the lowest command) is only 2.5~m/s.",
        r"Weak response to small turn commands: a 0.5~rad/s turn command gives about 0.15~rad/s; 1.0 and 1.5~rad/s give about 0.82 and 1.3.",
        r"Weakest scenarios: obstacle (score 43/100), slope (53), top-speed sweep (55). Pushes (70) are handled without falls.",
        r"Not modelled in training: timestep, solver iterations, tyre softness, command jitter, frame drop, battery sag, command delay."],
    "r10j_it499": [
        r"Wheel torque exceeds 80\% for more than 0.1~s on uneven ground from a 2.0~m/s command (7 of the speeds tested), over a 10~cm obstacle, and with an off-centre payload (one placement).",
        r"Speed falls behind the command at the top of the range: about 8\% under at 2.5~m/s and 7\% at 3.0~m/s. Highest peak speed among the full-factor models (about 3.06~m/s); maximum reliable speed 3.1~m/s.",
        r"Weak response to small turn commands (0.5~rad/s command gives about 0.11~rad/s; 1.0~rad/s gives 0.69).",
        r"Weakest scenarios: obstacle (54/100), slope (56), top-speed sweep (59), composite 60~s drive (74).",
        r"Not modelled in training: timestep, solver iterations, tyre softness, command jitter, frame drop, battery sag, command delay."],
    "c4_r0": [
        r"Wheel torque breaches are widespread: flat-ground speeds from 2.5~m/s up, uneven-ground speeds from 2.25~m/s up, six turning/forward combinations at low speed, a 10~kg payload on top and seven off-centre payload placements (including a centred one), and a 0.9$\times$ battery voltage.",
        r"It is the fastest model (peak 3.31~m/s on flat ground, but only because it pushes the wheel motors hardest), yet speed still falls short of the command at 2.5--3.0~m/s by up to 5\%.",
        r"Weak response to small turn commands (0.5~rad/s command gives about 0.41~rad/s in the mean, but with large variation between trials).",
        r"Standard randomisation only: no sensor biases, drag, cable forces, backlash, action filter or thermal derating were in its training, so its safety margin to these factors is lower (see the sim2real section).",
        r"Self-collision time 0.4~s in total across the whole suite (all in stair scenes); no leg contacts outside stairs."],
    "r10e_it499": [
        r"Wheel torque exceeds 80\% on uneven ground from a 2.0~m/s command (7 speeds), at a 3.5~m/s flat-ground command, and over a 10~cm obstacle.",
        r"The maximum reliable speed score is zero: its low-speed tracking is not within 10\% (e.g. 0.25~m/s is tracked as 0.22), so the suite's speed measure never starts. Peak speed reaches 3.05~m/s.",
        r"Very weak response to small turn commands: a 0.5~rad/s command gives 0.04~rad/s; turning at speed scores only 62/100.",
        r"No actuator/drag realism in training (drag, cable forces, action filter, thermal derating, strength mismatch, backlash).",
        r"Weakest scenarios: obstacle (48/100), top-speed sweep (56)."],
    "d1_r0": [
        r"Wheel torque exceeds 80\% on flat ground at 3.0--3.5~m/s, on uneven ground from 2.0~m/s (7 speeds), over a 10~cm obstacle, in two off-centre payload placements, and in two low-speed combined forward/turn commands.",
        r"Poor turning: a 1.5~rad/s turn command gives only 0.54~rad/s and 1.0 gives 0.23~rad/s (the weakest of the six); turning at speed scores 64/100 and the 60~s mixed drive 71/100.",
        r"Forward speed under-tracks at the top of the range (about 5\% at 3.0~m/s). Peak speed 3.16~m/s.",
        r"Sensor biases, drag, cable forces, backlash, action filter, thermal derating and strength mismatch were not in its training.",
        r"Weakest scenarios: obstacle (52/100), top-speed sweep (60)."],
    "r10b_it400": [
        r"The only model with falls and leg contacts: 4 falls and 82 leg-contact steps (2.4~s of self-collision) outside the stair scenes. It was stopped at 400 iterations with the weaker self-collision settings, so the legs sometimes cross or touch.",
        r"Wheel torque breaches on uneven ground from 1.75~m/s (8 speeds, the lowest onset of all models), at 3.5~m/s on flat ground, with a 10~kg payload on top and in five off-centre placements, at 0.9$\times$ voltage, and over a 10~cm obstacle.",
        r"Weakest robustness: pushes score 59/100, slippery ground 66, obstacles 31, mixed drive 70.",
        r"Forward speed over-shoots the command at moderate speed (2.0~m/s command gives 2.22~m/s) and the sideways response is weak at the lowest command (0.25~m/s gives 0.13).",
        r"Only 400 iterations of RMA10 training: the sim2real factors were in training but the policy had not converged."],
}

# ------------------------------------------------------------------ LaTeX pieces
def table_main():
    r = [r"\begin{tabular}{@{}l r r r r r r r@{}}\toprule",
         r"Model & Score & Gate & Falls & Leg & Self- & Peak & Max reliable \\",
         r" &  & failures & & contacts & collision & speed & speed \\",
         r" & (0--100) & \footnotesize{(no stairs, no dash)} & \footnotesize{(no stairs)} & \footnotesize{(steps)} & \footnotesize{(s)} & (m/s) & (m/s) \\\midrule"]
    for n in MODELS:
        m = M[n]
        mrs = {0.0: "0", 0.4375: "1.75", 0.625: "2.5", 0.775: "3.1"}.get(round(m["speed_domain"], 4), f"{m['speed_domain'] * 4:.1f}")
        gr = len(gate_rows(n))
        r.append(f"{TT(n)} & {m['score']:.1f} & {gr} & {m['falls_no_stairs']} & {m['leg_no_stairs']} & {m['self_collision_s_no_stairs']:.1f} & {m['peak_speed_mps']:.2f} & {mrs} \\\\")
    r.append(r"\bottomrule\end{tabular}")
    return "\n".join(r)


def lineage_tikz():
    return r"""
\begin{tikzpicture}[node distance=4mm, every node/.style={font=\footnotesize}, box/.style={draw,rounded corners,fill=blue!6,inner sep=3pt,minimum height=6mm}, fin/.style={draw,rounded corners,fill=green!14,thick,inner sep=3pt,minimum height=6mm}, >=stealth, ->]
\node[box] (b) at (0,0) {rma4\_stability\_2000};
\node[box] (c1) at (3.1,0) {c1\_selfcoll};
\node[box] (c2) at (5.7,0) {c2\_strong};
\node[box] (c4) at (8.4,0) {c4\_lateral};
\node[fin] (c4r) at (11.6,0.9) {\textbf{c4\_r0}};
\node[box] (d1) at (11.2,-0.9) {d1\_full\_dr};
\node[fin] (d1r) at (14.3,-0.9) {\textbf{d1\_r0}};
\node[box] (a) at (11.2,2.0) {r10a (300)};
\node[fin] (b4) at (14.3,2.0) {\textbf{r10b\_it400}};
\node[box] (e) at (2.2,-2.3) {r10e (500)};
\node[box] (f) at (4.9,-2.3) {r10f (500)};
\node[box] (h) at (7.6,-2.3) {r10h (600)};
\node[box] (j) at (10.3,-2.3) {r10j (500)};
\node[box] (k) at (13.0,-2.3) {r10k (400)};
\node[fin] (er) at (2.2,-3.4) {\textbf{r10e\_it499}};
\node[fin] (jr) at (10.3,-3.4) {\textbf{r10j\_it499}};
\node[fin] (kr) at (13.0,-3.4) {\textbf{r10k\_it399}};
\draw (b)--(c1); \draw (c1)--(c2); \draw (c2)--(c4); \draw (c4)--(c4r); \draw (c4)--(d1); \draw (d1)--(d1r); \draw (c4)--(a); \draw (a)--(b4);
\draw (d1) to[out=200,in=90] (e); \draw (e)--(f); \draw (f)--(h); \draw (h)--(j); \draw (j)--(k); \draw (e)--(er); \draw (j)--(jr); \draw (k)--(kr);
\end{tikzpicture}"""


def cov_sym(code):
    return {2: r"\cellcolor{green!25}", 1: r"\cellcolor{yellow!30}", 0: r"\cellcolor{red!10}"}[code]


def sim2real_table():
    R = r">{\raggedright\arraybackslash}"
    hdr = r"\begin{longtable}{@{}" + R + "p{2.55cm} " + R + "p{2.35cm} " + R + "p{1.5cm} " + R + "p{1.5cm} " + R + "p{1.5cm} " + R + r"p{2.0cm}@{}}" + "\n"
    hdr += r"\toprule Factor & Benchmark range (4 levels) & \texttt{c4\_r0} & \texttt{d1\_r0} & \texttt{r10e} & \texttt{r10b/j/k} \\\midrule\endhead" + "\n"
    rows = []
    for f in FAC_ORDER:
        fo = FAC[f]; rng = f"{fo.levels[0]:g}--{fo.levels[-1]:g} {esc(fo.unit)}"
        cells = " & ".join(cov_sym(c) + esc(t).replace("+-", r"$\pm$") for c, t in COV[f])
        rows.append(f"{esc(f.replace('_', ' '))} & {rng} & {cells} \\\\")
    return hdr + "\n".join(rows) + "\n" + r"\bottomrule\end{longtable}"


def bench_table():
    if not REAL:
        return r"\emph{(sim2real sweep results were not available when this report was built.)}"
    cols = "l " + "c " * len(MODELS)
    r = [r"\begin{longtable}{@{}p{3.1cm}" + "c" * len(MODELS) + r"@{}}", r"\toprule Factor & " + " & ".join(r"\rotatebox{60}{" + TT(n) + "}" for n in MODELS) + r" \\\midrule\endhead"]
    for f in FAC_ORDER:
        cells = []
        for n in MODELS:
            v = lv(f, n)
            ci = COLIDX[n]; tr = COV[f][ci][0]
            if v is None:
                cells.append("--")
            else:
                col = {0: "red!20", 1: "orange!25", 2: "yellow!25", 3: "green!15", 4: "green!35"}[v]
                cells.append(rf"\cellcolor{{{col}}}{v}" + (r"$^{\ast}$" if (tr == 0 and v >= 2) else ""))
        r.append(esc(f.replace("_", " ")) + " & " + " & ".join(cells) + r" \\")
    r.append(r"\bottomrule\end{longtable}")
    return "\n".join(r)


def per_model_section(n):
    m = M[n]; sec = [rf"\subsection{{{TT(n)}}}"]
    tr = TRAIN[n]
    sec.append(rf"\paragraph{{How it was trained.}} Chain: {tr['chain']}. {tr['text']}")
    d = m["domains"]
    sec.append(rf"""\paragraph{{Scores.}} Suite score \textbf{{{m['score']:.1f}}}/100. Domain scores (0 to 1): speed {d['speed']:.2f}, tracking {d['tracking']:.2f}, controllability {d['controllability']:.2f},
stability {d['stability']:.2f}, efficiency {d['efficiency']:.2f}, self-collision {d['self_collision']:.2f}, robustness {d['robustness']:.2f}.
Falls outside the stair scenes: \textbf{{{m['falls_no_stairs']}}} (including stairs and the unscored drop test: {m['falls_all']}). Leg-contact steps outside stairs: \textbf{{{m['leg_no_stairs']}}};
self-collision time outside stairs: {m['self_collision_s_no_stairs']:.1f}~s; trunk contacts: {m['trunk_contact_trials']}. Highest instantaneous forward speed: \textbf{{{m['peak_speed_mps']:.2f}~m/s}}
(fine top-speed sweep: {m['top_speed_fine_peak']:.2f}~m/s).""")
    ft = failure_table(n)
    if ft:
        sec.append(rf"\paragraph{{Gate failures ({len(gate_rows(n))}, stairs and dash not counted).}} The gate fails when a motor stays above 80\% of the torque it can deliver for more than 0.1~s (or the robot falls, touches itself, etc.). The cases that failed:")
        sec.append(r"\begin{center}\small\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.6cm} p{0.7cm} >{\raggedright\arraybackslash}p{6.0cm} >{\raggedright\arraybackslash}p{3.2cm}@{}}\toprule Scenario & \# & Failing cases & Motor(s) over the limit (cases) \\\midrule")
        for title, kind, k, ct, motor in ft:
            kind_s = "torque" if "torque" in kind else esc(kind)
            sec.append(rf"{esc(title)} & {k} & {esc(ct)} & {esc(motor)} \\")
        sec.append(r"\bottomrule\end{tabular}\end{center}")
        tot = Counter()
        for title, kind, k, ct, motor in ft:
            if motor != "-":
                for part in motor.split(", "):
                    mm = re.match(r"(\w+) \((\d+)\)", part)
                    if mm: tot[mm.group(1)] += int(mm.group(2))
        if tot:
            sec.append(r"\noindent\emph{Why:} the evaluator measures the torque each motor is asked for against what that motor can deliver at its current speed. " +
                       "Motors involved overall: " + ", ".join(f"{k} ({v})" for k, v in tot.most_common()) +
                       r". The wheel motors dominate: at higher speed their available torque falls (a motor delivers less as it spins faster), and bumps, a payload or low battery voltage then push the demand past 80\%.")
    else:
        sec.append(r"\paragraph{Gate failures.} None outside the stair and dash scenes.")
    rs = real_summary(n)
    if rs:
        sec.append(rf"""\paragraph{{Sim2real benchmark.}} Success with no disturbance: {rs['baseline'] * 100:.0f}\% (needs 90\%);
passes the first two levels of {rs['ok2']} of {rs['n']} factors (needs all), and all four levels of {rs['full']}.
Factors not reaching two levels: {esc(', '.join(f.replace('_', ' ') for f in rs['weak'])) if rs['weak'] else 'none'}.""")
    else:
        sec.append(r"\paragraph{Sim2real benchmark.} Results pending.")
    sec.append(r"\paragraph{Limitations (excluding stairs, the 100~m dash and trot).}\begin{itemize}[leftmargin=*,itemsep=1pt]")
    for l in LIMITS[n]:
        sec.append(r"\item " + l)
    sec.append(r"\end{itemize}")
    return "\n".join(sec)


def summary_findings():
    return r"""
\begin{itemize}[leftmargin=*,itemsep=2pt]
\item \textbf{None of the six passes the official gate.} The gate is a pass/fail check, and every model has at least six cases (outside stairs and the dash) where a motor, almost always a wheel motor, is asked for more than 80\% of the torque it can deliver for longer than 0.1~s.
\item \textbf{Best with every modelled sim2real factor trained:} \texttt{r10k\_it399} (fewest gate failures: 6, no falls, no leg contacts) and \texttt{r10j\_it499} (higher score and speed, 9 failures).
\item \textbf{Highest raw score and speed:} \texttt{c4\_r0} (68.6, 3.31~m/s peak), but with 29 gate failures and without most sim2real training.
\item \textbf{Only model with falls and leg contacts:} \texttt{r10b\_it400} (stopped early, weaker self-collision settings).
\item \textbf{Common limits:} wheel torque at speed on uneven ground, over obstacles and with payloads; speed under-tracking above 2.5~m/s; weak response to small turn commands.
\item \textbf{Stairs were not trained} and are excluded everywhere in this report; so are the 100~m dash scenes.
\end{itemize}"""


TEX = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{booktabs,longtable,array,xcolor,colortbl,graphicx,enumitem,float,amssymb,pifont,tikz,rotating,fancyhdr,caption}
\usepackage[hidelinks]{hyperref}
\usepackage{titlesec}
\titleformat{\section}{\Large\bfseries\color{blue!45!black}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\large\bfseries\color{blue!35!black}}{\thesubsection}{0.6em}{}
\pagestyle{fancy}\fancyhf{}\fancyfoot[C]{\thepage}\fancyhead[L]{\small RMA locomotion policies}\renewcommand{\headrulewidth}{0.2pt}
\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}
\newcommand{\rotatebox@}[2]{#2}
\begin{document}
\begin{titlepage}\centering\vspace*{3cm}
{\Huge\bfseries Wheeled-legged quadruped robot\\[4pt] Six RMA locomotion policies}\\[1.2cm]
{\Large Performance, evaluation, sim2real readiness and training}\\[2cm]
\begin{tabular}{rl}
Models & \texttt{r10k\_it399}, \texttt{r10j\_it499}, \texttt{c4\_r0}, \texttt{r10e\_it499}, \texttt{d1\_r0}, \texttt{r10b\_it400}\\
Evaluator & official \texttt{envsuite} v1.2.2 (suite and sim2real benchmark)\\
Robot & wheeled-legged quadruped, 4 legs with wheels, 16 actuated joints, 22.9~kg\\
Training hardware & one RTX 5050 Laptop GPU (8~GB)\\
\end{tabular}\\[2cm]
\parbox{0.8\textwidth}{\small\textbf{Scope.} Stair climbing was not trained and stair scenes are left out of all counts. The 100~m dash scenes and the trotting gait are not discussed. All numbers come from the files in \texttt{results/}.}
\end{titlepage}
\tableofcontents\newpage

\section{Summary}
@@MAINTABLE@@
\captionof{table}{Key results. \emph{Gate failures}: official gate reasons outside the stair and dash scenes. \emph{Falls} and \emph{leg contacts}: outside stair scenes. \emph{Peak speed}: highest instantaneous forward speed in any non-stair scene. \emph{Max reliable speed}: the suite's measure (highest command held within 10\% error, starting from the lowest command).}
@@FINDINGS@@
\begin{figure}[H]\centering\includegraphics[width=0.95\textwidth]{figs/domains.pdf}\caption{The suite's seven domain scores (higher is better).}\end{figure}

\section{How the models were evaluated}
All numbers come from the official evaluation suite \texttt{envsuite} (v1.2.2), a CPU MuJoCo simulation with the robot's real motor limits, observation history and fall rules. Commands are limited to 3.5~m/s forward.
Each scenario is run with several random seeds. The scenarios used here (in plain words):
\begin{itemize}[leftmargin=*,itemsep=1pt]
\item \textbf{Command sweep (flat):} forward, sideways and turning commands held for several seconds.
\item \textbf{Terrain sweeps (flat, uneven):} straight driving at forward commands from 0.25 to 3.5~m/s in steps of 0.25.
\item \textbf{Top-speed sweep, turning at speed, 60~s mixed drive.}
\item \textbf{Stress tests:} 10~kg payload (also off-centre), lower battery voltage, weaker motor torque constant, softer leg gains, command and observation delay, slippery ground, sideways pushes, rolling resistance, a 10~cm obstacle, a slope. (A stair test and a cliff-drop test are also in the suite; stairs are excluded here and the drop is unscored.)
\end{itemize}
\paragraph{Score.} Each scenario gets 0 to 100 from how close the robot's speeds are to the commands, the distance made, the energy used, a penalty for falls and a penalty for legs touching each other. The suite score is the average over all scored scenarios.
The suite also gives seven \emph{domain} scores between 0 and 1 (speed, tracking, controllability, stability, efficiency, self-collision, robustness).
\paragraph{Gate.} A separate pass/fail check. It fails if, at a gate point, the robot falls, any part touches itself or the trunk touches the ground, it tilts 70$^\circ$ or more, a simulation value becomes invalid, or any motor is above 80\% of its \emph{available} torque for more than 0.1~s. Available torque falls as a motor spins faster, so wheels at speed have little spare. \emph{Gate failures} in this report count each failing case separately, outside the stair scenes and the dash scenes.
\paragraph{Falls, leg contacts, self-collision.} A \emph{fall} is a tilt beyond the limit or the body too close to the ground. \emph{Leg contacts} are simulation steps where two legs touch each other (a reason for the score penalty). \emph{Self-collision time} is the time the self-collision sensor reports contact.
\paragraph{Speeds.} \emph{Peak speed} is the highest instantaneous forward speed seen in any non-stair scenario. \emph{Max reliable speed} is the suite's stricter measure: the highest command the robot holds within 10\% error, with every lower command also within 10\%; it is lower because the check starts at 0.25~m/s.
\paragraph{Sim2real benchmark (\texttt{envsuite real}).} Runs 30 realism factors (motors, delays, sensors, drag, contact, simulator settings), each at four increasing levels, in six scenarios (flat cruise, ripples, a push, 10~cm rough ground, 10~cm steps, 15$^\circ$ slopes). A level passes if at least 90\% of the runs succeed (survive and make at least half the commanded progress). The benchmark asks for two passed levels per factor and 90\% success with no factor applied.

\section{How the models were trained}
\paragraph{Method.} All six use \emph{RMA} (Rapid Motor Adaptation) with reinforcement learning (PPO, rsl\_rl) in the mjlab simulator on the GPU. Phase 1 trains a policy with extra (privileged) information about the robot and terrain; phase 2 trains an adaptation module that infers that information from the last 25 steps of what the robot can sense. The final policy is blind: it uses only the gyro, the gravity direction, joint encoders, its own previous actions and the velocity command. A gait prior (a periodic diagonal-trot pattern) is blended in at high commanded speeds. The policy runs at 50~Hz and exports to one TorchScript file.
\paragraph{Settings.} 2048 parallel robots, 24 steps per iteration, adaptive learning rate starting at $1.5\times10^{-4}$ (or $3\times10^{-4}$ for the earliest stages), entropy 0.003 to 0.006, speed curriculum that raises the commanded speed only when tracking is good. Phase 2: 300 iterations with 512 robots. One phase-1 iteration took about 2~s; a stage took 12 to 45~minutes.
\begin{figure}[H]\centering\resizebox{\textwidth}{!}{@@LINEAGE@@}\caption{Training lineage. Blue: training stages (iterations in brackets); green: released models (after phase 2 and export).}\end{figure}
@@TRAINSECS@@

\section{Sim2real: what was trained and how the policies do}
The table shows, for each of the 30 benchmark factors, what each training family covered: green = most of the benchmark range, yellow = part of it, red = not trained. (\texttt{r10b/j/k} share the same settings.)
@@S2RTABLE@@
@@S2RRESULT@@

\section{Per-model results}
@@MODELSECS@@

\section{Comparison and recommendations}
\begin{figure}[H]\centering\includegraphics[width=0.98\textwidth]{figs/tracking.pdf}\caption{Left: commanded versus achieved forward speed on flat ground. Right: commanded versus achieved turn rate when turning on the spot. Dotted line = perfect tracking.}\end{figure}
\begin{itemize}[leftmargin=*,itemsep=2pt]
\item \textbf{Use \texttt{r10k\_it399}} when the aim is the fewest gate failures with every modelled sim2real factor trained. Accept lower top speed (maximum reliable speed 2.5~m/s).
\item \textbf{Use \texttt{r10j\_it499}} for the same sim2real coverage with more speed (maximum reliable speed 3.1~m/s), at the cost of more torque breaches on uneven ground.
\item \textbf{\texttt{c4\_r0}} has the highest raw score but the most gate failures; use it only to compare against.
\item \textbf{\texttt{r10e\_it499}} and \textbf{\texttt{d1\_r0}} are intermediate steps; \texttt{d1\_r0}'s turning is poor.
\item \textbf{Avoid \texttt{r10b\_it400}}: it has falls and leg contacts.
\end{itemize}
\paragraph{Biggest open issue.} Wheel-motor torque at speed. A torque cap or a torque-aware speed command (limiting the commanded speed on rough ground or with a payload) would remove most remaining gate failures without retraining.

\section{Reproducing everything}
See the repository \texttt{README.md}. In short: \texttt{bash recipes/<model>.sh} retrains a model (last stage only, or \texttt{full} for the whole chain); \texttt{bash tools/evaluate.sh} re-scores it; \texttt{python tools/live\_viewer.py} drives it by keyboard.
Training is stochastic, so a retrained model will score a few points differently.
\end{document}
"""


def s2r_result():
    if not REAL:
        return r"\paragraph{Benchmark results.} Not available when this report was built."
    out = []
    out.append(r"\subsection{Benchmark result per factor}")
    out.append("Number = levels passed out of 4 (0 = fails even the mildest level, 2 = meets the benchmark's requirement, 4 = passes the whole range). $^{\\ast}$ = passes at least two levels although the factor was \\emph{not} in training.")
    if HEAT:
        out.append(r"\begin{figure}[H]\centering\includegraphics[width=0.85\textwidth]{figs/heat.pdf}\caption{Levels passed per factor (of 4).}\end{figure}")
    out.append(bench_table())
    out.append(r"\subsection{Overall benchmark outcome}")
    out.append(r"\begin{center}\small\begin{tabular}{@{}l c c c c l@{}}\toprule Model & No-disturbance success & Factors with $\geq$2 levels & Factors with all 4 & Scenarios failing at nominal & Numeric parity check \\\midrule")
    for n in MODELS:
        rs = real_summary(n)
        if rs:
            out.append(f"{TT(n)} & {rs['baseline'] * 100:.0f}\\% & {rs['ok2']}/{rs['n']} & {rs['full']} & {esc(', '.join(rs['failing_nominal']) or 'none')} & {'pass' if rs['parity'] else 'not met'} \\\\")
        else:
            out.append(f"{TT(n)} & -- & -- & -- & -- & -- \\\\")
    out.append(r"\bottomrule\end{tabular}\end{center}")
    have = [n for n in MODELS if n in REAL]
    pm = [n for n in have if REAL[n]["gates"]["margin"]["pass"]]
    pb = [n for n in have if REAL[n]["gates"]["baseline"]["pass"]]
    pp = [n for n in have if REAL[n]["gates"].get("parity", {}).get("pass")]
    po = [n for n in have if REAL[n]["gates"]["overall"]]
    L = lambda ns: ", ".join(TT(n) for n in ns) if ns else "none"
    out.append(r"The benchmark has three requirements: (1) at least 90\% success with no disturbance in all six scenarios, (2) at least two passed levels for every factor, (3) float32 and float64 versions of the network give the same actions (within $10^{-3}$). "
               rf"Requirement 2 is met by: {L(pm)}. Requirement 3 is met by: {L(pp)}. Requirement 1 is met by: {L(pb)}. All three (overall pass): {L(po)}. "
               r"Requirement 1 is where every model falls short: the three scenarios that fail with no disturbance are 10~cm rough ground, 10~cm steps (a stair-like obstacle, which was not trained) and 15$^\circ$ slopes, so the no-disturbance success is at most 50\% and the other columns of this section are measured on the three scenarios the policy does pass (flat cruise, ripples, a push).")
    # not trained but passes
    lines = []
    for n in MODELS:
        if n in REAL:
            ci = COLIDX[n]
            items = []
            for f in FAC_ORDER:
                v = lv(f, n)
                if v is not None and v >= 2 and COV[f][ci][0] == 0:
                    items.append(f"{f.replace('_', ' ')} ({v} of 4)")
            lines.append(rf"\item {TT(n)}: " + (esc("; ".join(items)) if items else "none"))
    out.append(r"\paragraph{Passed without being trained for it.} Factors where the policy passes at least two levels although the factor was not randomised in its training:")
    out.append(r"\begin{itemize}[leftmargin=*,itemsep=1pt]" + "\n".join(lines) + r"\end{itemize}")
    return "\n".join(out)


def build():
    tex = TEX
    tex = tex.replace("@@MAINTABLE@@", r"\begin{center}\small" + table_main() + r"\end{center}")
    tex = tex.replace("@@FINDINGS@@", summary_findings())
    tex = tex.replace("@@LINEAGE@@", lineage_tikz())
    tex = tex.replace("@@TRAINSECS@@", "")
    tex = tex.replace("@@S2RTABLE@@", r"{\footnotesize " + sim2real_table() + "}")
    tex = tex.replace("@@S2RRESULT@@", s2r_result())
    tex = tex.replace("@@MODELSECS@@", "\n\n".join(per_model_section(n) for n in MODELS))
    tex = tex.replace(r"\newcommand{\rotatebox@}[2]{#2}", "")
    (REP / "report.tex").write_text(tex)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=REP, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:]); sys.exit(1)
    print("report/report.pdf built")


if __name__ == "__main__":
    build()
