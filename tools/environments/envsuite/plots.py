"""The ten standard per-run plots of suite v1.2 (benchmark section 2).

Needs matplotlib (``pip install dhav-envsuite[plots]``). Each step log
(``logs/<scenario>_s<seed>.npz``) gives one folder of PNGs; trials are drawn
end to end on a common time axis with trial boundaries marked.

    envsuite plot results/logs/stress_push_s0.npz --out results/plots
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PLOTS = ("01_forward_velocity", "02_roll_pitch", "03_support_margin", "04_torque_ratio_heatmap",
         "05_wheel_slip", "06_wheel_contact_force", "07_power_cot", "08_reward_terms",
         "09_leg_joint_positions", "10_velocity_estimation_error")
G = 9.81


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_log(npz: Path, out_dir: Path) -> list[str]:
    from .contract import WHEEL_MASK
    from .steplog import load_npz
    plt = _plt()
    a, meta = load_npz(npz)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = float(meta.get("policy_dt", 0.02))
    n = len(a["t"])
    tt = np.arange(n) * dt
    ti = a["trial_index"]
    bounds = tt[np.nonzero(np.diff(ti))[0] + 1] if n else []
    title = f"{meta.get('env_id')} seed {meta.get('seed')}"
    files = []

    def fig(name, rows=1):
        f, ax = plt.subplots(rows, 1, figsize=(11, 3.2 * rows), squeeze=False)
        for x in ax[:, 0]:
            for b in bounds:
                x.axvline(b, color="0.85", lw=0.6)
            x.set_xlabel("time (s, trials end to end)")
        f.suptitle(f"{title}: {name[3:].replace('_', ' ')}")
        return f, ax[:, 0]

    def save(f, name):
        p = out_dir / f"{name}.png"
        f.tight_layout()
        f.savefig(p, dpi=90)
        plt.close(f)
        files.append(str(p))

    vx = a["true_lin_vel_b"][:, 0]
    f, (ax,) = fig(PLOTS[0])
    ax.plot(tt, a["cmd"][:, 0], label="commanded", lw=1)
    ax.plot(tt, vx, label="true", lw=0.8)
    if "est_lin_vel" in a:
        ax.plot(tt, a["est_lin_vel"][:, 0], label="estimated", lw=0.8)
    ax.set_ylabel("vx (m/s)")
    ax.legend(loc="upper right")
    save(f, PLOTS[0])

    f, (ax,) = fig(PLOTS[1])
    rpy = np.degrees(a["true_rpy"])
    ax.plot(tt, rpy[:, 0], label="roll")
    ax.plot(tt, rpy[:, 1], label="pitch")
    for s in (70, -70):
        ax.axhline(s, color="r", ls="--", lw=1)
    ax.set_ylabel("deg")
    ax.legend(loc="upper right")
    save(f, PLOTS[1])

    f, (ax,) = fig(PLOTS[2])
    ax.plot(tt, a["support_margin"])
    ax.axhline(0, color="r", ls="--", lw=1)
    ax.set_ylabel("COM margin inside support polygon (m)")
    save(f, PLOTS[2])

    f, (ax,) = fig(PLOTS[3])
    im = ax.imshow(a["tau_ratio"].T, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="magma",
                   extent=[0, n * dt, -0.5, a["tau_ratio"].shape[1] - 0.5], interpolation="nearest")
    ax.set_yticks(range(len(meta["joint_names"])))
    ax.set_yticklabels(meta["joint_names"], fontsize=6)
    f.colorbar(im, ax=ax, label="|tau| / available torque")
    save(f, PLOTS[3])

    f, (ax,) = fig(PLOTS[4])
    for i, w in enumerate(meta["wheel_names"]):
        ax.plot(tt, a["wheel_slip"][:, i], label=w, lw=0.7)
    ax.set_ylabel("slip (m/s)")
    ax.legend(loc="upper right")
    save(f, PLOTS[4])

    f, (ax,) = fig(PLOTS[5])
    for i, w in enumerate(meta["wheel_names"]):
        ax.plot(tt, a["wheel_contact_force"][:, i, 0], label=w, lw=0.7)
    ax.set_ylabel("normal force (N)")
    ax.legend(loc="upper right")
    save(f, PLOTS[5])

    f, (ax1, ax2) = fig(PLOTS[6], 2)
    ax1.plot(tt, a["power_total"])
    ax1.set_ylabel("sum |tau qdot| (W)")
    pos = a["base_pos"]
    dd = np.concatenate([[0], np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)])
    dd[np.concatenate([[False], np.diff(ti) != 0])] = 0.0
    md = np.cumsum(a["mass"] * dd)
    e = np.zeros(n)
    for k in np.unique(ti):  # energy_cum restarts per trial
        sel = ti == k
        e[sel] = a["energy_cum"][sel]
    ecum = np.cumsum(np.concatenate([[0], np.clip(np.diff(e), 0, None)]))
    with np.errstate(divide="ignore", invalid="ignore"):
        cot = np.where(md > 1.0, ecum / (G * md), np.nan)
    ax2.plot(tt, cot)
    ax2.set_ylabel("cumulative CoT  E/(m g d)")
    save(f, PLOTS[6])

    f, (ax,) = fig(PLOTS[7])
    rk = sorted(k for k in a if k.startswith("reward/"))
    if rk:
        vals = np.vstack([a[k] for k in rk])
        pos_v, neg_v = np.clip(vals, 0, None), np.clip(vals, None, 0)
        ax.stackplot(tt, pos_v, labels=[k[7:] for k in rk], lw=0)
        ax.stackplot(tt, neg_v, lw=0)
        ax.legend(loc="upper left", fontsize=5, ncol=4)
    ax.set_ylabel("weighted reward per step")
    save(f, PLOTS[7])

    f, (ax,) = fig(PLOTS[8])
    leg = [j for j, w in enumerate(WHEEL_MASK) if not w]
    rng = meta.get("joint_range") or [None] * len(meta["joint_names"])
    for j in leg:
        ln, = ax.plot(tt, a["true_q"][:, j], lw=0.7, label=meta["joint_names"][j])
        if rng[j] is not None:
            for v in rng[j]:
                ax.axhline(v, color=ln.get_color(), ls=":", lw=0.5)
    ax.set_ylabel("rad (limits dotted when known)")
    ax.legend(loc="upper right", fontsize=5, ncol=3)
    save(f, PLOTS[8])

    f, (ax1, ax2) = fig(PLOTS[9], 2)
    if "est_lin_vel" in a:
        err = np.linalg.norm(a["est_lin_vel"][:, :2] - a["true_lin_vel_b"][:, :2], axis=1)
        ax1.scatter(np.abs(vx), err, s=1)
        ax2.scatter(np.max(np.abs(a["wheel_slip"]), axis=1), err, s=1)
        ax1.set_xlabel("speed (m/s)")
        ax2.set_xlabel("max wheel slip (m/s)")
    else:
        for x in (ax1, ax2):
            x.text(0.5, 0.5, "not computable: " + meta["not_computable"]["est_lin_vel"],
                   ha="center", va="center", transform=x.transAxes)
    ax1.set_ylabel("|v_est - v_true| (m/s)")
    save(f, PLOTS[9])
    return files


def plot_run(out: Path, res: dict, which: str = "first") -> dict:
    out = Path(out)
    done = {}
    for paths in (res.get("step_logs") or {}).values():
        for p in (paths[:1] if which == "first" else paths):
            src = out / p
            if src.is_file():
                d = out / "plots" / Path(p).stem
                done[Path(p).stem] = [str(Path(x).relative_to(out)) for x in plot_log(src, d)]
    return done
