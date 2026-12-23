"""Figures for D16-D20: tests, communication captures, project setup, exclusions, borderline trees."""

from __future__ import annotations

import pathlib

import numpy as np
from matplotlib.patches import Patch

from style import (
    C_ACCENT,
    C_ALT,
    C_FAIL,
    C_MODEL,
    C_NEUTRAL,
    C_OK,
    C_REAL,
    C_RIG,
    C_WARN,
    barlabels,
    finish,
    plt,
    save,
    source_note,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- D16


def d16_suite_sizes():
    suites = [
        ("`xfarm/tests/`", 36, 315, False),
        ("`ops_kit/hil/tests/`", 34, 313, True),
        ("`GPU_Runner/tests/`", 13, 164, False),
        ("`environments/tests/`", 15, 144, False),
        ("`xfarm-cli/tests/`", 9, 143, False),
        ("`sim2real-bench/tests/`", 14, 137, False),
        ("`isaac-policy-bench/tests/`", 8, 96, False),
        ("`claude-supervisor-router/tests/`", 2, 82, False),
        ("`GPU_Runner/legacy/`", 2, 66, False),
        ("`benchmarks/site/test/` (Node)", 3, 13, False),
        ("`stage2-policy/tests/`", 4, 12, False),
        ("`dark/scripts/tests/`", 1, 7, False),
        ("`hybrid_gait/tests/`", 2, 6, False),
        ("`sim2real_bench/test_s2r_*.py`", 2, 6, False),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ys = np.arange(len(suites))[::-1]
    cols = [C_OK if s[3] else C_NEUTRAL for s in suites]
    bars = ax.barh(ys, [s[2] for s in suites], color=cols, height=0.62)
    barlabels(ax, bars)
    for y, s in zip(ys, suites):
        ax.text(6, y, f"{s[1]} files", va="center", fontsize=7, color="white")
    ax.set_yticks(ys, [s[0] for s in suites], fontsize=7.4)
    ax.set_xlabel("`def test_` functions")
    ax.set_xlim(0, 370)
    ax.legend(handles=[Patch(color=C_OK, label="actually executed (326 of 328 pass)"),
                       Patch(color=C_NEUTRAL, label="collected or claimed only")], loc="lower right")
    ax.set_title("D16  1,491 Python test functions across 142 files \u2014 one suite has been run")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Counted with `rg -c '^\\s*(async\\s+)?def test_'`; \u201ccollected\u201d adds parametrize expansion. The two failures in "
        "`ops_kit/hil` both come from the uncommitted 20 ms command-to-motor floor, not from a code fault. "
        "Nothing in any suite runs physics against the robot, Pi timing, torque-duration or actor size.",
    )
    save(fig, "d16_suite_sizes.png")


def d16_wheel_fixtures():
    fixtures = [
        ("`test_v122.py`\nno-load 45 kept", 45.0, C_FAIL),
        ("`HW_VELOCITY_RADS`\nwheel cap 40.0", 40.0, C_FAIL),
        ("`test_v122.py`\nfree spin 40.0 vs 35.9", 35.9, C_WARN),
        ("`sim2real-bench` v1.2.3\n`test_plant.py`", 34.0, C_OK),
        ("`test_s2r_plant.py`", 34.0, C_OK),
        ("`test_envelope.py`\nderate 34 \u00d7 0.85", 28.9, C_OK),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ys = np.arange(len(fixtures))[::-1]
    bars = ax.barh(ys, [f[1] for f in fixtures], color=[f[2] for f in fixtures], height=0.6)
    barlabels(ax, bars, fmt="{:.0f} rad/s")
    ax.axvspan(33, 35, color=C_ALT, alpha=0.3)
    ax.text(34, len(fixtures) - 0.25, "D01: real max\n33\u201335 rad/s", ha="center", fontsize=7.5, color=C_ALT)
    ax.set_yticks(ys, [f[0] for f in fixtures], fontsize=7.6)
    ax.set_xlabel("wheel no-load speed the test fixture asserts (rad/s)")
    ax.set_xlim(0, 54)
    ax.set_title("D16  The regression fixtures do not agree on how fast the wheel turns")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "The leg fixtures are consistent everywhere: 13.834 N\u00b7m at 20 rad/s, knee 27.668 N\u00b7m at 10 rad/s, plateaus "
        "38.71 / 77.42 N\u00b7m, zero torque at 24.3349 / 12.1674 rad/s, droop 16.76 N\u00b7m at 19 rad/s. Only the wheel row "
        "drifts. Check which suite produced a speed before you compare it with another.",
    )
    save(fig, "d16_wheel_fixtures.png")


def d16_growth():
    env = [23, 33, 84, 64, 157, 116, 164, 165, 177, 83, 182, 139]
    xf = [27, 39, 51, 69, 97, 110, 115, 144, 167, 202, 207, 218, 237, 250, 271]
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    ax.plot(range(len(env)), env, "o-", color=C_ACCENT, lw=1.6, ms=4, label="`environments`, as claimed in chat")
    ax.plot(range(len(xf)), xf, "o-", color=C_REAL, lw=1.6, ms=4, label="`xfarm`, as claimed in chat")
    ax.axhline(244, color=C_ACCENT, ls="--", lw=1.2)
    ax.text(len(xf) - 0.2, 248, "`environments` now: 244 collected", ha="right", fontsize=7.5, color=C_ACCENT)
    ax.axhline(342, color=C_REAL, ls="--", lw=1.2)
    ax.text(len(xf) - 0.2, 346, "`xfarm` now: 342 collected", ha="right", fontsize=7.5, color=C_REAL)
    ax.annotate(
        "counts fall as well as rise \u2014 the chat numbers\ncome from different machines with different\nextras installed, so they are not a series",
        (6, 60),
        fontsize=7.8,
        color="#444",
    )
    ax.set_xlabel("successive mentions in the conversation log (page order)")
    ax.set_ylabel("tests reported passing")
    ax.set_ylim(0, 380)
    ax.legend(loc="upper left")
    ax.set_title("D16  Chat-claimed test counts are not a measurement series")
    finish(ax, grid_axis="y")
    source_note(
        fig,
        "Only `ops_kit/hil` was actually executed for this audit (328 collected, 326 pass). `environments/.venv` "
        "collects 244 in 0.57 s with 3 skipped; `xfarm/.venv` collects 341 of 342 with 1 deselected. Everything else "
        "has no project venv and was not collected.",
    )
    save(fig, "d16_growth.png")


def d16_latency_test():
    parts = [("REAL  compute", 5.0, C_REAL), ("REAL  Pi I/O", 1.0, C_ALT), ("MODEL  CAN write", 2.0, C_MODEL),
             ("MODEL  wait for 5 ms motor frame", 2.0, C_WARN), ("RIG  applied", 0.0, C_RIG)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    left = 0
    for name, v, col in parts:
        ax.barh(0, v, left=left, height=0.5, color=col, label=f"{name}  {v:.1f} ms")
        if v:
            ax.text(left + v / 2, 0, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white")
        left += v
    ax.barh(-0.75, 24.0, height=0.3, color=C_RIG, alpha=0.4, hatch="//", edgecolor=C_RIG)
    ax.text(12, -0.75, "RIG Ethernet + Mac 24.0 ms: measured, NOT applied", ha="center", va="center", fontsize=7.6, color=C_RIG)
    ax.text(left + 0.4, 0, f"applied median {left:.1f} ms", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 27)
    ax.set_ylim(-1.3, 0.8)
    ax.set_yticks([])
    ax.set_xlabel("latency (ms)")
    ax.legend(loc="upper right", fontsize=7.2)
    ax.set_title("`--delay-from pi`: the rig is held out")
    finish(ax, grid_axis="x")

    modes = [("`pi`", False), ("`fixed`", False), ("`rtt`", True)]
    ys = np.arange(len(modes))[::-1]
    for y, (name, reached) in zip(ys, modes):
        ax2.barh(y, 24 if reached else 0.001, height=0.5, color=C_RIG if reached else C_OK)
        ax2.text(0.6, y, "RIG REACHED THE SIMULATED ROBOT (24 ms)" if reached else "no RIG reached the robot (asserted)",
                 va="center", fontsize=7.6, color="white" if reached else "#333")
    ax2.set_yticks(ys, [m[0] for m in modes])
    ax2.set_xlim(0, 27)
    ax2.set_xlabel("RIG latency applied (ms)")
    ax2.set_title("What each delay mode does")
    finish(ax2, grid_axis="x")

    fig.suptitle("D16  `test_latency_breakdown.py` \u2014 synthetic inputs, not a measurement", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "The test feeds fixed replies: 5 ms compute, 6 ms Pi dwell, 30 ms round trip. It proves only that `pi` and "
        "`fixed` keep the rig out of the loop, and that `rtt` must print \u201cRIG LATENCY REACHED THE SIMULATED ROBOT\u201d. "
        "No number here came from hardware.",
    )
    save(fig, "d16_latency_test.png")


# --------------------------------------------------------------------------- D17


def d17_buckets():
    buckets = [
        ("`eval_leaderboard`", 28, 1, True),
        ("`hardware_plant`", 20, 2, True),
        ("`repo_access_ops`", 17, 0, True),
        ("`excluded_noise`", 15, 1, False),
        ("`excluded_training`", 7, 0, False),
        ("`deploy_contract`", 5, 2, True),
        ("`pi_runtime`", 3, 3, True),
        ("`docs_report_submission`", 3, 0, True),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    ys = np.arange(len(buckets))[::-1]
    for y, (name, mp1, thread, kept) in zip(ys, buckets):
        base = C_REAL if kept else C_FAIL
        ax.barh(y, mp1, height=0.6, color=base, label="`#xterra_mp1`" if y == ys[0] else None)
        ax.barh(y, thread, left=mp1, height=0.6, color=base, alpha=0.45, label="`IIT_5709` thread" if y == ys[0] else None)
        ax.text(mp1 + thread + 0.4, y, f"{mp1 + thread}", va="center", fontsize=8, color="#333")
    ax.set_yticks(ys, [b[0] for b in buckets], fontsize=8)
    ax.set_xlabel("messages (107 total: 84 kept, 23 dropped)")
    ax.set_xlim(0, 35)
    ax.legend(loc="lower right")
    ax.set_title("D17  Aerofreak's Discord posts by bucket \u2014 red buckets were dropped, and they hold rules")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`_aerofreak_extract/`, built from `aerofreak_all_2026-12-05.pdf`. Rules hide in the dropped buckets: cite "
        "sources (1 Nov), ablations including failed runs (6 Nov), logs as TensorBoard or PDF and "
        "`mean_action_std` < 0.3 (30 Nov) are all in `excluded_training`; the 23 Nov confirmation that the posted "
        "curve is the one used in eval is in `excluded_noise`.",
    )
    save(fig, "d17_buckets.png")


def d17_whatsapp():
    folders = [
        ("`hil_bench_results/`", 355, 3582, "D06"),
        ("`media/`", 153, 94, "D14"),
        ("`eval_runs_pulsar/`", 41, 19, "D05"),
        ("`final_v3_nontrain/`", 20, 256, "D04"),
        ("`docs/`", 17, 23, "D11"),
        ("`organizer_kit/`", 8.9, 85, "D13"),
        ("`eval_analysis/`", 2.6, 84, "D05"),
        ("`pi_bench/`", 1.8, 41, "D07"),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ys = np.arange(len(folders))[::-1]
    bars = ax.barh(ys, [f[1] for f in folders], color=C_REAL, height=0.6)
    barlabels(ax, bars, fmt="{:.0f} MB")
    for y, f in zip(ys, folders):
        ax.text(4, y, f"owned by {f[3]}", va="center", fontsize=7.2, color="white")
    ax.set_yticks(ys, [f[0] for f in folders], fontsize=7.6)
    ax.set_xlabel("size on disk (MB)   \u2014 600 MB, 4,186 files in total")
    ax.set_xlim(0, 440)
    ax.set_title("Nothing in the WhatsApp extract is owned by D17 itself")
    finish(ax, grid_axis="x")

    kinds = [("jpg", 78), ("zip", 17), ("mp4", 16), ("pdf", 12), ("md", 8), ("webp", 3)]
    b2 = ax2.bar([k[0] for k in kinds], [k[1] for k in kinds], color=C_ACCENT, width=0.55)
    barlabels(ax2, b2)
    ax2.set_ylabel("attachments (134)")
    ax2.set_ylim(0, 95)
    ax2.set_title("`_chat.txt`: 1,083 messages, 9 people, 33 days")
    finish(ax2)

    fig.suptitle("D17  The WhatsApp capture is a delivery mechanism, not a division", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "`MANIFEST.json` lists 129 included and 50 excluded files, but 4 `pi_bench` zips (552,030 B) and 2 Aerofreak "
        "copies are in neither list, and the RARL folder it calls \u201c~202 MB\u201d is 268 MB on disk.",
    )
    save(fig, "d17_whatsapp.png")


def d17_convlog():
    days = [
        ("3 Nov", 74, 125, 170),
        ("4 Nov", 116, 156, 215),
        ("5 Nov", 5, 5, 8),
        ("14 Nov", 1, 1, 2),
        ("20 Nov", 31, 23, 47),
        ("21 Nov", 7, 7, 7),
        ("22 Nov", 15, 16, 24),
        ("30 Nov", 2, 0, 1),
        ("2 Dec", 2, 2, 2),
        ("5 Dec", 3, 3, 10),
        ("6 Dec", 1, 1, 1),
    ]
    x = np.arange(len(days))
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.bar(x, [d[1] for d in days], 0.6, color=C_NEUTRAL, alpha=0.4, label="pages of the export")
    ax.bar(x - 0.16, [d[2] for d in days], 0.3, color=C_REAL, label="messages from Parth")
    ax.bar(x + 0.16, [d[3] for d in days], 0.3, color=C_ACCENT, label="messages from the assistant")
    ax.set_xticks(x, [d[0] for d in days], fontsize=7.6)
    ax.set_ylabel("count")
    ax.legend(loc="upper right")
    ax.set_title("D17  `xTerra_full_conversation_log.pdf`: 826 messages over 253 pages, almost all in two days")
    finish(ax)
    source_note(
        fig,
        "This is a Parth-to-assistant log, not a team chat. It still contains 2 unredacted Kaggle API-token strings "
        "(pp. 81, 175) alongside its 93 `[redacted]` markers, plus Doc links, Discord URLs and IP addresses, so it "
        "must not leave the team.",
    )
    save(fig, "d17_convlog.png")


# --------------------------------------------------------------------------- D18


def d18_version_matrix():
    stacks = ["organiser", "uv locks\n(farm)", "deep / him", "JAX-MJX", "MJX 4.x", "Isaac", "Pi 4B"]
    rows = {
        "Python": ["3.12.13", "3.13.15", "3.12", "3.12", "3.12", "3.11", "3.14.8"],
        "torch": ["2.13.0", "2.15.0", "2.13.0", "2.15.0", "2.14.1", "2.7.0", "2.15.0"],
        "mujoco": ["3.10.0", "3.10.0", "3.10.0", "3.17.0", "4.0.1", "3.10.0", "4.1.0"],
        "numpy": ["2.4.6", "2.4.6", "2.4.6", "2.5.4", "2.5.4", "1.26.0", "2.5.5"],
        "warp-lang": ["1.15.0", "1.19.0", "1.15.0", "1.18.0", "\u2014", "\u2014", "\u2014"],
    }
    keys = list(rows)
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    for r, key in enumerate(keys):
        y = len(keys) - 1 - r
        ref = rows[key][0]
        for c, val in enumerate(rows[key]):
            if val == "\u2014":
                col, txt_col = "#f1f2f4", "#999"
            elif val == ref:
                col, txt_col = "#cfe3ea", "#14343f"
            else:
                col, txt_col = "#f6d7c4", "#7a3c10"
            ax.add_patch(plt.Rectangle((c - 0.47, y - 0.42), 0.94, 0.84, facecolor=col, edgecolor="white", lw=1.2))
            ax.text(c, y, val, ha="center", va="center", fontsize=8, color=txt_col)
    ax.set_xlim(-0.6, len(stacks) - 0.4)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xticks(range(len(stacks)), stacks, fontsize=8)
    ax.set_yticks(range(len(keys)), keys[::-1], fontsize=8.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("D18  There is no single environment \u2014 blue matches the organiser, orange does not")
    source_note(
        fig,
        "Only MuJoCo 3.10.0 matches the evaluator. The sharpest conflicts: `warp-lang` 1.15.0 (organiser) against "
        "1.19.0 (every free `uv` resolve), and a Pi running Python 3.14.8, which is outside every `<3.14` pin in the "
        "project. TorchScript written by 2.13\u20132.15 has never been verified against Isaac's 2.7.0.",
    )
    save(fig, "d18_version_matrix.png")


def d18_manifest_inventory():
    kinds = [
        ("`pyproject.toml`", 96, 11),
        ("`requirements*.txt`", 44, 16),
        ("`uv.lock`", 19, 6),
        ("`*.example.yaml` / `.json`", 20, 8),
        ("`*.sbatch`", 135, 119),
    ]
    x = np.arange(len(kinds))
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    b1 = ax.bar(x - 0.19, [k[1] for k in kinds], 0.36, color=C_NEUTRAL, alpha=0.6, label="files on disk")
    b2 = ax.bar(x + 0.19, [k[2] for k in kinds], 0.36, color=C_REAL, label="distinct by content hash")
    barlabels(ax, b1)
    barlabels(ax, b2)
    ax.set_xticks(x, [k[0] for k in kinds], fontsize=8)
    ax.set_ylabel("count")
    ax.set_ylim(0, 165)
    ax.legend(loc="upper left")
    ax.set_title("D18  Most manifests are copies: 96 `pyproject.toml` files, 11 distinct")
    finish(ax)
    source_note(
        fig,
        "73 of the 96 `pyproject.toml` files are the same `xterra_loco` manifest (57 of them under "
        "`GPU_Runner/release-src`). Nothing in the workspace uses `setup.cfg`, `environment.yml`, `Pipfile`, "
        "`Dockerfile` or a team `Makefile`. The root `requirements.txt` pins a MuJoCo Playground stack that no live "
        "project imports.",
    )
    save(fig, "d18_manifest_inventory.png")


def d18_envsuite_pins():
    pins = [
        ("xfarm 0.1.0", "v1.0.0", "`b134ea9`", False),
        ("xfarm 0.2.0", "v1.1.0", "`162c39f` (sandbox)", True),
        ("xfarm 0.2.1", "v1.1.0", "`6518bfe`", True),
        ("xfarm 0.3.0", "v1.2.0", "`c55f6b8`", False),
        ("xfarm 0.3.1", "v1.2.1", "`dcc234d` \u2192 `bd8a903`", True),
        ("xfarm 2.0.0", "v1.2.2", "`6f6b09a`", False),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    ys = np.arange(len(pins))[::-1]
    for y, (ver, tag, commit, moved) in zip(ys, pins):
        ax.barh(y, 1, color=C_FAIL if moved else C_OK, height=0.66)
        ax.text(0.02, y, f"{ver}   pins   {tag}", va="center", fontsize=8, color="white")
        ax.text(1.04, y, f"{commit}{'   \u2190 tag was re-pointed' if moved else ''}", va="center", fontsize=7.6,
                color=C_FAIL if moved else "#444")
    ax.set_xlim(0, 2.9)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title("D18  Three of six envsuite pins point at a tag that later moved")
    finish(ax, grid_axis="x")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    source_note(
        fig,
        "`v1.2.2` was pinned before it existed. `v1.2.1-1` (`1d2963c`) was a Kaggle backup. The committed "
        "`xfarm/uv.lock` is stale \u2014 it predates the `matplotlib` dev extra added on 8 Nov \u2014 so `uv sync --locked` "
        "would refuse it; the working copy is three revisions ahead.",
    )
    save(fig, "d18_envsuite_pins.png")


# --------------------------------------------------------------------------- D19


def d19_coverage():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [0.8, 1.45]})
    matched, unmatched = 1938 - 1286, 1286
    m_mb, u_mb = 8737 - 5669.5, 5669.5
    labels = ["weight files\n1,938", "size\n8,737 MB"]
    m_pct = [100 * matched / 1938, 100 * m_mb / 8737]
    u_pct = [100 - m_pct[0], 100 - m_pct[1]]
    ax.bar(labels, m_pct, 0.46, color=C_OK, label="matched by a D19 pattern")
    ax.bar(labels, u_pct, 0.46, bottom=m_pct, color=C_FAIL, label="matched by nothing")
    for i, (mv, uv, mtxt, utxt) in enumerate(zip(m_pct, u_pct, [f"{matched}", f"{m_mb:,.0f} MB"],
                                                 [f"{unmatched}", f"{u_mb:,.0f} MB"])):
        ax.text(i, mv / 2, f"{mtxt}\n{mv:.0f} %", ha="center", va="center", fontsize=8.5, color="white")
        ax.text(i, mv + uv / 2, f"{utxt}\n{uv:.0f} %", ha="center", va="center", fontsize=8.5, color="white")
    ax.set_ylabel("share of all weight files (%)")
    ax.set_ylim(0, 128)
    ax.legend(loc="upper center", fontsize=7.4)
    ax.set_title("Two thirds of the weights match nothing", fontsize=9.5)
    finish(ax)

    unmatched_by = [
        ("`GPU_Runner/results/`", 3774.4, 724),
        ("`GPU_Runner/release-src/`", 1095.4, 266),
        ("`dark-horse/r2, r6, r8, lc5`", 105.0, 49),
        ("`hybrid_gait/runs/`", 88.1, 60),
        ("`xfarm` outside `train/`", 82.4, 22),
        ("`sim2real-policy` warmstarts, models", 81.1, 18),
        ("`emin_job-/results`", 51.2, 10),
    ]
    ys = np.arange(len(unmatched_by))[::-1]
    ax2.barh(ys, [u[1] for u in unmatched_by], color=C_FAIL, height=0.46)
    for y, u in zip(ys, unmatched_by):
        ax2.text(22, y + 0.38, f"{u[0]}", va="bottom", fontsize=7.6, color="#333")
        ax2.text(u[1] * 1.12, y, f"{u[1]:,.0f} MB  \u00b7  {u[2]} `.pt`", va="center", fontsize=7.4, color="#444")
    ax2.set_yticks([])
    ax2.set_xscale("log")
    ax2.set_xlim(20, 30000)
    ax2.set_ylim(-0.7, len(unmatched_by) - 0.1)
    ax2.set_xlabel("size (MB, log scale)")
    ax2.set_title("Where those 1,286 unmatched weights live", fontsize=9.5)
    finish(ax2, grid_axis="x")
    ax2.spines["left"].set_visible(False)

    fig.suptitle("D19  The exclusion list is both too narrow and too wide", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "Workspace totals: 1,938 weight files, 8,737 MB (1,924 `.pt`, 6 `.pth`, 8 `.onnx`), excluding `.git`, "
        "`__pycache__` and `.DS_Store`. Nothing was run. Note that `*/submission/*.pt` matches the shipped policy, "
        "which must still ship \u2014 only its description is excluded.",
    )
    save(fig, "d19_coverage.png")


def d19_growth():
    stages = [
        ("explicit entries only\n(without `.git`, without the 1.3 GB zip)", 427.5, 2632),
        ("+ one-level globs\n(`*/train/`, `*/checkpoints/`, ...)", 1933.3, 2915),
        ("+ any-depth globs\n(`**/train/`, `**/checkpoints/`, ...)", 4804.0, 5592),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    ys = np.arange(len(stages))[::-1]
    bars = ax.barh(ys, [s[1] for s in stages], color=[C_REAL, C_WARN, C_FAIL], height=0.58)
    barlabels(ax, bars, fmt="{:,.0f} MB")
    for y, s in zip(ys, stages):
        ax.text(60, y, f"{s[2]:,} files", va="center", fontsize=7.6, color="white")
    ax.set_yticks(ys, [s[0] for s in stages], fontsize=7.6)
    ax.set_xlabel("size excluded (MB)")
    ax.set_xlim(0, 6000)
    ax.set_title("D19  How much the exclusion sweeps up, depending on how the globs are read")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "The reading changes the answer by more than 10x, which is why D19 is a record of exclusions rather than "
        "content. The baseline run's `train/` and `out/train/` are byte-identical at 538 MB each, so the any-depth "
        "figure double-counts that pair.",
    )
    save(fig, "d19_growth.png")


# --------------------------------------------------------------------------- D20


def d20_ownership():
    trees = {
        "`xfarm/` package\n64 files": [("D09", 29), ("D19", 19), ("D04", 10), ("D08", 5), ("D13", 1)],
        "`deep_arch/`\n874 files": [("D19", 459 + 26), ("D16", 201), ("D04", 68), ("D09", 67), ("D03", 45), ("D08", 8)],
        "`xfarm-cli/`\n17 modules": [("D09", 6), ("D07", 4), ("D19", 3), ("D04", 2), ("D13", 2)],
        "`GPU_Runner/jobs/`\n302 cards": [("D19", 241), ("D04", 41 + 6 + 4), ("D13", 3), ("D09", 7)],
    }
    owner_col = {"D03": C_ALT, "D04": C_ACCENT, "D07": C_WARN, "D08": C_MODEL, "D09": C_REAL, "D13": C_RIG, "D16": C_OK, "D19": C_NEUTRAL}
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    ys = np.arange(len(trees))[::-1]
    for y, (name, parts) in zip(ys, trees.items()):
        total = sum(p[1] for p in parts)
        left = 0
        for owner, v in parts:
            frac = 100 * v / total
            ax.barh(y, frac, left=left, height=0.55, color=owner_col[owner], edgecolor="white", lw=1.0)
            if frac > 7:
                ax.text(left + frac / 2, y, f"{owner}\n{v}", ha="center", va="center", fontsize=7.4, color="white")
            left += frac
    ax.set_yticks(ys, list(trees), fontsize=8)
    ax.set_xlabel("share of the tree (%)")
    ax.set_xlim(0, 100)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in sorted(owner_col.items())], ncol=8, loc="lower center",
              bbox_to_anchor=(0.5, -0.38), fontsize=7.6)
    ax.set_title("D20  No borderline tree can be routed whole \u2014 ownership comes from what the code does")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Eleven routings in `names.txt` fail this check. Homes come from the import graph, the job cards and file "
        "hashes, not from the repository name. The `GPU_Runner` eval-side cards are `test` 41, `eval` 6, `render` 4 "
        "and `ship` 3; its `paramfarm/` set (58 files) belongs to an unrelated project and is dropped.",
    )
    save(fig, "d20_ownership.png")


def d20_pi_bench():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
    pols = ["policy_A\n`1158f90c`", "policy_B\n`6d71eb45`"]
    compute = [17.97, 10.19]
    wake = [0.006, 0.002]
    x = np.arange(2)
    ax.bar(x, compute, 0.45, color=C_REAL, label="REAL  policy compute")
    ax.bar(x, wake, 0.45, bottom=compute, color=C_ALT, label="REAL  Pi wake-up")
    ax.bar(x, [0, 0], 0.45, bottom=np.array(compute) + np.array(wake), color=C_MODEL, label="MODEL  0 (offline bench)")
    ax.bar(x, [0, 0], 0.45, color=C_RIG, label="RIG  0 (offline bench)")
    for xi, (c, w) in enumerate(zip(compute, wake)):
        ax.text(xi, (c + w) / 2, f"{c + w:.2f} ms\napplied\nmean", ha="center", va="center", fontsize=8,
                color="white", fontweight="bold")
    ax.hlines([26.16, 17.90], x - 0.27, x + 0.27, color="#333", lw=1.6, label="compute p99")
    ax.hlines([32.42, 22.97], x - 0.27, x + 0.27, color=C_NEUTRAL, lw=1.4, label="compute max")
    for xi, (p99, mx) in enumerate(zip([26.16, 17.90], [32.42, 22.97])):
        ax.text(xi + 0.31, p99, f"p99 {p99:.2f}", va="center", fontsize=7.4, color="#333")
        ax.text(xi + 0.31, mx, f"max {mx:.2f}", va="center", fontsize=7.4, color=C_NEUTRAL)
    ax.axhline(20, color=C_RIG, ls="--", lw=1.3)
    ax.text(-0.62, 20.5, "20 ms policy step", fontsize=8, color=C_RIG)
    ax.set_xticks(x, pols)
    ax.set_xlim(-0.65, 1.85)
    ax.set_ylabel("latency (ms)")
    ax.set_ylim(0, 46)
    ax.legend(loc="upper center", fontsize=6.8, ncol=2)
    ax.set_title("Pi 4B, 50 Hz paced, 1 thread", fontsize=9.5)
    finish(ax)

    b = ax2.bar(pols, [847, 21], color=[C_FAIL, C_OK], width=0.45)
    barlabels(ax2, b)
    ax2.set_ylabel("deadline misses out of 6,000 ticks")
    ax2.set_ylim(0, 1150)
    ax2.text(1, 300, "same policy, rebuilt:\nmax |diff| 3.34e\u22126,\n0 steps over 1e\u22124", ha="center", fontsize=8, color="#444")
    ax2.set_title("All the misses are Pi compute", fontsize=9.5)
    finish(ax2)

    fig.suptitle("D20  `policy_pi_bench2`: the rebuild that bought back 8 ms a tick", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "REAL only: the bench is offline, so it has no RIG part and none reached a robot, and the robot's MODEL parts "
        "(CAN write, motor frame, controller) are not included and remain assumptions. The board was quiet during "
        "the run, so the real robot will be slower than this. `policy_A` is the F13f `gear_composite` of 2 Dec, no "
        "longer the shipped policy.",
    )
    save(fig, "d20_pi_bench.png")


def d20_trees():
    trees = [
        ("`GPU_Runner/`", 29208, "7.4 GB", "split"),
        ("`pulsar-design/`", 3792, "267.6 MB", "split"),
        ("`xfarm/`", 3718, "2.7 GB", "split"),
        ("`deep_arch/`", 885, "23.9 MB", "split"),
        ("conv `hybrid_gait`", 613, "135.0 MB", "split"),
        ("conv `sim2real-policy`", 285, "106.9 MB", "split"),
        ("conv `sim2real-bench`", 83, "3.5 MB", "whole"),
        ("`xfarm-cli/`", 51, "220.6 KB", "split"),
        ("`policy_pi_bench2/*.pt`", 2, "17.3 MB", "whole"),
        ("`ops_kit/rewards/`", 2, "25.7 KB", "split"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ys = np.arange(len(trees))[::-1]
    cols = [C_FAIL if t[3] == "split" else C_OK for t in trees]
    ax.barh(ys, [t[1] for t in trees], color=cols, height=0.6)
    for y, t in zip(ys, trees):
        ax.text(t[1] * 1.3, y, f"{t[1]:,} files  \u00b7  {t[2]}", va="center", fontsize=7.4, color="#333")
    ax.set_yticks(ys, [t[0] for t in trees], fontsize=7.8)
    ax.set_xscale("log")
    ax.set_xlim(1, 6e5)
    ax.set_xlabel("files in the tree (log scale)")
    ax.legend(handles=[Patch(color=C_FAIL, label="must be split across divisions"),
                       Patch(color=C_OK, label="routes whole")], loc="lower right")
    ax.set_title("D20  The ten borderline trees, and the two that survive a single routing")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Sizes exclude `.git` (`GPU_Runner` carries another 4.6 GB of it). `sim2real-bench` is the only large tree "
        "that routes whole, to D04, because it touches training only through interfaces. `policy_pi_bench2` stays in "
        "D07 because its weights are bench inputs with pinned hashes, not training output.",
    )
    save(fig, "d20_trees.png")


if __name__ == "__main__":
    d16_suite_sizes()
    d16_wheel_fixtures()
    d16_growth()
    d16_latency_test()
    d17_buckets()
    d17_whatsapp()
    d17_convlog()
    d18_version_matrix()
    d18_manifest_inventory()
    d18_envsuite_pins()
    d19_coverage()
    d19_growth()
    d20_trees()
    d20_ownership()
    d20_pi_bench()
