"""Figures for D11-D15: reports, design docs, organiser rules, media, research notes."""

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


# --------------------------------------------------------------------------- D11


def d11_catalogue():
    reports = [
        # (label, day-of-year offset from 1 Nov, pages, status)
        ("1  Overleaf paper (current draft)", 35, 0, "current"),
        ("2  End-term technical report", 30, 24, "superseded"),
        ("3  Pulsar report", 33, 24, "absorbed"),
        ("4  Round-C speed diagnostic", 22, 48, "superseded"),
        ("5  MK_42 on the Pi 4 (HIL)", 33, 7, "in force"),
        ("6  Deepak one-month report", 33, 26, "superseded"),
        ("7  PIPELINE_ANALYSIS", 9, 11, "historical"),
        ("8  DIAGNOSIS_AND_REDESIGN", 35, 6, "in force"),
        ("9  Six RMA policies", 11, 14, "historical"),
        ("10 Aux-PPO v2 estimator", 3, 8, "historical"),
        ("12 Review-meet notes", 23, 3, "partly superseded"),
        ("13 End-term guidelines (organiser)", 28, 6, "organiser"),
        ("14 XTERRA report template", 33, 20, "placeholder"),
        ("16 Go1 mock-PS report", -1, 8, "not DHAV"),
    ]
    colours = {
        "current": C_OK,
        "in force": C_REAL,
        "superseded": C_FAIL,
        "historical": C_NEUTRAL,
        "absorbed": C_ACCENT,
        "organiser": C_MODEL,
        "partly superseded": C_WARN,
        "placeholder": "#b9bcc2",
        "not DHAV": "#b9bcc2",
    }
    def when(day: int) -> str:
        if day < 0:
            return "30 Oct"
        return f"{day} Nov" if day <= 30 else f"{day - 30} Dec"

    reports = sorted(reports, key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ys = np.arange(len(reports))[::-1]
    for y, (label, day, pages, status) in zip(ys, reports):
        ax.barh(y, pages, height=0.62, color=colours[status])
        ax.text(pages + 0.8, y, f"{pages} pp  \u00b7  {when(day)}  \u00b7  {status}", va="center", fontsize=7.2, color="#444")
    ax.set_yticks(ys, [r[0] for r in reports], fontsize=7.6)
    ax.set_xlabel("pages")
    ax.set_xlim(0, 86)
    ax.legend(
        handles=[Patch(color=colours[s], label=s) for s in ("current", "in force", "superseded", "historical", "absorbed", "organiser")],
        ncol=3,
        loc="lower right",
        fontsize=7.2,
    )
    ax.set_title("D11  Eighteen reports, one of which you should submit")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "The current draft is `overleaf_paper/` (source only, not built, two figures missing), so it shows 0 pages. "
        "Reports 11, 15, 17 and 18 have no page count and are omitted. Everything written before 3 Dec quotes a "
        "superseded wheel-speed ceiling.",
    )
    save(fig, "d11_catalogue.png")


def d11_speed_claims():
    claims = [
        ("#2 end-term report\npeak", 9.80, C_FAIL),
        ("overleaf abstract P1\n(5 falls, 6 self-contacts)", 9.13, C_FAIL),
        ("#6 Deepak\n`gear_composite`", 9.40, C_FAIL),
        ("#3 Pulsar\n30 Nov board", 9.18, C_FAIL),
        ("overleaf abstract P2\n(clean)", 7.28, C_WARN),
        ("#4 Round-C\npeak", 6.74, C_WARN),
        ("v1.2.2 free-wheel\nceiling", 3.44, C_NEUTRAL),
        ("#4 rolling ceiling\n(`crr` 0.58 N\u00b7m)", 3.08, C_NEUTRAL),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ys = np.arange(len(claims))[::-1]
    bars = ax.barh(ys, [c[1] for c in claims], color=[c[2] for c in claims], height=0.6)
    barlabels(ax, bars, fmt="{:.2f} m/s")
    ax.axvspan(2.84, 3.01, color=C_ALT, alpha=0.25)
    ax.text(2.925, len(claims) - 0.2, "what the real wheel can do\n2.84\u20133.01 m/s (33\u201335 rad/s)", ha="center", fontsize=7.8, color=C_ALT)
    ax.set_yticks(ys, [c[0] for c in claims], fontsize=7.6)
    ax.set_xlabel("reported speed (m/s)")
    ax.set_xlim(0, 11.5)
    ax.set_title("D11  Headline speeds in the reports against the wheel they would have to turn")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "All simulation figures; no report in D11 contains a real-robot measurement. The 9.13 and 9.18 m/s runs both "
        "fell and self-collided, each of which is an automatic fail. Quote none of these without the correction.",
    )
    save(fig, "d11_speed_claims.png")


def d11_latency_claims():
    rows = [
        ("#4 Round-C card\n\u201cCortex-A76 ~7.97 ms\u201d", 7.97, "Mac M4 x10, wrong core (Pi 4B is A72)", C_FAIL),
        ("`dark/submission` card\n\u201c~3\u20135 ms on Pi 4\u201d", 5.0, "no source, no split", C_FAIL),
        ("#2 report\n\u201cbeta6 3.8 ms p99\u201d", 3.8, "host lump, not REAL", C_FAIL),
        ("#5 `v23_s0` bench", 3.95, "REAL compute, MODEL 0, RIG 0", C_OK),
        ("PI_OS_BUDGET `MODEL_A`", 7.17, "REAL compute + prep; viewer load inside", C_WARN),
        ("App. H finalist A", 6.51, "REAL compute; applied 12.3 ms total", C_OK),
        ("#5 MK_42 with daemons", 75.62, "REAL compute; 3.8x over budget", C_OK),
        ("#5 MK_42 live HIL", 73.1, "REAL ~73 + RIG ~10: RIG REACHED THE ROBOT", C_RIG),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ys = np.arange(len(rows))[::-1]
    bars = ax.barh(ys, [r[1] for r in rows], color=[r[3] for r in rows], height=0.6)
    for y, r in zip(ys, rows):
        ax.text(r[1] + 1.6, y, r[2], va="center", fontsize=7.2, color="#444")
    ax.axvline(20, color="#111", ls="--", lw=1.2)
    ax.text(20.4, len(rows) - 0.35, "20 ms policy step", fontsize=8)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=7.6)
    ax.set_xlabel("quoted latency (ms)")
    ax.set_xlim(0, 125)
    ax.set_title("D11  Latency in the reports: what each number is actually measuring")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Green = a clean REAL compute measurement with MODEL 0 and RIG 0. Red = not a Pi measurement at all. "
        "The MK_42 live HIL run is the one case where RIG time reached the simulated robot (73.1 ms applied against "
        "83 ms wall, so RIG ~10 ms): it must be rerun before it is scored, though its compute verdict stands.",
    )
    save(fig, "d11_latency_claims.png")


# --------------------------------------------------------------------------- D12


def d12_knowledge_sections():
    sections = [
        ("How to read, TOC", 6, 41),
        ("1 Project and timeline", 42, 87),
        ("2 HIL and RPi 4B", 88, 214),
        ("3 Training", 215, 354),
        ("4 xfarm, farms, scoring", 355, 422),
        ("5 envsuite, benchmarks, dark", 423, 451),
        ("6 GPU_Runner", 452, 483),
        ("7 Reward breakdown", 484, 559),
        ("8 Checks and correlation", 560, 599),
        ("9 Sim-to-real benches", 600, 649),
        ("10 Results", 650, 747),
        ("11 Assumptions (20 rows)", 748, 775),
        ("12 Hardware limits, max speed", 776, 821),
        ("13 Organiser rules", 822, 877),
        ("14 Gaps and conflicts (9 rows)", 878, 908),
        ("15 Appendix index", 909, 940),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ys = np.arange(len(sections))[::-1]
    sizes = [hi - lo for _, lo, hi in sections]
    cols = [C_REAL if s < 60 else (C_ACCENT if s < 100 else C_MODEL) for s in sizes]
    for y, (name, lo, hi), col in zip(ys, sections, cols):
        ax.barh(y, hi - lo, left=lo, height=0.62, color=col)
        ax.text(hi + 8, y, f"{hi - lo} lines", va="center", fontsize=7.2, color="#444")
    ax.set_yticks(ys, [s[0] for s in sections], fontsize=7.6)
    ax.set_xlabel("line number in `DHAV-Hy_project_knowledge.md`  (body ends at 940; appendices A\u2013W run to 10,440)")
    ax.set_xlim(0, 1130)
    ax.set_title("D12  Where to look in the 10,440-line knowledge file")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "Compiled 5 Dec. Claims are tagged `[measured]` `[code]` `[computed]` `[assumed]` `[organiser]`. Appendices "
        "A\u2013W are sanitised copies of other documents; 0 token patterns and 0 Drive links remain. The file's own claim "
        "that it was built from \u201cchat plus Mac plus Discord\u201d is wrong \u2014 \u00a714.1 says the chat was not readable.",
    )
    save(fig, "d12_knowledge_sections.png")


def d12_doc_bytes():
    docs = [
        ("`pulsar-design/reports/`", 12_126_329),
        ("`DHAV-Hy_project_knowledge.md`", 661_527),
        ("`pulsar-design/` root docs", 360_220),
        ("`pulsar-design/stages/`", 290_460),
        ("`story.md`", 122_522),
        ("`fast_aux/docs/`", 104_779),
        ("`ops_kit/docs/`", 56_290),
        ("`GPU_Runner/docs/`", 53_596),
        ("`xfarm-cli/docs/`", 46_481),
        ("`dark-horse/docs/`", 41_011),
        ("`stage2-policy/docs/`", 40_967),
        ("`xfarm/docs/`", 31_967),
        ("`pulsar-design/reference/`", 26_273),
        ("`summary.md`", 22_755),
        ("other root notes + `dark/docs/`", 10_098 + 10_022 + 12_855 + 3_916 + 13_960 + 10_925 + 3_460),
    ]
    total = sum(d[1] for d in docs)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ys = np.arange(len(docs))[::-1]
    cols = [C_MODEL if "pulsar" in d[0] else C_REAL for d in docs]
    bars = ax.barh(ys, [d[1] / 1e6 for d in docs], color=cols, height=0.62)
    barlabels(ax, bars, fmt="{:.2f} MB")
    ax.set_yticks(ys, [d[0] for d in docs], fontsize=7.4)
    ax.set_xscale("log")
    ax.set_xlim(0.003, 40)
    ax.set_xlabel("size (MB, log scale)")
    ax.set_title(f"D12  117 design documents, {total/1e6:.1f} MB \u2014 and 86 % of the bytes are one folder")
    ax.legend(handles=[Patch(color=C_MODEL, label="`pulsar-design/` (a design line, not the shipped policy)"),
                       Patch(color=C_REAL, label="everything else")], loc="lower right")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`pulsar-design/reports/` is 8.34 MB of JSON plus 2.57 MB of HTML. Pulsar stops at 30 Nov with S4 untrained, "
        "so none of it describes the shipped `final.pt`. No document in D12 records a physical-robot result.",
    )
    save(fig, "d12_doc_bytes.png")


# --------------------------------------------------------------------------- D13


def d13_scoring():
    parts = [("real robot, 100 m", 60, C_REAL), ("simulation", 25, C_ACCENT), ("report", 10, C_ALT), ("novelty", 5, C_MODEL)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    wedges, _ = ax.pie([p[1] for p in parts], colors=[p[2] for p in parts], startangle=90,
                       wedgeprops=dict(width=0.42, edgecolor="white", lw=1.5))
    ax.legend(wedges, [f"{p[0]}  \u2014 {p[1]} %" for p in parts], loc="center", fontsize=8, frameon=False)
    ax.set_title("How the challenge is scored")

    gaps = [
        ("`final.pt` is TorchScript", "4 Nov"),
        ("`deploy.yaml` max speed = trained speed", "4 Nov"),
        ("Pi 4B, 20 ms step", "18 Nov"),
        ("leg torque\u2013speed curve", "21 Nov"),
        ("wheel max speed 33\u201335 rad/s", "3 Dec"),
        ("numeric `vx_max`", "never"),
        ("Pi RAM", "never"),
        ("policy size cap", "never"),
        ("wheel motor model", "never"),
        ("braking curve used in eval", "never"),
        ("stopping distance, self-collision margin", "never"),
        ("observation document", "never"),
    ]
    ys = np.arange(len(gaps))[::-1]
    cols = [C_OK if g[1] != "never" else C_FAIL for g in gaps]
    ax2.barh(ys, [1] * len(gaps), color=cols, height=0.62, alpha=0.85)
    for y, g in zip(ys, gaps):
        ax2.text(0.02, y, g[0], va="center", fontsize=7.6, color="white")
        ax2.text(1.03, y, g[1], va="center", fontsize=7.6, color=C_OK if g[1] != "never" else C_FAIL)
    ax2.set_xlim(0, 1.35)
    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.set_title("What the brief left out, and whether it was ever answered")
    finish(ax2, grid_axis="x")
    for s in ("left", "bottom"):
        ax2.spines[s].set_visible(False)

    fig.suptitle("D13  The rules as written, and the six questions that were never answered", fontsize=10.5, fontweight="bold", y=1.03)
    source_note(
        fig,
        "Brief: `xTerra Robotics.pdf` (7 pp, 29 Oct). Later rulings come from the raw Aerofreak Discord capture, not "
        "from `KEY_FACTS.md`, which has one wrong line and drops several rules. The guidelines list four score rows "
        "but call them \u201cthree components\u201d.",
    )
    save(fig, "d13_scoring.png")


def d13_rulings():
    rulings = [
        (1, "fork, `Mehul0x` access; ~1M-param actor OK", "repo"),
        (4, "TorchScript required; `deploy.yaml` max speed; stairs out", "contract"),
        (6, "ablations must include failed runs", "report"),
        (9, "hide personal info", "report"),
        (10, "one fall or one self-collision = fail; kp derate at limits", "hardware"),
        (11, "ZIP naming `<teamcode>_<companyname>`", "submission"),
        (16, "hand-switched or gated nets OK  (NOT in the capture)", "contract"),
        (18, "output not clipped; actuator block, effort limit, clip, `policy_dt` locked; \u201cURDF is wrong\u201d", "hardware"),
        (21, "P50 leg torque\u2013speed curve published; `num_one_step_obs` 60", "hardware"),
        (23, "review meet: gate, then speed + CoT; no stairs, no FPV", "eval"),
        (29, "curve is used in eval; braking = flipped curve; daily evals", "hardware"),
        (30, "paper-style report; peak torque not holdable; `mean_action_std` < 0.3", "report"),
        (33, "no wheel model; braking curve withheld; measure Pi runtime", "hardware"),
        (34, "wheel max speed 33\u201335 rad/s (actual)", "hardware"),
        (35, "re-eval at wheel `condim 6`, 35 rad/s", "eval"),
    ]
    cat_col = {"repo": C_NEUTRAL, "contract": C_ACCENT, "hardware": C_REAL, "report": C_ALT, "eval": C_MODEL, "submission": C_WARN}
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ys = np.arange(len(rulings))[::-1]
    for y, (day, text, cat) in zip(ys, rulings):
        ax.plot([0, day], [y, y], color="#e3e5e8", lw=0.8, zorder=1)
        ax.plot([day], [y], "o", color=cat_col[cat], ms=7, zorder=3)
        ax.text(day + 0.6, y, text, va="center", fontsize=7.3, color="#333")
    ax.set_xticks([1, 8, 15, 22, 29, 35], ["1 Nov", "8 Nov", "15 Nov", "22 Nov", "29 Nov", "5 Dec"])
    ax.set_yticks([])
    ax.set_xlim(0, 86)
    ax.set_ylim(-1, len(rulings))
    ax.legend(handles=[Patch(color=c, label=k) for k, c in cat_col.items()], ncol=6, loc="lower left", fontsize=7.4)
    ax.set_title("D13  Rulings that changed the problem after the brief was published")
    finish(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    source_note(
        fig,
        "Source: `_aerofreak_extract/` (5 Dec capture of Aerofreak's Discord posts, 107 messages). The 16 Nov gating "
        "ruling is the one entry that is NOT in the capture despite its \u201cfull history\u201d \u2014 it survives only in the "
        "Discord summary and the conversation log.",
    )
    save(fig, "d13_rulings.png")


def d13_licenses():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    have, missing = 22, 68
    ax.barh([1], [have], color=C_OK, height=0.5, label=f"has `LICENSE` ({have})")
    ax.barh([1], [missing], left=[have], color=C_FAIL, height=0.5, label=f"missing `LICENSE` ({missing})")
    ax.text(have / 2, 1, str(have), ha="center", va="center", fontsize=9, color="white")
    ax.text(have + missing / 2, 1, str(missing), ha="center", va="center", fontsize=9, color="white")
    ax.barh([0], [11], color=C_RIG, height=0.5)
    ax.barh([0], [57], left=[11], color="#d6a8ae", height=0.5)
    ax.text(11.6, 0, "11 carry meshes or MJCF", va="center", fontsize=7.4, color="#5a2730")
    ax.text(11 + 57 + 1.5, 0, "57 constants only", va="center", fontsize=7.4, color="#5a2730")
    ax.set_yticks([1, 0], ["all 90 `dhav1w/`\ndirectories", "the 68 that\nare missing it"], fontsize=7.8)
    ax.set_xlabel("directories")
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.55, 1.75)
    ax.legend(loc="upper right", fontsize=7.2)
    ax.set_title("The robot licence is missing from 68 of 90 copies", fontsize=9.5)
    finish(ax, grid_axis="x")

    notice = [
        ("`dark`", False), ("`dark-horse`", False), ("`himloco-train`", False), ("organizer_kit", False),
        ("`RMA`", True), ("`sim2real-policy`", True), ("`thou_shall_move_laterally`", True),
    ]
    ys2 = np.arange(len(notice))[::-1]
    for y, (name, has) in zip(ys2, notice):
        ax2.barh(y, 1, color=C_OK if has else C_FAIL, height=0.66)
        ax2.text(0.03, y, name, va="center", fontsize=7.8, color="white")
        ax2.text(1.05, y, "present" if has else "MISSING", va="center", fontsize=7.6,
                 color=C_OK if has else C_FAIL, fontweight="bold" if not has else "normal")
    ax2.set_xlim(0, 1.75)
    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.set_title("`NOTICE` is required by the licence")
    finish(ax2, grid_axis="x")
    for s in ("left", "bottom"):
        ax2.spines[s].set_visible(False)

    fig.suptitle("D13  Licence compliance gaps in the robot description", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "`dhav1w/LICENSE` is the DHAV-Hy Robot Description Licence (not Apache): Inter IIT 15.0 participation plus "
        "non-commercial research, redistributable only inside a derived repo with `LICENSE` and `NOTICE` unmodified. "
        "`NOTICE` exists only in `RMA`, `sim2real-policy` and `thou_shall_move_laterally`. The end-term guidelines "
        "forbid redistribution outright, which is stricter still \u2014 use the stricter reading.",
    )
    save(fig, "d13_licenses.png")


# --------------------------------------------------------------------------- D14


def d14_inventory():
    kinds = [("MP4 video", 40, 344 - 12 - 0.9, C_REAL), ("JPG photo", 78, 12, C_ACCENT), ("PNG figure", 16, 0.9, C_ALT)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    b = ax.bar([k[0] for k in kinds], [k[1] for k in kinds], color=[k[3] for k in kinds], width=0.5)
    barlabels(ax, b)
    ax.set_ylabel("files (134 total)")
    ax.set_ylim(0, 95)
    ax.set_title("By kind")
    finish(ax)

    sets = [
        ("`hybrid_gait_broken_lego_bricks/videos/`", 150, C_REAL),
        ("WhatsApp `media/videos/`", 142, C_NEUTRAL),
        ("`draco/videos/`", 14, C_ACCENT),
        ("WhatsApp `media/photos/`", 12, C_NEUTRAL),
        ("`submit/videos/` (Go1, not DHAV)", 6.7, C_FAIL),
        ("`Aux-PPO/figures/`", 4.9, C_ALT),
        ("`thou-shall-climb/video/`", 4.6, C_ALT),
        ("`draco/assets/figures/`", 3.5, C_ALT),
    ]
    ys = np.arange(len(sets))[::-1]
    bars = ax2.barh(ys, [s[1] for s in sets], color=[s[2] for s in sets], height=0.6)
    barlabels(ax2, bars, fmt="{:.0f} MB")
    ax2.set_yticks(ys, [s[0] for s in sets], fontsize=7.2)
    ax2.set_xlabel("size (MB)")
    ax2.set_xlim(0, 195)
    ax2.set_title("By location \u2014 344 MB total, 73 MiB of it duplicates")
    finish(ax2, grid_axis="x")

    fig.suptitle("D14  The media inventory", fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "No GIF, WebM, MOV, SVG or PDF; the WhatsApp \u201cGIF\u201d is an MP4. Each WhatsApp copy is 120 B smaller than the "
        "repo original (the `encoder=Lavf63.1.102` tag is dropped), so the repo copies are the originals. "
        "None of the 13 chat-named image files exists in the workspace under its name.",
    )
    save(fig, "d14_inventory.png")


def d14_clip_claims():
    clips = [
        ("01 100 m flat out", 9.80, C_FAIL),
        ("07 100 m soft turf", 8.45, C_FAIL),
        ("03 slippery terrain", 6.55, C_FAIL),
        ("05 10 kg payload 100 m", 5.97, C_FAIL),
        ("02 rough terrain 5 cm", 4.51, C_WARN),
        ("04 climbing stairs", 1.60, C_OK),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ys = np.arange(len(clips))[::-1]
    bars = ax.barh(ys, [c[1] for c in clips], color=[c[2] for c in clips], height=0.6)
    barlabels(ax, bars, fmt="{:.2f} m/s")
    ax.axvspan(2.84, 3.01, color=C_ALT, alpha=0.3)
    ax.text(2.925, len(clips) - 0.3, "real wheel ceiling\n2.84\u20133.01 m/s", ha="center", fontsize=7.5, color=C_ALT)
    ax.set_yticks(ys, [c[0] for c in clips], fontsize=8)
    ax.set_xlabel("speed claimed in the README beside the clip (m/s)")
    ax.set_xlim(0, 11.5)
    ax.set_title("D14  What the showcase videos claim \u2014 and the one clip the real wheel could deliver")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`hybrid_gait_broken_lego_bricks/videos/`, 7 clips at 1280x720/30, recorded with `s2r=off` and ideal physics. "
        "The actuator law is unverified: the recorder wraps a `drive_world_s2r.py` that is absent from the workspace, "
        "and `orgsim.py` used `actuator_model=\"auto\"` until 6 Dec.",
    )
    save(fig, "d14_clip_claims.png")


def d14_figure_status():
    figs = [
        ("`fig_curve.png`  leg curve vs legacy", True),
        ("`fig_wheel.png`  $\\tau=14(1-\\omega/45)$", False),
        ("`fig_T2.png`  limits 19.03 / 9.52 / 45", False),
        ("`fig_ladder.png`  3.87 and 3.44 m/s", False),
        ("`fig_dash.png`  $v^*$ 16.40 / 13.22 / 8.62", False),
        ("`fig_reduced.png`  stance wheel at 40 rad/s", False),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 3.0))
    ys = np.arange(len(figs))[::-1]
    for y, (name, current) in zip(ys, figs):
        ax.barh(y, 1, color=C_OK if current else C_FAIL, height=0.62)
        ax.text(0.02, y, name, va="center", fontsize=8, color="white")
        ax.text(1.03, y, "current" if current else "superseded: drawn on the 40/45 rad/s wheel",
                va="center", fontsize=7.6, color=C_OK if current else C_FAIL)
    ax.set_xlim(0, 2.6)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title("D14  The six max-speed figures: five cannot be reused")
    finish(ax, grid_axis="x")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    source_note(
        fig,
        "These exist only inside `max_speed_and_reward_pack.zip` (1,331,211 B, 30 Nov) and appear in no names list. "
        "`fig_curve.png` survives because it plots the 21 Nov measured curve; its 19.03 rad/s marker is still "
        "assumption A3.",
    )
    save(fig, "d14_figure_status.png")


# --------------------------------------------------------------------------- D15


def d15_survey_sources():
    sources = [
        ("clearlab-sustech/Wheel-Legged-Gym", 12),
        ("lbnmahs/quadrrl", 6),
        ("Albusgive/wheel_legged_genesis", 5),
        ("SJTU-MKH/robot_lab", 4),
        ("zyicome/Wheel-Legged-Lab", 4),
        ("EmberLuo/wheel_quadruped_genesis", 4),
        ("kjzju/go2w_rl_gym", 4),
        ("MickyasTA/wheeled_quadruped_robot", 4),
        ("ReMAR 2024 (Bennett)", 4),
        ("arXiv 2402.06143", 4),
        ("leggedrobotics/legged_gym", 3),
        ("Isaac Lab terrain API v2.0.0", 3),
        ("JunfengLin07/granular_terrain", 3),
        ("Soft Contact 2025 (Lee)", 3),
        ("engineai_legged_gym", 1),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    ys = np.arange(len(sources))[::-1]
    cols = [C_REAL if s[1] >= 5 else C_NEUTRAL for s in sources]
    bars = ax.barh(ys, [s[1] for s in sources], color=cols, height=0.62)
    barlabels(ax, bars)
    ax.set_yticks(ys, [s[0] for s in sources], fontsize=7.4)
    ax.set_xlabel("times cited in the terrain survey")
    ax.set_xlim(0, 14.5)
    ax.set_title("D15  The terrain survey leans on one repository")
    finish(ax, grid_axis="x")
    source_note(
        fig,
        "`reports/Wheel Legged Terrain Survey.md` and the three `research_notes/` files it merges (14 Nov, untracked). "
        "The survey admits its own gaps: no DHAV-1W limits, so no thresholds; no comparison with the xTerra "
        "environments; and no code was run.",
    )
    save(fig, "d15_survey_sources.png")


def d15_reward_shares():
    terms = [("`wheel_target_diff`", 51.0), ("`yaw_rate_zero`", 24.0), ("everything else", 22.5), ("speed + `track_vx`", 2.5)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})
    cols = [C_FAIL, C_WARN, C_NEUTRAL, C_REAL]
    left = 0
    for (name, v), col in zip(terms, cols):
        ax.barh(0, v, left=left, height=0.5, color=col)
        ax.text(left + v / 2, 0, f"{v} %", ha="center", va="center", fontsize=8, color="white")
        left += v
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.8, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("share of $|w_k\\,E[r_k]|\\;/\\;\\Sigma|w_j\\,E[r_j]|$")
    ax.legend(handles=[Patch(color=c, label=t[0]) for t, c in zip(terms, cols)], ncol=2, loc="upper center", fontsize=7.4)
    ax.set_title("Reward share: speed is 2.5 % of it")
    finish(ax, grid_axis="x")

    pol = [("F3v7", 5.7), ("1106", 6.1), ("F3v9", 6.5)]
    b = ax2.bar([p[0] for p in pol], [p[1] for p in pol], color=C_ACCENT, width=0.45)
    barlabels(ax2, b, fmt="{:.1f}")
    ax2.axhline(7.0, color=C_FAIL, ls="--", lw=1.2)
    ax2.text(2.45, 7.1, "reward still pays up to 7 m/s", ha="right", fontsize=7.8, color=C_FAIL)
    ax2.axhspan(2.84, 3.01, color=C_ALT, alpha=0.3)
    ax2.text(1, 3.2, "real wheel ceiling 2.84\u20133.01 m/s", ha="center", fontsize=7.5, color=C_ALT)
    ax2.set_ylabel("speed the policy actually stops at (m/s)")
    ax2.set_ylim(0, 8)
    ax2.set_title("Policies stop below the reward's own ceiling")
    finish(ax2)

    fig.suptitle("D15  The 20 Nov reward audit: the thing being rewarded is not the thing being measured",
                 fontsize=10.5, fontweight="bold", y=1.04)
    source_note(
        fig,
        "Measured setup: envsuite v1.2.2, flat, CPU; commands 3\u20137.5 m/s x three policies x seeds 0\u20132 = 70 runs, "
        "0 falls, plus 8 turn runs and 156 analytic configs. The D11 report calls the 51 % figure a share of gradient "
        "magnitude; it is a share of reward magnitude. Gradient cosine was never measured.",
    )
    save(fig, "d15_reward_shares.png")


def d15_audit_findings():
    findings = [
        ("standing still pays \u2248 2.6 /s at rest\n(running only wins if falls < ~1 per 18 s)", "A/M/S"),
        ("`x_lane` is 0.70 of the 1.02 penalty slope\ncorr($v_x$, `x_lane`) \u2212 0.72 / \u2212 0.79", "M"),
        ("smoothness penalty is 2.4\u20134x larger\nat cmd 7 than at cmd 4", "M"),
        ("30 of 156 analytic configs peak below 7 m/s", "S"),
        ("IoU is 1.0 for every dense pair \u2014\nshare is not pressure; use gradient cosine", "M"),
        ("a leg sits at full torque ~80 %\nof cruise steps", "M"),
        ("section 6 / HIM-PPO: penalty 1.71\nvs tracking 0.36 at 6.9 m/s", "S"),
    ]
    tag_col = {"M": C_REAL, "S": C_MODEL, "A/M/S": C_ACCENT}
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ys = np.arange(len(findings))[::-1]
    for y, (text, tag) in zip(ys, findings):
        ax.barh(y, 1, color=tag_col[tag], height=0.72, alpha=0.9)
        ax.text(0.015, y, text, va="center", fontsize=7.6, color="white")
        ax.text(1.03, y, tag, va="center", fontsize=8, color=tag_col[tag], fontweight="bold")
    ax.set_xlim(0, 1.18)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.legend(handles=[Patch(color=c, label={"M": "[M] measured", "S": "[S] analytic + measured slope", "A/M/S": "[A/M/S] all three"}[k])
                       for k, c in tag_col.items()], ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22), fontsize=7.6)
    ax.set_title("D15  What the reward audit found")
    finish(ax, grid_axis="x")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    source_note(
        fig,
        "`REWARD_TERMS.md` (758-line final revision) exists in the workspace only inside "
        "`max_speed_and_reward_pack.zip`; Appendix B of the knowledge file is a sanitised copy. The audit's own A/B "
        "tests never ran, and gradient cosine, per-term advantage and turns above 3 m/s were never measured.",
    )
    save(fig, "d15_audit_findings.png")


if __name__ == "__main__":
    d11_catalogue()
    d11_speed_claims()
    d11_latency_claims()
    d12_knowledge_sections()
    d12_doc_bytes()
    d13_scoring()
    d13_rulings()
    d13_licenses()
    d14_inventory()
    d14_clip_claims()
    d14_figure_status()
    d15_survey_sources()
    d15_reward_shares()
    d15_audit_findings()
