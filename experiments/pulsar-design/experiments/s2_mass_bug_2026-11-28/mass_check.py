"""Count S2 episodes with a wrong recorded mass and what a push did in them (reads saved files only)."""

import glob
import json
import sys

import numpy as np

ROBOT_MASS_KG = 22.91
MAX_PAYLOAD_KG = 20.0
DATA_ROOT = sys.argv[1]

rows = []
for json_path in sorted(glob.glob(f"{DATA_ROOT}/*/part_*.json")):
    folder = json_path.rsplit("/", 1)[0]
    names = json.load(open(f"{folder}/collect.json"))["truth_names"]
    column = {name: index for index, name in enumerate(names)}
    part = json.load(open(json_path))
    arrays = np.load(json_path[:-5] + ".npz")
    truth, episode_ids = arrays["truth"], arrays["epi"]
    for episode in part["episodes"]:
        ticks = truth[episode_ids == episode["episode"]]
        if len(ticks) == 0:
            continue
        push = ticks[:, column["push_recent"]] > 0.5
        fall = ticks[:, column["fall"]] > 0.5
        first_push = int(np.argmax(push)) if push.any() else None
        first_fall = int(np.argmax(fall)) if fall.any() else None
        rows.append(
            (
                episode["mass_kg"],
                push.any(),
                fall.any(),
                first_push is not None and first_fall is not None and 0 <= first_fall - first_push <= 50,
                episode["ticks"] < episode["ticks_expected"],
            )
        )

mass = np.array([row[0] for row in rows])
pushed = np.array([row[1] for row in rows])
fell = np.array([row[2] for row in rows])
fell_within_1s_of_push = np.array([row[3] for row in rows])
is_wrong = mass > ROBOT_MASS_KG + MAX_PAYLOAD_KG + 0.5
print(f"episodes {len(rows)}; wrong mass {is_wrong.sum()} ({100 * is_wrong.mean():.1f} %)")
print("wrong-mass quantiles kg:", np.percentile(mass[is_wrong], [0, 10, 50, 90, 100]).round(1))
for label, group in (("wrong", is_wrong), ("right", ~is_wrong)):
    with_push = group & pushed
    print(
        f"{label}: n {group.sum()}, pushed {with_push.sum()}, "
        f"fall rate pushed {fell[with_push].mean():.3f}, not pushed {fell[group & ~pushed].mean():.3f}, "
        f"fall within 1 s of a push {fell_within_1s_of_push[with_push].mean():.3f}"
    )
