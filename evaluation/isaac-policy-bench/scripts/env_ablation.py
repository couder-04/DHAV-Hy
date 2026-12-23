#!/usr/bin/env python3
"""LAPTOP (MuJoCo): which real-life environment effect matters? Runs the 100 m dash with the policy on the flat ideal field, then
with each effect switched on alone, then all together, and prints one table.

    python scripts/env_ablation.py                      # ideal profile, 2 seeds (wind direction is the only random draw)
    python scripts/env_ablation.py --profile nominal --seeds 3 --out results/env_ablation_nominal

This is MuJoCo, not Isaac Sim: the soft-ground / mud effects use MuJoCo's solref contact and the same explicit forces. It shows the
SIZE and DIRECTION of each effect on this policy, to decide what is worth running on the instance. It does not prove the Isaac result.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import actuator, environment, episode, obs, scenarios  # noqa: E402
from core.mujoco_backend import MujocoBackend  # noqa: E402
from core.policy import TorchPolicy  # noqa: E402

LANE_MUD = {"surface.mud_patches.fixed": [[-14.0, 0.0, 3.5, 1.0], [38.0, 0.3, 2.5, 1.0]],
            "surface.wet_patches.fixed": [[-33.0, 0.4, 4.0, 0.9], [22.0, -0.3, 5.0, 0.8]],
            "surface.mud_patches.density_per_1000m2": 0.0, "surface.wet_patches.density_per_1000m2": 0.0}
SURF = {"surface.enabled": True}
CONFIGS = {
    "flat (reference)":            None,
    "terrain (uneven ground)":     {"terrain.enabled": True},
    "friction field (dry)":        {**SURF, "surface.soft_ground": False},
    "friction field + wet 0.5":    {**SURF, "surface.soft_ground": False, "surface.weather_moisture": 0.5},
    "soft ground (dry)":           {**SURF},
    "soft ground (wet 0.5)":       {**SURF, "surface.weather_moisture": 0.5},
    "mud on the lane":             {**SURF, **LANE_MUD, "mud.enabled": True},
    "air drag + wind":             {"air.enabled": True},
    "slip-dependent friction":     {**SURF, "surface.soft_ground": False, "surface.mu_noise_rel": 0.0, "slip_friction.enabled": True},
    "battery sag":                 {"battery.enabled": True},
    "motor heating":               {"thermal.enabled": True, "thermal.start_C": 80.0},
    "ALL: amateur_pitch_wet":      "amateur_pitch_wet",
}


# what, inside "mud", makes the robot fall? Each entry switches on ONE mud effect on the lane patches; everything else is dry-grass.
DRY = {"surface.mu_mud": 0.65, "surface.rolling_m_mud": 0.0043, "surface.soft_ground": False,
       "mud.viscous_drag_Ns_per_m": 0.0, "mud.suction_N": 0.0, "mud.pickup_kg_per_m": 0.0}
MUD_BASE = {**SURF, **LANE_MUD, "mud.enabled": True, "surface.contact_stiffness_N_per_m": {"dry": 28000.0, "wet": 28000.0, "mud": 28000.0},
            "surface.sinkage_k_Pa": {"dry": 4000000.0, "wet": 4000000.0, "mud": 4000000.0}, "surface.sinkage_max_m": {"dry": 0.01, "wet": 0.01, "mud": 0.01}}
CONFIGS_MUD = {
    "no mud effect (reference)":      {**MUD_BASE, **DRY},
    "mud mu 0.25 only":               {**MUD_BASE, **DRY, "surface.mu_mud": 0.25},
    "mud mu 0.45 only":               {**MUD_BASE, **DRY, "surface.mu_mud": 0.45},
    "mud rolling resistance 0.2 only": {**MUD_BASE, **DRY, "surface.rolling_m_mud": 0.0172},
    "mud soft contact only":          {**MUD_BASE, **DRY, "surface.soft_ground": True,
                                       "surface.contact_stiffness_N_per_m": {"dry": 28000.0, "wet": 28000.0, "mud": 2200.0},
                                       "surface.sinkage_k_Pa": {"dry": 4000000.0, "wet": 4000000.0, "mud": 800000.0},
                                       "surface.sinkage_max_m": {"dry": 0.01, "wet": 0.01, "mud": 0.03}},
    "mud drag, cap 0.05 x load":      {**MUD_BASE, **DRY, "mud.viscous_drag_Ns_per_m": 20.0, "mud.viscous_max_load_fraction": 0.05},
    "mud drag, cap 0.10 x load":      {**MUD_BASE, **DRY, "mud.viscous_drag_Ns_per_m": 20.0, "mud.viscous_max_load_fraction": 0.10},
    "mud drag, cap 0.15 x load":      {**MUD_BASE, **DRY, "mud.viscous_drag_Ns_per_m": 20.0, "mud.viscous_max_load_fraction": 0.15},
    "mud drag, cap 0.20 x load":      {**MUD_BASE, **DRY, "mud.viscous_drag_Ns_per_m": 20.0, "mud.viscous_max_load_fraction": 0.20},
    "mud drag, cap 0.30 x load":      {**MUD_BASE, **DRY, "mud.viscous_drag_Ns_per_m": 20.0, "mud.viscous_max_load_fraction": 0.30},
    "mud suction 25 only":            {**MUD_BASE, **DRY, "mud.suction_N": 25.0},
    "mud carried on wheel only":      {**MUD_BASE, **DRY, "mud.pickup_kg_per_m": 0.02},
    "ALL mud effects":                {**SURF, **LANE_MUD, "mud.enabled": True},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", choices=("all", "mud"), help="all = the effect ablation, mud = one mud effect at a time")
    ap.add_argument("--profile", default="ideal", choices=("ideal", "nominal"))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "results/env_ablation"))
    a = ap.parse_args()
    robot = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())
    run = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
    field = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
    c = obs.Contract(robot)
    j = robot["joints"]
    lim = actuator.ActuatorLimits(c.kind, c.effort, j["saturation"], j["velocity_limit"])
    eps = scenarios.expand(run, field, {"dash_100m"})
    ep = eps[0]
    ep = dict(ep, material="grass_dry")                       # the same surface as the Isaac runs
    pol = TorchPolicy(str(ROOT / run["policy"]["path"]), "cpu")
    rows = []
    for name, spec in (CONFIGS if a.group == "all" else CONFIGS_MUD).items():
        env = None
        if spec is not None:
            cfg = environment.load_config(ROOT / "configs/environment.yaml", spec if isinstance(spec, str) else None,
                                          {} if isinstance(spec, str) else spec)
            env = environment.Environment(cfg, field, robot["body"]["total_mass_kg_mjcf"])
        res = []
        t0 = time.time()
        for sd in range(a.seeds):
            be = MujocoBackend(str(ROOT / "assets/xmls/scene_flat.xml"), c.names, dt=run["physics"]["dt"], default_pos=c.default,
                               init_z=robot["body"]["init_pos_z"], contact="training", terrain=None if env is None else env.terrain)
            r = episode.run_episode(be, pol, c, lim, ep, a.profile, int(run["seed"]) + sd, run, field, env=env)
            res.append(r["metrics"])
        fell = [m["fell"] for m in res]
        fin = [m["finished_course"] for m in res]
        rows.append({"config": name, "finished": f"{sum(fin)}/{len(res)}", "fell": f"{sum(fell)}/{len(res)}",
                     "dash_time_s": float(np.mean([m["dash_time_s"] for m in res if m.get("dash_time_s")])) if any(fin) else None,
                     "distance_m": float(np.mean([m["distance_m"] for m in res])), "peak_vx": float(np.mean([m["peak_vx"] for m in res])),
                     "peak_tilt_deg": float(np.mean([m["peak_tilt_deg"] for m in res])), "wheel_slip": float(np.mean([m["mean_abs_wheel_slip"] for m in res])),
                     "cot": float(np.mean([m["cost_of_transport"] for m in res if m.get("cost_of_transport")])) if any(m.get("cost_of_transport") for m in res) else None,
                     "fall_x": [round(m["distance_m"] - 0.6, 1) for m in res if m["fell"]], "wall_s": round(time.time() - t0, 1)})
        print(f"{name:28s} finished {rows[-1]['finished']} fell {rows[-1]['fell']} dash {rows[-1]['dash_time_s']} dist {rows[-1]['distance_m']:.1f}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation.json").write_text(json.dumps(rows, indent=2))
    ref = rows[0]
    md = [f"# Environment ablation (MuJoCo, {a.profile} profile, {a.seeds} seeds, 100 m dash, surface grass_dry)\n",
          "| effect on | finished | fell (distance when fell) | dash time s | peak vx m/s | peak tilt deg | wheel slip |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        dt = "-" if r["dash_time_s"] is None else f"{r['dash_time_s']:.1f}"
        md.append(f"| {r['config']} | {r['finished']} | {r['fell']} {r['fall_x'] if r['fall_x'] else ''} | {dt} | {r['peak_vx']:.2f} | {r['peak_tilt_deg']:.1f} | {r['wheel_slip']:.2f} |")
    (out / "ablation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
