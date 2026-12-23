"""The ground the robot will actually be scored on: grass or marble, depending on rain (imp.txt line 16).

The bench's own friction_scale / rolling_scale are relative wobbles around whatever the model's XML declares. That
is the right thing for domain randomisation, but it never puts the robot on the two surfaces the organisers named,
which sit far apart: polished marble is slick (mu about 0.2-0.45) with almost no rolling drag and a hard contact,
while grass grips better but costs several times the rolling resistance and deflects under the wheels. Real ground
is also not uniform - a damp patch or a thin spot of turf under one side is what pulls a 100 m dash off its line -
so each ground geom and each wheel gets its own draw around the surface's mean.

apply_surface() writes ABSOLUTE values, so it composes with the s2r profile's scales applied on top of it.
"""
from __future__ import annotations

import numpy as np

# mu: sliding friction. roll: rolling friction (MuJoCo geom_friction[2]). solref_tc: contact time constant (softness).
# patch_std: lognormal spread applied per geom and per wheel, i.e. how patchy the grip is across the course.
SURFACES = {
    "marble": {"mu": (0.30, 0.45), "roll": (0.002, 0.006), "solref_tc": (0.004, 0.008), "patch_std": 0.03},
    "wet_marble": {"mu": (0.12, 0.25), "roll": (0.002, 0.006), "solref_tc": (0.004, 0.008), "patch_std": 0.06},
    "grass": {"mu": (0.55, 0.80), "roll": (0.025, 0.045), "solref_tc": (0.015, 0.030), "patch_std": 0.12},
    "damp_grass": {"mu": (0.40, 0.65), "roll": (0.030, 0.060), "solref_tc": (0.020, 0.040), "patch_std": 0.18},
}
NAMES = ("none", *SURFACES)


def wheel_geom_ids(model) -> list[int]:
    """Collidable geoms whose name (or whose body's name) says wheel."""
    import mujoco
    out = []
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        if "wheel" in gn.lower() or "wheel" in bn.lower():
            out.append(g)
    return out


def ground_geom_ids(model) -> list[int]:
    """Collidable geoms attached to the worldbody: the plane, the height fields, the obstacles."""
    return [g for g in range(model.ngeom)
            if model.geom_bodyid[g] == 0 and (model.geom_contype[g] or model.geom_conaffinity[g])]


# Organiser cockpit/bench: grass only on flat / field course / drag strip (drive_world TRACKS y).
ORGANISER_GRASS_Y = (0.0, 30.0, 60.0)
ORGANISER_LANE_HALF = 2.5


def ground_geoms_near_y(model, ys, half_w: float = ORGANISER_LANE_HALF) -> list[int]:
    """Ground geoms whose centre y lies in a lane around one of `ys`."""
    out = []
    for g in ground_geom_ids(model):
        y = float(model.geom_pos[g][1])
        if any(abs(y - yy) <= half_w + 0.5 for yy in ys):
            out.append(g)
    return out


def apply_organiser_grass(model, seed: int = 0) -> dict:
    """Grass (mu 0.55–0.80) on flat / field / dash lanes only; other tracks keep their materials."""
    ground = ground_geoms_near_y(model, ORGANISER_GRASS_Y)
    info = apply_surface(model, "grass", seed=seed, ground=ground, wheels=wheel_geom_ids(model))
    info["lanes_y"] = list(ORGANISER_GRASS_Y)
    info["note"] = "grass on flat/field/dash only; mu 0.55..0.80"
    return info


def apply_surface(model, name: str, seed: int = 0, wheels: list[int] | None = None,
                  ground: list[int] | None = None) -> dict:
    """Put the model's contacts on `name`. Returns what was applied (for the run report). 'none' changes nothing."""
    if name in (None, "", "none"):
        return {"surface": "none"}
    if str(name).startswith("mu:"):
        mu = float(name[3:])
        for i in (ground_geom_ids(model) if ground is None else ground) + (
                wheel_geom_ids(model) if wheels is None else wheels):
            model.geom_friction[i, 0] = mu
        return {"surface": name, "mu": mu}
    if name not in SURFACES:
        raise ValueError(f"surface must be one of {NAMES} or mu:<x>; got {name!r}")
    S = SURFACES[name]
    rng = np.random.default_rng([int(seed), 1601])
    g_ids = ground_geom_ids(model) if ground is None else list(ground)
    w_ids = wheel_geom_ids(model) if wheels is None else list(wheels)
    mu0 = float(rng.uniform(*S["mu"]))
    roll0 = float(rng.uniform(*S["roll"]))
    tc0 = float(rng.uniform(*S["solref_tc"]))
    std = float(S["patch_std"])

    def patch(n):
        return np.exp(rng.normal(0.0, std, n)) if std > 0 else np.ones(n)

    gp, wp = patch(len(g_ids)), patch(len(w_ids))
    for k, g in enumerate(g_ids):
        model.geom_friction[g, 0] = mu0 * gp[k]
        if model.geom_priority[g] >= 2:
            model.geom_friction[g, 2] = roll0 * gp[k]
        model.geom_solref[g, 0] = tc0
    for k, g in enumerate(w_ids):
        model.geom_friction[g, 0] = mu0 * wp[k]
        model.geom_friction[g, 2] = roll0 * wp[k]
        model.geom_solref[g, 0] = tc0
    return {"surface": name, "mu": round(mu0, 4), "rolling": round(roll0, 5), "solref_tc": round(tc0, 5),
            "patch_std": std, "ground_geoms": len(g_ids), "wheel_geoms": len(w_ids),
            "wheel_mu_spread": round(float(wp.max() - wp.min()), 4) if len(w_ids) else 0.0}
