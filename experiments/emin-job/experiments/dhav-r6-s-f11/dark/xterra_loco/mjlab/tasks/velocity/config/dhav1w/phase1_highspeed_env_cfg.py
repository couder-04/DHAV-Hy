"""dhav1w HInf ``phase1-highspeed`` env — phase1's recipe aimed at top speed.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``.

Derives from :func:`.phase1_env_cfg.dhav1w_phase1_env_cfg` and changes four
things only, so the obs/action/reward contract — and therefore a phase1
checkpoint's warm start — carries over verbatim:

1. Speed curriculum: ``x_min``/``x_max`` phase1's 0.5/2.0 -> 1.0/3.0 m/s. A
   campaign cannot raise a ceiling that lives in the env cfg, so this needs its
   own registration rather than a reweight.
2. Terrain: phase1's five-column mix with the slope columns at 25 deg,
   ``random_rough`` ramping to 0.10 m and the drop column at 0.20 share. No
   stairs, no discrete obstacles.
3. Default stance: hip abduction 0.0 rad on all four corners, inherited from
   ``dhav1w_constants.INIT_STATE``. FK of (hip 0.0, thigh 0.65/0.87,
   calf -1.44/-1.37528) with the four wheels grounded is 0.44049 m (see
   ``_STANCE_HEIGHT_M``); this builder only has to keep
   ``base_pose.default_height`` in step with it.
4. Divergence guard: ``bad_root_state.max_lin_vel`` 10.0 -> 12.0, so a fully
   tracked command-box corner cannot itself terminate the episode.

Everything else — the 60-d actor obs, the 414-d critic, the 26-term reward set,
the payload randomization, the H-Inf adversary, the terrain curriculum — is
phase1's.

Legs are forced by the terrain, not by a reward: pure rolling holds a grade only
up to atan(mu) = atan(0.6) = 31 deg on flat contact, a 25 deg slope at speed
loads the wheels asymmetrically, and the drop column has no rolling solution.
"""

import copy
import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
)

from xterra_loco.mjlab.terrains import HfDropPlatformTerrainCfg
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    UniformBasePoseCommandCfg,
    XTerraVelocityCommandCfg,
)

from .phase1_env_cfg import _PHASE1_DROP_M, dhav1w_phase1_env_cfg

# --- default stance -------------------------------------------------------
_HIP_ABDUCTION = 0.0

_STANCE_HEIGHT_M = 0.44049  # hip 0.0; 0.43844 at +-0.0175, 0.43689 at 0.03

_EPISODE_LENGTH_S = 14.0
"""Episode length.

Runway is not the binding constraint at 24 m tiles: the grid is 480 x 120 m, so
a mid-grid spawn has ~240 m of x before the apron. 14 s buys steady-state time —
at ~3 m/s^2 the acceleration transient is ~3.3 s, so 76% of the episode is spent
at speed — and covers ~2.3 tiles of travel.
"""

# --- terrain --------------------------------------------------------------
_SLOPE_DEG = 25.0
_SLOPE_TAN = math.tan(math.radians(_SLOPE_DEG))  # 0.46631

_TILE_M = 24.0
"""Sub-terrain tile edge.

The binding number is the promotion bar, not the crossing time:
`terrain_levels_vel` promotes on `distance > terrain_generator.size[0] / 2`, so
24 m tiles put the bar at 12 m = 3.0 s at 4 m/s (8 m tiles put it at 1.0 s,
where promotion measured displacement rather than skill and every column
ratcheted to the same level). Cost is geometry: 20 x 5 tiles of 24 m is a
480 x 120 m grid = 1.44 M heightfield cells at `horizontal_scale` 0.2.

`num_rows` stays 20: cutting it would renumber the ladder and make converged
levels non-comparable, and the level is what `_champion_spawn_level` reads to
place the next run's spawn.
"""

_HIGHSPEED_TERRAIN_CFG = TerrainGeneratorCfg(
    seed=42,
    size=(_TILE_M, _TILE_M),
    # 50 m apron (phase1 uses 25 m). Mostly slack now that tiles are 24 m — a
    # mid-grid spawn has ~240 m of x — but an env on row 0 or row 19 driving off
    # the end has only the apron. Past it is nothing: the dhav1w base builder
    # pops `out_of_terrain_bounds` and the border is a ring of boxes, so a robot
    # that outruns the apron drives off the world and `bad_root_state` catches
    # it on the way down. A wasted episode, not a corrupted one.
    border_width=50.0,
    num_rows=20,
    # Inert under `curriculum=True`: `TerrainGenerator` sets
    # `_num_cols = len(sub_terrains)` in curriculum mode — one column per
    # sub-terrain, five here — so the grid is 20 x 5, not 20 x 10. `proportion`
    # still governs which column an env spawns into.
    num_cols=10,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.20),
        # Slight uneven with a difficulty ramp: row 0 at 0.005 m up to a
        # 0.10 m ceiling, which is a real perturbation to a fast wheel rather
        # than a texture. horizontal_scale 0.2 everywhere is the measured
        # MJ_MAXCONPAIR overflow bound.
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.30,
            noise_range=(0.005, 0.10),
            noise_step=0.005,
            downsampled_scale=0.2,
            horizontal_scale=0.2,
        ),
        # 25 deg on both slope columns, under the mu = 0.6 rolling cone
        # (atan(0.6) = 31 deg): a grade the wheels can hold in principle, so the
        # difficulty is holding it at speed rather than a friction-infeasible
        # arrest.
        "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            horizontal_scale=0.2,
        ),
        # Descending: the wheels overrun downhill, so this column is what
        # prices braking authority at 25 deg. Moves with the ascending column.
        "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, _SLOPE_TAN),
            platform_width=3.0,
            inverted=True,
            horizontal_scale=0.2,
        ),
        # 0.20 share. The cliff ramps with difficulty (`min_drop` 0.2 m at
        # row 0 to `drop_height` 2.0 m at row 19); the extra share is
        # population, since the drop is the column most likely to end an
        # episode at speed.
        
        #are you sure you want to train with this? We would be impressed if it can land cleanly after jumping off though
        "drop2m": HfDropPlatformTerrainCfg(
            proportion=0.20,
            drop_height=_PHASE1_DROP_M,
            min_drop=0.2,
            platform_size=3.0,
            horizontal_scale=0.2,
        ),
    },
)


def dhav1w_phase1_highspeed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """phase1's recipe with the speed ceiling, terrain and stance opened up."""
    from xterra_loco.mjlab.rl.product_reward import maybe_install
    maybe_install()
    cfg = dhav1w_phase1_env_cfg(play=play)
    cfg.episode_length_s = _EPISODE_LENGTH_S

    # ---- payload: phase1's band is INHERITED, not overridden here ----
    # The full band applies from step 0; there is no iteration schedule.
    #
    # The inherited band: trunk mass e^(2*alpha) over alpha (-0.0735, 0.4309) =
    # 6.80 -> 18.65 kg (-1.1 to +10.8 kg; total robot 21.6 -> 33.5 kg against
    # 22.714 kg nominal), COM offset +-0.025 m in x/y and -0.03/+0.10 m in z,
    # re-drawn on a global 4-6 s timer. `zero_frac` 0.2 with `fixed_zero: True`
    # pins the first 20% of the fleet at exactly nominal for the whole run, so
    # there is always a stable unloaded population.

    # ---- the tracking kernel has to stay alive at the new ceiling ----
    # `track_*_percmd_exp` scores exp(-e^2/std^2) with
    # std = clip(k*|cmd|, std_min, std_max) (`mdp/rewards.py:_percmd_err2`).
    # phase1's 0.25 m/s cap goes flat at a 3 m/s command — a 1 m/s error pays
    # exp(-16) ~ 1e-7 with a gradient of the same order, so only the penalties
    # have slope and standing still wins.
    #
    # 0.4 = k(0.4) * x_max(1.0), so std stays proportional to the command
    # instead of saturating. std_min stays 0.1, so slow and standing commands
    # are judged exactly as tightly as before. KEEP THIS TIED TO x_max: raise
    # the ceiling without raising these and the kernel saturates, the tracking
    # gradient vanishes at the top of the box, and standing still wins.
    import os
    _xmax = float(os.environ.get("DARK_XMAX", "1.0"))   # forward ceiling, m/s
    for _term, _std_max in (("track_lin_vel_x", 0.4 * _xmax),
                            ("track_avg_lin_vel_xy", 0.27 * _xmax)):
        _r = cfg.rewards.get(_term)
        if _r is not None:
            _r.params = {**_r.params, "std_max": _std_max}
    # `track_lin_vel_y` and `track_ang_vel_z` keep phase1's 0.25: their ceilings
    # are unchanged here, and a tight lateral kernel suppresses drift.

    # `directional_progress` pays min(progress, max_progress_rate), so phase1's
    # 2.0 cap leaves the top third of the new box unpaid. Raised to the x
    # ceiling, 3.0.
    _prog = cfg.rewards.get("directional_progress")
    if _prog is not None:
        _prog.params = {**_prog.params, "max_progress_rate": max(_xmax, 3.0)}

    # ---- default stance ----
    # Hip abduction is inherited from `dhav1w_constants.INIT_STATE` (0.0 on all
    # four), so only the pose command's nominal is set here — otherwise every
    # standing policy is charged a height error it cannot pay off.
    pose_cmd = cfg.commands["base_pose"]
    assert isinstance(pose_cmd, UniformBasePoseCommandCfg)
    pose_cmd.default_height = _STANCE_HEIGHT_M

    # ---- divergence guard above the command-box corner ----
    term = cfg.terminations.get("bad_root_state")
    if term is not None:
        term.params = {**term.params, "max_lin_vel": 12.0}

    # ---- terrain ----
    generator = copy.deepcopy(_HIGHSPEED_TERRAIN_CFG)
    if play:
        generator.num_rows = 5
        generator.num_cols = 5
        generator.border_width = 10.0
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = generator
    # Row 0 is phase1's from-scratch default; `terrain_levels_vel` promotes a
    # fresh policy up within a few hundred iterations. Set this to 2 when
    # warm-starting, to skip ground a driving policy already holds.
    cfg.scene.terrain.max_init_terrain_level = (
        generator.num_rows - 1 if play else 0
    )

    if play:
        return cfg

    # ---- the command envelope's starting box ----
    # lin_vel_x is owned by the `speed_levels` curriculum; this only sets the
    # starting value.
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-0.5, 0.5)
    # 7 s resampling = exactly two command segments per 14 s episode. The cost:
    # `heading_command=True` means a resample is a new heading as well as a new
    # speed, and the ~3.3 s acceleration transient leaves only ~3.7 s of settled
    # top speed per segment. If `max_vx_achieved_mps` and the delivery fraction
    # fall together, lengthen this first.
    twist.resampling_time_range = (7.0, 7.0)

    # ---- speed curriculum ----
    # Forward cap runs 0.5 -> 1.0 m/s with the fleet's mean terrain level.
    # Raise x_max in stages, and raise the `std_max` values above with it or
    # the tracking kernel saturates at the top of the box.
    cfg.curriculum["speed_levels"].params = {
        "command_name": "twist",
        "x_min": float(os.environ.get("DARK_XMIN", "0.5")),
        "x_max": _xmax,
    }

    return cfg
