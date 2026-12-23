"""xfarm 3.0: the v3 training terrains (``terrain_set: v3``).

The suite gates on ``terrain_sweep_stairs`` (10 cm rises, 1 m treads, three up, three down), but the
starter task trains flat, rough, slopes and a drop, with no stairs. On the 29-policy board stairs were
the largest single block of failures (42-45 of 51 points). A blind policy can only react to a step
from its history, so the data must contain steps. This layer keeps the task's own sub-terrains (and
its ladder) and adds, one curriculum column each, as heightfields (terrain_hf: 15 in all; foot-only terrains such as stepping
stones or narrow beams are left out, a wheeled robot only learns to fall there):

  stairs_up, stairs_down   rise 2 -> 10 cm, tread 1.0 m, up three / down three (the suite's gate stairs)
  stairs_fine              rise 2 -> 8 cm, tread 0.4 m (towards ``stress_stairs``)
  obstacles                blocks 2 -> 10 cm (``stress_obstacle``)
  grass                    Perlin noise up to 6 cm
  waves                    long waves up to 8 cm
  stairs_random            uneven rises 2 -> 10 cm, 1 m treads (a regular staircase can be memorised)
  grid_random              1 m cells at random heights up to 10 cm
  grid_tilted              2 m cells tilted up to 8 deg (roll / pitch recovery)
  curbs                    square rings of curbs 2 -> 10 cm, every heading crosses them

config.yaml:  terrain_set: v3     (default: off, the task's own terrains)
"""

from __future__ import annotations

from typing import Any

H_SCALE = 0.2  # the starter generator's heightfield scale (contact-budget bound)


def apply_terrain_set(env_cfg: Any, exp: dict) -> list[str]:
    name = exp.get("terrain_set")
    if not name:
        return []
    if str(name).lower() != "v3":
        return [f"terrain_set: unknown '{name}' (v3); task terrains kept"]
    terrain = getattr(env_cfg.scene, "terrain", None)
    gen = getattr(terrain, "terrain_generator", None)
    if gen is None:
        return ["terrain_set: the task has no terrain generator; task terrains kept"]
    try:
        import mjlab.terrains as t
    except Exception as e:  # noqa: BLE001
        return [f"terrain_set: mjlab unavailable ({type(e).__name__}); task terrains kept"]
    size = tuple(gen.size)
    sub = dict(gen.sub_terrains)
    from .terrain_hf import HfCurbsCfg, HfGridCfg, HfStairsCfg
    sub["stairs_up"] = HfStairsCfg(proportion=0.10, size=size, sign=1.0, horizontal_scale=H_SCALE)
    sub["stairs_down"] = HfStairsCfg(proportion=0.10, size=size, sign=-1.0, horizontal_scale=H_SCALE)
    sub["stairs_fine"] = HfStairsCfg(proportion=0.05, size=size, tread=0.4, rise_range=(0.02, 0.08),
                                     horizontal_scale=H_SCALE)
    sub["stairs_random"] = HfStairsCfg(proportion=0.05, size=size, random_rises=True, horizontal_scale=H_SCALE)
    sub["obstacles"] = t.HfDiscreteObstaclesTerrainCfg(
        proportion=0.10, size=size, obstacle_width_range=(0.5, 1.0), obstacle_height_range=(0.02, 0.10),
        num_obstacles=int(0.08 * size[0] * size[1]), platform_width=3.0, horizontal_scale=H_SCALE)
    sub["grass"] = t.HfPerlinNoiseTerrainCfg(
        proportion=0.05, size=size, height_range=(0.0, 0.06), horizontal_scale=H_SCALE)
    sub["waves"] = t.HfWaveTerrainCfg(
        proportion=0.05, size=size, amplitude_range=(0.02, 0.08), num_waves=4, horizontal_scale=H_SCALE)
    sub["grid_random"] = HfGridCfg(proportion=0.05, size=size, horizontal_scale=H_SCALE)
    sub["grid_tilted"] = HfGridCfg(proportion=0.05, size=size, cell=2.0, height_range=(0.02, 0.06), tilt_deg=8.0,
                                   horizontal_scale=H_SCALE)
    sub["curbs"] = HfCurbsCfg(proportion=0.05, size=size, horizontal_scale=H_SCALE)
    gen.sub_terrains = sub
    return []
