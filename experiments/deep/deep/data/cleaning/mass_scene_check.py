"""Compare collector robot subtree mass and total mass by terrain family."""

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import cast
from uuid import uuid4

import numpy as np

from deep.data.cleaning.mass_fix import right_mass_kg
from deep.data.collection.episode_world import SimulationStack, prepare_scene
from deep.data.collection.scene import SceneBuilder, scene_xml
from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.physics import surface_properties

PAYLOADS_KG = (0.0, 5.0, 20.0)
TERRAIN_OVERRIDES = {
    "flat": {},
    "slope": {"slope_deg": 10.0},
    "side_slope": {"side_deg": 5.0},
    "soil": {"soil_on": 1.0},
    "turf": {"soil_on": 1.0, "grass": 0.8, "turf_bump_m": 0.01},
    "bump": {"bump_m": 0.05},
    "obstacle": {"obstacle_m": 0.10, "obstacle_count": 3.0},
    "smooth": {"smooth_noise_m": 0.03},
    "wave": {"wave_m": 0.04, "wave_count": 3.0},
    "stairs": {"step_m": 0.08, "step_count": 3.0},
    "drop_deck": {"drop_on": 1.0, "drop_m": 0.25},
}


@dataclass(frozen=True)
class SceneWorld:
    """A named terrain family and complete collector world parameters."""

    family: str
    parameters: dict[str, float]


LINK_MASS_FACTORS = (0.9, 1.0, 1.1)  # the range of the world parameter link_mass


def world_rows() -> Iterator[SceneWorld]:
    """Yield one nominal world per family and payload, with a fixed terrain seed."""
    nominal = {parameter.name: parameter.nominal_value for parameter in WORLD_PARAMETERS}
    for family, overrides in TERRAIN_OVERRIDES.items():
        for payload_kg in PAYLOADS_KG:
            for link_mass in LINK_MASS_FACTORS:
                parameters = dict(nominal, **overrides, payload_kg=payload_kg, link_mass=link_mass)
                yield SceneWorld(family, parameters)


def _mass_row(stack: SimulationStack, world: SceneWorld) -> dict[str, str | float]:
    surface = surface_properties(world.parameters)
    rng = np.random.default_rng(0)
    xml, deck_height_m, _ = scene_xml(
        stack.scene_builder, world.parameters, surface, rng, "s2_mass"
    )
    # Keep the organiser's location for relative XML asset paths.
    scene_path = Path(stack.scene_builder.write_scene(xml, f"scene_s2_mass_{uuid4().hex}.xml"))
    try:
        scene = prepare_scene(stack, scene_path, world.parameters, surface, deck_height_m)
    finally:
        scene_path.unlink()
    payload_kg = world.parameters["payload_kg"]
    link_mass = world.parameters["link_mass"]
    expected_mass_kg = right_mass_kg(payload_kg, link_mass)
    return dict(
        family=world.family,
        payload_kg=payload_kg,
        link_mass=link_mass,
        subtree_mass_kg=scene.mass_kg,
        expected_mass_kg=expected_mass_kg,
        difference_kg=scene.mass_kg - expected_mass_kg,
        total_mass_kg=float(scene.mujoco_api.mj_getTotalmass(scene.model)),
    )


def main(argv: list[str] | None = None) -> int:
    """Compile the terrain scenes and print a JSON table of measured masses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", required=True, type=Path, help="organiser rollout scripts")
    arguments = parser.parse_args(argv)
    sys.path.insert(0, str(arguments.scripts.resolve()))
    import_module("mujoco")
    stack = SimulationStack(
        evaluator=import_module("eval_policy_dhav1w"),
        driver_api=import_module("sim2sim_mujoco_dhav1w"),
        scene_builder=cast(SceneBuilder, import_module("_scene_builder")),
    )
    print(json.dumps([_mass_row(stack, world) for world in world_rows()], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
