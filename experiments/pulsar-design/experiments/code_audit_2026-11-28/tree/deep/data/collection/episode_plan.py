"""Expand accepted worlds into driver-matched collection episodes."""

from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from deep.s0.sampler import World

_COMMAND_STREAM = 0
_ACTION_NOISE_STREAM = 1
_MAX_PACKED_EPISODE_SEED = np.iinfo(np.int64).max


def world_count(episode_count: int, matched_worlds: int) -> int:
    """Return the number of sampled worlds needed for the episode budget."""
    if matched_worlds and episode_count % matched_worlds:
        raise ValueError("--episodes must be divisible by --matched-worlds")
    return episode_count // max(matched_worlds, 1)


def expand_matched_worlds(
    worlds: Sequence[World], matched_worlds: int, driver_count: int
) -> list[World]:
    """Repeat each sampled world with different drivers and episode seeds."""
    plan = []
    for world_group, world in enumerate(worlds):
        parameters = world.to_dict()
        world_seed = int(parameters["seed"])
        first_driver = int(parameters["driver"])
        for match_index in range(matched_worlds):
            episode_seed = np.random.SeedSequence([world_seed, len(plan)]).generate_state(
                1, dtype=np.uint64
            )[0]
            plan.append(
                World.from_parameters(
                    parameters
                    | {
                        "driver": (first_driver + match_index) % driver_count,
                        "world_group": world_group,
                        "episode_seed": int(episode_seed) & _MAX_PACKED_EPISODE_SEED,
                    }
                )
            )
    return plan


def worker_episode_indices(
    episode_count: int, worker_index: int, worker_count: int, matched_worlds: int
) -> Iterator[int]:
    """Assign whole matched groups to each worker in episode-index order."""
    group_size = max(matched_worlds, 1)
    for first_episode in range(worker_index * group_size, episode_count, worker_count * group_size):
        yield from range(first_episode, first_episode + group_size)


def command_rng(world_parameters: Mapping[str, float]) -> np.random.Generator:
    """Draw matched commands independently of the shared terrain stream."""
    return np.random.default_rng([int(world_parameters["episode_seed"]), _COMMAND_STREAM])


def action_noise_rng(world_parameters: Mapping[str, float]) -> np.random.Generator:
    """Draw noise from a separate stream for each episode, including unmatched ones."""
    episode_seed = int(world_parameters.get("episode_seed", world_parameters["seed"]))
    return np.random.default_rng([episode_seed, _ACTION_NOISE_STREAM])


def matched_episode_metadata(
    world_parameters: Mapping[str, float], *, is_carry_robot_values_enabled: bool
) -> dict[str, int]:
    """Identify matched episodes in the part sidecar, including failed episodes."""
    if "world_group" not in world_parameters:
        return {}
    metadata = {
        "world_group": int(world_parameters["world_group"]),
        "world_seed": int(world_parameters["seed"]),
        "seed": int(world_parameters["episode_seed"]),
    }
    if is_carry_robot_values_enabled:
        metadata["robot_group"] = metadata["world_group"]
    return metadata
