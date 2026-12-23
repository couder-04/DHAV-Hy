"""Draw feasible worlds and episode command schedules.

WorldSampler takes a seed and optional WorldSamplerConfig. It returns
World records with sampled parameters and an episode seed. CommandSchedule
uses a world, episode duration, and random generator to build commands.

>>> from deep.s0.sampler import WorldSampler
>>> world = WorldSampler().draw(seed=7)
>>> matrix, column_names = world.to_matrix()
"""
