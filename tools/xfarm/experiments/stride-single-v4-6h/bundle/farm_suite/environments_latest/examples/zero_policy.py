"""Minimal policy: hold the default stance with the wheels braked.

    envsuite run --policy examples/zero_policy.py --out results --scenarios flat_tracking

Observation / action layout: see ``envsuite.contract`` (OBS_DIM, ACT_DIM,
obs_spec(), action_spec()).
"""

import numpy as np

from envsuite.contract import ACT_DIM, OBS_DIM


class ZeroPolicy:
    def reset(self):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        assert obs.shape == (OBS_DIM,)
        return np.zeros(ACT_DIM, dtype=np.float32)


def make_policy():
    return ZeroPolicy()
