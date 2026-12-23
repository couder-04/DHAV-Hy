"""Template: plug ANY policy into the benchmark.

    python -m envsuite real --policy examples/custom_policy_template.py --out report

The benchmark calls your policy like this, every 20 ms (50 Hz):

    obs    = float array, shape (OBS_DIM,)   # default 360 = 6 history frames x 60 numbers
    action = policy.act(obs)                 # float array, shape (16,)

Layout, joint order and action scaling are documented in README.md ("The policy contract") and
printed by ``envsuite.contract.obs_spec()`` / ``action_spec()``.

Three situations:

1. Your policy already uses the default contract (60-number frame, 6-frame history, 16 actions):
   just return it from ``act``. Nothing else to do.

2. It ships a ``deploy.yaml`` next to the weights (``.pt`` / ``.onnx``): pass the weights file and
   the contract is read from that yaml automatically; no wrapper needed:
       python -m envsuite real --policy path/to/model.pt --out report

3. Its observation is built differently (other history length, extra terms such as a gait phase,
   a different ordering, an internal state machine ...): write a thin wrapper like the one below.
   It receives the benchmark's observation, rebuilds whatever your policy expects, runs it, and
   returns the 16 raw actions. ``reset`` is called at the start of every trial: clear any state.
"""

import numpy as np

from envsuite.contract import ACT_DIM, OBS_DIM, Contract, obs_spec


class MyPolicy:
    # Optional: declare a different contract (history length, joint order, scales ...).
    # Build it from a deploy.yaml:  contract = Contract.from_deploy_yaml("path/to/deploy.yaml")
    contract = Contract()

    def __init__(self):
        # Load your model here (torch.jit.load, onnxruntime.InferenceSession, ...).
        self.model = None
        self.state = None

    def reset(self, seed: int = 0):
        """Called at the start of every trial (the benchmark passes a seed). Clear internal state."""
        self.state = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        assert obs.shape == (OBS_DIM,), f"expected {OBS_DIM} observation numbers, got {obs.shape}"
        # ---- replace this block with your policy -------------------------------------------
        # x = rebuild_my_observation(obs)         # e.g. slice the newest frame, add a gait phase
        # action = self.model(x)                  # run the network
        action = np.zeros(ACT_DIM)                # placeholder: hold the default stance
        # ------------------------------------------------------------------------------------
        return np.asarray(action, dtype=np.float64).reshape(ACT_DIM)


def make_policy():
    return MyPolicy()


if __name__ == "__main__":        # print the observation layout the benchmark gives you
    import json
    print(json.dumps(obs_spec(), indent=1)[:1500])
