"""Runner cfg for the DRACO race tasks.

Actor stays the repo's plain 512-256-128 ELU MLP (deploy contract). Only the
ALGORITHM changes: ``RacePPO`` (CaT + aux head) with rsl-rl's mirror loss.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    dhav1w_phase1_ppo_runner_cfg,
)

RACE_PPO_CLASS = "xterra_loco.mjlab.tasks.velocity.config.dhav1w.race.race_ppo:RacePPO"
RACE_MIRROR_FN = "xterra_loco.mjlab.tasks.velocity.config.dhav1w.race.race_symmetry:race_mirror"


@dataclass
class RacePpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    symmetry_cfg: dict | None = None
    cat_cfg: dict | None = None
    aux_cfg: dict | None = None


def race_ppo_runner_cfg(stage: str = "s2", role: str = "plain") -> RslRlOnPolicyRunnerCfg:
    """role: "plain" (v1 S1/S2/S3), "teacher" (v2: actor also sees the privileged
    aux group), "student" (v2: deployable 360-d actor, critic keeps aux)."""
    cfg = dhav1w_phase1_ppo_runner_cfg()
    base = cfg.algorithm
    alg = RacePpoAlgorithmCfg(**{k: getattr(base, k) for k in base.__dataclass_fields__})
    alg.class_name = RACE_PPO_CLASS
    alg.entropy_coef = 0.005 if stage != "s1" else 0.008
    alg.num_mini_batches = 4
    alg.symmetry_cfg = {
        "data_augmentation_func": RACE_MIRROR_FN,
        "use_data_augmentation": False,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.2,
    }
    alg.cat_cfg = {"enabled": stage != "s1", "ramp_iters": 1500 if stage == "s2" else 300}
    alg.aux_cfg = {"enabled": True, "coef": 0.5}
    # Ablations for the technical report: RACE_ABLATE="cat,aux,mirror,..."
    ablate = {s.strip() for s in os.environ.get("RACE_ABLATE", "").split(",") if s.strip()}
    if "cat" in ablate:
        alg.cat_cfg["enabled"] = False
    if "aux" in ablate:
        alg.aux_cfg["enabled"] = False
    if "mirror" in ablate:
        alg.symmetry_cfg = None
    if role in ("teacher", "student"):
        alg.cat_cfg = {"enabled": "cat" not in ablate, "mode": "lagrange"}
        cfg.obs_groups = {"actor": ("actor", "aux") if role == "teacher" else ("actor",),
                          "critic": ("critic", "aux")}
        # The teacher already SEES aux; an estimator head on it is pointless.
        alg.aux_cfg = {"enabled": role == "student" and "aux" not in ablate, "coef": 0.5}
    if stage in ("ra", "rb", "rf", "rc", "master"):
        # One-notebook pipeline: deployable 360-d actor warm-started from the pilot,
        # asymmetric critic also reads the privileged aux group (new columns start
        # at zero, RaceRunner), CaT ramps in over ~1000 iterations.
        alg.cat_cfg = {"enabled": "cat" not in ablate, "ramp_iters": 1000}
        cfg.obs_groups = {"actor": ("actor",), "critic": ("critic", "aux")}
    cfg.algorithm = alg
    cfg.experiment_name = f"draco_{stage}" if role == "plain" else f"draco_{stage}_{role}"
    cfg.logger = "tensorboard"
    cfg.save_interval = 25  # a Colab disconnect loses at most 25 iterations
    cfg.max_iterations = {"s1": 1500, "s2": 3000, "s3": 1500, "v2": 3000,
                          "ra": 1200, "rb": 1200, "rf": 1200, "rc": 1200, "master": 1500}[stage]
    # RACE_STEPS_PER_ENV: on a small GPU (fewer envs) collect longer rollouts so one
    # iteration still holds ~98k samples (4096 x 24). Iteration counts, the speed
    # gate's episodes-per-decision and the CaT ramp then keep their meaning.
    if os.environ.get("RACE_STEPS_PER_ENV"):
        cfg.num_steps_per_env = int(os.environ["RACE_STEPS_PER_ENV"])
    return cfg
