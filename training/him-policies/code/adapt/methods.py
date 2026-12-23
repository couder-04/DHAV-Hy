"""Method registry: how each method rewrites a base runner config.

``apply_method(rl_cfg, name)`` returns a copy of the base task's runner cfg
with the actor/algorithm swapped for the method's plug-ins. Everything else —
env, rewards, curriculum, PPO hyperparameters, network head widths — stays
the base task's, so arms differ only in the method.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field

from mjlab.rl import RslRlModelCfg, RslRlPpoAlgorithmCfg

ACTOR_CLASS = "adapt.actor:AdaptActor"
ALGO_CLASS = "adapt.algorithm:AdaptPPO"
DAGGER_ALGO_CLASS = "adapt.dagger:DaggerPPO"
BASELINE_ALGO_CLASS = "adapt.telemetry:TelemetryPPO"


@dataclass
class AdaptModelCfg(RslRlModelCfg):
    method: str = "estimator"
    method_cfg: dict = field(default_factory=dict)


@dataclass
class AdaptPpoCfg(RslRlPpoAlgorithmCfg):
    aux_learning_rate: float = 1.0e-3
    aux_num_epochs: int = 5
    aux_num_mini_batches: int = 4
    aux_max_grad_norm: float = 10.0
    ppo_enabled: bool = True
    dagger: dict = field(default_factory=dict)  # DAgger students only (adapt.dagger)


# name -> (actor method, method_cfg overrides, algorithm overrides)
METHODS: dict[str, tuple[str | None, dict, dict]] = {
    "baseline": (None, {}, {}),  # the stock MLP on the full history, stock PPO
    "estimator": ("estimator", {}, {}),
    "him": ("him", {}, {}),
    "dreamwaq": ("dreamwaq", {}, {}),
    "cts": ("cts", {}, {}),
    "rma_teacher": ("rma", {"phase": "teacher"}, {}),
    "rma_adapt": ("rma", {"phase": "adapt"}, {"ppo_enabled": False}),
    # Privileged terrain specialists (not deployable), then DAgger into a blind student.
    "ppo_expert": ("expert", {"prior": "none"}, {}),
    "mpc_expert": ("expert", {"prior": "mpc", "init_std": 0.5}, {}),
    "dagger_mpc": ("estimator", {}, {"class_name": DAGGER_ALGO_CLASS}),
    "dagger_ppo": ("estimator", {}, {"class_name": DAGGER_ALGO_CLASS}),
    # Round-1 networks, before the paper audit: load and reproduce older checkpoints.
    "estimator_v1": ("estimator", {"aux_heads": False}, {}),
    "him_v1": ("him", {"target": "next_frame", "target_hidden": (512, 256, 128),
                       "temperature": 0.2}, {}),
    "dreamwaq_v1": ("dreamwaq", {"enc_hidden": (256, 128), "decoder_input": "velocity_latent",
                                 "adaboot": False}, {}),
    "rma_teacher_v1": ("rma", {"phase": "teacher", "teacher_input": "critic", "encoder": "mlp"}, {}),
    "rma_adapt_v1": ("rma", {"phase": "adapt", "teacher_input": "critic", "encoder": "mlp"},
                     {"ppo_enabled": False}),
}


def apply_method(rl_cfg, name: str):
    if name not in METHODS:
        raise SystemExit(f"[adapt] unknown method {name!r}; choose from {sorted(METHODS)}")
    method, method_cfg, algo_over = METHODS[name]
    method_cfg = dict(method_cfg)
    init_std = method_cfg.pop("init_std", None)
    cfg = copy.deepcopy(rl_cfg)
    if method is None:
        # Stock MLP and PPO maths; only the diagnostics are added.
        cfg.algorithm.class_name = BASELINE_ALGO_CLASS
        return cfg
    actor_fields = {f.name: getattr(cfg.actor, f.name) for f in dataclasses.fields(cfg.actor)}
    actor_fields.update(class_name=ACTOR_CLASS, method=method, method_cfg=method_cfg)
    if init_std is not None and actor_fields.get("distribution_cfg"):
        actor_fields["distribution_cfg"] = {**actor_fields["distribution_cfg"], "init_std": init_std}
    cfg.actor = AdaptModelCfg(**actor_fields)
    algo_fields = {f.name: getattr(cfg.algorithm, f.name) for f in dataclasses.fields(cfg.algorithm)}
    algo_fields.update(class_name=ALGO_CLASS)
    algo_fields.update(algo_over)
    cfg.algorithm = AdaptPpoCfg(**algo_fields)
    return cfg


# DAgger student -> the expert method its teachers were trained with.
DAGGER_TEACHER = {"dagger_mpc": "mpc_expert", "dagger_ppo": "ppo_expert"}


def task_suffix(name: str) -> str:
    """CamelCase suffix with no dashes (the stack splits task ids on '-')."""
    return "Adapt" + "".join(p.capitalize() for p in name.split("_"))
