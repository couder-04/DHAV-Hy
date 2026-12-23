"""One flag per M2 arm; with every flag off the build is B0's (D71, D84, D85, D97).

Each arm is an optional config (None = off). `build_arm_parts` turns the arms that are on
into what the B0 pieces accept: extra reward terms for the registry
(`deep.s4.terms.with_extra_reward_terms`), extra losses for `PpoLearner`, and schedule hooks
for `PpoRunner`. With `S4ArmConfig()` all three are empty, so the registry, head order, loss
and optimiser are B0's. Arm 4-3 (distillation) is a separate procedure (`deep.s4.distill`);
its flag only tells the job to run it.
"""

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn

from deep.s4.auxiliary import AnchorConfig, AnchorLoss, AuxiliaryConfig, AuxiliaryLoss
from deep.s4.distill import DaggerConfig, TeacherInput
from deep.s4.ppo.extra_loss import ExtraLoss
from deep.s4.references.joint_reference import GaitReference
from deep.s4.references.priors import (
    GaitPriorConfig,
    GaitReferencePrior,
    SteppingPriorConfig,
    SteppingReferencePrior,
)
from deep.s4.terms import TermSpec


@dataclass(frozen=True, kw_only=True)
class DistillationConfig:
    """Arm 4-3: which inputs the teacher reads and the DAgger settings (both required)."""

    teacher_input: TeacherInput
    dagger: DaggerConfig


@dataclass(frozen=True, kw_only=True)
class S4ArmConfig:
    """The M2 arms; each is off (None) unless the run's config sets it.

    Attributes
    ----------
    gait_prior : GaitPriorConfig | None
        M2.1 G1 joint reference with the G2 rhythm (X2 / X6, D85).
    stepping_prior : SteppingPriorConfig | None
        M2.1 Deepak's stepping reference (D84).
    auxiliary : AuxiliaryConfig | None
        M2.3 arm 4-1, Aux-PPO heads.
    anchor : AnchorConfig | None
        M2.3 arm 4-2, fading anchor.
    distillation : DistillationConfig | None
        M2.2 arm 4-3, teacher -> DAgger student -> PPO fine-tune.
    """

    gait_prior: GaitPriorConfig | None = None
    stepping_prior: SteppingPriorConfig | None = None
    auxiliary: AuxiliaryConfig | None = None
    anchor: AnchorConfig | None = None
    distillation: DistillationConfig | None = None


@dataclass(frozen=True, kw_only=True)
class ArmInputs:
    """Run-time objects some arms need (None where the arm is off).

    Attributes
    ----------
    actor_latent_width : int
        Width of the actor trunk output (the last hidden size), for the auxiliary heads.
    gait_reference : GaitReference | None
        The M0.13 extractor output, loaded (gait prior).
    anchor_policy : nn.Module | None
        The frozen anchor (anchor arm).
    """

    actor_latent_width: int
    gait_reference: GaitReference | None = None
    anchor_policy: nn.Module | None = None


@dataclass(frozen=True)
class ArmParts:
    """What the arms that are on add to B0's registry, learner and runner."""

    extra_reward_terms: tuple[TermSpec, ...]
    extra_losses: tuple[ExtraLoss, ...]
    schedule_hooks: tuple[Callable[[float], None], ...]


def _required(value: object, message: str) -> object:
    if value is None:
        raise ValueError(message)
    return value


def build_arm_parts(arms: S4ArmConfig, inputs: ArmInputs) -> ArmParts:
    """Return the extra terms, losses and schedule hooks of the arms that are on."""
    terms: list[TermSpec] = []
    losses: list[ExtraLoss] = []
    hooks: list[Callable[[float], None]] = []
    if arms.gait_prior is not None:
        reference = _required(inputs.gait_reference, "the gait prior needs gait_reference")
        gait_prior = GaitReferencePrior(reference, arms.gait_prior)
        terms.append(gait_prior.term_spec())
        hooks.append(gait_prior.weight.set_training_fraction)
    if arms.stepping_prior is not None:
        stepping_prior = SteppingReferencePrior(arms.stepping_prior)
        terms.append(stepping_prior.term_spec())
        hooks.append(stepping_prior.weight.set_training_fraction)
    if arms.auxiliary is not None:
        losses.append(AuxiliaryLoss(arms.auxiliary, inputs.actor_latent_width))
    if arms.anchor is not None:
        anchor_policy = _required(inputs.anchor_policy, "the anchor arm needs anchor_policy")
        anchor_loss = AnchorLoss(anchor_policy, arms.anchor)
        losses.append(anchor_loss)
        hooks.append(anchor_loss.weight.set_training_fraction)
    return ArmParts(tuple(terms), tuple(losses), tuple(hooks))
