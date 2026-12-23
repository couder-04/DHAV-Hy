"""S4 observations: actor layout E0 (S1 + S2 + S3), S2 belief stage, critic privileged inputs."""

from deep.s4.observations.belief import BeliefStage, StreamingBelief, load_belief_network
from deep.s4.observations.layout import (
    S2_BELIEF_SIZE,
    S3_CONTRACT_SIZE,
    ActorObservationLayout,
    assemble_actor_observations,
)
from deep.s4.observations.privileged import (
    PRIVILEGED_STATE_FIELDS,
    assemble_critic_observations,
    privileged_state,
    privileged_state_size,
)

__all__ = [
    "PRIVILEGED_STATE_FIELDS",
    "S2_BELIEF_SIZE",
    "S3_CONTRACT_SIZE",
    "ActorObservationLayout",
    "BeliefStage",
    "StreamingBelief",
    "assemble_actor_observations",
    "assemble_critic_observations",
    "load_belief_network",
    "privileged_state",
    "privileged_state_size",
]
