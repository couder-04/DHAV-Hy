"""Build Stage 2 predictors for evaluator channels and H1 history features.

Episode arms consume padded channel histories or stream one tick at a time.
Guesser consumes prebuilt H1 feature rows. Both return standardised head tensors
from forward and physical-unit predictions from predict. GuesserConfig reads
checkpoint settings, and ARCHS describes the episode models built on Base.

    from deep.s2.networks import GuesserConfig, build
    config = GuesserConfig.from_dict(checkpoint["cfg"])
    model = build(config, 0)
"""

from deep.s2.networks.attention import AttnFull
from deep.s2.networks.base import Base
from deep.s2.networks.config import ACTIVATIONS, LOG_SIGMA_RANGE, GuesserConfig
from deep.s2.networks.fades import t_eff_from_bank
from deep.s2.networks.gru import MTGRU, MTGRUSpread
from deep.s2.networks.h1 import Core, Guesser
from deep.s2.networks.h1_attention import Attention
from deep.s2.networks.h1_legacy import LearnedEMA, SequenceGuesser
from deep.s2.networks.h1_parts import (
    Heads,
    Scalers,
    ScalerSamples,
    migrate_checkpoint,
    set_logit_shift,
    to_units,
)
from deep.s2.networks.h1_sequence import H1Sequence
from deep.s2.networks.lru import LRU, LRUWide
from deep.s2.networks.mlp import MLP5
from deep.s2.networks.registry import ARCHS, ArchSpec, build, solve_scale, weight_counts
from deep.s2.networks.tcn import TCN, EvidenceStore, TCNStore
from deep.s2.networks.tokens import Tokens

__all__ = [
    "ACTIVATIONS",
    "ARCHS",
    "LOG_SIGMA_RANGE",
    "LRU",
    "MLP5",
    "MTGRU",
    "TCN",
    "ArchSpec",
    "Attention",
    "AttnFull",
    "Base",
    "Core",
    "EvidenceStore",
    "Guesser",
    "GuesserConfig",
    "H1Sequence",
    "Heads",
    "LRUWide",
    "LearnedEMA",
    "MTGRUSpread",
    "ScalerSamples",
    "Scalers",
    "SequenceGuesser",
    "TCNStore",
    "Tokens",
    "build",
    "migrate_checkpoint",
    "set_logit_shift",
    "solve_scale",
    "t_eff_from_bank",
    "to_units",
    "weight_counts",
]
