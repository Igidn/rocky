"""Learned policy: shared types, sequence trunks, heads, injection and wiring."""

from __future__ import annotations

from .heads import GaussianHead, HeadOutputs, TriggerHead, ValueHead
from .injection import MODE_COUNT, StateInjection
from .sequence import SequencePolicy, sequence_policy_from_config
from .trunks import (
    GRUTrunk,
    MambaTrunk,
    MLPTrunk,
    SequenceTrunk,
    TransformerTrunk,
    build_trunk,
)
from .types import Actor, PolicyOutput, SequenceState, entropy, log_prob

__all__ = [
    "Actor",
    "GRUTrunk",
    "GaussianHead",
    "HeadOutputs",
    "MODE_COUNT",
    "MambaTrunk",
    "MLPTrunk",
    "PolicyOutput",
    "SequencePolicy",
    "SequenceState",
    "SequenceTrunk",
    "StateInjection",
    "TransformerTrunk",
    "TriggerHead",
    "ValueHead",
    "build_trunk",
    "entropy",
    "log_prob",
    "sequence_policy_from_config",
]
