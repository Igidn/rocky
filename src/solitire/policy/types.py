"""Shared types and probability helpers for the learned policy.

The policy emits a hybrid action: a continuous block (5-D diagonal Gaussian in
physical units) and a discrete trigger block (4 independent Bernoulli logits).
Everything here is pure torch so the types can be reused by any trunk or head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "Actor",
    "PolicyOutput",
    "SequenceState",
    "entropy",
    "log_prob",
]

ACTION_DIM = 5
TRIGGER_DIM = 4

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_2PIE = 0.5 * math.log(2.0 * math.pi * math.e)


@dataclass
class SequenceState:
    """Recurrent carry between policy calls.

    ``trunk`` is opaque to callers: a GRU hidden state, a Mamba state, a KV
    cache, or ``None`` for memoryless trunks.  ``step`` counts policy steps
    since the episode reset and is shaped ``(N,)``.
    """

    trunk: Any
    step: Tensor


@dataclass
class PolicyOutput:
    """Distribution parameters produced by the policy heads.

    ``a_mean`` / ``a_log_std`` parameterize the 5-D Gaussian in physical
    units, ``trigger_logits`` the 4 Bernoulli trigger probabilities, and
    ``value`` the critic estimate.  The leading dimension is the batch ``N``.
    """

    a_mean: Tensor  # (N, 5) physical units
    a_log_std: Tensor  # (N, 5)
    trigger_logits: Tensor  # (N, 4)
    value: Tensor  # (N,)


def _require_tensor(name: str, value: Any) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _require_last_dim(name: str, value: Tensor, size: int) -> None:
    if value.dim() == 0:
        raise ValueError(f"{name} must have at least one dimension, got a scalar")
    if value.shape[-1] != size:
        raise ValueError(
            f"{name} must have last dimension {size}, got shape {tuple(value.shape)}"
        )


def _validate_output(output: PolicyOutput) -> None:
    """Check that a :class:`PolicyOutput` is internally consistent."""
    if not isinstance(output, PolicyOutput):
        raise TypeError(f"output must be a PolicyOutput, got {type(output).__name__}")

    a_mean = _require_tensor("a_mean", output.a_mean)
    a_log_std = _require_tensor("a_log_std", output.a_log_std)
    trigger_logits = _require_tensor("trigger_logits", output.trigger_logits)
    value = _require_tensor("value", output.value)

    _require_last_dim("a_mean", a_mean, ACTION_DIM)
    _require_last_dim("a_log_std", a_log_std, ACTION_DIM)
    _require_last_dim("trigger_logits", trigger_logits, TRIGGER_DIM)

    if a_log_std.shape != a_mean.shape:
        raise ValueError(
            "a_log_std must match a_mean shape "
            f"{tuple(a_mean.shape)}, got {tuple(a_log_std.shape)}"
        )
    if trigger_logits.shape[:-1] != a_mean.shape[:-1]:
        raise ValueError(
            "trigger_logits leading shape must match a_mean leading shape "
            f"{tuple(a_mean.shape[:-1])}, got {tuple(trigger_logits.shape[:-1])}"
        )
    if value.shape != a_mean.shape[:-1]:
        raise ValueError(
            "value must have shape "
            f"{tuple(a_mean.shape[:-1])}, got {tuple(value.shape)}"
        )


def _broadcast_leading(*shapes: torch.Size) -> torch.Size:
    try:
        return torch.broadcast_shapes(*shapes)
    except RuntimeError as exc:
        raise ValueError(
            "leading dimensions are not broadcastable: "
            + ", ".join(str(tuple(shape)) for shape in shapes)
        ) from exc


def log_prob(output: PolicyOutput, actions: Tensor, triggers: Tensor) -> Tensor:
    """Log probability of ``actions`` and ``triggers`` under ``output``.

    ``actions`` is compared against the 5-D Gaussian and ``triggers`` against
    the 4 Bernoulli logits.  ``triggers`` may be bool or a float in ``[0, 1]``;
    soft targets are scored as their Bernoulli cross-entropy.  The result is
    summed over the action and trigger dimensions, giving shape ``(N,)`` or the
    broadcast leading shape.
    """
    _validate_output(output)

    actions = _require_tensor("actions", actions)
    triggers = _require_tensor("triggers", triggers)
    _require_last_dim("actions", actions, ACTION_DIM)
    _require_last_dim("triggers", triggers, TRIGGER_DIM)

    lead = _broadcast_leading(
        output.a_mean.shape[:-1],
        actions.shape[:-1],
        output.trigger_logits.shape[:-1],
        triggers.shape[:-1],
    )

    # Gaussian log-density, kept in log-std space to avoid forming a variance.
    centered = (actions - output.a_mean) * torch.exp(-output.a_log_std)
    gauss = -0.5 * centered.square() - output.a_log_std - _HALF_LOG_2PI
    gauss = gauss.sum(dim=-1)

    targets = triggers.to(dtype=output.trigger_logits.dtype)
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError("triggers must be bool or values in [0, 1]")
    logits = output.trigger_logits.expand(*lead, TRIGGER_DIM)
    targets = targets.expand(*lead, TRIGGER_DIM)
    bernoulli = -F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    bernoulli = bernoulli.sum(dim=-1)

    return gauss + bernoulli


def entropy(output: PolicyOutput) -> Tensor:
    """Summed entropy of the Gaussian and Bernoulli blocks.

    Each Gaussian dimension contributes its differential entropy and each
    trigger its categorical entropy, giving shape ``(N,)``.
    """
    _validate_output(output)

    gauss = (_HALF_LOG_2PIE + output.a_log_std).sum(dim=-1)

    # H(sigmoid(z)) = softplus(-|z|) + |z| * sigmoid(-|z|), stable for large |z|.
    abs_logits = output.trigger_logits.abs()
    bernoulli = F.softplus(-abs_logits) + abs_logits * torch.sigmoid(-abs_logits)
    bernoulli = bernoulli.sum(dim=-1)

    return gauss + bernoulli


@runtime_checkable
class Actor(Protocol):
    """Interface implemented by the policy network."""

    def act(
        self, obs: Tensor, state: SequenceState | None = None
    ) -> tuple[PolicyOutput, SequenceState]:
        """Sample an action and advance the recurrent state."""
        ...

    def evaluate_actions(
        self,
        obs: Tensor,
        actions: Tensor,
        triggers: Tensor,
        state: SequenceState | None = None,
    ) -> tuple[PolicyOutput, SequenceState]:
        """Score given actions and advance the recurrent state."""
        ...
