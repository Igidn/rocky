"""Output heads that turn trunk features into policy distribution parameters.

Each head is a small, independent ``nn.Module`` that consumes a
``(N, hidden_size)`` feature block and produces one piece of the hybrid policy
output: the continuous-action Gaussian parameters, the discrete trigger
logits, or the scalar value estimate.  :class:`HeadOutputs` bundles the three
head results so the sequence policy can assemble a
:class:`~solitire.policy.types.PolicyOutput` in one place.

The heads contain no sequence logic; they operate on whatever leading shape the
trunk emits and only touch the last feature dimension.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..config import PolicyConfig
from .types import ACTION_DIM, TRIGGER_DIM, PolicyOutput

__all__ = ["GaussianHead", "HeadOutputs", "TriggerHead", "ValueHead"]

# Bounds for the learned log standard deviation.  The lower bound keeps the
# Gaussian from collapsing to a point mass (which would make the log-density
# unbounded), while the upper bound stops the exploration noise from blowing up
# early in training.
LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
LOG_STD_INIT = -1.0


def _resolve_hidden(cfg: PolicyConfig | int) -> int:
    """Return the feature width, accepting a config or a bare integer."""
    hidden = cfg if isinstance(cfg, int) else cfg.hidden_size
    hidden = int(hidden)
    if hidden <= 0:
        raise ValueError(f"hidden size must be positive, got {hidden}")
    return hidden


def _resolve_action_dim(cfg: PolicyConfig | int, action_dim: int | None) -> int:
    """Return the continuous-action width from an override or the config."""
    if action_dim is None:
        action_dim = getattr(cfg, "action_dim", ACTION_DIM)
    action_dim = int(action_dim)
    if action_dim <= 0:
        raise ValueError(f"action dimension must be positive, got {action_dim}")
    return action_dim


def _check_features(features: Tensor, hidden_size: int) -> None:
    """Validate that the last feature dimension matches the head width."""
    if not isinstance(features, Tensor):
        raise TypeError(
            f"features must be a torch.Tensor, got {type(features).__name__}"
        )
    if features.dim() == 0 or features.shape[-1] != hidden_size:
        raise ValueError(
            f"features must have last dimension {hidden_size}, "
            f"got shape {tuple(features.shape)}"
        )


def _init_linear(layer: nn.Linear, gain: float) -> None:
    """Orthogonally initialise ``layer`` with a zero bias.

    The initialisation draws from PyTorch's global RNG, so a fixed seed
    reproduces the parameters exactly while different seeds give independent
    heads.
    """
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


@dataclass
class HeadOutputs:
    """Bundle of the tensors produced by the policy heads.

    Attributes
    ----------
    a_mean:
        ``(N, action_dim)`` Gaussian mean in physical action units.
    a_log_std:
        ``(N, action_dim)`` Gaussian log standard deviation, already clamped.
    trigger_logits:
        ``(N, trigger_dim)`` independent Bernoulli logits.
    value:
        ``(N,)`` scalar critic estimate.
    """

    a_mean: Tensor
    a_log_std: Tensor
    trigger_logits: Tensor
    value: Tensor

    def to_policy_output(self) -> PolicyOutput:
        """Assemble the bundled tensors into a :class:`PolicyOutput`."""
        return PolicyOutput(
            a_mean=self.a_mean,
            a_log_std=self.a_log_std,
            trigger_logits=self.trigger_logits,
            value=self.value,
        )


class GaussianHead(nn.Module):
    """Diagonal Gaussian head over the continuous action block.

    The head predicts a state-dependent mean and a state-independent, learned
    log standard deviation per action dimension.  Actions stay in physical
    units -- no squashing is applied, since feasibility is handled downstream.
    The log standard deviation is clamped to ``[LOG_STD_MIN, LOG_STD_MAX]`` so
    the returned distribution always has a finite, positive scale.

    Parameters
    ----------
    cfg:
        Policy configuration supplying ``hidden_size`` (and ``action_dim``
        when no override is given).  A bare integer is accepted as the hidden
        size.
    action_dim:
        Optional override for the number of continuous action dimensions.
    """

    LOG_STD_MIN = LOG_STD_MIN
    LOG_STD_MAX = LOG_STD_MAX

    def __init__(
        self, cfg: PolicyConfig | int, action_dim: int | None = None
    ) -> None:
        super().__init__()
        self.hidden_size = _resolve_hidden(cfg)
        self.action_dim = _resolve_action_dim(cfg, action_dim)

        self.mean = nn.Linear(self.hidden_size, self.action_dim)
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), LOG_STD_INIT, dtype=torch.float32)
        )
        _init_linear(self.mean, gain=0.01)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(mean, log_std)``, each shaped ``(..., action_dim)``."""
        _check_features(features, self.hidden_size)
        mean = self.mean(features)
        log_std = self.log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        log_std = log_std.to(dtype=mean.dtype, device=mean.device)
        return mean, log_std.expand_as(mean)


class TriggerHead(nn.Module):
    """Bernoulli head for the discrete event triggers.

    Each trigger is modelled independently, so the head emits one logit per
    trigger with no coupling between them.  Callers apply a sigmoid (or feed
    the logits straight into a Bernoulli distribution).

    Parameters
    ----------
    cfg:
        Policy configuration supplying ``hidden_size``.  A bare integer is
        accepted as the hidden size.
    trigger_dim:
        Number of independent triggers.
    """

    def __init__(
        self, cfg: PolicyConfig | int, trigger_dim: int = TRIGGER_DIM
    ) -> None:
        super().__init__()
        self.hidden_size = _resolve_hidden(cfg)
        self.trigger_dim = int(trigger_dim)
        if self.trigger_dim <= 0:
            raise ValueError(
                f"trigger dimension must be positive, got {self.trigger_dim}"
            )

        self.logits = nn.Linear(self.hidden_size, self.trigger_dim)
        _init_linear(self.logits, gain=0.01)

    def forward(self, features: Tensor) -> Tensor:
        """Return trigger logits shaped ``(..., trigger_dim)``."""
        _check_features(features, self.hidden_size)
        return self.logits(features)


class ValueHead(nn.Module):
    """Scalar critic head.

    Projects the trunk features to a single value estimate per batch element.

    Parameters
    ----------
    cfg:
        Policy configuration supplying ``hidden_size``.  A bare integer is
        accepted as the hidden size.
    """

    def __init__(self, cfg: PolicyConfig | int) -> None:
        super().__init__()
        self.hidden_size = _resolve_hidden(cfg)
        self.value = nn.Linear(self.hidden_size, 1)
        _init_linear(self.value, gain=1.0)

    def forward(self, features: Tensor) -> Tensor:
        """Return the value estimate shaped ``(...,)``."""
        _check_features(features, self.hidden_size)
        return self.value(features).squeeze(-1)
