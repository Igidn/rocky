"""Sequence policy that wires a trunk, state injection and output heads.

``SequencePolicy`` is the single entry point used by training and evaluation:
it maps a flat observation to the hybrid policy distribution parameters and
advances the recurrent carry.  It owns three pieces of bookkeeping that the
individual building blocks deliberately leave to the caller:

* the recurrent carry, carried between calls as a :class:`SequenceState`;
* the trigger cadence -- the trigger head is refreshed every fourth policy
  step and its previous logits are held in between;
* truncated backpropagation through time, which detaches the carry at every
  ``context_window`` boundary.

The module contains no loss functions and no optimiser logic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn

from ..config import PolicyConfig
from ..env.booster_env import ACTION_DIM
from ..env.obs import OBS_BLOCKS, OBS_DIM
from .heads import GaussianHead, TriggerHead, ValueHead
from .injection import StateInjection
from .trunks import SequenceTrunk, build_trunk
from .types import TRIGGER_DIM, PolicyOutput, SequenceState

__all__ = ["SequencePolicy", "sequence_policy_from_config"]

#: Number of policy steps between trigger-head evaluations.
TRIGGER_EVERY = 4

#: Number of continuous event features consumed by the injection module.
_EVENT_DIM = 4


def _obs_block_slice(name: str) -> slice:
    """Return the slice of ``name`` within the flat observation vector."""
    start = 0
    for block, dim in OBS_BLOCKS:
        if block == name:
            return slice(start, start + dim)
        start += dim
    raise KeyError(f"unknown observation block {name!r}")


_MODE_SLICE = _obs_block_slice("mode_onehot")
_EVENT_SLICE = _obs_block_slice("event_flags")


@dataclass
class _Carry(SequenceState):
    """Sequence state plus the trigger logits held between evaluations.

    The extra field stays private to the policy: callers only rely on the
    ``trunk`` and ``step`` fields of :class:`SequenceState`.
    """

    trigger_logits: Tensor | None = None


def _detach(value: Any) -> Any:
    """Recursively detach tensors inside a trunk carry."""
    if isinstance(value, Tensor):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach(item) for item in value)
    if isinstance(value, list):
        return [_detach(item) for item in value]
    if isinstance(value, dict):
        return {key: _detach(item) for key, item in value.items()}
    return value


def _stack_outputs(outputs: list[PolicyOutput]) -> PolicyOutput:
    """Stack per-step outputs along a new leading time dimension."""
    return PolicyOutput(
        a_mean=torch.stack([out.a_mean for out in outputs]),
        a_log_std=torch.stack([out.a_log_std for out in outputs]),
        trigger_logits=torch.stack([out.trigger_logits for out in outputs]),
        value=torch.stack([out.value for out in outputs]),
    )


class SequencePolicy(nn.Module):
    """Hybrid actor-critic built from a sequence trunk and three heads.

    Parameters
    ----------
    cfg:
        Policy configuration.  ``obs_dim`` and ``action_dim`` are overridden
        by the explicit constructor arguments so the trunk and heads always
        agree on their input/output widths.
    obs_dim:
        Width of the flat observation accepted by :meth:`act`.
    action_dim:
        Width of the continuous action block (the four trigger logits are
        appended by the trigger head, giving ``action_dim + 4`` deployment
        columns).
    """

    def __init__(
        self,
        cfg: PolicyConfig,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        if obs_dim <= 0:
            raise ValueError(f"obs_dim must be positive, got {obs_dim}")
        if action_dim <= 0:
            raise ValueError(f"action_dim must be positive, got {action_dim}")

        cfg = replace(cfg, obs_dim=int(obs_dim), action_dim=int(action_dim))
        self.cfg = cfg
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.context_window = max(1, int(cfg.context_window))
        self.trigger_every = TRIGGER_EVERY

        self.trunk: SequenceTrunk = build_trunk(cfg.trunk, cfg)
        self.injection = StateInjection.from_config(cfg, event_dim=_EVENT_DIM)
        self.gaussian = GaussianHead(cfg, action_dim=self.action_dim)
        self.trigger = TriggerHead(cfg, trigger_dim=TRIGGER_DIM)
        self.value = ValueHead(cfg)

    # ------------------------------------------------------------------
    # State handling
    # ------------------------------------------------------------------
    def _device(self) -> torch.device:
        for param in self.parameters():
            return param.device
        return torch.device("cpu")

    def initial_state(
        self, batch: int, device: torch.device | str | None = None
    ) -> SequenceState:
        """Return a zeroed carry for ``batch`` independent sequences."""
        if batch <= 0:
            raise ValueError(f"batch must be positive, got {batch}")
        device = torch.device(device) if device is not None else self._device()
        trunk = self.trunk.init_state(batch, device=device)
        step = torch.zeros(batch, dtype=torch.long, device=device)
        return _Carry(trunk=trunk, step=step, trigger_logits=None)

    def _coerce_state(self, state: SequenceState, device: torch.device) -> _Carry:
        if not isinstance(state, SequenceState):
            raise TypeError(
                f"state must be a SequenceState, got {type(state).__name__}"
            )
        step = state.step
        if not isinstance(step, Tensor):
            raise TypeError(f"state.step must be a torch.Tensor, got {type(step).__name__}")
        step = step.to(device=device, dtype=torch.long)
        if isinstance(state, _Carry):
            logits = state.trigger_logits
            if isinstance(logits, Tensor) and logits.device != device:
                logits = logits.to(device)
            return _Carry(trunk=state.trunk, step=step, trigger_logits=logits)
        return _Carry(trunk=state.trunk, step=step, trigger_logits=None)

    def _truncate(self, carry: _Carry) -> _Carry:
        """Detach the carry at a truncated-BPTT window boundary."""
        boundary = (carry.step % self.context_window) == 0
        if not bool(boundary.any()):
            return carry
        logits = carry.trigger_logits
        return _Carry(
            trunk=_detach(carry.trunk),
            step=carry.step,
            trigger_logits=None if logits is None else logits.detach(),
        )

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------
    def _check_obs(self, obs: Tensor) -> None:
        if not isinstance(obs, Tensor):
            raise TypeError(f"obs must be a torch.Tensor, got {type(obs).__name__}")
        if obs.dim() not in (2, 3):
            raise ValueError(
                f"obs must be (N, {self.obs_dim}) or (T, N, {self.obs_dim}), "
                f"got {tuple(obs.shape)}"
            )
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"obs must have last dimension {self.obs_dim}, got {tuple(obs.shape)}"
            )

    def _mode_event(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Recover the mode index and event features from the observation."""
        lead = obs.shape[:-1]
        if obs.shape[-1] < OBS_DIM:
            mode = torch.zeros(lead, dtype=torch.long, device=obs.device)
            event = obs.new_zeros(*lead, _EVENT_DIM)
            return mode, event

        mode_onehot = obs[..., _MODE_SLICE]
        mode = mode_onehot.argmax(dim=-1)
        event = obs[..., _EVENT_SLICE]
        return mode, event

    # ------------------------------------------------------------------
    # Core step
    # ------------------------------------------------------------------
    def _step(self, obs: Tensor, carry: _Carry) -> tuple[PolicyOutput, _Carry]:
        hidden, trunk = self.trunk(obs, carry.trunk)
        mode, event = self._mode_event(obs)
        hidden = self.injection(hidden, mode, event)

        a_mean, a_log_std = self.gaussian(hidden)
        value = self.value(hidden)

        batch = obs.shape[0]
        cached = carry.trigger_logits
        if cached is not None and cached.shape != (batch, TRIGGER_DIM):
            cached = None

        refresh = (carry.step % self.trigger_every) == 0
        if cached is None:
            trigger_logits = self.trigger(hidden)
        elif bool(refresh.any()):
            fresh = self.trigger(hidden)
            trigger_logits = torch.where(refresh.unsqueeze(-1), fresh, cached)
        else:
            trigger_logits = cached

        output = PolicyOutput(
            a_mean=a_mean,
            a_log_std=a_log_std,
            trigger_logits=trigger_logits,
            value=value,
        )
        next_carry = _Carry(
            trunk=trunk,
            step=carry.step + 1,
            trigger_logits=trigger_logits,
        )
        return output, next_carry

    def _run(
        self, obs: Tensor, state: SequenceState | None
    ) -> tuple[PolicyOutput, SequenceState]:
        self._check_obs(obs)
        batch = obs.shape[-2] if obs.dim() == 3 else obs.shape[0]
        if state is None:
            state = self.initial_state(batch, device=obs.device)
        carry = self._coerce_state(state, obs.device)
        if carry.step.shape != (batch,):
            raise ValueError(
                f"state.step must have shape ({batch},), got {tuple(carry.step.shape)}"
            )

        if obs.dim() == 2:
            output, carry = self._step(obs, carry)
            return output, self._truncate(carry)

        outputs: list[PolicyOutput] = []
        for index in range(obs.shape[0]):
            output, carry = self._step(obs[index], carry)
            carry = self._truncate(carry)
            outputs.append(output)
        return _stack_outputs(outputs), carry

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def act(
        self, obs: Tensor, state: SequenceState | None = None
    ) -> tuple[PolicyOutput, SequenceState]:
        """Return the policy distribution parameters and the next carry.

        ``obs`` is either one step ``(N, obs_dim)`` or a sequence
        ``(T, N, obs_dim)``.  The continuous block is an unbounded diagonal
        Gaussian and the trigger block four independent Bernoulli logits; the
        returned tensors are the parameters those distributions are sampled
        from.  Trigger logits only refresh every :data:`TRIGGER_EVERY` steps.
        """
        return self._run(obs, state)

    def evaluate_actions(
        self,
        obs: Tensor,
        actions: Tensor,
        triggers: Tensor,
        state: SequenceState | None = None,
    ) -> tuple[PolicyOutput, SequenceState]:
        """Return the same head outputs as :meth:`act` for given actions.

        PPO needs the distribution parameters that scored the stored actions;
        no sampling happens here, so the result is identical to :meth:`act`
        for the same observation and carry.
        """
        lead = obs.shape[:-1] if isinstance(obs, Tensor) else ()
        if not isinstance(actions, Tensor) or actions.shape[-1:] != (self.action_dim,):
            got = tuple(actions.shape) if isinstance(actions, Tensor) else type(actions).__name__
            raise ValueError(
                f"actions must have last dimension {self.action_dim}, got {got}"
            )
        if not isinstance(triggers, Tensor) or triggers.shape[-1:] != (TRIGGER_DIM,):
            got = tuple(triggers.shape) if isinstance(triggers, Tensor) else type(triggers).__name__
            raise ValueError(
                f"triggers must have last dimension {TRIGGER_DIM}, got {got}"
            )
        if actions.shape[:-1] != lead or triggers.shape[:-1] != lead:
            raise ValueError(
                "actions and triggers must match the observation batch shape "
                f"{tuple(lead)}"
            )
        return self._run(obs, state)


def sequence_policy_from_config(
    cfg: PolicyConfig,
    obs_dim: int = OBS_DIM,
    action_dim: int = ACTION_DIM,
) -> SequencePolicy:
    """Build a :class:`SequencePolicy` from a policy configuration."""
    return SequencePolicy(cfg, obs_dim=obs_dim, action_dim=action_dim)
