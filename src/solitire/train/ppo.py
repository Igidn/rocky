"""Proximal policy optimisation for the sequence policy.

This module owns the PPO maths and the update loop only: generalised advantage
estimation, the clipped surrogate / value / entropy objective, an optional KL
anchor to a prior actor, and the optimiser step with sequence-aware
minibatching, gradient accumulation, mixed precision and a linear learning-rate
schedule.

Minibatches are drawn over *environment rows* (whole sequences), never over
flattened time steps.  The recurrent carry stored at the start of a rollout
window is sliced for the selected rows and the window is replayed from that
carry, resetting finished rows at episode boundaries so the recurrent state
stays valid.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from typing import Any

import torch
from torch import Tensor

from ..policy.types import PolicyOutput, entropy, log_prob
from .rollout import RolloutBatch

__all__ = [
    "PPOMetrics",
    "PPOTrainer",
    "compute_gae",
    "ppo_loss",
]

#: Numerical floor used when normalising advantages and forming ratios.
_EPS = 1e-8


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _as_tensor(name: str, value: Any) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _same_shape(names: tuple[str, ...], tensors: tuple[Tensor, ...]) -> tuple[int, ...]:
    shape = tuple(tensors[0].shape)
    for name, tensor in zip(names, tensors, strict=True):
        if tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {tuple(tensor.shape)}"
            )
    return shape


# ---------------------------------------------------------------------------
# Generalised advantage estimation
# ---------------------------------------------------------------------------


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    gamma: float,
    lam: float,
    *,
    masks: Tensor | None = None,
    last_values: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return ``(advantages, returns)`` for a window of transitions.

    ``rewards``, ``values`` and ``dones`` share shape ``(T, ...)``; the
    recursion runs backwards over the leading time axis.  A done flag drops the
    value bootstrap at that boundary.  ``masks`` overrides that rule when
    supplied: a value of one means the *next stored value* belongs to the same
    episode, zero means it does not.  When ``masks`` is omitted it is the
    complement of ``dones``.

    A continuation mask alone cannot bootstrap a truncated episode: after an
    auto-reset the next stored value belongs to the new episode, not to the
    state where the old one was cut.  Supply the value of that state through
    ``last_values`` at the end of the window (or extend the window); otherwise
    the truncation is treated like a termination.  ``last_values`` defaults to
    zeros, the only safe choice when the next observation value is unknown.
    """
    rewards = _as_tensor("rewards", rewards)
    values = _as_tensor("values", values)
    dones = _as_tensor("dones", dones)
    if rewards.dim() < 1:
        raise ValueError(f"rewards must have a time axis, got shape {tuple(rewards.shape)}")
    _same_shape(("values", "dones"), (values, dones))
    if tuple(values.shape) != tuple(rewards.shape):
        raise ValueError(
            f"values must match rewards shape {tuple(rewards.shape)}, "
            f"got {tuple(values.shape)}"
        )
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not 0.0 <= float(lam) <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")

    if masks is None:
        continuation = (1.0 - dones.to(rewards.dtype))
    else:
        masks = _as_tensor("masks", masks)
        if tuple(masks.shape) != tuple(rewards.shape):
            raise ValueError(
                f"masks must match rewards shape {tuple(rewards.shape)}, "
                f"got {tuple(masks.shape)}"
            )
        continuation = masks.to(rewards.dtype)

    next_values = torch.empty_like(values)
    next_values[:-1] = values[1:]
    if last_values is None:
        next_values[-1] = 0.0
    else:
        last_values = _as_tensor("last_values", last_values)
        if tuple(last_values.shape) != tuple(values.shape[1:]):
            raise ValueError(
                f"last_values must have shape {tuple(values.shape[1:])}, "
                f"got {tuple(last_values.shape)}"
            )
        next_values[-1] = last_values

    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    for step in range(rewards.shape[0] - 1, -1, -1):
        mask = continuation[step]
        delta = rewards[step] + gamma * next_values[step] * mask - values[step]
        gae = delta + gamma * lam * mask * gae
        advantages[step] = gae

    return advantages, advantages + values


# ---------------------------------------------------------------------------
# Metrics and objective
# ---------------------------------------------------------------------------


@dataclass
class PPOMetrics:
    """Scalar diagnostics from one PPO loss or update.

    Every field is a plain float so the dataclass can be logged directly.
    """

    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0
    kl_anchor: float = 0.0
    total_loss: float = 0.0
    learning_rate: float = 0.0
    entropy_coef: float = 0.0
    kl_coef: float = 0.0
    grad_norm: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Plain ``name -> float`` mapping for logging."""
        return {name: float(value) for name, value in asdict(self).items()}


def _masked_mean(value: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return value.mean()
    weights = mask.to(value.dtype)
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def ppo_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    values: Tensor,
    old_values: Tensor,
    returns: Tensor,
    advantages: Tensor,
    entropies: Tensor,
    *,
    clip: float,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    mask: Tensor | None = None,
    anchor_log_probs: Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[Tensor, PPOMetrics]:
    """Clipped-surrogate PPO loss with value, entropy and optional KL terms.

    All per-sample tensors share shape ``(T, ...)``.  ``mask`` weights valid
    transitions (it is the continuation mask from a rollout window).  When
    ``anchor_log_probs`` is given, ``kl_coef`` weights a sampled KL penalty
    ``E[log pi - log pi_prior]`` towards that prior actor.
    """
    names = (
        "log_probs",
        "old_log_probs",
        "values",
        "old_values",
        "returns",
        "advantages",
        "entropies",
    )
    tensors = (
        log_probs,
        old_log_probs,
        values,
        old_values,
        returns,
        advantages,
        entropies,
    )
    for name, tensor in zip(names, tensors, strict=True):
        _as_tensor(name, tensor)
    _same_shape(names, tensors)
    if clip < 0.0:
        raise ValueError(f"clip must be >= 0, got {clip}")
    if mask is not None:
        _as_tensor("mask", mask)
        if tuple(mask.shape) != tuple(advantages.shape):
            raise ValueError(
                f"mask must match advantages shape {tuple(advantages.shape)}, "
                f"got {tuple(mask.shape)}"
            )
    if anchor_log_probs is not None:
        _as_tensor("anchor_log_probs", anchor_log_probs)
        if tuple(anchor_log_probs.shape) != tuple(log_probs.shape):
            raise ValueError(
                "anchor_log_probs must match log_probs shape "
                f"{tuple(log_probs.shape)}, got {tuple(anchor_log_probs.shape)}"
            )

    log_ratio = log_probs - old_log_probs
    ratio = log_ratio.exp()
    surrogate = torch.min(
        ratio * advantages,
        torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages,
    )
    policy_loss = -_masked_mean(surrogate, mask)

    value_clipped = old_values + torch.clamp(values - old_values, -clip, clip)
    value_loss = _masked_mean(
        torch.maximum((values - returns).square(), (value_clipped - returns).square()),
        mask,
    )

    entropy_mean = _masked_mean(entropies, mask)
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_mean

    kl_anchor = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)
    if anchor_log_probs is not None:
        kl_anchor = _masked_mean(log_probs - anchor_log_probs, mask)
        loss = loss + kl_coef * kl_anchor

    approx_kl = _masked_mean((ratio - 1.0) - log_ratio, mask)
    clip_fraction = _masked_mean(
        ((ratio - 1.0).abs() > clip).to(log_probs.dtype), mask
    )

    metrics = PPOMetrics(
        policy_loss=float(policy_loss.detach()),
        value_loss=float(value_loss.detach()),
        entropy=float(entropy_mean.detach()),
        approx_kl=float(approx_kl.detach()),
        clip_fraction=float(clip_fraction.detach()),
        kl_anchor=float(kl_anchor.detach()),
        total_loss=float(loss.detach()),
    )
    return loss, metrics


# ---------------------------------------------------------------------------
# Tree helpers for the opaque recurrent carry
# ---------------------------------------------------------------------------


def _batch_axis(
    value: Tensor,
    batch: int,
    ref1: Tensor | None = None,
    ref2: Tensor | None = None,
) -> int:
    """Axis of ``value`` that indexes the ``batch`` environment rows.

    The carry is opaque, so the axis cannot be assumed to be leading: a GRU
    state is ``(layers, batch, hidden)`` while a KV cache is
    ``(batch, heads, time, head_dim)``.  Two reference tensors built for
    ``batch + 1`` and ``batch + 2`` rows identify the axis as the only
    dimension that grows by one and two respectively.
    """
    if value.dim() == 0:
        return 0
    candidates = [axis for axis in range(value.dim()) if value.shape[axis] == batch]
    if (
        ref1 is not None
        and ref2 is not None
        and ref1.dim() == value.dim() == ref2.dim()
    ):
        matches = [
            axis
            for axis in range(value.dim())
            if ref1.shape[axis] == value.shape[axis] + 1
            and ref2.shape[axis] == value.shape[axis] + 2
        ]
        if len(matches) == 1:
            return matches[0]
        if matches:
            candidates = matches
    return candidates[0] if candidates else 0


def _tree_index(
    value: Any,
    rows: Tensor,
    batch: int,
    ref1: Any = None,
    ref2: Any = None,
) -> Any:
    """Select environment ``rows`` from every tensor in a nested carry."""
    if isinstance(value, Tensor):
        axis = _batch_axis(
            value,
            batch,
            ref1 if isinstance(ref1, Tensor) else None,
            ref2 if isinstance(ref2, Tensor) else None,
        )
        return value.index_select(axis, rows)
    if isinstance(value, dict):
        return {
            key: _tree_index(
                item,
                rows,
                batch,
                ref1.get(key) if isinstance(ref1, dict) else None,
                ref2.get(key) if isinstance(ref2, dict) else None,
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        first = ref1 if isinstance(ref1, (list, tuple)) else [None] * len(value)
        second = ref2 if isinstance(ref2, (list, tuple)) else [None] * len(value)
        items = [
            _tree_index(item, rows, batch, a, b)
            for item, a, b in zip(value, first, second, strict=False)
        ]
        return type(value)(items) if isinstance(value, tuple) else items
    if is_dataclass(value) and not isinstance(value, type):
        changes = {
            field.name: _tree_index(
                getattr(value, field.name),
                rows,
                batch,
                getattr(ref1, field.name, None) if ref1 is not None else None,
                getattr(ref2, field.name, None) if ref2 is not None else None,
            )
            for field in fields(value)
        }
        return replace(value, **changes)
    return value


def _tree_to_dtype(value: Any, dtype: torch.dtype) -> Any:
    """Cast every floating-point tensor in a nested carry to ``dtype``."""
    if isinstance(value, Tensor):
        return value.to(dtype=dtype) if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: _tree_to_dtype(item, dtype) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_tree_to_dtype(item, dtype) for item in value]
        return type(value)(items) if isinstance(value, tuple) else items
    if is_dataclass(value) and not isinstance(value, type):
        changes = {
            field.name: _tree_to_dtype(getattr(value, field.name), dtype)
            for field in fields(value)
        }
        return replace(value, **changes)
    return value


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class PPOTrainer:
    """Run PPO updates for a recurrent actor-critic.

    Parameters
    ----------
    policy:
        The actor-critic module.  It must implement ``act`` /
        ``evaluate_actions`` and, for a recurrent trunk, ``initial_state``.
    cfg:
        A training configuration (anything exposing ``ppo`` and optionally
        ``policy``, ``device``, ``seed`` and ``total_steps``) or a bare PPO
        configuration object.
    ppo_cfg:
        Explicit PPO hyper-parameters; overrides ``cfg.ppo`` when given.
    optimizer:
        Optimiser over ``policy`` parameters; Adam is built when omitted.
    prior:
        Optional frozen actor used for the KL anchor (for example a behaviour
        cloning checkpoint).  It is never added to the optimiser.
    device:
        Compute device; defaults to the policy parameter device.
    generator:
        Torch generator used for minibatch shuffling.  A seeded CPU generator
        is created when omitted, so updates are deterministic.
    total_updates:
        Number of updates spanning the learning-rate schedule.  Derived from
        ``cfg.total_steps`` and the rollout length when available.
    grad_accum_steps:
        Minibatches accumulated before one optimiser step.
    entropy_coef_end / kl_coef_end:
        Final values of the annealed entropy bonus and KL anchor weight.
    amp_dtype:
        Autocast dtype on CUDA.  Defaults to bfloat16 when supported, else
        float16.  Autocast is always disabled on CPU.
    scaler:
        Optional gradient scaler for float16 autocast.
    """

    def __init__(
        self,
        policy: Any,
        cfg: Any,
        *,
        ppo_cfg: Any | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        prior: Any | None = None,
        device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
        total_updates: int | None = None,
        grad_accum_steps: int | None = None,
        entropy_coef_end: float | None = None,
        kl_coef_end: float | None = None,
        amp_dtype: torch.dtype | None = None,
        scaler: Any | None = None,
    ) -> None:
        self.policy = policy
        self.prior = prior
        self.ppo = ppo_cfg if ppo_cfg is not None else getattr(cfg, "ppo", cfg)
        self._cfg = cfg

        self.device = self._resolve_device(policy, cfg, device)
        self._dtype = self._policy_dtype(policy)

        self._seed = int(getattr(cfg, "seed", 0))
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(self._seed)
        self._generator = generator

        self.learning_rate = float(self.ppo.learning_rate)
        self.learning_rate_end = float(self.ppo.learning_rate_end)
        self.clip = float(self.ppo.clip)
        self.gamma = float(self.ppo.gamma)
        self.gae_lambda = float(self.ppo.gae_lambda)
        self.epochs = int(self.ppo.epochs)
        self.minibatch_size = int(self.ppo.minibatch_size)
        self.value_coef = float(self.ppo.value_coef)
        self.max_grad_norm = float(self.ppo.max_grad_norm)
        self.target_kl = float(self.ppo.target_kl)

        self.entropy_coef_start = float(self.ppo.entropy_coef)
        self.entropy_coef_end = (
            float(entropy_coef_end)
            if entropy_coef_end is not None
            else float(getattr(self.ppo, "entropy_coef_end", 0.0))
        )
        self.kl_coef_start = float(self.ppo.kl_coef)
        self.kl_coef_end = (
            float(kl_coef_end)
            if kl_coef_end is not None
            else float(getattr(self.ppo, "kl_coef_end", 0.0))
        )

        if total_updates is None:
            total_updates = self._derive_total_updates(cfg)
        if total_updates is not None and total_updates < 1:
            raise ValueError(f"total_updates must be >= 1, got {total_updates}")
        self.total_updates = total_updates
        self._update_count = 0

        if grad_accum_steps is None:
            grad_accum_steps = int(getattr(self.ppo, "grad_accum_steps", 1))
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
        self.grad_accum_steps = grad_accum_steps

        parameters = [param for param in policy.parameters() if param.requires_grad]
        if not parameters:
            raise ValueError("policy has no trainable parameters")
        self.optimizer = (
            optimizer
            if optimizer is not None
            else torch.optim.Adam(parameters, lr=self.learning_rate, eps=1e-5)
        )

        self._amp_enabled, self._amp_dtype = self._resolve_amp(self.device, amp_dtype)
        self._scaler = self._resolve_scaler(scaler)

        if self.prior is not None:
            self.prior.eval()

    # -- setup -------------------------------------------------------------

    @staticmethod
    def _resolve_device(
        policy: Any, cfg: Any, device: str | torch.device | None
    ) -> torch.device:
        if device is not None:
            return torch.device(device)
        for parameter in policy.parameters():
            return parameter.device
        return torch.device(getattr(cfg, "device", "cpu"))

    @staticmethod
    def _policy_dtype(policy: Any) -> torch.dtype:
        for parameter in policy.parameters():
            return parameter.dtype
        return torch.get_default_dtype()

    def _derive_total_updates(self, cfg: Any) -> int | None:
        total_steps = getattr(cfg, "total_steps", None)
        rollout_steps = getattr(self.ppo, "rollout_steps", None)
        if total_steps is None or rollout_steps is None:
            return None
        rollout_steps = int(rollout_steps)
        if rollout_steps <= 0:
            return None
        return max(1, int(total_steps) // rollout_steps)

    @staticmethod
    def _resolve_amp(
        device: torch.device, amp_dtype: torch.dtype | None
    ) -> tuple[bool, torch.dtype | None]:
        if device.type != "cuda":
            return False, None
        if amp_dtype is None:
            bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            amp_dtype = torch.bfloat16 if bf16 else torch.float16
        return True, amp_dtype

    def _resolve_scaler(self, scaler: Any | None) -> Any | None:
        if scaler is not None:
            return scaler
        if not self._amp_enabled or self._amp_dtype != torch.float16:
            return None
        try:
            return torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):  # pragma: no cover - older torch
            return torch.cuda.amp.GradScaler()

    # -- schedules ---------------------------------------------------------

    def _progress(self) -> float:
        if not self.total_updates:
            return 0.0
        return min(1.0, self._update_count / float(self.total_updates))

    @staticmethod
    def _anneal(start: float, end: float, progress: float) -> float:
        return start + (end - start) * progress

    # -- public API --------------------------------------------------------

    def update(
        self,
        batch: RolloutBatch,
        *,
        last_values: Tensor | None = None,
    ) -> dict[str, float]:
        """Run one PPO update over ``batch`` and return scalar diagnostics.

        ``batch.hidden`` is the recurrent carry at the first step of the
        window.  ``last_values`` optionally bootstraps the value after the
        final step; it defaults to zeros.
        """
        self._validate_batch(batch)
        moved = batch.to(self.device)
        advantages, returns = self._advantages(moved, last_values)
        advantages = self._normalise_advantages(advantages)

        progress = self._progress()
        learning_rate = self._anneal(
            self.learning_rate, self.learning_rate_end, progress
        )
        entropy_coef = self._anneal(
            self.entropy_coef_start, self.entropy_coef_end, progress
        )
        kl_coef = self._anneal(self.kl_coef_start, self.kl_coef_end, progress)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        n_envs = moved.n_envs
        rows_per_minibatch = min(n_envs, max(1, self.minibatch_size))
        ref1, ref2 = self._carry_references(n_envs)

        self.policy.train()
        if self.prior is not None:
            self.prior.eval()
        self.optimizer.zero_grad(set_to_none=True)

        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        pending = 0
        stop = False
        grad_norm = 0.0

        for _ in range(self.epochs):
            order = torch.randperm(n_envs, generator=self._generator)
            for start in range(0, n_envs, rows_per_minibatch):
                rows = order[start : start + rows_per_minibatch].to(self.device)
                hidden = _tree_to_dtype(
                    _tree_index(moved.hidden, rows, n_envs, ref1, ref2),
                    self._dtype,
                )
                loss, metrics = self._minibatch_loss(
                    moved,
                    rows,
                    hidden,
                    advantages,
                    returns,
                    entropy_coef,
                    kl_coef,
                )
                if self._scaler is not None:
                    self._scaler.scale(loss).backward()
                else:
                    loss.backward()
                pending += 1

                for name, value in metrics.as_dict().items():
                    totals[name] = totals.get(name, 0.0) + value
                    counts[name] = counts.get(name, 0) + 1

                if pending >= self.grad_accum_steps:
                    grad_norm = self._optimizer_step(pending)
                    pending = 0

                if self.target_kl > 0.0 and metrics.approx_kl > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                break

        if pending:
            grad_norm = self._optimizer_step(pending)

        self._update_count += 1

        summary = {name: value / max(1, counts[name]) for name, value in totals.items()}
        summary["grad_norm"] = grad_norm
        summary["learning_rate"] = learning_rate
        summary["entropy_coef"] = entropy_coef
        summary["kl_coef"] = kl_coef
        return summary

    # -- batch handling ----------------------------------------------------

    def _validate_batch(self, batch: RolloutBatch) -> None:
        if not isinstance(batch, RolloutBatch):
            raise TypeError(
                f"batch must be a RolloutBatch, got {type(batch).__name__}"
            )
        if batch.obs.dim() != 3:
            raise ValueError(
                f"batch.obs must be (T, N, obs_dim), got {tuple(batch.obs.shape)}"
            )
        n_steps, n_envs = batch.n_steps, batch.n_envs
        if n_steps < 1 or n_envs < 1:
            raise ValueError(
                f"batch must contain at least one step and one env, "
                f"got T={n_steps}, N={n_envs}"
            )
        for name in ("log_probs", "values", "rewards", "dones", "masks"):
            tensor = getattr(batch, name)
            if tuple(tensor.shape) != (n_steps, n_envs):
                raise ValueError(
                    f"batch.{name} must have shape {(n_steps, n_envs)}, "
                    f"got {tuple(tensor.shape)}"
                )
        for name in ("actions", "triggers"):
            tensor = getattr(batch, name)
            if tensor.shape[:2] != (n_steps, n_envs):
                raise ValueError(
                    f"batch.{name} must start with {(n_steps, n_envs)}, "
                    f"got {tuple(tensor.shape)}"
                )

    def _advantages(
        self, batch: RolloutBatch, last_values: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        if batch.advantages is not None and batch.returns is not None:
            return batch.advantages, batch.returns
        if last_values is not None:
            last_values = last_values.to(self.device)
        advantages, returns = compute_gae(
            batch.rewards,
            batch.values,
            batch.dones,
            self.gamma,
            self.gae_lambda,
            masks=batch.masks,
            last_values=last_values,
        )
        batch.advantages = advantages
        batch.returns = returns
        return advantages, returns

    @staticmethod
    def _normalise_advantages(advantages: Tensor) -> Tensor:
        if advantages.numel() == 0:
            return advantages
        mean = advantages.mean()
        std = advantages.std(unbiased=False)
        return (advantages - mean) / (std + _EPS)

    def _carry_references(self, n_envs: int) -> tuple[Any, Any]:
        if not hasattr(self.policy, "initial_state"):
            return None, None
        try:
            ref1 = self.policy.initial_state(n_envs + 1, device=self.device)
            ref2 = self.policy.initial_state(n_envs + 2, device=self.device)
        except TypeError:
            ref1 = self.policy.initial_state(n_envs + 1)
            ref2 = self.policy.initial_state(n_envs + 2)
        return ref1, ref2

    # -- window replay -----------------------------------------------------

    def _window_outputs(
        self, actor: Any, batch: RolloutBatch, rows: Tensor, hidden: Any
    ) -> PolicyOutput:
        """Replay the whole window for ``rows`` from the window-start carry.

        Episode boundaries split each row into segments.  Every segment is
        replayed from a carry that is uniform across the rows in its batch: the
        window-start carry for the first segment of a row, or a fresh carry for
        a segment that starts after a reset.  Segments of equal length are
        batched together, so a KV cache never has to be merged with one of a
        different time length.
        """
        obs = batch.obs.index_select(1, rows).to(dtype=self._dtype)
        actions = batch.actions.index_select(1, rows).to(dtype=self._dtype)
        triggers = batch.triggers.index_select(1, rows)
        n_steps = batch.n_steps
        n_rows = int(rows.numel())

        if hidden is None:
            output, _ = actor.evaluate_actions(obs, actions, triggers, hidden)
            return output

        done = batch.dones.index_select(1, rows) > 0.5
        reset_at = torch.zeros_like(done)
        if n_steps > 1:
            reset_at[1:] = done[:-1]
        if not bool(reset_at.any()):
            output, _ = actor.evaluate_actions(obs, actions, triggers, hidden)
            return output

        a_mean = obs.new_zeros(n_steps, n_rows, actions.shape[-1])
        a_log_std = obs.new_zeros(n_steps, n_rows, actions.shape[-1])
        trigger_logits = obs.new_zeros(n_steps, n_rows, triggers.shape[-1])
        values = obs.new_zeros(n_steps, n_rows)

        groups: dict[tuple[int, bool], list[tuple[int, int]]] = {}
        reset_steps = reset_at.nonzero(as_tuple=False)
        for row in range(n_rows):
            starts = [0]
            starts.extend(
                int(step)
                for step, other in reset_steps.tolist()
                if other == row
            )
            starts.append(n_steps)
            for begin, end in zip(starts[:-1], starts[1:], strict=True):
                if end > begin:
                    groups.setdefault((end - begin, begin == 0), []).append((row, begin))

        offsets = torch.arange(n_steps, device=self.device)
        for (length, from_hidden), segments in groups.items():
            local_rows = torch.tensor(
                [row for row, _ in segments], device=self.device, dtype=torch.long
            )
            starts = torch.tensor(
                [begin for _, begin in segments], device=self.device, dtype=torch.long
            )
            time_index = starts.unsqueeze(0) + offsets[:length].unsqueeze(1)
            row_index = local_rows.unsqueeze(0)

            if from_hidden:
                ref1, ref2 = self._reset_references(actor, n_rows)
                state = _tree_index(hidden, local_rows, n_rows, ref1, ref2)
            else:
                state = actor.initial_state(len(segments), device=self.device)

            output, _ = actor.evaluate_actions(
                obs[time_index, row_index],
                actions[time_index, row_index],
                triggers[time_index, row_index],
                state,
            )
            a_mean[time_index, row_index] = output.a_mean
            a_log_std[time_index, row_index] = output.a_log_std
            trigger_logits[time_index, row_index] = output.trigger_logits
            values[time_index, row_index] = output.value

        return PolicyOutput(
            a_mean=a_mean,
            a_log_std=a_log_std,
            trigger_logits=trigger_logits,
            value=values,
        )

    def _reset_references(self, actor: Any, batch: int) -> tuple[Any, Any]:
        if not hasattr(actor, "initial_state"):
            return None, None
        try:
            ref1 = actor.initial_state(batch + 1, device=self.device)
            ref2 = actor.initial_state(batch + 2, device=self.device)
        except TypeError:
            ref1 = actor.initial_state(batch + 1)
            ref2 = actor.initial_state(batch + 2)
        return ref1, ref2

    # -- loss --------------------------------------------------------------

    def _minibatch_loss(
        self,
        batch: RolloutBatch,
        rows: Tensor,
        hidden: Any,
        advantages: Tensor,
        returns: Tensor,
        entropy_coef: float,
        kl_coef: float,
    ) -> tuple[Tensor, PPOMetrics]:
        context = (
            torch.autocast(device_type="cuda", dtype=self._amp_dtype)
            if self._amp_enabled and self._amp_dtype is not None
            else nullcontext()
        )
        with context:
            output = self._window_outputs(self.policy, batch, rows, hidden)
            actions = batch.actions.index_select(1, rows).to(dtype=self._dtype)
            triggers = batch.triggers.index_select(1, rows)
            old_log_probs = batch.log_probs.index_select(1, rows).float()
            old_values = batch.values.index_select(1, rows).float()
            # Every collected step is a valid sample, including terminal ones.
            # ``batch.masks`` only describes GAE continuation and is not a loss
            # mask: dropping terminal steps would hide terminal rewards from
            # both the policy and the critic.
            advantage = advantages.index_select(1, rows).float()
            target = returns.index_select(1, rows).float()

            new_log_probs = log_prob(output, actions, triggers).float()
            entropies = entropy(output).float()

            anchor = None
            if self.prior is not None and kl_coef != 0.0:
                with torch.no_grad():
                    prior_output = self._window_outputs(
                        self.prior, batch, rows, hidden
                    )
                anchor = log_prob(prior_output, actions, triggers).float()

            loss, metrics = ppo_loss(
                new_log_probs,
                old_log_probs,
                output.value.float(),
                old_values,
                target,
                advantage,
                entropies,
                clip=self.clip,
                value_coef=self.value_coef,
                entropy_coef=entropy_coef,
                anchor_log_probs=anchor,
                kl_coef=kl_coef,
            )
        return loss, metrics

    # -- optimiser ---------------------------------------------------------

    def _optimizer_step(self, count: int) -> float:
        """Average ``count`` accumulated minibatch gradients, then step."""
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        parameters = [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        ]
        if self._scaler is not None:
            self._scaler.unscale_(self.optimizer)
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(count)
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
        if self._scaler is not None:
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(grad_norm)
