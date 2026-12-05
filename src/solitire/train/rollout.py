"""Rollout collection for the sequence policy.

The collector drives a batched :class:`~solitire.env.booster_env.BoosterEnv`
with an actor, samples the hybrid guidance / trigger action from the policy
distribution, auto-resets finished environments through the partial-reset API,
and packs the transitions into a :class:`RolloutBatch` for PPO or distillation.

Determinism
-----------
Action sampling, trigger sampling and auto-reset seeds all come from one
private :class:`torch.Generator` seeded by ``TrainConfig.seed``.  No global RNG
state is read or written.  A collector restarted with the same seed and the
same environment reset key therefore reproduces the same rollout.

Trigger cadence
---------------
The trigger head only makes a decision every ``1 / (trigger_hz * policy_dt)``
policy steps.  Between decisions the last trigger vector (and the logits that
generated it) are held, so the stored log-probability is the one of the action
that was actually executed.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

import torch
from torch import Tensor

from ..policy.types import (
    PolicyOutput,
    SequenceState,
    log_prob,
)

__all__ = [
    "EpisodeRecord",
    "ModeStats",
    "RolloutBatch",
    "RolloutCollector",
    "RolloutStats",
]


@dataclass
class RolloutBatch:
    """A fixed-length window of transitions from ``N`` parallel environments.

    All per-step tensors have a leading time dimension ``T``.  ``hidden`` is the
    recurrent carry at the first step of the window.  ``dones`` is one on every
    episode boundary (termination or truncation, matching the environment's
    ``terminated | truncated``) and ``masks`` is its complement: a recurrent
    consumer resets the carry of a row before the step after a zero mask, and
    the value bootstrap is dropped at the same boundary.  ``advantages`` /
    ``returns`` are filled by the PPO stage.
    """

    obs: Tensor  # (T, N, OBS_DIM)
    actions: Tensor  # (T, N, 5)
    triggers: Tensor  # (T, N, 4) bool
    log_probs: Tensor  # (T, N)
    values: Tensor  # (T, N)
    rewards: Tensor  # (T, N)
    dones: Tensor  # (T, N)
    masks: Tensor  # (T, N) valid-step / continuation mask
    hidden: Any  # window-start SequenceState
    advantages: Tensor | None = None
    returns: Tensor | None = None

    @property
    def n_steps(self) -> int:
        """Number of time steps ``T`` in the window."""
        return int(self.obs.shape[0])

    @property
    def n_envs(self) -> int:
        """Number of parallel environments ``N`` in the window."""
        return int(self.obs.shape[1])

    def to(self, device: str | torch.device) -> RolloutBatch:
        """Return a copy with every tensor field moved to ``device``."""
        moved = {
            name: getattr(self, name).to(device)
            if isinstance(getattr(self, name), Tensor)
            else getattr(self, name)
            for name in (
                "obs",
                "actions",
                "triggers",
                "log_probs",
                "values",
                "rewards",
                "dones",
                "masks",
                "advantages",
                "returns",
            )
        }
        return RolloutBatch(hidden=_move_tree(self.hidden, device), **moved)


@dataclass
class EpisodeRecord:
    """Summary of one finished episode."""

    mode: int
    steps: int
    total_reward: float
    outcome: str
    terminated: bool
    truncated: bool


@dataclass
class ModeStats:
    """Aggregated episode statistics for one flight mode."""

    episodes: int = 0
    total_reward: float = 0.0
    total_steps: int = 0
    outcomes: dict[str, int] = field(default_factory=dict)

    @property
    def mean_reward(self) -> float:
        """Mean episode return for this mode (``0`` before any episode)."""
        return self.total_reward / self.episodes if self.episodes else 0.0

    @property
    def mean_steps(self) -> float:
        """Mean episode length for this mode (``0`` before any episode)."""
        return self.total_steps / self.episodes if self.episodes else 0.0

    @property
    def success_rate(self) -> float:
        """Fraction of episodes that ended in a stable touchdown."""
        return self.outcomes.get("success", 0) / self.episodes if self.episodes else 0.0

    def record(self, episode: EpisodeRecord) -> None:
        """Fold one finished episode into the aggregate."""
        self.episodes += 1
        self.total_reward += episode.total_reward
        self.total_steps += episode.steps
        self.outcomes[episode.outcome] = self.outcomes.get(episode.outcome, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        """Plain-container view for logging."""
        return {
            "episodes": self.episodes,
            "mean_reward": self.mean_reward,
            "mean_steps": self.mean_steps,
            "success_rate": self.success_rate,
            "outcomes": dict(self.outcomes),
        }


@dataclass
class RolloutStats:
    """Per-mode episode aggregates accumulated across collection calls."""

    per_mode: dict[int, ModeStats] = field(default_factory=dict)

    def record(self, episode: EpisodeRecord) -> None:
        """Fold one episode into the matching mode bucket."""
        self.per_mode.setdefault(episode.mode, ModeStats()).record(episode)

    def reset(self) -> None:
        """Drop every aggregate."""
        self.per_mode.clear()

    def summary(self) -> dict[int, dict[str, Any]]:
        """Per-mode plain-container snapshot."""
        return {mode: stats.as_dict() for mode, stats in self.per_mode.items()}


class RolloutCollector:
    """Collect on-policy transitions from a batched booster environment.

    Parameters
    ----------
    env:
        A reset :class:`~solitire.env.booster_env.BoosterEnv`.  The collector
        never performs a full reset; finished rows are restarted through
        ``env.reset_indices``.
    actor:
        Anything implementing the :class:`~solitire.policy.types.Actor`
        protocol.  When it exposes ``initial_state`` that method is used to
        materialise / reset the recurrent carry.
    cfg:
        A :class:`~solitire.config.TrainConfig` supplying the seed and the
        trigger cadence (``cfg.policy.trigger_hz``).
    """

    def __init__(self, env: Any, actor: Any, cfg: Any) -> None:
        self.env = env
        self.actor = actor
        self.cfg = cfg

        self._device = torch.device(getattr(env, "device", "cpu"))
        self._seed = int(getattr(cfg, "seed", 0))
        self._gen = torch.Generator(device=self._device)
        self._gen.manual_seed(self._seed)

        self._trigger_period = self._resolve_trigger_period(env, cfg)

        self._obs: Tensor | None = None
        self._trigger_phase: Tensor | None = None
        self._held_triggers: Tensor | None = None
        self._cached_logits: Tensor | None = None
        self._ep_return: Tensor | None = None
        self._ep_len: Tensor | None = None

        self.stats = RolloutStats()
        self.last_episodes: list[EpisodeRecord] = []

    # -- public API --------------------------------------------------------

    def collect(
        self, n_steps: int, state: SequenceState | None = None
    ) -> tuple[RolloutBatch, SequenceState]:
        """Collect ``n_steps`` transitions and return the batch and final carry."""
        n_steps = int(n_steps)
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")

        obs = self._current_obs()
        n = int(obs.shape[0])
        self._bind_batch(n, obs)
        state = self._initial_carry(state, n, obs)
        hidden = _clone_state(state)
        self.last_episodes = []

        obs_rows: list[Tensor] = []
        action_rows: list[Tensor] = []
        trigger_rows: list[Tensor] = []
        log_prob_rows: list[Tensor] = []
        value_rows: list[Tensor] = []
        reward_rows: list[Tensor] = []
        done_rows: list[Tensor] = []
        mask_rows: list[Tensor] = []

        with torch.no_grad():
            for _ in range(n_steps):
                output, state = self.actor.act(obs, state)

                decide = self._trigger_phase == 0
                fresh = torch.bernoulli(
                    torch.sigmoid(output.trigger_logits), generator=self._gen
                ).to(torch.bool)
                triggers = torch.where(decide[:, None], fresh, self._held_triggers)
                logits = torch.where(
                    decide[:, None], output.trigger_logits, self._cached_logits
                )

                actions = output.a_mean + output.a_log_std.exp() * torch.randn(
                    output.a_mean.shape,
                    generator=self._gen,
                    device=output.a_mean.device,
                    dtype=output.a_mean.dtype,
                )
                scored = PolicyOutput(
                    a_mean=output.a_mean,
                    a_log_std=output.a_log_std,
                    trigger_logits=logits,
                    value=output.value,
                )
                log_probs = log_prob(scored, actions, triggers)

                env_action = torch.cat(
                    (actions, triggers.to(dtype=actions.dtype)), dim=-1
                )
                result = self.env.step(env_action)

                done = (result.terminated | result.truncated).to(torch.bool)
                obs_rows.append(obs.detach())
                action_rows.append(actions.detach())
                trigger_rows.append(triggers.detach())
                log_prob_rows.append(log_probs.detach())
                value_rows.append(output.value.detach())
                reward_rows.append(result.reward.detach())
                done_rows.append(done.detach())
                mask_rows.append((~done).to(result.reward.dtype).detach())

                self._account_episodes(result, done)
                next_obs = self._advance(result, done)
                state = self._reset_carry(state, done, n, obs.device)
                self._advance_triggers(triggers, logits, done)
                obs = next_obs

        self._obs = obs.detach()
        batch = RolloutBatch(
            obs=torch.stack(obs_rows),
            actions=torch.stack(action_rows),
            triggers=torch.stack(trigger_rows),
            log_probs=torch.stack(log_prob_rows),
            values=torch.stack(value_rows),
            rewards=torch.stack(reward_rows),
            dones=torch.stack(done_rows).to(reward_rows[0].dtype),
            masks=torch.stack(mask_rows),
            hidden=hidden,
        )
        return batch, state

    def reset(self) -> None:
        """Forget cached observations / trigger holds after an external env reset."""
        self._obs = None
        self._trigger_phase = None
        self._held_triggers = None
        self._cached_logits = None
        self._ep_return = None
        self._ep_len = None
        self._gen.manual_seed(self._seed)
        self.last_episodes = []

    # -- setup -------------------------------------------------------------

    @staticmethod
    def _resolve_trigger_period(env: Any, cfg: Any) -> int:
        """Policy steps between trigger decisions (at least one)."""
        env_cfg = getattr(env, "cfg", None)
        env_cfg = getattr(env_cfg, "env", env_cfg)
        policy_dt = float(getattr(env_cfg, "policy_dt", 0.0) or 0.0)
        policy_cfg = getattr(cfg, "policy", None)
        trigger_hz = float(getattr(policy_cfg, "trigger_hz", 0.0) or 0.0)
        if policy_dt <= 0.0 or trigger_hz <= 0.0:
            return 1
        return max(1, int(round(1.0 / (trigger_hz * policy_dt))))

    def _current_obs(self) -> Tensor:
        """Current observation, reconstructed from the env state on first use."""
        if self._obs is not None:
            return self._obs
        truth = getattr(self.env, "truth", None)
        if truth is None:
            raise RuntimeError("env must be reset before collecting rollouts")
        eskf = getattr(self.env, "eskf", None)
        nav = eskf.nav_state() if eskf is not None else None
        prev_action = getattr(self.env, "_prev_action", None)
        obs = self.env.obs.build(
            truth, nav, None, prev_action, getattr(self.env, "cfg", None)
        )
        return obs.obs

    def _bind_batch(self, n: int, obs: Tensor) -> None:
        """Allocate per-batch bookkeeping on the first call (or after reset)."""
        if self._trigger_phase is not None and self._trigger_phase.shape[0] == n:
            return
        self._trigger_phase = torch.zeros(n, dtype=torch.int64, device=obs.device)
        self._held_triggers = torch.zeros(
            (n, 4), dtype=torch.bool, device=obs.device
        )
        self._cached_logits = torch.zeros(
            (n, 4), dtype=obs.dtype, device=obs.device
        )

    def _initial_carry(
        self, state: SequenceState | None, n: int, obs: Tensor
    ) -> SequenceState | None:
        """Materialise a fresh carry when the actor exposes ``initial_state``."""
        if state is not None or not hasattr(self.actor, "initial_state"):
            return state
        try:
            return self.actor.initial_state(n, device=obs.device)
        except TypeError:
            return self.actor.initial_state(n)

    # -- per-step bookkeeping ---------------------------------------------

    def _advance(self, result: Any, done: Tensor) -> Tensor:
        """Next observation, using partial resets for finished rows."""
        next_obs = result.obs.obs.detach()
        if not bool(done.any()):
            return next_obs
        idx = done.nonzero(as_tuple=False).reshape(-1)
        seeds = torch.randint(
            0,
            2**31 - 1,
            (idx.numel(),),
            generator=self._gen,
            device=self._device,
            dtype=torch.int64,
        )
        reset_obs = self.env.reset_indices(idx, key=seeds).obs
        return torch.where(done[:, None], reset_obs, next_obs)

    def _advance_triggers(
        self, triggers: Tensor, logits: Tensor, done: Tensor
    ) -> None:
        """Hold the last decision, and restart cadence on reset rows."""
        period = self._trigger_period
        phase = (self._trigger_phase + 1) % period
        self._trigger_phase = torch.where(
            done, torch.zeros_like(phase), phase
        )
        self._held_triggers = torch.where(
            done[:, None], torch.zeros_like(triggers), triggers
        )
        self._cached_logits = torch.where(
            done[:, None], torch.zeros_like(logits), logits
        )

    def _reset_carry(
        self, state: SequenceState | None, done: Tensor, n: int, device: torch.device
    ) -> SequenceState | None:
        """Reset the recurrent carry of finished rows.

        The trunk state is opaque, so its batch axis is inferred from the shape
        difference between a batch-``n`` and a batch-1 initial state rather than
        assumed to be the leading axis (a GRU carry, for example, is
        ``(layers, batch, hidden)``).
        """
        if state is None or not bool(done.any()):
            return state

        fresh = None
        single = None
        if hasattr(self.actor, "initial_state"):
            try:
                fresh = self.actor.initial_state(n, device=device)
            except TypeError:
                fresh = self.actor.initial_state(n)
            try:
                single = self.actor.initial_state(1, device=device)
            except TypeError:
                single = self.actor.initial_state(1)

        if fresh is not None:
            trunk = _tree_where(done, fresh.trunk, state.trunk, single.trunk)
        else:
            trunk = _tree_zero(done, state.trunk)
        step = torch.where(done, torch.zeros_like(state.step), state.step)
        return _replace_state(state, trunk=trunk, step=step)

    def _account_episodes(self, result: Any, done: Tensor) -> None:
        """Accumulate returns and record per-mode statistics at boundaries."""
        reward = result.reward
        if self._ep_return is None:
            self._ep_return = torch.zeros_like(reward)
            self._ep_len = torch.zeros_like(reward, dtype=torch.int64)
        self._ep_return = self._ep_return + reward
        self._ep_len = self._ep_len + 1

        if not bool(done.any()):
            return

        mode = result.info.get("mode") if isinstance(result.info, dict) else None
        termination = (
            result.info.get("debug", {}).get("termination", {})
            if isinstance(result.info, dict)
            else {}
        )
        for row in done.nonzero(as_tuple=False).reshape(-1).tolist():
            mode_id = int(mode[row]) if mode is not None else -1
            terminated = bool(result.terminated[row])
            truncated = bool(result.truncated[row])
            episode = EpisodeRecord(
                mode=mode_id,
                steps=int(self._ep_len[row]),
                total_reward=float(self._ep_return[row]),
                outcome=_outcome(termination, row, terminated, truncated),
                terminated=terminated,
                truncated=truncated,
            )
            self.stats.record(episode)
            self.last_episodes.append(episode)
            self._ep_return[row] = 0.0
            self._ep_len[row] = 0


# -- helpers ---------------------------------------------------------------


def _outcome(
    termination: Any, row: int, terminated: bool, truncated: bool
) -> str:
    """Classify an episode end from the termination flags."""
    def flag(name: str) -> bool:
        value = termination.get(name) if isinstance(termination, dict) else None
        if value is None:
            return False
        return bool(value[row]) if torch.is_tensor(value) else bool(value)

    if flag("touchdown"):
        return "success"
    if flag("crash"):
        return "crash"
    if truncated or flag("out_of_window") or flag("out_of_bounds"):
        return "truncated"
    if flag("max_time"):
        return "timeout"
    if flag("fuel_exhausted"):
        return "fuel_exhausted"
    return "terminated" if terminated else "unknown"


def _batch_dim(done: Tensor, full: Tensor, single: Tensor | None) -> int | None:
    """Axis of ``full`` that indexes the ``N`` environments.

    ``single`` is the same state built for one environment.  The batch axis is
    the dimension whose size differs between the two (``1`` vs ``N``), which
    disambiguates layouts such as a GRU carry ``(layers, N, hidden)`` where
    more than one dimension can equal ``N``.  Without that reference the only
    safe choices are an unambiguous size match or the leading axis.
    """
    if single is not None and single.ndim == full.ndim and single.shape != full.shape:
        differing = [d for d in range(full.ndim) if full.shape[d] != single.shape[d]]
        if len(differing) == 1:
            return differing[0]
    matches = [d for d in range(full.ndim) if full.shape[d] == done.shape[0]]
    if not matches:
        return None
    return matches[0]


def _mask_rows(done: Tensor, new: Tensor, old: Tensor, single: Tensor | None) -> Tensor:
    """Select ``new`` on finished rows and keep ``old`` elsewhere."""
    if bool(done.all()):
        return new
    dim = _batch_dim(done, old, single)
    if dim is None:
        return old
    shape = [1] * old.ndim
    shape[dim] = done.shape[0]
    return torch.where(done.reshape(shape), new, old)


def _tree_where(
    done: Tensor, new: Any, old: Any, single: Any = None
) -> Any:
    """Select ``new`` on finished rows and keep ``old`` elsewhere, recursively."""
    if isinstance(old, Tensor) and isinstance(new, Tensor):
        return _mask_rows(done, new, old, single if isinstance(single, Tensor) else None)
    if isinstance(old, dict) and isinstance(new, dict):
        ref = single if isinstance(single, dict) else {}
        return {
            key: _tree_where(done, new.get(key), old[key], ref.get(key))
            for key in old
        }
    if isinstance(old, (list, tuple)) and isinstance(new, (list, tuple)):
        ref = single if isinstance(single, (list, tuple)) else [None] * len(old)
        values = [
            _tree_where(done, n, o, r)
            for n, o, r in zip(new, old, ref, strict=False)
        ]
        return type(old)(values) if isinstance(old, tuple) else values
    return old


def _tree_zero(done: Tensor, value: Any) -> Any:
    """Zero finished rows of a nested carry when no initial state is available."""
    if isinstance(value, Tensor):
        return _mask_rows(done, torch.zeros_like(value), value, None)
    if isinstance(value, dict):
        return {key: _tree_zero(done, item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_tree_zero(done, item) for item in value]
        return type(value)(items) if isinstance(value, tuple) else items
    return value


def _clone_tree(value: Any) -> Any:
    """Detach and deep-copy a nested carry so later mutation cannot alias it."""
    if isinstance(value, Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_tree(item) for item in value)
    try:
        return copy.deepcopy(value)
    except Exception:  # pragma: no cover - opaque non-copyable carry
        return value


def _replace_state(state: SequenceState, **changes: Any) -> SequenceState:
    """Rebuild a state with ``changes`` while preserving its concrete type.

    Policies may subclass :class:`SequenceState` with private cache fields
    (for example held trigger logits); recreating a plain ``SequenceState``
    would silently drop them.
    """
    if is_dataclass(state) and not isinstance(state, type):
        return replace(state, **changes)
    return SequenceState(**changes)


def _clone_state(state: SequenceState | None) -> SequenceState | None:
    """Detached copy of a sequence state (``None`` stays ``None``)."""
    if state is None:
        return None
    if is_dataclass(state) and not isinstance(state, type):
        return replace(
            state,
            **{
                f.name: _clone_tree(getattr(state, f.name))
                for f in fields(state)
            },
        )
    return SequenceState(
        trunk=_clone_tree(state.trunk), step=state.step.detach().clone()
    )


def _move_tree(value: Any, device: str | torch.device) -> Any:
    """Move every tensor in a nested carry to ``device``."""
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tree(item, device) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{f.name: _move_tree(getattr(value, f.name), device) for f in fields(value)},
        )
    return value
