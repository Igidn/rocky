"""Per-step reward model (SPEC §7.4).

The reward is a *dense* sum of mode-weighted tracking costs plus optional
potential-based shaping and the terminal / crash terms::

    r_t = - w_p · ||p - p_ref||²
          - w_v · ||v - v_ref||²
          - w_a · (1 - cos θ_err)
          - w_w · ||ω||²
          - w_f · throttle
          - w_u · ||u - u_prev||²
          + terminal_bonus · 1[success]
          - crash_penalty  · 1[crash]
          + shaping

Design rules honoured here:

* Reward is computed from **truth** state (``state`` / ``prev``); the policy
  only ever sees the ESKF posterior (SPEC §3.2).
* ``p_ref`` / ``v_ref`` / ``a_ref`` come from an injected
  :class:`~solitire.env.types.ReferenceProvider` -- ``env`` never imports
  ``expert`` (SPEC §8.1, work-split "Boundaries").
* Per-mode weight overrides (SPEC §7.4 "mode-specific weights") are selected by
  ``state.mode``; entry prioritises attitude, landing prioritises terminal
  accuracy.
* Potential-based shaping ``F = γ·Φ(s') - Φ(s)`` preserves the optimal policy
  (SPEC §7.4 "potential-based shaping to preserve optimality").

The model is *stateful* only in the cached previous action used for the
action-rate term; call :meth:`RewardModel.reset` at episode boundaries (the
environment does this in ``reset``).  Everything else is a pure function of the
arguments.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor

from ..config import RewardConfig, RewardWeights
from ..plant.state import TruthState
from ..quat import rotate

__all__ = ["RewardBreakdown", "RewardModel"]

#: Ordered per-step cost names, matching :class:`~solitire.config.RewardWeights`.
WEIGHT_NAMES: tuple[str, ...] = (
    "position",
    "velocity",
    "attitude",
    "rate",
    "throttle",
    "action_rate",
)

_EPS: float = 1e-6


def _resolve_cfg(cfg: Any) -> RewardConfig | None:
    """Extract a :class:`RewardConfig` from an ``AppConfig`` / ``RewardConfig``."""
    if cfg is None:
        return None
    if isinstance(cfg, RewardConfig):
        return cfg
    reward = getattr(cfg, "reward", None)
    return reward if isinstance(reward, RewardConfig) else None


def _weights_tensor(weights: RewardWeights, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Pack a :class:`RewardWeights` into a ``(6,)`` tensor in :data:`WEIGHT_NAMES` order."""
    return torch.tensor(
        [float(getattr(weights, name)) for name in WEIGHT_NAMES],
        device=device,
        dtype=dtype,
    )


def _vec(value: Any, n: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Coerce ``value`` into a batched ``(n, dim)`` tensor (pad / truncate / broadcast).

    ``None`` becomes zeros.  A 1-D input of length ``n`` is treated as a single
    feature column; a length-1 batch is broadcast.  The last dimension is padded
    with zeros or truncated to exactly ``dim``.
    """
    if value is None:
        return torch.zeros((n, dim), device=device, dtype=dtype)
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 0:
        t = t.reshape(1, 1)
    elif t.ndim == 1:
        t = t.reshape(n, 1) if t.shape[0] == n else t.reshape(1, -1)
    if t.shape[0] != n:
        if t.shape[0] == 1:
            t = t.expand(n, -1)
        else:
            raise ValueError(f"expected batch {n}, got {t.shape[0]}")
    width = t.shape[1]
    if width == dim:
        return t
    if width > dim:
        return t[:, :dim]
    pad = torch.zeros((n, dim - width), device=device, dtype=dtype)
    return torch.cat((t, pad), dim=1)


def _flag(value: Any, n: int, device: torch.device, default: Tensor) -> Tensor:
    """Coerce a success / crash flag into a bool ``(n,)`` tensor.

    ``None`` keeps ``default`` (already a bool ``(n,)`` tensor); otherwise the
    value is coerced, broadcast, and reshaped to ``(n,)``.
    """
    if value is None:
        return default
    t = value if torch.is_tensor(value) else torch.as_tensor(value, device=device)
    t = t.to(device=device, dtype=torch.bool).reshape(-1)
    if t.shape[0] == 1 and n != 1:
        t = t.expand(n)
    return t


def _action_vector(cmd: Any, n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Extract the ``(n, 5)`` guidance action ``[a_cmd(3), roll, aux]`` from ``cmd``.

    Accepts a tensor / array-like (already the 5-vector) or an object exposing
    ``a_cmd`` plus ``roll_cmd`` / ``roll`` and ``aux`` (e.g. a shielded action).
    """
    if cmd is None:
        return torch.zeros((n, 5), device=device, dtype=dtype)
    if torch.is_tensor(cmd) or not hasattr(cmd, "a_cmd"):
        return _vec(cmd, n, 5, device, dtype)
    a_cmd = _vec(getattr(cmd, "a_cmd", None), n, 3, device, dtype)
    roll = _vec(getattr(cmd, "roll_cmd", getattr(cmd, "roll", None)), n, 1, device, dtype)
    aux = _vec(getattr(cmd, "aux", None), n, 1, device, dtype)
    return torch.cat((a_cmd, roll, aux), dim=1)


@dataclass
class RewardBreakdown:
    """Signed per-term reward contributions, each a ``(N,)`` tensor.

    Every field is already signed (costs are negative, bonuses positive), so the
    scalar reward is simply :attr:`total`.  Keeping the terms separate lets the
    environment log a reward decomposition and lets tests assert on individual
    contributions.
    """

    position: Tensor
    velocity: Tensor
    attitude: Tensor
    rate: Tensor
    throttle: Tensor
    action_rate: Tensor
    shaping: Tensor
    terminal: Tensor
    crash: Tensor

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.position.shape[0]

    def __len__(self) -> int:
        return self.n

    @property
    def total(self) -> Tensor:
        """The scalar reward: the sum of every term."""
        return (
            self.position
            + self.velocity
            + self.attitude
            + self.rate
            + self.throttle
            + self.action_rate
            + self.shaping
            + self.terminal
            + self.crash
        )

    def as_dict(self) -> dict[str, Tensor]:
        """Flatten to a ``name -> tensor`` mapping (includes ``total``)."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["total"] = self.total
        return out

    def index(self, idx: Any) -> RewardBreakdown:
        """Select a sub-batch of environments across every term."""
        return replace(self, **{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def to(self, device: str | torch.device) -> RewardBreakdown:
        """Return a copy with every term moved to ``device``."""
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self)})


class RewardModel:
    """Mode-conditioned dense reward (SPEC §7.4).

    Parameters
    ----------
    cfg:
        An :class:`~solitire.config.AppConfig`, a
        :class:`~solitire.config.RewardConfig`, or ``None`` (built-in defaults).
        A per-call ``cfg`` passed to :meth:`__call__` / :meth:`breakdown`
        overrides this for that step.

    Notes
    -----
    The action-rate term needs the previous action.  It is taken from the
    ``prev_action`` keyword when supplied, otherwise from an internal cache that
    :meth:`reset` clears at episode boundaries.
    """

    def __init__(self, cfg: Any = None) -> None:
        self.cfg: RewardConfig = _resolve_cfg(cfg) or RewardConfig()
        self._u_prev: Tensor | None = None

    def reset(self) -> None:
        """Clear the cached previous action (call at episode start)."""
        self._u_prev = None

    def __call__(
        self,
        prev: TruthState,
        state: TruthState,
        cmd: Any,
        ref: Any = None,
        events: Any = None,
        cfg: Any = None,
        *,
        success: Any = None,
        crash: Any = None,
        prev_action: Any = None,
    ) -> Tensor:
        """Return the scalar reward ``(N,)`` for one policy step."""
        return self.breakdown(
            prev,
            state,
            cmd,
            ref,
            events,
            cfg,
            success=success,
            crash=crash,
            prev_action=prev_action,
        ).total

    def breakdown(
        self,
        prev: TruthState,
        state: TruthState,
        cmd: Any,
        ref: Any = None,
        events: Any = None,
        cfg: Any = None,
        *,
        success: Any = None,
        crash: Any = None,
        prev_action: Any = None,
    ) -> RewardBreakdown:
        """Compute the reward and its per-term :class:`RewardBreakdown`.

        ``events`` is accepted for interface symmetry with the environment step
        but does not contribute to the SPEC §7.4 reward.  ``success`` / ``crash``
        default to ``False``: the reward model never infers them from the mode
        (a crash can share the ``TERMINAL`` mode, so a mode-based guess would
        mislabel a crash as a success).  The environment passes the
        :class:`~solitire.env.termination.TerminationChecker` flags so the
        terminal bonus / crash penalty are exact.
        """
        reward_cfg = _resolve_cfg(cfg) or self.cfg
        n = state.n
        device, dtype = state.p.device, state.p.dtype

        p_ref, v_ref, a_ref = self._reference(ref, state, n, device, dtype)
        p_ref_prev, v_ref_prev, _ = self._reference(ref, prev, n, device, dtype)

        weights = self._weight_matrix(reward_cfg, state.mode, n, device, dtype)
        base = _weights_tensor(reward_cfg.weights, device, dtype)

        pos_err = (state.p - p_ref).pow(2).sum(dim=-1)
        vel_err = (state.v - v_ref).pow(2).sum(dim=-1)
        pos_err_prev = (prev.p - p_ref_prev).pow(2).sum(dim=-1)
        vel_err_prev = (prev.v - v_ref_prev).pow(2).sum(dim=-1)

        att_err = self._attitude_error(state.q, a_ref, n, device, dtype)
        rate_err = state.w.pow(2).sum(dim=-1)

        u = _action_vector(cmd, n, device, dtype)
        u_prev = self._resolve_prev_action(prev_action, u, n, device, dtype)
        action_err = (u - u_prev).pow(2).sum(dim=-1)

        position = -weights[:, 0] * pos_err
        velocity = -weights[:, 1] * vel_err
        attitude = -weights[:, 2] * att_err
        rate = -weights[:, 3] * rate_err
        throttle = -weights[:, 4] * state.throttle.to(device=device, dtype=dtype)
        action_rate = -weights[:, 5] * action_err

        shaping = self._shaping(reward_cfg, base, pos_err, vel_err, pos_err_prev, vel_err_prev)

        no_flag = torch.zeros(n, dtype=torch.bool, device=device)
        # Success / crash are *inputs* from the TerminationChecker, never
        # inferred from the mode: a crash can leave the vehicle in the TERMINAL
        # mode, so guessing success from ``mode == TERMINAL`` would mislabel a
        # crash as a success (paying the terminal bonus on a crash).  Absent an
        # explicit flag the reward model assumes neither.
        success_flag = _flag(success, n, device, default=no_flag)
        crash_flag = _flag(crash, n, device, default=no_flag)
        terminal = float(reward_cfg.terminal_bonus) * success_flag.to(dtype)
        crash_term = -float(reward_cfg.crash_penalty) * crash_flag.to(dtype)

        # Cache the current action for the next step's action-rate term.
        self._u_prev = u.detach().clone()

        return RewardBreakdown(
            position=position,
            velocity=velocity,
            attitude=attitude,
            rate=rate,
            throttle=throttle,
            action_rate=action_rate,
            shaping=shaping,
            terminal=terminal,
            crash=crash_term,
        )

    # -- internals ---------------------------------------------------------

    def _reference(
        self, ref: Any, state: TruthState, n: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Resolve ``(p_ref, v_ref, a_ref)`` as ``(n, 3)`` tensors from ``ref``."""
        if ref is None:
            zero = torch.zeros((n, 3), device=device, dtype=dtype)
            return zero, zero, zero
        if hasattr(ref, "reference"):
            p, v, a = ref.reference(state)
        elif isinstance(ref, (tuple, list)) and len(ref) == 3:
            p, v, a = ref
        else:
            p, v, a = ref, None, None
        return (
            _vec(p, n, 3, device, dtype),
            _vec(v, n, 3, device, dtype),
            _vec(a, n, 3, device, dtype),
        )

    def _weight_matrix(
        self, cfg: RewardConfig, mode: Tensor, n: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """Per-environment ``(n, 6)`` weights: base row, overridden per mode."""
        base = _weights_tensor(cfg.weights, device, dtype)
        weights = base.unsqueeze(0).expand(n, -1).clone()
        for key, mode_weights in cfg.mode_weights.items():
            try:
                mode_int = int(key)
            except (TypeError, ValueError):
                continue
            row = _weights_tensor(mode_weights, device, dtype)
            mask = (mode == mode_int).unsqueeze(-1)
            weights = torch.where(mask, row.unsqueeze(0), weights)
        return weights

    @staticmethod
    def _attitude_error(
        q: Tensor, a_ref: Tensor, n: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """``1 - cos θ_err`` between the body +X axis and the reference direction.

        The guidance reference is a *direction* (``a_ref``); the body nose (+X)
        should align with it.  When ``a_ref`` is (near) zero -- e.g. coast /
        unpowered descent -- the attitude cost is defined as ``0`` so an
        undefined reference direction cannot inject a spurious penalty.
        """
        body_x = torch.zeros((n, 3), device=device, dtype=dtype)
        body_x[:, 0] = 1.0
        body_x = rotate(q, body_x)  # body +X in NED
        norm = a_ref.norm(dim=-1, keepdim=True)
        valid = (norm > _EPS).squeeze(-1)
        ref_dir = a_ref / norm.clamp_min(_EPS)
        cos_err = (body_x * ref_dir).sum(dim=-1).clamp(-1.0, 1.0)
        return torch.where(valid, 1.0 - cos_err, torch.zeros_like(cos_err))

    def _shaping(
        self,
        cfg: RewardConfig,
        base: Tensor,
        pos_err: Tensor,
        vel_err: Tensor,
        pos_err_prev: Tensor,
        vel_err_prev: Tensor,
    ) -> Tensor:
        """Potential-based shaping ``γ·Φ(s') - Φ(s)`` with ``Φ = -(w_p·pos + w_v·vel)``.

        Using the (mode-independent) base position / velocity weights keeps the
        potential a well-defined function of the state alone, so the shaping is
        policy-invariant (Ng et al., 1999) even across mode transitions.
        """
        if not cfg.potential_shaping:
            return torch.zeros_like(pos_err)
        phi_state = -(base[0] * pos_err + base[1] * vel_err)
        phi_prev = -(base[0] * pos_err_prev + base[1] * vel_err_prev)
        return float(cfg.discount) * phi_state - phi_prev

    def _resolve_prev_action(
        self, prev_action: Any, u: Tensor, n: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """Previous action: explicit ``prev_action`` else the internal cache (zeros)."""
        if prev_action is not None:
            return _vec(prev_action, n, 5, device, dtype)
        if self._u_prev is None:
            return torch.zeros((n, 5), device=device, dtype=dtype)
        return self._u_prev.to(device=device, dtype=dtype)