"""Zero-effort-miss / zero-effort-velocity powered-descent guidance.

The law predicts where the vehicle would coast under gravity alone over the
remaining time-to-go, then commands the acceleration that cancels the terminal
position and velocity error.  Everything is batched over ``N`` environments and
expressed in the local NED frame (``+z`` points down, so gravity is ``+g`` on
``z`` and a braking command is negative on ``z``).

:class:`ZEMZEVGuidance` implements both the closed-loop command interface and
the reference-provider interface used by reward shaping.  Both entry points run
the same core solve, so the reference is always consistent with the command.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..plant.state import TruthState
from .types import GuidanceCommand

__all__ = ["ZEMZEVConfig", "ZEMZEVGuidance"]

_EPS = 1e-9


@dataclass
class ZEMZEVConfig:
    """Tunables for :class:`ZEMZEVGuidance`.

    Attributes
    ----------
    p_target, v_target:
        Terminal position [m] and velocity [m/s] in NED.  The default is a
        soft touchdown at the origin with zero velocity.
    gravity_m_s2:
        Gravitational acceleration magnitude [m/s^2], applied along NED ``+z``
        (down).  Must be non-negative.
    tgo_gain:
        Multiplier on the time-to-go estimate.  The base estimate is
        ``2 * range / closing_speed``, the time a constant deceleration needs to
        cover the remaining range while bleeding the closing speed to zero; a
        larger gain gives a gentler, more conservative brake.
    tgo_min, tgo_max:
        Clamps [s] applied to the time-to-go.  ``tgo_min`` keeps the command
        finite as the vehicle reaches the target; ``tgo_max`` bounds the
        command when the vehicle is barely closing.
    a_cmd_min, a_cmd_max:
        Bounds [m/s^2] on the *thrust* acceleration magnitude (gravity
        excluded).  The inertial command handed to the inner loop is the
        clamped thrust acceleration plus gravity.
    roll_gain, roll_limit:
        Roll command is ``roll_gain * atan2(a_y, -a_z)``, clamped to
        ``[-roll_limit, roll_limit]`` [rad].  It banks toward the lateral part
        of the thrust command.
    aux_scale:
        Scale factor on the auxiliary channel, which reports the normalized
        thrust demand ``|a_cmd| / a_cmd_max`` in ``[0, 1]``.
    """

    p_target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    v_target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity_m_s2: float = 9.80665
    tgo_gain: float = 2.0
    tgo_min: float = 1.0
    tgo_max: float = 120.0
    a_cmd_min: float = 0.0
    a_cmd_max: float = 40.0
    roll_gain: float = 1.0
    roll_limit: float = 0.35
    aux_scale: float = 1.0

    def __post_init__(self) -> None:
        for name in ("p_target", "v_target"):
            target = getattr(self, name)
            if len(target) != 3 or not all(bool(torch.isfinite(torch.tensor(c))) for c in target):
                raise ValueError(f"{name} must be three finite numbers, got {target!r}")
        scalars = (
            ("gravity_m_s2", self.gravity_m_s2),
            ("tgo_gain", self.tgo_gain),
            ("tgo_min", self.tgo_min),
            ("tgo_max", self.tgo_max),
            ("a_cmd_min", self.a_cmd_min),
            ("a_cmd_max", self.a_cmd_max),
            ("roll_gain", self.roll_gain),
            ("roll_limit", self.roll_limit),
            ("aux_scale", self.aux_scale),
        )
        for name, value in scalars:
            if not torch.isfinite(torch.tensor(float(value))):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.gravity_m_s2 < 0.0:
            raise ValueError(f"gravity_m_s2 must be >= 0, got {self.gravity_m_s2}")
        if self.tgo_gain <= 0.0:
            raise ValueError(f"tgo_gain must be > 0, got {self.tgo_gain}")
        if not 0.0 < self.tgo_min <= self.tgo_max:
            raise ValueError(
                f"need 0 < tgo_min <= tgo_max, got [{self.tgo_min}, {self.tgo_max}]"
            )
        if not (0.0 <= self.a_cmd_min <= self.a_cmd_max) or self.a_cmd_max <= 0.0:
            raise ValueError(
                f"need 0 <= a_cmd_min <= a_cmd_max and a_cmd_max > 0, got "
                f"[{self.a_cmd_min}, {self.a_cmd_max}]"
            )
        if self.roll_limit < 0.0:
            raise ValueError(f"roll_limit must be >= 0, got {self.roll_limit}")


@dataclass
class _Solution:
    """Core guidance quantities shared by the command and reference paths."""

    p_ref: Tensor  # (N, 3) terminal position reference, NED
    v_ref: Tensor  # (N, 3) terminal velocity reference, NED
    a_ref: Tensor  # (N, 3) thrust acceleration command, NED
    a_inertial: Tensor  # (N, 3) thrust plus gravity, NED
    roll: Tensor  # (N,)
    aux: Tensor  # (N,)


class ZEMZEVGuidance:
    """Classical ZEM/ZEV powered-descent guidance, batched over ``N``.

    Parameters
    ----------
    cfg:
        Guidance tunables; a default :class:`ZEMZEVConfig` is used when
        omitted.

    Notes
    -----
    The guidance is stateless, so it can be shared across environments and
    called at any cadence.  Non-finite rows of the truth state are treated as
    already at the target with zero velocity, which yields a finite hover-like
    command instead of propagating ``NaN``.
    """

    def __init__(self, cfg: ZEMZEVConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else ZEMZEVConfig()

    def __call__(self, state: TruthState) -> GuidanceCommand:
        """Return the guidance command for ``state`` (same as :meth:`command`)."""
        return self.command(state)

    def command(self, state: TruthState) -> GuidanceCommand:
        """Return the closed-loop :class:`GuidanceCommand` from truth.

        ``a_cmd`` is the inertial NED acceleration (thrust plus gravity) that
        the inner loop tracks; ``roll_cmd`` banks toward its lateral component
        and ``aux`` reports the normalized thrust demand.
        """
        solution = self._solve(state)
        return GuidanceCommand(
            a_cmd=solution.a_inertial,
            roll_cmd=solution.roll,
            aux=solution.aux,
        )

    def reference(self, state: TruthState) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(p_ref, v_ref, a_ref)``, each ``(N, 3)``, for ``state``.

        ``p_ref``/``v_ref`` are the terminal position and velocity targets and
        ``a_ref`` is the thrust acceleration direction the body should align
        with.  Sharing the core solve keeps the reference consistent with
        :meth:`command`.
        """
        solution = self._solve(state)
        return solution.p_ref, solution.v_ref, solution.a_ref

    def _target(
        self, value: tuple[float, float, float], n: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """Return a ``(N, 3)`` tensor for a configured target triple."""
        base = torch.tensor(value, device=device, dtype=dtype)
        return base.unsqueeze(0).expand(n, 3)

    def _solve(self, state: TruthState) -> _Solution:
        """Compute the shared ZEM/ZEV quantities for ``state``."""
        cfg = self.cfg
        n = state.p.shape[0]
        device, dtype = state.p.device, state.p.dtype

        p_ref = self._target(cfg.p_target, n, device, dtype)
        v_ref = self._target(cfg.v_target, n, device, dtype)
        gravity = torch.zeros(3, device=device, dtype=dtype)
        gravity[2] = cfg.gravity_m_s2

        p, v = state.p, state.v
        finite = torch.isfinite(p).all(dim=-1) & torch.isfinite(v).all(dim=-1)
        p_safe = torch.where(finite.unsqueeze(-1), p, p_ref)
        v_safe = torch.where(finite.unsqueeze(-1), v, torch.zeros_like(v))

        delta = p_ref - p_safe
        distance = delta.norm(dim=-1)
        closing = (delta * v_safe).sum(dim=-1) / distance.clamp_min(_EPS)
        closing = closing.clamp_min(_EPS)
        tgo = cfg.tgo_gain * distance / closing
        tgo = torch.nan_to_num(tgo, nan=cfg.tgo_min, posinf=cfg.tgo_max, neginf=cfg.tgo_min)
        tgo = tgo.clamp(min=cfg.tgo_min, max=cfg.tgo_max)

        tgo_col = tgo.unsqueeze(-1)
        tgo2 = (tgo * tgo).unsqueeze(-1)
        # Zero-effort terminal errors: where position and velocity would be
        # under gravity alone versus where they should be at time-to-go.
        zem = p_ref - (p_safe + v_safe * tgo_col + 0.5 * gravity * tgo2)
        zev = v_ref - (v_safe + gravity * tgo_col)
        a_ctrl = 6.0 * zem / tgo2 - 2.0 * zev / tgo_col

        magnitude = a_ctrl.norm(dim=-1, keepdim=True)
        clamped = magnitude.clamp(min=cfg.a_cmd_min, max=cfg.a_cmd_max)
        scale = torch.where(
            magnitude > _EPS, clamped / magnitude.clamp_min(_EPS), torch.zeros_like(magnitude)
        )
        a_ctrl = a_ctrl * scale
        a_inertial = a_ctrl + gravity

        active = magnitude.squeeze(-1) > _EPS
        roll = torch.atan2(a_ctrl[..., 1], -a_ctrl[..., 2]) * cfg.roll_gain
        roll = roll.clamp(-cfg.roll_limit, cfg.roll_limit)
        roll = torch.where(active, roll, torch.zeros_like(roll))

        aux = (a_ctrl.norm(dim=-1) / cfg.a_cmd_max * cfg.aux_scale).clamp(0.0, 1.0)

        return _Solution(
            p_ref=p_ref,
            v_ref=v_ref,
            a_ref=a_ctrl,
            a_inertial=a_inertial,
            roll=roll,
            aux=aux,
        )
