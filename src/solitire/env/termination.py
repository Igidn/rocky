"""Episode termination / truncation (SPEC §5.5, §5.8, §2).

The environment step ends in one of two ways:

* **terminated** -- a true episode end: a stable touchdown, a crash, fuel
  exhaustion, or the maximum episode time (SPEC §5.8 "Termination on touchdown,
  crash, or max time").
* **truncated** -- an artificial cut: the vehicle left the legal envelope
  (missed a phase window) or exceeded the altitude bound (SPEC §5.8
  "Truncation on mode violations (e.g., late ignition, out-of-envelope)").

Sensed stable contact is owned by :class:`~solitire.plant.contact.ContactModel`
and fed through :class:`~solitire.env.phase.PhaseMachine`, which moves the state
to :class:`~solitire.env.phase.Mode` ``TERMINAL``.  This checker therefore treats
``mode == TERMINAL`` as the touchdown signal and only needs to catch the failures
that never reach it: a hard impact, a tip-over, and propellant exhaustion.

The checker is a pure function of the truth state plus configuration -- it keeps
no per-episode state -- so it is safe to call once per policy step for the whole
batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor

from ..config import EnvConfig, TerminationConfig
from ..plant.state import TruthState
from ..quat import rotate
from .phase import LEGAL_WINDOWS, Mode, PhaseEvents

__all__ = ["TerminationChecker", "TerminationFlags"]

#: Modes whose ``t_phase`` is bounded by a legal window.  PRELAUNCH is excluded
#: (its window is the countdown, not a mission envelope) and TERMINAL is
#: excluded (touchdown ends the episode before a window overrun matters).
_WINDOWED_MODES = (int(Mode.ASCENT), int(Mode.COAST), int(Mode.BOOSTBACK),
                   int(Mode.ENTRY), int(Mode.AERO_DESCENT), int(Mode.LANDING_BURN))


def _resolve_env(cfg: Any) -> EnvConfig | None:
    """Extract an :class:`EnvConfig` from an ``AppConfig`` / ``EnvConfig`` / None."""
    if isinstance(cfg, EnvConfig):
        return cfg
    env = getattr(cfg, "env", None)
    return env if isinstance(env, EnvConfig) else None


def _resolve_termination(cfg: Any, env: EnvConfig | None) -> TerminationConfig:
    """Resolve the :class:`TerminationConfig` from any accepted config object."""
    if isinstance(cfg, TerminationConfig):
        return cfg
    if env is not None and isinstance(env.termination, TerminationConfig):
        return env.termination
    return TerminationConfig()


def _windows(env: EnvConfig | None) -> dict[int, Any]:
    """Merge configured phase windows over :data:`LEGAL_WINDOWS` defaults."""
    windows = dict(LEGAL_WINDOWS)
    if env is not None:
        for window in env.legal_windows:
            windows[int(window.mode)] = window
    return windows


def _vehicle_geometry(cfg: Any) -> tuple[float, float]:
    """Resolve ``(length_m, diameter_m)`` from an ``AppConfig`` (0 when absent)."""
    vehicle = getattr(cfg, "vehicle", None)
    if vehicle is None:
        return 0.0, 0.0
    return float(getattr(vehicle, "length_m", 0.0) or 0.0), float(
        getattr(vehicle, "diameter_m", 0.0) or 0.0
    )


def _tilt_rad(q: Tensor, p: Tensor) -> Tensor:
    """Angle ``[N]`` between the body nose axis (+X) and local vertical (up).

    Matches :meth:`~solitire.plant.contact.ContactModel.landed`: the nose is
    rotated into NED and compared with the up direction ``[0, 0, -1]``.  A
    rocket standing on its tail has ``tilt == 0``; a rocket lying on its side has
    ``tilt == pi/2``.
    """
    n = p.shape[0]
    device, dtype = p.device, p.dtype
    nose_body = torch.zeros((n, 3), device=device, dtype=dtype)
    nose_body[:, 0] = 1.0
    nose_ned = rotate(q.to(device=device, dtype=dtype), nose_body)
    up = torch.zeros((n, 3), device=device, dtype=dtype)
    up[:, 2] = -1.0
    cos_tilt = (nose_ned * up).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.acos(cos_tilt)


@dataclass
class TerminationFlags:
    """Per-cause episode-end flags, each a boolean ``(N,)`` tensor.

    ``touchdown`` / ``crash`` / ``fuel_exhausted`` / ``max_time`` make up
    :attr:`terminated`; ``out_of_window`` / ``out_of_bounds`` make up
    :attr:`truncated`.  Keeping the causes separate lets the environment log a
    failure taxonomy (SPEC §9) and lets the reward model pay the terminal bonus
    only on a real touchdown.
    """

    touchdown: Tensor  # (N,) stable contact, mode TERMINAL
    crash: Tensor  # (N,) hard impact or tip-over
    fuel_exhausted: Tensor  # (N,) propellant below the configured minimum
    max_time: Tensor  # (N,) episode time limit reached
    out_of_window: Tensor  # (N,) t_phase past the mode's legal window
    out_of_bounds: Tensor  # (N,) altitude envelope exceeded

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.touchdown.shape[0]

    def __len__(self) -> int:
        return self.n

    @property
    def terminated(self) -> Tensor:
        """True episode end: touchdown, crash, fuel exhaustion, or time limit."""
        return self.touchdown | self.crash | self.fuel_exhausted | self.max_time

    @property
    def truncated(self) -> Tensor:
        """Artificial cut: envelope violation, unless the episode truly ended."""
        return (self.out_of_window | self.out_of_bounds) & ~self.terminated

    def as_dict(self) -> dict[str, Tensor]:
        """Flatten to ``name -> tensor`` (includes the two aggregates)."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["terminated"] = self.terminated
        out["truncated"] = self.truncated
        return out

    def index(self, idx: Any) -> TerminationFlags:
        """Select a sub-batch of environments across every flag."""
        return replace(self, **{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def to(self, device: str | torch.device) -> TerminationFlags:
        """Return a copy with every flag moved to ``device``."""
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self)})


class TerminationChecker:
    """Decide when a batched episode ends (SPEC §5.8).

    Parameters
    ----------
    cfg:
        Optional default configuration: an :class:`~solitire.config.AppConfig`,
        :class:`~solitire.config.EnvConfig`, or
        :class:`~solitire.config.TerminationConfig`.  A per-call ``cfg`` passed
        to :meth:`flags` / :meth:`check` overrides it.

    Notes
    -----
    Ground handling is a safety net for the failure cases that never reach a
    stable touchdown.  The pad plane comes from ``cfg.env.contact`` when
    available (default NED z = 0), and "on the ground" means the *lowest* point
    of the airframe / feet reached it -- ``TruthState.p`` is the centre of mass,
    so an upright booster resting on its legs still has the CG about half a body
    length above the pad.  Vehicle geometry is read from ``cfg.vehicle`` when the
    checker is given an :class:`~solitire.config.AppConfig`; without it the
    clearance reduces to the leg offsets.  Leg contact itself is modelled by the
    contact model and reported through the phase machine's ``touchdown`` signal.

    Impact / tip-over checks only apply on the ground, so a large attitude offset
    during the flip or boostback is not a crash.  ``PRELAUNCH`` never crashes: a
    booster sitting on the pad (or an uninitialised zeroed state) is not an
    impact.  When both ``EnvConfig.max_episode_time_s`` and
    ``TerminationConfig.max_episode_time_s`` are available the tighter limit
    wins.
    """

    def __init__(self, cfg: Any = None) -> None:
        self.cfg = cfg

    def flags(
        self,
        state: TruthState,
        events: PhaseEvents | None = None,
        cfg: Any = None,
    ) -> TerminationFlags:
        """Compute every episode-end cause for one policy step.

        ``events`` is accepted for interface symmetry with the environment
        step; event-driven violations (late ignition, illegal deploy) are
        already gated by :class:`~solitire.env.phase.PhaseMachine`, so no event
        changes the outcome here.
        """
        resolved = self.cfg if cfg is None else cfg
        env = _resolve_env(resolved)
        term = _resolve_termination(resolved, env)

        n = state.n
        device, dtype = state.p.device, state.p.dtype
        mode = state.mode
        terminal = mode == int(Mode.TERMINAL)

        ground = float(env.contact.ground_altitude_m) if env is not None else 0.0
        altitude = ground - state.p[:, 2]  # NED z is down: altitude = ground - z
        tilt = _tilt_rad(state.q, state.p)
        max_tilt = math.radians(float(term.max_tilt_deg))

        # Track the lowest airframe / foot point rather than the centre of mass:
        # ``p`` is the CG, which sits about half a body length above the pad even
        # when the booster rests on its legs (``ContactModel`` puts the feet at
        # ``-(length/2) - leg_drop * legs`` along body X).  Projecting that offset
        # onto the local vertical gives a conservative ground clearance for the
        # current tilt.
        length, diameter = _vehicle_geometry(resolved)
        legs = state.legs.to(device=device, dtype=dtype)
        leg_drop = float(env.contact.leg_drop_m) if env is not None else 0.0
        leg_span = float(env.contact.leg_span_m) if env is not None else 0.0
        axial = 0.5 * length + leg_drop * legs
        radial = 0.5 * diameter + leg_span * legs
        # The airframe extends both ways along body X from the CG, so an
        # inverted attitude (tilt > 90 deg) must not subtract from the extent.
        clearance = axial * torch.cos(tilt).abs() + radial * torch.sin(tilt)
        on_ground = (altitude - clearance) <= 0.0
        grounded = on_ground | terminal

        descent = state.v[:, 2]  # NED down: positive == descending
        horizontal = state.v[:, :2].norm(dim=-1)
        # Liftoff is legitimately fast, upward and possibly pitched over while
        # still near the pad, so impact and tip-over limits only apply once the
        # vehicle is in a descent mode.  There the vertical rate is used as a
        # magnitude so a hard bounce is caught as well as a hard touchdown.
        descent_mode = (mode != int(Mode.PRELAUNCH)) & (mode != int(Mode.ASCENT))
        hard_impact = grounded & descent_mode & (
            (descent.abs() > float(term.max_impact_speed_m_s))
            | (horizontal > float(term.max_impact_horizontal_speed_m_s))
        )
        tip_over = grounded & descent_mode & (tilt > max_tilt)
        # Sitting on the pad before launch is not a crash, even for an
        # uninitialised (zeroed) state whose identity attitude reads as 90 deg.
        crash = (hard_impact | tip_over) & (mode != int(Mode.PRELAUNCH))

        mass = state.m.to(device=device, dtype=dtype)
        prop = state.m_prop.to(device=device, dtype=dtype)
        # Fraction of the current (wet) mass; the ``mass > 0`` guard keeps an
        # all-zero placeholder state from reading as "out of propellant".
        fuel_exhausted = (mass > 0) & (prop <= float(term.min_propellant_fraction) * mass)

        # ``EnvConfig`` and ``TerminationConfig`` both carry an episode limit;
        # the tighter one wins so either can shorten the episode.
        max_episode = float(term.max_episode_time_s)
        if env is not None:
            max_episode = min(max_episode, float(env.max_episode_time_s))
        max_time = state.t >= max_episode

        window_max = self._window_max(mode, env, dtype)
        windowed = torch.zeros(n, dtype=torch.bool, device=device)
        for m in _WINDOWED_MODES:
            windowed |= mode == m
        out_of_window = windowed & (state.t_phase > window_max)

        out_of_bounds = altitude > float(term.max_altitude_m)

        return TerminationFlags(
            touchdown=terminal & ~crash,
            crash=crash,
            fuel_exhausted=fuel_exhausted,
            max_time=max_time,
            out_of_window=out_of_window,
            out_of_bounds=out_of_bounds,
        )

    def check(
        self,
        state: TruthState,
        events: PhaseEvents | None = None,
        cfg: Any = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(terminated, truncated)`` boolean ``(N,)`` tensors."""
        flags = self.flags(state, events, cfg)
        return flags.terminated, flags.truncated

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _window_max(mode: Tensor, env: EnvConfig | None, dtype: torch.dtype) -> Tensor:
        """Per-environment ``max_time_s`` of the current mode's legal window."""
        windows = _windows(env)
        default = windows.get(int(Mode.TERMINAL), LEGAL_WINDOWS[int(Mode.TERMINAL)])
        hi = torch.full_like(mode, float(default.max_time_s), dtype=dtype)
        for m, window in windows.items():
            hi = torch.where(
                mode == int(m),
                torch.full_like(hi, float(window.max_time_s)),
                hi,
            )
        return hi
