from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch
from torch import Tensor

from ..config import EnvConfig, PhaseWindow
from ..plant.state import TruthState

__all__ = ["LEGAL_WINDOWS", "Mode", "PhaseEvents", "PhaseMachine"]


class Mode(IntEnum):
    """Flight phases (SPEC §5.6).  Values are the mode indices used everywhere."""

    PRELAUNCH = 0
    ASCENT = 1
    COAST = 2
    BOOSTBACK = 3
    ENTRY = 4
    AERO_DESCENT = 5
    LANDING_BURN = 6
    TERMINAL = 7


#: Default legal trigger windows per mode, used when ``EnvConfig.legal_windows``
#: is empty.  ``t_phase`` is seconds since the current mode was entered, so each
#: window is relative to mode entry (SPEC §5.6 "learned triggers within allowed
#: windows").  The shipped ``configs/env.json`` carries the same table.
#:
#: ``predicate`` / ``target`` define the *state* condition that drives the
#: schedule transition out of the mode (SPEC §5.6 "transitions are state
#: predicates, not timers"); the time window is only the legal envelope for the
#: learned triggers.  A ``target`` of ``None`` means the threshold is not yet
#: decided (SPEC §15.2 #2): the predicate never fires, so nothing trains
#: against a placeholder value.
LEGAL_WINDOWS: dict[int, PhaseWindow] = {
    int(Mode.PRELAUNCH): PhaseWindow(
        mode=int(Mode.PRELAUNCH), min_time_s=-5.0, max_time_s=0.0,
        predicate="liftoff", target=0.0,
    ),
    int(Mode.ASCENT): PhaseWindow(
        mode=int(Mode.ASCENT), min_time_s=0.0, max_time_s=120.0,
        predicate="speed_at_least", target=None,  # MECO speed TBD (§15.2 #2)
    ),
    int(Mode.COAST): PhaseWindow(
        mode=int(Mode.COAST), min_time_s=0.0, max_time_s=300.0,
        predicate=None,  # boostback ignition is a learned trigger
    ),
    int(Mode.BOOSTBACK): PhaseWindow(
        mode=int(Mode.BOOSTBACK), min_time_s=0.0, max_time_s=120.0,
        predicate="downrange_at_most", target=0.0,  # downrange velocity reversed
    ),
    int(Mode.ENTRY): PhaseWindow(
        mode=int(Mode.ENTRY), min_time_s=0.0, max_time_s=300.0,
        predicate="speed_at_most", target=None,  # entry-burn cutoff TBD (§15.2 #2)
    ),
    int(Mode.AERO_DESCENT): PhaseWindow(
        mode=int(Mode.AERO_DESCENT), min_time_s=0.0, max_time_s=300.0,
        predicate=None,  # landing ignition is a learned trigger
    ),
    int(Mode.LANDING_BURN): PhaseWindow(
        mode=int(Mode.LANDING_BURN), min_time_s=0.0, max_time_s=60.0,
        predicate="touchdown", target=0.0,
    ),
    int(Mode.TERMINAL): PhaseWindow(mode=int(Mode.TERMINAL), min_time_s=0.0, max_time_s=10.0),
}

#: Schedule exit target for each mode that has a predicate-driven transition.
#: Modes absent here (COAST, AERO_DESCENT, TERMINAL) have no schedule exit.
_SCHEDULE_EXIT: dict[int, int] = {
    int(Mode.PRELAUNCH): int(Mode.ASCENT),
    int(Mode.ASCENT): int(Mode.COAST),
    int(Mode.BOOSTBACK): int(Mode.ENTRY),
    int(Mode.ENTRY): int(Mode.AERO_DESCENT),
    int(Mode.LANDING_BURN): int(Mode.TERMINAL),
}


@dataclass
class PhaseEvents:
    """Learned trigger decisions for one policy step, batched over ``[N]``.

    Each field is a boolean ``[N]`` tensor; ``env`` consumes them to start / stop
    burns and deploy the legs.  A trigger that is requested outside its legal
    window is suppressed (see :class:`PhaseMachine`).
    """

    boostback_ignite: Tensor  # (N,) bool
    entry_ignite: Tensor  # (N,) bool
    landing_ignite: Tensor  # (N,) bool
    deploy_legs: Tensor  # (N,) bool

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.boostback_ignite.shape[0]

    def __len__(self) -> int:
        return self.n

    def any(self) -> bool:
        """True if any trigger fired anywhere in the batch (debug / logging)."""
        return bool(
            self.boostback_ignite.any()
            or self.entry_ignite.any()
            or self.landing_ignite.any()
            or self.deploy_legs.any()
        )


class PhaseMachine:
    """Hard-coded phase schedule with legal trigger windows.

    The machine owns ``state.mode`` and ``state.t_phase``: :meth:`step` advances
    the phase timers, applies schedule-driven transitions, gates the learned
    triggers against the current mode's legal window, and commits the resulting
    mode / timer back onto ``state`` in place.
    """

    def __init__(self, cfg: EnvConfig | None = None) -> None:
        self.cfg = cfg
        self._windows = self._resolve_windows(cfg)

    @classmethod
    def from_config(cls, cfg: EnvConfig | Any) -> PhaseMachine:
        """Build from an :class:`~solitire.config.EnvConfig` (or ``AppConfig``)."""
        env = getattr(cfg, "env", cfg)
        return cls(env)

    @staticmethod
    def _resolve_windows(cfg: EnvConfig | None) -> dict[int, PhaseWindow]:
        """Merge the configured windows over :data:`LEGAL_WINDOWS` defaults."""
        windows = dict(LEGAL_WINDOWS)
        configured = getattr(cfg, "legal_windows", None) if cfg is not None else None
        for window in configured or ():
            windows[int(window.mode)] = window
        return windows

    def reset(self, n: int, cfg: EnvConfig | None = None) -> None:
        """Bind the machine to ``n`` environments.

        ``cfg`` optionally replaces the configuration used for the legal
        windows (the construction-time config is kept otherwise).  The actual
        per-environment mode / timer live on the :class:`TruthState` passed to
        :meth:`step`, so ``reset`` only fixes the batch size.
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        if cfg is not None:
            self.cfg = cfg
            self._windows = self._resolve_windows(cfg)
        self._n = int(n)

    @staticmethod
    def _request(
        raw: Tensor | None,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> Tensor:
        """Coerce a trigger request into a boolean ``[N]`` tensor."""
        if raw is None:
            return torch.zeros(shape, dtype=torch.bool, device=device)
        if not torch.is_tensor(raw):
            raw = torch.as_tensor(raw, device=device)
        return raw.to(device=device, dtype=torch.bool).reshape(shape)

    def step(
        self,
        state: TruthState,
        cmd: Any = None,
        dt: float = 0.0,
        touchdown: Tensor | None = None,
    ) -> PhaseEvents:
        """Advance the phase machine one policy step and return the triggers.

        Parameters
        ----------
        state:
            Batched truth state; ``state.mode`` / ``state.t_phase`` are updated
            in place.
        cmd:
            Optional command object carrying the learned trigger requests.  Any
            of ``boostback_ignite`` / ``entry_ignite`` / ``landing_ignite`` /
            ``deploy_legs`` may be a bool ``[N]`` tensor (or array-like); a
            missing attribute is treated as "no request".  Pass ``None`` to run
            the schedule with no learned triggers.
        dt:
            Policy step duration (s).  Defaults to ``cfg.policy_dt`` when the
            machine was built with a config, else ``0`` (callers that advance
            ``t_phase`` in the plant can leave this at ``0``).
        touchdown:
            Optional bool ``[N]`` "stable touchdown" signal (typically
            ``ContactModel.landed(state)``).  It is the *sensed* input to the
            ``touchdown`` predicate that drives ``LANDING_BURN -> TERMINAL``;
            ``None`` is treated as "no touchdown".  This is a measurement, not
            a learned trigger, so it is passed separately from ``cmd``.

        Returns
        -------
        PhaseEvents
            The gated triggers for this step.
        """
        mode = state.mode
        n = mode.shape[0]
        device, dtype = mode.device, state.t_phase.dtype

        if dt <= 0.0 and self.cfg is not None:
            dt = float(getattr(self.cfg, "policy_dt", 0.0) or 0.0)

        # Phase timers advance first; transitions are evaluated against the
        # window that was open *during* the step that just elapsed.
        t_phase = state.t_phase + float(dt)
        lo, hi = self._window_bounds_tensor(mode, n, device, dtype)
        in_window = (t_phase >= lo) & (t_phase <= hi)

        raw = self._requests(cmd, n, device)
        events = PhaseEvents(
            boostback_ignite=raw[0] & in_window & (mode == int(Mode.COAST)),
            entry_ignite=raw[1] & in_window & (mode == int(Mode.ENTRY)),
            landing_ignite=raw[2] & in_window & (mode == int(Mode.AERO_DESCENT)),
            deploy_legs=raw[3] & in_window,
        )

        # Schedule-driven transitions are *state predicates* (SPEC §5.6): a mode
        # with a predicate leaves it when that predicate holds, regardless of the
        # timer.  The learned triggers below can also force a transition, but
        # only inside the legal window.
        target = self._schedule_target(mode, state, touchdown)
        target = torch.where(
            events.boostback_ignite, torch.full_like(mode, int(Mode.BOOSTBACK)), target
        )
        target = torch.where(events.entry_ignite, torch.full_like(mode, int(Mode.ENTRY)), target)
        target = torch.where(
            events.landing_ignite, torch.full_like(mode, int(Mode.LANDING_BURN)), target
        )

        transitioned = target != mode
        new_mode = torch.where(transitioned, target, mode)
        new_t_phase = torch.where(transitioned, torch.zeros_like(t_phase), t_phase)

        state.mode = new_mode.to(torch.int64)
        state.t_phase = new_t_phase
        return events

    def _schedule_target(
        self, mode: Tensor, state: TruthState, touchdown: Tensor | None
    ) -> Tensor:
        """Next mode for predicate-driven transitions (others map to self).

        A mode leaves via its schedule exit only when the configured predicate
        holds for that environment.  Modes without a predicate (or without an
        exit) stay put.
        """
        target = mode
        for src, dst in _SCHEDULE_EXIT.items():
            window = self._windows.get(src)
            predicate = window.predicate if window is not None else None
            if predicate is None:
                continue
            holds = self._eval_predicate(predicate, window.target, state, touchdown)
            target = torch.where(
                (mode == int(src)) & holds, torch.full_like(mode, int(dst)), target
            )
        return target

    @staticmethod
    def _eval_predicate(
        name: str, target: float | None, state: TruthState, touchdown: Tensor | None
    ) -> Tensor:
        """Evaluate a named state predicate -> bool ``[N]``.

        Predicates are pure functions of the truth state (plus the optional
        sensed ``touchdown``), mirroring how a real guidance computer decides a
        phase boundary from its navigation solution.

        A threshold predicate whose ``target`` is ``None`` (undecided)
        never fires, so an unresolved boundary cannot be trained
        against by accident.  ``liftoff`` / ``touchdown`` need no threshold.
        """
        speed = state.v.norm(dim=-1)  # inertial speed, m/s
        if name == "liftoff":
            return state.t >= (target if target is not None else 0.0)
        if name == "touchdown":
            if touchdown is None:
                return torch.zeros_like(speed, dtype=torch.bool)
            return touchdown.to(device=speed.device, dtype=torch.bool)
        # Remaining predicates are threshold comparisons; require a target.
        if target is None:
            return torch.zeros_like(speed, dtype=torch.bool)
        if name == "speed_at_least":
            return speed >= target
        if name == "speed_at_most":
            return speed <= target
        if name == "downrange_at_most":
            # Downrange is the horizontal NED displacement from the pad; the
            # boostback burn has done its job once downrange velocity is
            # reversed (non-positive downrange rate).
            return state.v[:, 0] <= target
        if name == "altitude_at_most":
            # NED z is down, so altitude = -p_z.
            return -state.p[:, 2] <= target
        raise ValueError(f"unknown phase predicate {name!r}")

    def _window_bounds_tensor(
        self, mode: Tensor, n: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Vectorised ``(lo, hi)`` legal bounds for a batch of modes.

        Modes without an explicit window fall back to the terminal window.
        """
        default = self._windows.get(int(Mode.TERMINAL), LEGAL_WINDOWS[int(Mode.TERMINAL)])
        lo = torch.full((n,), float(default.min_time_s), device=device, dtype=dtype)
        hi = torch.full((n,), float(default.max_time_s), device=device, dtype=dtype)
        for m, window in self._windows.items():
            mask = mode == int(m)
            lo = torch.where(mask, torch.full_like(lo, float(window.min_time_s)), lo)
            hi = torch.where(mask, torch.full_like(hi, float(window.max_time_s)), hi)
        return lo, hi

    def _requests(self, cmd: Any, n: int, device: torch.device) -> list[Tensor]:
        """Extract and coerce the four trigger requests from ``cmd``."""
        shape = (n,)
        names = ("boostback_ignite", "entry_ignite", "landing_ignite", "deploy_legs")
        return [self._request(getattr(cmd, name, None), shape, device) for name in names]

    def legal_window(self, mode: int) -> PhaseWindow:
        """The :class:`PhaseWindow` governing learned triggers for ``mode``."""
        return self._windows.get(int(mode), LEGAL_WINDOWS[int(Mode.TERMINAL)])

    @property
    def n(self) -> int:
        """Batch size bound by the last :meth:`reset` (0 before ``reset``)."""
        return getattr(self, "_n", 0)
