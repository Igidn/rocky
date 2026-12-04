from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import torch

from ..quat import normalize
from .dynamics import PlantModels, dynamics_rhs
from .state import TruthState

__all__ = ["integrate_substeps", "rk4_step"]


def _combine(base: TruthState, terms: list[tuple[float, TruthState]]) -> TruthState:
    """Return ``base + sum(scale * term)`` for every floating field.

    Each ``term`` is a derivative :class:`TruthState` produced by
    :func:`~solitire.plant.dynamics.dynamics_rhs`.  Integral fields (``mode``)
    are not integrated -- they are driven by the phase machine, not the plant --
    so they are carried over from ``base`` unchanged.  This keeps the RK4
    arithmetic purely in floating point and avoids ever rounding ``mode``.
    """
    updates: dict[str, Any] = {}
    for f in fields(base):
        name = f.name
        base_val = getattr(base, name)
        if not torch.is_floating_point(base_val):
            updates[name] = base_val
            continue
        acc = base_val.clone()
        for scale, term in terms:
            acc = acc + scale * getattr(term, name)
        updates[name] = acc
    return replace(base, **updates)


def rk4_step(
    state: TruthState,
    cmd: Any,
    models: PlantModels,
    cfg: Any,
    dt: float,
) -> TruthState:
    k1 = dynamics_rhs(state, cmd, models, cfg)
    k2 = dynamics_rhs(_combine(state, [(0.5 * dt, k1)]), cmd, models, cfg)
    k3 = dynamics_rhs(_combine(state, [(0.5 * dt, k2)]), cmd, models, cfg)
    k4 = dynamics_rhs(_combine(state, [(dt, k3)]), cmd, models, cfg)

    new = _combine(
        state,
        [(dt / 6.0, k1), (dt / 3.0, k2), (dt / 3.0, k3), (dt / 6.0, k4)],
    )
    return replace(new, q=normalize(new.q))


def integrate_substeps(
    state: TruthState,
    cmd: Any,
    models: PlantModels,
    cfg: Any,
    dt: float,
    n: int,
) -> TruthState:
    """Integrate ``state`` forward by ``n`` fixed RK4 substeps of size ``dt``.

    This is the plant-side workhorse for one policy step: the environment calls
    it with the fixed plant ``dt`` (5 ms) and the configured substep count so a
    20 ms policy step is covered by ``n`` deterministic RK4 steps.  ``cmd`` is
    held constant across all substeps.

    Parameters
    ----------
    state:
        Current batched truth state (``[N]`` tensors).
    cmd:
        Actuator command (``ActuatorCommand``-like) or ``None``.
    models:
        The :class:`~solitire.plant.dynamics.PlantModels` bundle.
    cfg:
        Configuration used to resolve gravity.
    dt:
        Substep size in seconds.
    n:
        Number of substeps; must be ``>= 0``.  ``n == 0`` returns ``state``
        unchanged.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    for _ in range(n):
        state = rk4_step(state, cmd, models, cfg, dt)
    return state
