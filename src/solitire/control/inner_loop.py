from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from ..plant.vehicle import VehicleModel
from ..quat import conjugate, rotate

__all__ = ["ActuatorCommand", "InnerLoop"]

_G0 = 9.80665
_EPS = 1e-9
# Relative tolerance for "the required thrust force is zero".  Scaled by the
# vehicle weight so it behaves the same in float32 and float64.
_ENGINE_OFF_REL = 1e-6


@dataclass
class ActuatorCommand:
    """Actuator demand produced by :class:`InnerLoop`, batched over ``[N]``.

    Attributes
    ----------
    throttle:
        ``(N,)`` commanded throttle in ``[0, 1]``.
    gimbal:
        ``(N, 2)`` engine gimbal ``(pitch, yaw)`` in radians, using the plant
        convention ``direction = [1, yaw, -pitch]``.
    fin:
        ``(N, 2)`` grid-fin deflection per control channel in radians.  The two
        channels are driven in common mode for pure roll.
    """

    throttle: Tensor  # (N,)
    gimbal: Tensor  # (N, 2)
    fin: Tensor  # (N, 2)


def _vehicle_section(cfg: Any) -> Any:
    """Return the ``VehicleConfig``-like section of ``cfg`` (or ``cfg`` itself).

    Accepts an ``AppConfig`` (``cfg.vehicle``), a bare ``VehicleConfig`` (no
    ``vehicle`` attribute, returned unchanged) or ``None``.
    """
    section = getattr(cfg, "vehicle", None)
    return cfg if section is None else section


def _gravity(cfg: Any) -> float:
    """Resolve gravitational acceleration ``[m/s^2]`` from ``cfg``.

    Mirrors :func:`solitire.plant.dynamics._gravity`: accepts an ``AppConfig``
    (``cfg.aero.atmosphere.gravity_m_s2``), a bare atmosphere config
    (``cfg.gravity_m_s2``) or ``None`` and falls back to ``9.80665``.
    """
    aero = getattr(cfg, "aero", None)
    atmosphere = getattr(aero, "atmosphere", None)
    g = getattr(atmosphere, "gravity_m_s2", None)
    if g is None:
        g = getattr(cfg, "gravity_m_s2", None)
    return _G0 if g is None else float(g)


def _fin_limit(cfg: Any) -> float:
    """Resolve the grid-fin max deflection ``[rad]`` from ``cfg``.

    Reads ``cfg.aero.grid_fin.max_deflection_rad`` for an ``AppConfig`` and
    falls back to a bare ``max_deflection_rad`` attribute; ``0.0`` (no fin
    authority) when the information is absent.
    """
    aero = getattr(cfg, "aero", None)
    grid_fin = getattr(aero, "grid_fin", None)
    limit = getattr(grid_fin, "max_deflection_rad", None)
    if limit is None:
        limit = getattr(cfg, "max_deflection_rad", None)
    return 0.0 if limit is None else float(limit)


def _tilt(direction: Tensor, cos_theta: Tensor) -> Tensor:
    """Rotate unit ``direction`` away from itself by ``acos(cos_theta)``.

    The returned unit vector keeps its projection onto ``direction`` equal to
    ``cos_theta``; the remainder is bled off along a deterministic
    perpendicular.  Used by the throttle bucket to spend excess minimum-thrust
    magnitude sideways instead of along the requested direction.
    """
    c = cos_theta.clamp(-1.0, 1.0)
    s = (1.0 - c * c).clamp_min(0.0).sqrt()

    # Pick the world axis least aligned with ``direction`` so the cross product
    # is well conditioned for every direction (including near-axis ones).
    least = direction.abs().argmin(dim=-1, keepdim=True)
    axis = torch.zeros_like(direction).scatter_(-1, least, 1.0)
    perp = torch.cross(direction, axis, dim=-1)
    perp = perp / perp.norm(dim=-1, keepdim=True).clamp_min(_EPS)

    tilted = c.unsqueeze(-1) * direction + s.unsqueeze(-1) * perp
    return tilted / tilted.norm(dim=-1, keepdim=True).clamp_min(_EPS)


def _gimbal(direction: Tensor, limit: float) -> Tensor:
    """Small-angle gimbal ``(pitch, yaw)`` for a body-frame thrust direction.

    Inverts the plant convention ``direction = [1, yaw, -pitch]``:
    ``pitch = -d_z / d_x`` and ``yaw = d_y / d_x``.  The denominator is clamped
    to a small positive value, so a direction with ``d_x <= 0`` saturates the
    gimbal toward the requested lateral direction instead of dividing by zero.
    """
    dx = direction[..., 0].clamp_min(_EPS)
    gimbal = torch.stack((-direction[..., 2] / dx, direction[..., 1] / dx), dim=-1)
    if limit <= 0.0:
        return torch.zeros_like(gimbal)
    return gimbal.clamp(-limit, limit)


class InnerLoop:
    """INDI inner loop: inertial-acceleration command -> actuator command.

    Inverts a desired inertial acceleration ``a_cmd`` (NED) into throttle,
    engine gimbal and grid-fin deflection (SPEC §7.2, §3.1).  The required
    thrust force is ``F = m (a_cmd - g_ned)`` with ``g_ned = [0, 0, +9.80665]``
    (NED, z down).  Its body-frame direction sets the gimbal and its magnitude
    over the altitude-dependent full-throttle thrust sets the throttle.  Below
    the minimum throttle the excess magnitude is bled off by tilting the thrust
    (the "throttle bucket"); above the maximum it is clamped in magnitude only.
    Fins carry pure roll, allocated in common mode across the two channels.

    Parameters
    ----------
    vehicle:
        Optional :class:`VehicleModel`.  When omitted it is built (and cached)
        from the ``VehicleConfig`` found in ``cfg`` on the first call.
    min_throttle, max_throttle, gimbal_limit, fin_limit:
        Optional overrides; when omitted each is resolved from ``cfg``.

    Notes
    -----
    ``a_cmd`` is the *total* inertial acceleration, gravity included.  A zero
    ``a_cmd`` is therefore a hover request (thrust balances weight), while
    ``a_cmd == g_ned`` is free fall and turns the engine off.
    """

    def __init__(
        self,
        vehicle: VehicleModel | None = None,
        *,
        min_throttle: float | None = None,
        max_throttle: float | None = None,
        gimbal_limit: float | None = None,
        fin_limit: float | None = None,
    ) -> None:
        self._vehicle = vehicle
        self._min_throttle = min_throttle
        self._max_throttle = max_throttle
        self._gimbal_limit = gimbal_limit
        self._fin_limit = fin_limit
        # Cache of the vehicle model built from ``cfg`` (compared by identity,
        # holding a reference so the id cannot be recycled) and the device/dtype
        # it was built for.
        self._cached_cfg: Any = None
        self._cached_key: tuple[torch.device, torch.dtype] | None = None
        self._cached_vehicle: VehicleModel | None = None

    def _resolve_vehicle(self, cfg: Any, vehicle_cfg: Any, state: TruthState) -> VehicleModel:
        if self._vehicle is not None:
            return self._vehicle
        key = (state.p.device, state.p.dtype)
        if self._cached_cfg is cfg and self._cached_key == key and self._cached_vehicle is not None:
            return self._cached_vehicle
        if vehicle_cfg is None:
            raise ValueError("InnerLoop needs a VehicleModel or a cfg carrying vehicle parameters")
        vehicle = VehicleModel.from_config(vehicle_cfg, device=state.p.device, dtype=state.p.dtype)
        self._cached_cfg = cfg
        self._cached_key = key
        self._cached_vehicle = vehicle
        return vehicle

    def __call__(
        self,
        a_cmd: Tensor,
        roll_cmd: Tensor,
        state: TruthState,
        cfg: Any,
    ) -> ActuatorCommand:
        """Map an acceleration/roll command to actuators.

        Parameters
        ----------
        a_cmd:
            ``(N, 3)`` desired inertial acceleration in NED, m/s^2.
        roll_cmd:
            ``(N,)`` normalized roll command; ``+/-1`` requests full grid-fin
            authority.
        state:
            Current plant :class:`TruthState` (uses ``p``, ``q`` and ``m``).
        cfg:
            ``AppConfig`` or a bare ``VehicleConfig``; the fin limit is read
            from ``cfg.aero.grid_fin`` (or ``cfg.max_deflection_rad``) when
            present.  A ``cfg`` without vehicle parameters is rejected.

        Returns
        -------
        ActuatorCommand
            ``throttle`` ``(N,)``, ``gimbal`` ``(N, 2)`` and ``fin`` ``(N, 2)``.
        """
        n, device, dtype = state.p.shape[0], state.p.device, state.p.dtype
        a_cmd = a_cmd.to(device=device, dtype=dtype)
        roll_cmd = roll_cmd.to(device=device, dtype=dtype)
        if n == 0:
            return ActuatorCommand(
                throttle=torch.zeros(0, device=device, dtype=dtype),
                gimbal=torch.zeros((0, 2), device=device, dtype=dtype),
                fin=torch.zeros((0, 2), device=device, dtype=dtype),
            )
        if not torch.isfinite(a_cmd).all() or not torch.isfinite(roll_cmd).all():
            raise ValueError("InnerLoop commands must be finite")

        vehicle_cfg = _vehicle_section(cfg)
        g = _gravity(cfg)
        vehicle = self._resolve_vehicle(cfg, vehicle_cfg, state)

        def resolved(override: float | None, name: str, default: float) -> float:
            if override is not None:
                return float(override)
            value = getattr(vehicle_cfg, name, None)
            return default if value is None else float(value)

        min_t = resolved(self._min_throttle, "min_throttle", 0.0)
        max_t = resolved(self._max_throttle, "max_throttle", 1.0)
        lo, hi = (min_t, max_t) if min_t <= max_t else (max_t, min_t)
        gimbal_limit = resolved(self._gimbal_limit, "gimbal_limit_rad", 0.0)
        fin_limit = float(self._fin_limit) if self._fin_limit is not None else _fin_limit(cfg)

        # Required thrust force in NED: F = m (a_cmd - g_ned).  Mass is clamped
        # non-negative so a bad state cannot flip the force direction.
        mass = state.m.clamp_min(0.0)
        gravity = torch.as_tensor([0.0, 0.0, g], device=device, dtype=dtype)
        force_ned = (a_cmd - gravity) * mass.unsqueeze(-1)
        force_mag = force_ned.norm(dim=-1)

        # Rotate into the body frame and normalize to a thrust direction.
        body_force = rotate(conjugate(state.q), force_ned)
        direction = body_force / body_force.norm(dim=-1, keepdim=True).clamp_min(_EPS)

        # Thrust available at the current (geometric) altitude.  ``thrust_full``
        # is at throttle 1.0, so ``force_mag / thrust_full`` is a true throttle
        # fraction regardless of the configured maximum throttle.
        alt = (-state.p[:, 2]).clamp_min(0.0)
        thrust_full = vehicle.thrust(alt, torch.ones_like(alt)).clamp_min(0.0)

        raw = force_mag / thrust_full.clamp_min(_EPS)
        engine_off = (force_mag <= _ENGINE_OFF_REL * (mass * g + 1.0)) | (thrust_full <= _EPS)

        # Throttle bucket: below min throttle keep the requested projection but
        # bleed the excess magnitude sideways.
        below = raw < lo
        cos_theta = (force_mag / (lo * thrust_full).clamp_min(_EPS)).clamp(-1.0, 1.0)
        tilted = _tilt(direction, cos_theta)
        bucketed = below & ~engine_off
        direction = torch.where(bucketed.unsqueeze(-1), tilted, direction)

        throttle = raw.clamp(lo, hi).clamp(0.0, 1.0)
        throttle = torch.where(engine_off, torch.zeros_like(throttle), throttle)

        gimbal = _gimbal(direction, gimbal_limit)
        gimbal = torch.where(engine_off.unsqueeze(-1), torch.zeros_like(gimbal), gimbal)

        # Pure roll: common-mode deflection of the two fin channels.
        if fin_limit > 0.0:
            deflection = (roll_cmd * fin_limit).clamp(-fin_limit, fin_limit)
        else:
            deflection = torch.zeros_like(roll_cmd)
        fin = torch.stack((deflection, deflection), dim=-1)

        return ActuatorCommand(throttle=throttle, gimbal=gimbal, fin=fin)
