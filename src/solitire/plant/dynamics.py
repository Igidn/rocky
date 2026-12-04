from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch

from ..quat import mul, rotate
from .aero import AeroModel
from .atmosphere import Atmosphere, WindField
from .contact import ContactModel
from .grid_fin import GridFinModel
from .propulsion import PropulsionModel
from .state import TruthState
from .vehicle import VehicleModel

__all__ = ["PlantModels", "dynamics_rhs"]

_EPS = 1e-12
_G0 = 9.80665


@dataclass
class PlantModels:
    """Bundle of every plant sub-model the dynamics RHS composes.

    The environment builds one of these (see :meth:`from_config`) and hands it,
    together with the truth state and the actuator command, to
    :func:`dynamics_rhs`.  Keeping the models in one value makes the dependency
    explicit and lets the integrator / environment pass a single object around.
    """

    vehicle: VehicleModel
    atmosphere: Atmosphere
    wind: WindField
    propulsion: PropulsionModel
    aero: AeroModel
    grid_fin: GridFinModel
    contact: ContactModel

    @classmethod
    def from_config(
        cls,
        cfg: Any,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> PlantModels:
        """Build every sub-model from a loaded :class:`~solitire.config.AppConfig`.

        ``cfg`` is the top-level ``AppConfig`` (``load_config()``); the vehicle,
        atmosphere, wind, body-aero and grid-fin sections come from
        ``cfg.vehicle`` / ``cfg.aero`` and the contact geometry from
        ``cfg.env.contact``.  This mirrors the construction order in the
        work-split integration notes.
        """
        vehicle = VehicleModel.from_config(cfg.vehicle, device=device, dtype=dtype)
        atmosphere = Atmosphere.from_config(cfg.aero.atmosphere)
        wind = WindField.from_config(cfg.aero.wind)
        propulsion = PropulsionModel(vehicle, cfg.vehicle)
        aero = AeroModel.from_config(cfg.aero.body, device=device, dtype=dtype)
        grid_fin = GridFinModel.from_config(cfg.aero.grid_fin, device=device, dtype=dtype)
        contact = ContactModel.from_config(
            cfg.env.contact, cfg.vehicle, device=device, dtype=dtype
        )
        return cls(
            vehicle=vehicle,
            atmosphere=atmosphere,
            wind=wind,
            propulsion=propulsion,
            aero=aero,
            grid_fin=grid_fin,
            contact=contact,
        )


def _gravity(cfg: Any) -> float:
    """Resolve the gravitational acceleration ``[m/s^2]`` from ``cfg``.

    Accepts an ``AppConfig`` (``cfg.aero.atmosphere.gravity_m_s2``), a bare
    ``AtmosphereConfig`` (``cfg.gravity_m_s2``) or ``None``; falls back to the
    standard ``9.80665`` so a caller that only needs the composition still works.
    """
    aero = getattr(cfg, "aero", None)
    atmosphere = getattr(aero, "atmosphere", None)
    g = getattr(atmosphere, "gravity_m_s2", None)
    if g is None:
        g = getattr(cfg, "gravity_m_s2", None)
    return _G0 if g is None else float(g)


def _apply_command(state: TruthState, cmd: Any) -> TruthState:
    """Return ``state`` with the actuator positions taken from ``cmd``.

    ``cmd`` is an ``ActuatorCommand``-like object (anything exposing ``throttle``,
    ``gimbal`` and ``fin``).  When a field is missing it is left at the value in
    ``state``.  Passing ``cmd=None`` is a no-op, so the RHS then evaluates at the
    actual actuator positions stored in the truth state.
    """
    if cmd is None:
        return state
    return replace(
        state,
        throttle=getattr(cmd, "throttle", state.throttle),
        gimbal=getattr(cmd, "gimbal", state.gimbal),
        fin=getattr(cmd, "fin", state.fin),
    )


def dynamics_rhs(
    state: TruthState,
    cmd: Any,
    models: PlantModels,
    cfg: Any,
) -> TruthState:
    """Evaluate the plant time derivative at ``state`` (batched over ``[N]``).

    Parameters
    ----------
    state:
        Current plant truth.  Its ``throttle`` / ``gimbal`` / ``fin`` are the
        actual actuator positions used for the force evaluation.
    cmd:
        Optional actuator command (``ActuatorCommand``-like).  When given, its
        ``throttle`` / ``gimbal`` / ``fin`` override the state's for this
        evaluation; pass ``None`` to use the truth state's actual positions.
    models:
        The :class:`PlantModels` bundle providing every force / moment model.
    cfg:
        Configuration used to resolve gravity (an ``AppConfig``, an
        ``AtmosphereConfig`` or ``None``).

    Returns
    -------
    TruthState
        The derivative ``d(state)/dt``: ``t`` and ``t_phase`` advance at ``1``,
        ``p``/``v``/``q``/``w``/``m``/``m_prop`` follow SPEC §5.2, and the
        actuator / mode / leg fields have zero derivative (they are driven
        elsewhere).
    """
    state = _apply_command(state, cmd)

    p, v, q, w = state.p, state.v, state.q, state.w
    n = p.shape[0]
    device, dtype = p.device, p.dtype

    # Geometric altitude (NED z points down) and the ambient air / wind there.
    alt = (-p[:, 2]).clamp_min(0.0)
    air = models.atmosphere(alt)
    wind = models.wind.sample(state.t, alt, None)

    # Sum every body-frame contribution (all sub-models return body-frame
    # force / moment, so they add directly before the single NED rotation).
    f_thrust, t_thrust = models.propulsion.forces(state, air)
    f_aero, t_aero = models.aero.forces_moments(state, air, wind)
    f_fin, t_fin = models.grid_fin.forces_moments(state, air, wind)
    f_contact, t_contact = models.contact.forces_moments(state)

    force_body = f_thrust + f_aero + f_fin + f_contact
    moment_body = t_thrust + t_aero + t_fin + t_contact

    # Translational: a = (1/m) R(q) F_body + g (NED).  Wind enters through the
    # relative velocity inside the aero / grid-fin models, not as a separate term.
    force_ned = rotate(q, force_body)
    accel = force_ned / state.m.clamp_min(_EPS).unsqueeze(-1)
    accel = accel + torch.tensor([0.0, 0.0, _gravity(cfg)], device=device, dtype=dtype)

    # Rotational attitude kinematics: q_dot = 0.5 * q (x) [0, omega].
    omega_quat = torch.cat((torch.zeros_like(w[:, :1]), w), dim=-1)
    q_dot = 0.5 * mul(q, omega_quat)

    # Rotational dynamics: omega_dot = I^-1 (tau_body - omega x (I omega)).
    inertia = models.vehicle.inertia(state.m_prop)  # (N, 3, 3)
    ang_mom = torch.matmul(inertia, w.unsqueeze(-1)).squeeze(-1)  # I omega
    gyro = torch.cross(w, ang_mom, dim=-1)  # omega x I omega
    tau = moment_body - gyro
    w_dot = torch.linalg.solve(inertia, tau.unsqueeze(-1)).squeeze(-1)

    # Mass / propellant depletion (mdot is positive; mass decreases).
    mdot = models.vehicle.mdot(alt, state.throttle)
    m_dot = -mdot
    m_prop_dot = -mdot

    zero = torch.zeros(n, device=device, dtype=dtype)
    zero2 = torch.zeros((n, 2), device=device, dtype=dtype)
    return replace(
        state,
        t=torch.ones(n, device=device, dtype=dtype),
        p=v,
        v=accel,
        q=q_dot,
        w=w_dot,
        m=m_dot,
        m_prop=m_prop_dot,
        mode=torch.zeros(n, dtype=torch.int64, device=device),
        t_phase=torch.ones(n, device=device, dtype=dtype),
        legs=zero,
        gimbal=zero2,
        throttle=zero.clone(),
        fin=zero2.clone(),
    )
