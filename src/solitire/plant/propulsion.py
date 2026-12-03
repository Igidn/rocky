from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor

from ..config import VehicleConfig
from .state import TruthState
from .vehicle import VehicleModel

__all__ = ["PropulsionModel", "PropulsionState"]

_EPS = 1e-12


def _first_order_alpha(dt: float, tau: float) -> float:
    """Exact zero-order-hold first-order lag weight ``1 - exp(-dt / tau)``.

    ``tau <= 0`` collapses to an instantaneous response (``alpha = 1``) and
    ``dt == 0`` yields ``alpha = 0`` (no change), both of which keep the
    integrator well behaved at the edges of the envelope.
    """
    if tau <= 0.0:
        return 1.0
    if dt <= 0.0:
        return 0.0
    return 1.0 - math.exp(-dt / tau)


def _resolve_key(key: object, device: torch.device) -> torch.Generator | None:
    """Turn a user ``key`` into a ``torch.Generator`` (or ``None`` for default RNG)."""
    if isinstance(key, torch.Generator):
        return key
    if key is None:
        return None
    if isinstance(key, int):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(key))
        return gen
    raise TypeError(f"key must be a torch.Generator, int or None, got {type(key).__name__}")


@dataclass
class PropulsionState:
    """Dynamic propulsion actuator state, batched over ``[N]``.

    This is the propulsion subsystem's slice of the plant truth: the *actual*
    (lagged) throttle and gimbal plus the fixed per-episode thrust
    misalignment.  The environment steps it with :class:`PropulsionModel` and
    writes the result back into a :class:`TruthState` via :meth:`apply`.
    """

    throttle: Tensor  # (N,) actual throttle in [0, 1]
    gimbal: Tensor  # (N, 2) actual gimbal angles (pitch, yaw), rad
    misalignment: Tensor  # (N, 2) fixed thrust-vector bias (pitch, yaw), rad

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.throttle.shape[0]

    def __len__(self) -> int:
        return self.n

    @classmethod
    def from_truth(
        cls,
        state: TruthState,
        *,
        misalignment: Tensor | None = None,
    ) -> PropulsionState:
        """Extract the actuator state from a plant :class:`TruthState`.

        ``misalignment`` defaults to zeros when not supplied (e.g. at the very
        first reset before the dispersion sampler has drawn a bias).
        """
        n = state.throttle.shape[0]
        if misalignment is None:
            misalignment = torch.zeros(
                (n, 2), device=state.throttle.device, dtype=state.throttle.dtype
            )
        return cls(
            throttle=state.throttle,
            gimbal=state.gimbal,
            misalignment=misalignment,
        )

    def apply(self, state: TruthState) -> TruthState:
        """Return a copy of ``state`` with the actual throttle/gimbal written in."""
        return replace(state, throttle=self.throttle, gimbal=self.gimbal)

    def index(self, idx: Any) -> PropulsionState:
        """Select a subset of environments (see :func:`TruthState.index`)."""
        return replace(self, **{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def to(self, device: str | torch.device) -> PropulsionState:
        """Return a copy with every tensor moved to ``device``."""
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self)})


class PropulsionModel:
    """Batched propulsion model: spool, gimbal, thrust resolution.

    Parameters
    ----------
    vehicle:
        The :class:`VehicleModel` providing thrust / Isp / mdot curves.
    cfg:
        Optional :class:`VehicleConfig` override.  When omitted the vehicle's
        own params are used, so the model always agrees with the vehicle it
        wraps.
    cg_to_engine_m:
        Distance from the centre of gravity to the engine gimbal plane along
        the body X axis (metres).  Defaults to half the vehicle length (CG at
        the geometric centre, engine at the base).  This is the moment arm that
        turns a gimballed thrust vector into a control moment.
    """

    def __init__(
        self,
        vehicle: VehicleModel,
        cfg: VehicleConfig | None = None,
        *,
        cg_to_engine_m: float | None = None,
    ) -> None:
        self.vehicle = vehicle
        params = vehicle.params
        # Prefer an explicit cfg, else mirror the vehicle's params so the two
        # can never disagree about limits / spool constants.
        self._min_throttle = float(cfg.min_throttle if cfg is not None else params.min_throttle)
        self._max_throttle = float(cfg.max_throttle if cfg is not None else params.max_throttle)
        self._spool_tau = float(
            cfg.throttle_spool_tau_s if cfg is not None else params.throttle_spool_tau_s
        )
        self._gimbal_limit = float(
            cfg.gimbal_limit_rad if cfg is not None else params.gimbal_limit_rad
        )
        self._gimbal_slew = float(
            cfg.gimbal_slew_rad_s if cfg is not None else params.gimbal_slew_rad_s
        )
        self._gimbal_tau = float(
            cfg.gimbal_lag_tau_s if cfg is not None else params.gimbal_lag_tau_s
        )
        self._misalignment_deg = float(
            cfg.thrust_misalignment_deg
            if cfg is not None
            else params.thrust_misalignment_deg
        )
        self._cg_to_engine = (
            float(cg_to_engine_m)
            if cg_to_engine_m is not None
            else 0.5 * float(params.length_m)
        )
        # Fixed per-episode thrust misalignment (pitch, yaw) in radians.  A
        # scalar 0.0 broadcasts cleanly; ``set_misalignment`` installs a [N, 2]
        # tensor at reset.  Kept on the model (not the truth state) because the
        # plant TruthState schema is pinned and has no misalignment field.
        self._misalignment: Tensor | float = 0.0

    @classmethod
    def from_config(
        cls,
        cfg: VehicleConfig,
        *,
        vehicle: VehicleModel | None = None,
        cg_to_engine_m: float | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> PropulsionModel:
        """Build from a :class:`VehicleConfig` (reads ``configs/vehicle.json``)."""
        if vehicle is None:
            vehicle = VehicleModel.from_config(cfg, device=device, dtype=dtype)
        return cls(vehicle, cfg, cg_to_engine_m=cg_to_engine_m)

    @property
    def min_throttle(self) -> float:
        return self._min_throttle

    @property
    def max_throttle(self) -> float:
        return self._max_throttle

    @property
    def gimbal_limit(self) -> float:
        return self._gimbal_limit

    @property
    def cg_to_engine_m(self) -> float:
        return self._cg_to_engine

    def set_misalignment(self, misalignment: Tensor | float) -> None:
        """Install the per-episode thrust misalignment ``[N, 2]`` (rad)."""
        self._misalignment = misalignment

    def sample_misalignment(
        self,
        n: int,
        key: object = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Draw a fresh ``[N, 2]`` misalignment (rad) for a batch of episodes.

        Each component is ``N(0, sigma)`` with ``sigma = thrust_misalignment_deg``
        converted to radians.  Returns zeros when the configured misalignment is
        zero, so a nominal vehicle is exactly aligned.  ``key`` may be a
        ``torch.Generator``, an ``int`` seed, or ``None`` (default RNG).
        """
        if device is None:
            device = self.vehicle.params.mass_fraction.device
        if dtype is None:
            dtype = self.vehicle.params.mass_fraction.dtype
        if self._misalignment_deg <= 0.0 or n == 0:
            return torch.zeros((n, 2), device=device, dtype=dtype)
        sigma = math.radians(self._misalignment_deg)
        gen = _resolve_key(key, torch.device(device))
        noise = torch.randn((n, 2), generator=gen, device=device, dtype=dtype)
        return noise * sigma

    def step(self, throttle_cmd: Tensor, state: TruthState, dt: float) -> Tensor:
        """Advance the throttle spool; return the new actual throttle ``[N]``.

        A command ``<= 0`` requests engine-off and spools toward ``0``; a
        positive command is clamped to ``[min_throttle, max_throttle]`` first.
        The response is an exact first-order lag with time constant
        ``throttle_spool_tau_s``.
        """
        cmd = throttle_cmd.clamp(0.0, 1.0)
        on = cmd > _EPS
        target = torch.where(
            on,
            cmd.clamp(self._min_throttle, self._max_throttle),
            torch.zeros_like(cmd),
        )
        alpha = _first_order_alpha(dt, self._spool_tau)
        return state.throttle + alpha * (target - state.throttle)

    def step_gimbal(self, gimbal_cmd: Tensor, state: TruthState, dt: float) -> Tensor:
        """Advance the gimbal; return the new actual gimbal ``[N, 2]`` (rad).

        The command is clamped to ``+/- gimbal_limit`` and rate-limited to
        ``gimbal_slew_rad_s`` relative to the current actual gimbal, then a
        first-order lag (``gimbal_lag_tau_s``) smooths the approach.  Because
        the slewed target is always within one slew step of the current state,
        the actual gimbal can never exceed the slew rate.
        """
        cmd = gimbal_cmd.clamp(-self._gimbal_limit, self._gimbal_limit)
        current = state.gimbal
        max_delta = self._gimbal_slew * dt
        delta = (cmd - current).clamp(-max_delta, max_delta)
        target = current + delta
        alpha = _first_order_alpha(dt, self._gimbal_tau)
        return current + alpha * (target - current)

    def thrust(self, alt: Tensor, throttle: Tensor) -> Tensor:
        """Thrust magnitude ``[N]`` (delegates to the vehicle model)."""
        return self.vehicle.thrust(alt, throttle)

    def mdot(self, alt: Tensor, throttle: Tensor) -> Tensor:
        """Propellant mass flow ``[kg/s]`` (delegates to the vehicle model)."""
        return self.vehicle.mdot(alt, throttle)

    def forces(self, state: TruthState, air: Any) -> tuple[Tensor, Tensor]:
        """Resolve the engine force and moment in the body frame.

        Returns ``(force[N, 3], moment[N, 3])`` where ``force`` is the thrust
        vector along the (gimballed, misaligned) body X axis and ``moment`` is
        ``r x force`` about the centre of gravity, with ``r`` the vector from
        the CG to the engine gimbal plane.  ``air`` is accepted for interface
        symmetry with the other plant force models (thrust already accounts for
        ambient pressure through the vehicle's altitude blend) and is unused.
        """
        # NED z points down, so geometric altitude is -p_z (clamped at the pad).
        alt = (-state.p[:, 2]).clamp_min(0.0)
        thrust = self.vehicle.thrust(alt, state.throttle)

        # Small-angle gimbal + fixed misalignment -> body-frame thrust direction.
        pitch = state.gimbal[:, 0] + self._misalignment_pitch(state)
        yaw = state.gimbal[:, 1] + self._misalignment_yaw(state)
        direction = torch.stack(
            (torch.ones_like(pitch), yaw, -pitch),
            dim=-1,
        )
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        force = thrust.unsqueeze(-1) * direction

        # Thrust acts at the engine plane, offset from the CG along -X (base).
        r = torch.zeros_like(force)
        r[:, 0] = -self._cg_to_engine
        moment = torch.cross(r, force, dim=-1)
        return force, moment

    def _misalignment_pitch(self, state: TruthState) -> Tensor:
        mis = self._misalignment
        if torch.is_tensor(mis):
            return mis[:, 0]
        return torch.full_like(state.gimbal[:, 0], float(mis))

    def _misalignment_yaw(self, state: TruthState) -> Tensor:
        mis = self._misalignment
        if torch.is_tensor(mis):
            return mis[:, 1]
        return torch.full_like(state.gimbal[:, 1], float(mis))
