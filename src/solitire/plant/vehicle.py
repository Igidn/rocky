from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import VehicleConfig

__all__ = ["VehicleModel", "VehicleParams"]

G0 = 9.80665
_EPS = 1e-12


def _align(t: Tensor, x: Tensor) -> Tensor:
    """Return ``t`` on the same device/dtype as ``x`` (no-op when equal)."""
    if t.device == x.device and t.dtype == x.dtype:
        return t
    return t.to(device=x.device, dtype=x.dtype)


def _interp1d(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """Batched 1-D linear interpolation with endpoint clamping.

    ``xp`` is a sorted ``[K]`` tensor of sample abscissae and ``fp`` holds the
    matching values, either ``[K]`` or ``[K, D]``.  ``x`` is ``[N]``; the result
    is ``[N]`` or ``[N, D]``.  ``x`` values outside ``[xp[0], xp[-1]]`` clamp to
    the nearest endpoint.
    """
    if xp.numel() == 1:
        # Degenerate single-sample table: broadcast the lone value.
        return fp[0].expand(x.shape + fp.shape[1:])

    x = x.clamp(xp[0], xp[-1])
    idx = torch.searchsorted(xp, x, right=True).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    t = (x - x0) / (x1 - x0).clamp_min(_EPS)
    if fp.ndim > 1:
        t = t.unsqueeze(-1)
    return f0 + t * (f1 - f0)


@dataclass(frozen=True)
class VehicleParams:
    """Immutable, tensor-backed vehicle parameters.

    This is the in-code form of ``configs/vehicle.json``.  Scalar values mirror
    the config; the ``*_table`` tensors are pre-sorted interpolation samples
    (empty tensors mean "use the scalar values / analytic fallback").
    """

    name: str
    diameter_m: float
    length_m: float
    dry_mass_kg: float
    propellant_mass_kg: float
    engines: int

    thrust_sl_n: float
    thrust_vac_n: float
    isp_sl_s: float
    isp_vac_s: float
    min_throttle: float
    max_throttle: float
    throttle_spool_tau_s: float
    thrust_misalignment_deg: float

    gimbal_limit_rad: float
    gimbal_slew_rad_s: float
    gimbal_lag_tau_s: float

    grid_fins: int
    grid_fin_span_m: float

    # Exponential-atmosphere scale height used for the SL/vac blend, metres.
    scale_height_m: float

    # Interpolation tables (sorted ascending by abscissa).
    mass_fraction: Tensor  # (K,)
    mass_kg: Tensor  # (K,)
    inertia_diag: Tensor  # (K, 3) -> ixx, iyy, izz
    thrust_altitude_m: Tensor  # (K,)
    thrust_sl_table: Tensor  # (K,)
    thrust_vac_table: Tensor  # (K,)
    isp_table: Tensor  # (K,) effective (already blended) Isp

    @classmethod
    def from_config(
        cls,
        cfg: VehicleConfig,
        *,
        scale_height_m: float = 8500.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> VehicleParams:
        """Build params from a :class:`VehicleConfig`, pre-sorting the tables."""

        def tensor(values: list[float] | list[list[float]]) -> Tensor:
            return torch.as_tensor(values, dtype=dtype, device=device)

        def sorted_rows(rows: list[tuple[float, list[float]]]) -> tuple[Tensor, Tensor]:
            # rows: list of (abscissa, payload); sort by abscissa.
            rows = sorted(rows, key=lambda r: r[0])
            xp = tensor([r[0] for r in rows])
            fp = tensor([r[1] for r in rows]) if rows else torch.zeros(
                (0, len(rows[0][1])) if rows else (0, 0), dtype=dtype, device=device
            )
            return xp, fp

        mass_rows = [
            (p.propellant_fraction, [p.mass_kg, p.ixx, p.iyy, p.izz]) for p in cfg.mass_table
        ]
        if mass_rows:
            mass_fraction, mass_fp = sorted_rows(mass_rows)
            mass_kg = mass_fp[:, 0]
            inertia_diag = mass_fp[:, 1:4]
        else:
            mass_fraction = torch.zeros(0, dtype=dtype, device=device)
            mass_kg = torch.zeros(0, dtype=dtype, device=device)
            inertia_diag = torch.zeros((0, 3), dtype=dtype, device=device)

        thrust_rows = [
            (p.altitude_m, [p.thrust_sl_n, p.thrust_vac_n, p.isp_s]) for p in cfg.thrust_table
        ]
        if thrust_rows:
            thrust_altitude_m, thrust_fp = sorted_rows(thrust_rows)
            thrust_sl_table = thrust_fp[:, 0]
            thrust_vac_table = thrust_fp[:, 1]
            isp_table = thrust_fp[:, 2]
        else:
            thrust_altitude_m = torch.zeros(0, dtype=dtype, device=device)
            thrust_sl_table = torch.zeros(0, dtype=dtype, device=device)
            thrust_vac_table = torch.zeros(0, dtype=dtype, device=device)
            isp_table = torch.zeros(0, dtype=dtype, device=device)

        return cls(
            name=cfg.name,
            diameter_m=cfg.diameter_m,
            length_m=cfg.length_m,
            dry_mass_kg=cfg.dry_mass_kg,
            propellant_mass_kg=cfg.propellant_mass_kg,
            engines=cfg.engines,
            thrust_sl_n=cfg.thrust_sl_n,
            thrust_vac_n=cfg.thrust_vac_n,
            isp_sl_s=cfg.isp_sl_s,
            isp_vac_s=cfg.isp_vac_s,
            min_throttle=cfg.min_throttle,
            max_throttle=cfg.max_throttle,
            throttle_spool_tau_s=cfg.throttle_spool_tau_s,
            thrust_misalignment_deg=cfg.thrust_misalignment_deg,
            gimbal_limit_rad=cfg.gimbal_limit_rad,
            gimbal_slew_rad_s=cfg.gimbal_slew_rad_s,
            gimbal_lag_tau_s=cfg.gimbal_lag_tau_s,
            grid_fins=cfg.grid_fins,
            grid_fin_span_m=cfg.grid_fin_span_m,
            scale_height_m=scale_height_m,
            mass_fraction=mass_fraction,
            mass_kg=mass_kg,
            inertia_diag=inertia_diag,
            thrust_altitude_m=thrust_altitude_m,
            thrust_sl_table=thrust_sl_table,
            thrust_vac_table=thrust_vac_table,
            isp_table=isp_table,
        )


class VehicleModel:
    """Batched evaluator for vehicle mass, inertia, thrust, mdot and Isp."""

    def __init__(self, params: VehicleParams) -> None:
        self.params = params

    @classmethod
    def from_config(
        cls,
        cfg: VehicleConfig,
        *,
        scale_height_m: float = 8500.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> VehicleModel:
        """Construct from a :class:`VehicleConfig` (reads ``configs/vehicle.json``)."""
        params = VehicleParams.from_config(
            cfg, scale_height_m=scale_height_m, device=device, dtype=dtype
        )
        return cls(params)

    # -- convenience accessors -------------------------------------------------

    @property
    def dry_mass_kg(self) -> float:
        return self.params.dry_mass_kg

    @property
    def propellant_mass_kg(self) -> float:
        return self.params.propellant_mass_kg

    @property
    def total_mass_kg(self) -> float:
        """Liftoff (fully fuelled) mass, kg."""
        return self.params.dry_mass_kg + self.params.propellant_mass_kg

    @property
    def reference_area_m2(self) -> float:
        """Body reference area ``pi * (d/2)^2``, m^2."""
        return math.pi * (self.params.diameter_m / 2.0) ** 2

    @property
    def min_throttle(self) -> float:
        return self.params.min_throttle

    @property
    def max_throttle(self) -> float:
        return self.params.max_throttle

    # -- mass properties -------------------------------------------------------

    def _propellant_fraction(self, m_prop: Tensor) -> Tensor:
        prop = self.params.propellant_mass_kg
        if prop <= 0.0:
            return torch.zeros_like(m_prop)
        return (m_prop / prop).clamp(0.0, 1.0)

    def mass(self, m_prop: Tensor) -> Tensor:
        """Total mass ``[N]`` (kg) for propellant mass ``m_prop`` ``[N]``."""
        p = self.params
        if p.mass_fraction.numel() > 0:
            frac = self._propellant_fraction(m_prop)
            return _interp1d(frac, _align(p.mass_fraction, m_prop), _align(p.mass_kg, m_prop))
        return p.dry_mass_kg + m_prop.clamp_min(0.0)

    def inertia(self, m_prop: Tensor) -> Tensor:
        """Inertia tensor ``[N, 3, 3]`` (kg m^2) for propellant mass ``m_prop``."""
        p = self.params
        if p.mass_fraction.numel() > 0:
            frac = self._propellant_fraction(m_prop)
            diag = _interp1d(
                frac,
                _align(p.mass_fraction, m_prop),
                _align(p.inertia_diag, m_prop),
            )
        else:
            m = self.mass(m_prop)
            r = 0.5 * p.diameter_m
            length = p.length_m
            ixx = 0.5 * m * r * r  # roll about the long (X) axis
            iyy = m * (3.0 * r * r + length * length) / 12.0  # transverse
            diag = torch.stack((ixx, iyy, iyy), dim=-1)
        return torch.diag_embed(diag)

    # -- propulsion ------------------------------------------------------------

    def _pressure_ratio(self, alt: Tensor) -> Tensor:
        """Ambient pressure ratio ``p / p0 = exp(-alt / H)`` (clamped at 1)."""
        return torch.exp(-alt.clamp_min(0.0) / self.params.scale_height_m)

    def thrust(self, alt: Tensor, throttle: Tensor) -> Tensor:
        """Thrust ``[N]`` at altitude ``alt`` ``[N]`` and ``throttle`` ``[N]``."""
        p = self.params
        # Pressure ratio weights sea level (ratio -> 1) and vacuum (ratio -> 0).
        ratio = self._pressure_ratio(alt)
        if p.thrust_altitude_m.numel() > 0:
            alt_m = _align(p.thrust_altitude_m, alt)
            sl = _interp1d(alt, alt_m, _align(p.thrust_sl_table, alt))
            vac = _interp1d(alt, alt_m, _align(p.thrust_vac_table, alt))
        else:
            sl = torch.full_like(alt, p.thrust_sl_n)
            vac = torch.full_like(alt, p.thrust_vac_n)
        effective = vac + (sl - vac) * ratio
        return effective * throttle.clamp(0.0, 1.0)

    def isp(self, alt: Tensor) -> Tensor:
        """Effective specific impulse ``[s]`` at altitude ``alt`` ``[N]``."""
        p = self.params
        if p.thrust_altitude_m.numel() > 0:
            return _interp1d(
                alt,
                _align(p.thrust_altitude_m, alt),
                _align(p.isp_table, alt),
            )
        ratio = self._pressure_ratio(alt)
        return p.isp_vac_s + (p.isp_sl_s - p.isp_vac_s) * ratio

    def mdot(self, alt: Tensor, throttle: Tensor) -> Tensor:
        """Propellant mass flow ``[kg/s]`` (positive) at ``alt`` and ``throttle``."""
        thrust = self.thrust(alt, throttle)
        return thrust / (self.isp(alt) * G0).clamp_min(_EPS)
