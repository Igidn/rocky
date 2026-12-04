from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..config import GridFinConfig
from ..quat import conjugate, rotate
from .state import TruthState

__all__ = ["GridFinCoefficients", "GridFinModel"]

_EPS = 1e-12


def _axis_index(axis: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Locate ``x`` ``[N]`` within a sorted ``axis`` ``[K]``.

    Returns ``(i0, i1, t)`` with ``x`` between ``axis[i0]`` and ``axis[i1]`` and
    weight ``t`` (``x = (1 - t) axis[i0] + t axis[i1]``).  ``x`` is clamped to
    the axis range so out-of-table queries reuse the edge cell; a single-sample
    axis degenerates to ``i0 == i1`` and ``t == 0``.
    """
    n = axis.numel()
    if n == 1:
        zero = torch.zeros_like(x, dtype=torch.long)
        return zero, zero, torch.zeros_like(x)

    xc = x.clamp(axis[0], axis[-1])
    idx = torch.searchsorted(axis, xc, right=True).clamp(1, n - 1)
    x0, x1 = axis[idx - 1], axis[idx]
    t = (xc - x0) / (x1 - x0).clamp_min(_EPS)
    return idx - 1, idx, t


def _interp2d(
    grid: Tensor,
    gx: Tensor,
    gy: Tensor,
    x: Tensor,
    y: Tensor,
) -> Tensor:
    """Batched bilinear interpolation of ``grid`` ``[M, D]`` at ``(x, y)``.

    ``gx``/``gy`` are the sorted axis abscissae; ``x``/``y`` are ``[N]`` query
    tensors on the same device/dtype.  The result is ``[N]``.
    """
    i0, i1, tx = _axis_index(gx, x)
    j0, j1, ty = _axis_index(gy, y)

    c00 = grid[i0, j0]
    c01 = grid[i0, j1]
    c10 = grid[i1, j0]
    c11 = grid[i1, j1]

    c0 = c00 + ty * (c01 - c00)
    c1 = c10 + ty * (c11 - c10)
    return c0 + tx * (c1 - c0)


@dataclass(frozen=True)
class GridFinCoefficients:
    """Immutable, tensor-backed grid-fin geometry and authority tables.

    In-code form of the ``grid_fin`` section of ``configs/aero.json``.  The
    ``cl_table`` / ``cd_table`` are folded into complete ``Mach x deflection``
    grids (deflection axis in radians, converted from the degree-valued JSON
    samples).  ``t_hat`` / ``r_pos`` / ``fin_sign`` / ``fin_channel`` precompute
    the per-fin geometry so the hot path is a short loop over ``count`` fins.
    """

    count: int
    span_m: float
    chord_m: float
    area_m2: float
    max_deflection_rad: float
    hinge_torque_nm: float
    mount_x_m: float
    body_radius_m: float
    azimuth_offset_rad: float

    mach_grid: Tensor  # (M,) sorted ascending
    defl_grid: Tensor  # (D,) radians, sorted ascending
    cl_grid: Tensor  # (M, D) normal-force coefficient (signed)
    cd_mach_grid: Tensor  # (M,) sorted ascending (cd table axes)
    cd_defl_grid: Tensor  # (D,) radians, sorted ascending
    cd_grid: Tensor  # (M, D) axial drag coefficient (even in deflection)

    # Per-fin geometry, each (count,) / (count, 3):
    t_hat: Tensor  # (count, 3) undeflected surface tangent (control direction)
    r_pos: Tensor  # (count, 3) fin CP position relative to CG, body frame
    fin_sign: Tensor  # (count,) +1 first half / -1 second half (opposing pair)
    fin_channel: Tensor  # (count,) deflection channel index (0 or 1)

    @classmethod
    def from_config(
        cls,
        cfg: GridFinConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> GridFinCoefficients:
        """Build coefficients from a :class:`GridFinConfig`, folding the tables
        into complete grids.

        Raises
        ------
        ValueError
            If a non-empty ``cl_table`` / ``cd_table`` is not a full
            ``Mach x deflection`` tensor-product grid.
        """

        def tensor(values: list[float]) -> Tensor:
            return torch.as_tensor(values, dtype=dtype, device=device)

        def fold(points: list[Any], value_key: str) -> tuple[Tensor, Tensor, Tensor]:
            mach_vals = sorted({float(p.mach) for p in points})
            defl_vals = sorted({math.radians(float(p.deflection_deg)) for p in points})
            if points:
                m, d = len(mach_vals), len(defl_vals)
                if m * d != len(points):
                    raise ValueError(
                        "aero.grid_fin tables must be a complete Mach x deflection "
                        f"grid: got {len(points)} points for a {m}x{d} grid"
                    )
            else:
                mach_vals, defl_vals = [0.0], [0.0]
            grid = torch.zeros((len(mach_vals), len(defl_vals)), dtype=dtype, device=device)
            mi = {v: i for i, v in enumerate(mach_vals)}
            di = {v: i for i, v in enumerate(defl_vals)}
            for p in points:
                grid[mi[float(p.mach)], di[math.radians(float(p.deflection_deg))]] = float(
                    getattr(p, value_key)
                )
            return tensor(mach_vals), tensor(defl_vals), grid

        cl_mach, cl_defl, cl_grid = fold(cfg.cl_table, "cl")
        cd_mach, cd_defl, cd_grid = fold(cfg.cd_table, "cd")

        count = int(cfg.count)
        offset = math.radians(float(cfg.azimuth_offset_deg))
        radius = float(cfg.body_radius_m) + 0.5 * float(cfg.span_m)
        half = count // 2
        t_hat = torch.zeros((count, 3), dtype=dtype, device=device)
        r_pos = torch.zeros((count, 3), dtype=dtype, device=device)
        fin_sign = torch.ones(count, dtype=dtype, device=device)
        fin_channel = torch.zeros(count, dtype=torch.long, device=device)
        for i in range(count):
            phi = offset + i * (2.0 * math.pi / count)
            cph, sph = math.cos(phi), math.sin(phi)
            t_hat[i] = torch.tensor((0.0, -sph, cph), dtype=dtype, device=device)
            r_pos[i] = torch.tensor(
                (float(cfg.mount_x_m), radius * cph, radius * sph), dtype=dtype, device=device
            )
            fin_sign[i] = 1.0 if i < half else -1.0
            fin_channel[i] = i % 2

        return cls(
            count=count,
            span_m=float(cfg.span_m),
            chord_m=float(cfg.chord_m),
            area_m2=float(cfg.area_m2),
            max_deflection_rad=float(cfg.max_deflection_rad),
            hinge_torque_nm=float(cfg.hinge_torque_nm),
            mount_x_m=float(cfg.mount_x_m),
            body_radius_m=float(cfg.body_radius_m),
            azimuth_offset_rad=offset,
            mach_grid=cl_mach,
            defl_grid=cl_defl,
            cl_grid=cl_grid,
            cd_mach_grid=cd_mach,
            cd_defl_grid=cd_defl,
            cd_grid=cd_grid,
            t_hat=t_hat,
            r_pos=r_pos,
            fin_sign=fin_sign,
            fin_channel=fin_channel,
        )


class GridFinModel:
    """Batched grid-fin aerodynamics.

    ``forces_moments`` returns the aerodynamic force and moment **in the body
    frame** (matching :class:`~solitire.plant.aero.AeroModel` and
    :class:`~solitire.plant.propulsion.PropulsionModel`, so ``dynamics`` can sum
    them before rotating into NED).  Both vanish as the relative airspeed goes
    to zero.  The model is stateless and deterministic.
    """

    def __init__(self, coeffs: GridFinCoefficients) -> None:
        self.coeffs = coeffs
        # Cache coefficients re-cast onto a non-native device/dtype so repeated
        # calls with a differently-placed state avoid per-step copies.
        self._cache: dict[tuple[str, torch.dtype], GridFinCoefficients] = {}

    @classmethod
    def from_config(
        cls,
        cfg: GridFinConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> GridFinModel:
        """Construct from a :class:`GridFinConfig` (``grid_fin`` in aero.json)."""
        return cls(GridFinCoefficients.from_config(cfg, device=device, dtype=dtype))

    @property
    def count(self) -> int:
        return self.coeffs.count

    @property
    def area_m2(self) -> float:
        return self.coeffs.area_m2

    @property
    def max_deflection_rad(self) -> float:
        return self.coeffs.max_deflection_rad

    def _aligned(self, device: torch.device, dtype: torch.dtype) -> GridFinCoefficients:
        """Return coefficients on ``device``/``dtype`` (cached, no-op if native)."""
        c = self.coeffs
        if c.mach_grid.device == device and c.mach_grid.dtype == dtype:
            return c
        key = (str(device), dtype)
        aligned = self._cache.get(key)
        if aligned is None:
            aligned = GridFinCoefficients(
                count=c.count,
                span_m=c.span_m,
                chord_m=c.chord_m,
                area_m2=c.area_m2,
                max_deflection_rad=c.max_deflection_rad,
                hinge_torque_nm=c.hinge_torque_nm,
                mount_x_m=c.mount_x_m,
                body_radius_m=c.body_radius_m,
                azimuth_offset_rad=c.azimuth_offset_rad,
                mach_grid=c.mach_grid.to(device=device, dtype=dtype),
                defl_grid=c.defl_grid.to(device=device, dtype=dtype),
                cl_grid=c.cl_grid.to(device=device, dtype=dtype),
                cd_mach_grid=c.cd_mach_grid.to(device=device, dtype=dtype),
                cd_defl_grid=c.cd_defl_grid.to(device=device, dtype=dtype),
                cd_grid=c.cd_grid.to(device=device, dtype=dtype),
                t_hat=c.t_hat.to(device=device, dtype=dtype),
                r_pos=c.r_pos.to(device=device, dtype=dtype),
                fin_sign=c.fin_sign.to(device=device, dtype=dtype),
                fin_channel=c.fin_channel.to(device=device),
            )
            self._cache[key] = aligned
        return aligned

    def cl(self, mach: Tensor, deflection: Tensor) -> Tensor:
        """Normal-force coefficient ``[N]`` at ``Mach`` / ``deflection`` (rad)."""
        c = self._aligned(mach.device, mach.dtype)
        return _interp2d(c.cl_grid, c.mach_grid, c.defl_grid, mach, deflection)

    def cd(self, mach: Tensor, deflection: Tensor) -> Tensor:
        """Axial drag coefficient ``[N]`` at ``Mach`` / ``deflection`` (rad)."""
        c = self._aligned(mach.device, mach.dtype)
        return _interp2d(c.cd_grid, c.cd_mach_grid, c.cd_defl_grid, mach, deflection)

    def forces_moments(
        self, state: TruthState, air: Any, wind: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Body-frame grid-fin force and moment ``(force[N, 3], moment[N, 3])``.

        ``air`` is an :class:`~solitire.plant.atmosphere.AirState` (uses ``rho``
        and ``sound_speed``); ``wind`` is the NED wind vector ``[N, 3]`` (or
        ``None`` for still air).
        """
        v = state.v
        n = v.shape[0]
        c = self._aligned(v.device, v.dtype)
        if c.count == 0 or n == 0:
            zero = torch.zeros((n, 3), device=v.device, dtype=v.dtype)
            return zero, zero.clone()

        v_rel_ned = v if wind is None else v - wind
        # NED -> body: R(q)^T = R(conj(q)).
        v_rel = rotate(conjugate(state.q), v_rel_ned)

        speed = v_rel.norm(dim=-1)
        q_dyn = 0.5 * air.rho * speed * speed
        mach = speed / air.sound_speed.clamp_min(_EPS)
        # Unit relative-wind direction; the q_dyn ~ V^2 factor drives the force
        # to zero as V -> 0, so the clamped divide stays finite.
        v_hat = v_rel / speed.clamp_min(_EPS).unsqueeze(-1)

        x_hat = torch.zeros_like(v_hat)
        x_hat[:, 0] = 1.0
        max_defl = c.max_deflection_rad

        force = torch.zeros_like(v_hat)
        moment = torch.zeros_like(v_hat)
        for i in range(c.count):
            delta = (state.fin[:, c.fin_channel[i]] * c.fin_sign[i]).clamp(-max_defl, max_defl)
            normal = q_dyn * c.area_m2 * self.cl(mach, delta)
            drag = q_dyn * c.area_m2 * self.cd(mach, delta)

            # Deflected surface normal: rotate the tangent toward +X by delta.
            n_hat = torch.cos(delta).unsqueeze(-1) * c.t_hat[i] + torch.sin(
                delta
            ).unsqueeze(-1) * x_hat
            f_i = normal.unsqueeze(-1) * n_hat - drag.unsqueeze(-1) * v_hat
            force = force + f_i
            moment = moment + torch.cross(c.r_pos[i].expand_as(f_i), f_i, dim=-1)

        return force, moment
