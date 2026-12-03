from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..config import BodyAeroConfig
from ..quat import conjugate, rotate
from .state import TruthState

__all__ = ["AeroCoefficients", "AeroModel"]

_EPS = 1e-12


def _axis_index(axis: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Locate ``x`` ``[N]`` within a sorted ``axis`` ``[K]``.

    Returns ``(i0, i1, t)`` such that the value lies between ``axis[i0]`` and
    ``axis[i1]`` with weight ``t`` (``x = (1 - t) axis[i0] + t axis[i1]``).
    ``x`` is clamped to the axis range, so out-of-table queries reuse the edge
    cell.  A single-sample axis degenerates to ``i0 == i1`` and ``t == 0``.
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


def _interp3d(
    grid: Tensor,
    gx: Tensor,
    gy: Tensor,
    gz: Tensor,
    x: Tensor,
    y: Tensor,
    z: Tensor,
) -> Tensor:
    """Batched trilinear interpolation of ``grid`` ``[M, A, B]`` at ``(x, y, z)``.

    ``gx``/``gy``/``gz`` are the sorted axis abscissae; ``x``/``y``/``z`` are
    ``[N]`` query tensors on the same device/dtype.  The result is ``[N]``.
    """
    i0, i1, tx = _axis_index(gx, x)
    j0, j1, ty = _axis_index(gy, y)
    k0, k1, tz = _axis_index(gz, z)

    c000 = grid[i0, j0, k0]
    c001 = grid[i0, j0, k1]
    c010 = grid[i0, j1, k0]
    c011 = grid[i0, j1, k1]
    c100 = grid[i1, j0, k0]
    c101 = grid[i1, j0, k1]
    c110 = grid[i1, j1, k0]
    c111 = grid[i1, j1, k1]

    # Interleave along z (beta), then y (alpha), then x (Mach).
    c00 = c000 + tz * (c001 - c000)
    c01 = c010 + tz * (c011 - c010)
    c10 = c100 + tz * (c101 - c100)
    c11 = c110 + tz * (c111 - c110)
    c0 = c00 + ty * (c01 - c00)
    c1 = c10 + ty * (c11 - c10)
    return c0 + tx * (c1 - c0)


@dataclass(frozen=True)
class AeroCoefficients:
    """Immutable, tensor-backed body-aerodynamics parameters.

    In-code form of the ``body`` section of ``configs/aero.json``.  The
    ``cd_table`` is pre-sorted into a complete ``Mach x alpha x beta`` grid so
    the hot path is a single trilinear lookup.  ``alpha``/``beta`` axes are in
    radians (converted from the degree-valued JSON samples).
    """

    reference_area_m2: float
    base_drag_cd: float
    cp_offset_m: float
    mach_grid: Tensor  # (M,) sorted ascending
    alpha_grid: Tensor  # (A,) radians, sorted ascending
    beta_grid: Tensor  # (B,) radians, sorted ascending
    cd_grid: Tensor  # (M, A, B) trim drag coefficient (excludes base drag)

    @classmethod
    def from_config(
        cls,
        cfg: BodyAeroConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> AeroCoefficients:
        """Build coefficients from a :class:`BodyAeroConfig`, folding the table
        into a complete grid.

        Raises
        ------
        ValueError
            If ``cd_table`` is non-empty but does not form a full
            ``Mach x alpha x beta`` tensor-product grid.
        """

        def tensor(values: list[float]) -> Tensor:
            return torch.as_tensor(values, dtype=dtype, device=device)

        points = cfg.cd_table
        mach_vals = sorted({float(p.mach) for p in points})
        alpha_vals = sorted({math.radians(float(p.alpha_deg)) for p in points})
        beta_vals = sorted({math.radians(float(p.beta_deg)) for p in points})

        if points:
            m, a, b = len(mach_vals), len(alpha_vals), len(beta_vals)
            if m * a * b != len(points):
                raise ValueError(
                    "aero.body.cd_table must be a complete Mach x alpha x beta "
                    f"grid: got {len(points)} points for a {m}x{a}x{b} grid"
                )
        else:
            # No table: fall back to a single zero cell so the trim term is 0
            # and the total Cd is just ``base_drag_cd``.
            mach_vals, alpha_vals, beta_vals = [0.0], [0.0], [0.0]

        grid = torch.zeros(
            (len(mach_vals), len(alpha_vals), len(beta_vals)), dtype=dtype, device=device
        )
        mi = {v: i for i, v in enumerate(mach_vals)}
        ai = {v: i for i, v in enumerate(alpha_vals)}
        bi = {v: i for i, v in enumerate(beta_vals)}
        for p in points:
            i = mi[float(p.mach)]
            j = ai[math.radians(float(p.alpha_deg))]
            k = bi[math.radians(float(p.beta_deg))]
            grid[i, j, k] = float(p.cd)

        return cls(
            reference_area_m2=float(cfg.reference_area_m2),
            base_drag_cd=float(cfg.base_drag_cd),
            cp_offset_m=float(cfg.cp_offset_m),
            mach_grid=tensor(mach_vals),
            alpha_grid=tensor(alpha_vals),
            beta_grid=tensor(beta_vals),
            cd_grid=grid,
        )


class AeroModel:
    """Batched body aerodynamics: drag from a tabulated ``Cd(Mach, alpha, beta)``.

    The model evaluates the free-stream relative to the surrounding air, then
    returns the aerodynamic force and moment **in the body frame** (matching
    :class:`~solitire.plant.propulsion.PropulsionModel`, so ``dynamics`` can sum
    them before rotating into NED).

    Model
    -----
    * relative velocity ``v_rel = v - wind`` (NED) is rotated into the body
      frame; ``V = |v_rel|``, ``Mach = V / a``, dynamic pressure
      ``q = 0.5 rho V^2``;
    * angle of attack ``alpha = atan2(v_rel_z, v_rel_x)`` and sideslip
      ``beta = atan2(v_rel_y, hypot(v_rel_x, v_rel_z))``;
    * ``Cd = Cd_table(Mach, alpha, beta) + base_drag_cd`` and the drag force is
      ``-q Cd A`` along the relative wind (opposing motion);
    * the resultant acts at the centre of pressure, offset ``cp_offset_m`` along
      body +X from the CG, giving ``moment = r_cp x force``.  A negative
      ``cp_offset_m`` (CP aft of the CG) is statically restoring.

    Grid fins are modelled separately (T9); this class is the bare airframe.
    """

    def __init__(self, coeffs: AeroCoefficients) -> None:
        self.coeffs = coeffs
        # Cache coefficients re-cast onto a non-native device/dtype so repeated
        # calls with a differently-placed state avoid per-step copies.
        self._cache: dict[tuple[str, torch.dtype], AeroCoefficients] = {}

    @classmethod
    def from_config(
        cls,
        cfg: BodyAeroConfig,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> AeroModel:
        """Construct from a :class:`BodyAeroConfig` (``configs/aero.json``)."""
        return cls(AeroCoefficients.from_config(cfg, device=device, dtype=dtype))

    @property
    def reference_area_m2(self) -> float:
        return self.coeffs.reference_area_m2

    @property
    def base_drag_cd(self) -> float:
        return self.coeffs.base_drag_cd

    @property
    def cp_offset_m(self) -> float:
        return self.coeffs.cp_offset_m

    def _aligned(self, device: torch.device, dtype: torch.dtype) -> AeroCoefficients:
        """Return coefficients on ``device``/``dtype`` (cached, no-op if native)."""
        c = self.coeffs
        if c.mach_grid.device == device and c.mach_grid.dtype == dtype:
            return c
        key = (str(device), dtype)
        aligned = self._cache.get(key)
        if aligned is None:
            aligned = AeroCoefficients(
                reference_area_m2=c.reference_area_m2,
                base_drag_cd=c.base_drag_cd,
                cp_offset_m=c.cp_offset_m,
                mach_grid=c.mach_grid.to(device=device, dtype=dtype),
                alpha_grid=c.alpha_grid.to(device=device, dtype=dtype),
                beta_grid=c.beta_grid.to(device=device, dtype=dtype),
                cd_grid=c.cd_grid.to(device=device, dtype=dtype),
            )
            self._cache[key] = aligned
        return aligned

    def cd(self, mach: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
        """Total drag coefficient ``[N]`` (table + base) at ``Mach``/``alpha``/``beta``."""
        c = self._aligned(mach.device, mach.dtype)
        table = _interp3d(c.cd_grid, c.mach_grid, c.alpha_grid, c.beta_grid, mach, alpha, beta)
        return table + c.base_drag_cd

    def forces_moments(
        self, state: TruthState, air: Any, wind: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Body-frame aerodynamic force and moment ``(force[N, 3], moment[N, 3])``.

        ``air`` is an :class:`~solitire.plant.atmosphere.AirState` (uses ``rho``
        and ``sound_speed``); ``wind`` is the NED wind vector ``[N, 3]`` (or
        ``None`` for still air).  Both force and moment vanish as ``V -> 0``.
        """
        v = state.v
        v_rel_ned = v if wind is None else v - wind
        # NED -> body: R(q)^T = R(conj(q)).
        v_rel = rotate(conjugate(state.q), v_rel_ned)

        vx, vy, vz = v_rel.unbind(-1)
        speed = v_rel.norm(dim=-1)
        q_dyn = 0.5 * air.rho * speed * speed
        mach = speed / air.sound_speed.clamp_min(_EPS)

        alpha = torch.atan2(vz, vx)
        beta = torch.atan2(vy, (vx * vx + vz * vz).clamp_min(_EPS).sqrt())

        cd = self.cd(mach, alpha, beta)
        drag = q_dyn * cd * self.coeffs.reference_area_m2

        # Drag opposes the relative wind; dividing by a clamped speed keeps the
        # direction finite while the q_dyn ~ V^2 factor drives the force to 0.
        force = -(drag / speed.clamp_min(_EPS)).unsqueeze(-1) * v_rel

        # Resultant acts at the CP, offset from the CG along body +X.
        r = torch.zeros_like(force)
        r[:, 0] = self.coeffs.cp_offset_m
        moment = torch.cross(r, force, dim=-1)
        return force, moment