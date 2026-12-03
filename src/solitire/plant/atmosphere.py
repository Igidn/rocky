from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import AtmosphereConfig, WindConfig

__all__ = ["AirState", "Atmosphere", "WindField", "isa"]

# Standard ISA tropopause: above this altitude the temperature is held constant
# (isothermal extension) instead of continuing to lapse.  The reference vehicle
# apogees near 80-100 km, deep in the isothermal regime where density is tiny.
TROPOPAUSE_M = 11_000.0

_TWO_PI = 2.0 * math.pi


@dataclass
class AirState:
    """Ambient air properties at one altitude, batched over ``[N]``.

    All fields are ``[N]`` tensors on a common device/dtype.
    """

    rho: Tensor  # density, kg/m^3
    pressure: Tensor  # static pressure, Pa
    temperature: Tensor  # static temperature, K
    sound_speed: Tensor  # speed of sound, m/s

    @property
    def n(self) -> int:
        """Number of batched samples (``N``)."""
        return self.rho.shape[0]

    def __len__(self) -> int:
        return self.n

    def to(self, device: str | torch.device) -> AirState:
        """Return a copy with every field moved to ``device``."""
        return AirState(
            rho=self.rho.to(device),
            pressure=self.pressure.to(device),
            temperature=self.temperature.to(device),
            sound_speed=self.sound_speed.to(device),
        )


def _as_float(alt: Tensor) -> Tensor:
    """Promote an integer altitude tensor to floating point (no-op otherwise)."""
    return alt if alt.is_floating_point() else alt.float()


class Atmosphere:
    """Batched ISA-style atmosphere.

    The model follows the standard lower-atmosphere construction:

    * troposphere (``0 <= h <= 11 km``): linear temperature lapse with the
      barometric pressure law ``p = p0 (T/T0)^(g / (R L))``;
    * above the tropopause: isothermal at the tropopause temperature with an
      exponential pressure decay.

    Altitude is clamped to ``[0, max_altitude_m]`` so callers can pass
    unnormalised NED-down positions directly.
    """

    def __init__(self, cfg: AtmosphereConfig) -> None:
        self.cfg = cfg
        # Pre-extracted scalars keep the hot path free of attribute lookups.
        self._p0 = float(cfg.sea_level_pressure_pa)
        self._t0 = float(cfg.sea_level_temp_k)
        self._lapse = float(cfg.temperature_lapse_k_m)
        self._g = float(cfg.gravity_m_s2)
        self._gas = float(cfg.gas_constant)
        self._gamma = float(cfg.gamma)
        self._h_max = float(cfg.max_altitude_m)
        # Temperature / pressure at the tropopause (constants of the model).
        self._t_trop = self._t0 - self._lapse * TROPOPAUSE_M
        if self._lapse > 0.0:
            self._p_trop = self._p0 * (self._t_trop / self._t0) ** (
                self._g / (self._gas * self._lapse)
            )
        else:
            self._p_trop = self._p0 * math.exp(
                -self._g * TROPOPAUSE_M / (self._gas * self._t0)
            )

    @classmethod
    def from_config(cls, cfg: AtmosphereConfig) -> Atmosphere:
        """Construct from an :class:`AtmosphereConfig` (``configs/aero.json``)."""
        return cls(cfg)

    def __call__(self, alt: Tensor) -> AirState:
        """Evaluate the atmosphere at geometric altitude ``alt`` ``[N]`` (m)."""
        alt = _as_float(alt)
        h = alt.clamp(0.0, self._h_max)

        if self._lapse > 0.0:
            # Troposphere: temperature lapses linearly, pressure is barometric.
            t_trop = self._t0 - self._lapse * h
            exp = self._g / (self._gas * self._lapse)
            p_trop = self._p0 * (t_trop / self._t0).clamp_min(1e-6) ** exp
            # Isothermal layer above the tropopause.
            p_iso = self._p_trop * torch.exp(
                -self._g * (h - TROPOPAUSE_M) / (self._gas * self._t_trop)
            )
            above = h > TROPOPAUSE_M
            temperature = torch.where(above, torch.full_like(h, self._t_trop), t_trop)
            pressure = torch.where(above, p_iso, p_trop)
        else:
            # Isothermal everywhere (lapse disabled): pure exponential decay.
            temperature = torch.full_like(h, self._t0)
            pressure = self._p0 * torch.exp(-self._g * h / (self._gas * self._t0))

        rho = pressure / (self._gas * temperature).clamp_min(1e-6)
        sound_speed = torch.sqrt(self._gamma * self._gas * temperature)
        return AirState(
            rho=rho,
            pressure=pressure,
            temperature=temperature,
            sound_speed=sound_speed,
        )


def isa(
    alt: Tensor | float | list[float],
    cfg: AtmosphereConfig | None = None,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> AirState:
    """Convenience wrapper: evaluate the ISA atmosphere at ``alt``.

    ``alt`` may be a tensor (its device/dtype are preserved) or array-like, in
    which case ``device``/``dtype`` (default ``float32``) are applied.  ``cfg``
    defaults to :class:`AtmosphereConfig` with standard sea-level values.
    """
    if not isinstance(alt, Tensor):
        alt = torch.as_tensor(alt, device=device, dtype=dtype or torch.get_default_dtype())
    return Atmosphere(cfg if cfg is not None else AtmosphereConfig())(alt)


def _hash_unit(seed: Tensor, salt: int) -> Tensor:
    """Deterministic pseudo-random phase in ``[0, 1)`` from a float seed.

    A GLSL-style sine hash: cheap, vectorised, and reproducible across calls so
    the wind field stays a coherent function of ``(t, alt, key)`` rather than
    redrawn noise.  ``salt`` decorrelates the three wind components.
    """
    x = seed * 12.9898 + salt * 78.233
    v = torch.sin(x) * 43758.5453
    return v - torch.floor(v)


class WindField:
    """Batched mean-wind + Dryden-style gust field.

    ``sample(t, alt, key)`` returns the wind vector ``[N, 3]`` in NED
    (North, East, Down).  The mean profile is horizontal, oriented by
    ``direction_deg`` (clockwise from North, the direction the wind blows
    *toward*), optionally log-scaled with altitude.  Gusts are a small sum of
    sinusoids whose spatial/temporal frequency is set by
    ``dryden_wavelength_m`` and whose amplitude decays with a
    ``gust_scale_height_m`` e-folding; per-environment phases come from ``key``.
    """

    def __init__(self, cfg: WindConfig) -> None:
        self.cfg = cfg
        self._mean_speed = float(cfg.mean_speed_m_s)
        self._dir = math.radians(float(cfg.direction_deg))
        self._gust = float(cfg.gust_intensity)
        self._gust_h = max(float(cfg.gust_scale_height_m), 1e-6)
        self._wavelength = max(float(cfg.dryden_wavelength_m), 1e-6)
        self._h_max = float(cfg.max_altitude_m)
        self._log_profile = bool(cfg.log_profile)
        self._seed = int(cfg.seed)
        self._k = _TWO_PI / self._wavelength

    @classmethod
    def from_config(cls, cfg: WindConfig) -> WindField:
        """Construct from a :class:`WindConfig` (``configs/aero.json``)."""
        return cls(cfg)

    def _seeds(self, key: object, n: int, device: torch.device) -> Tensor:
        """Resolve ``key`` into a per-environment float seed tensor ``[N]``."""
        if key is None:
            return torch.full((n,), float(self._seed), device=device)
        if isinstance(key, torch.Generator):
            return torch.randint(
                0, 2**31 - 1, (n,), generator=key, device=device
            ).to(torch.get_default_dtype())
        if isinstance(key, Tensor):
            flat = key.reshape(-1)
            if flat.numel() == 1:
                flat = flat.expand(n)
            elif flat.numel() != n:
                raise ValueError(
                    f"key must have 1 or {n} entries, got {flat.numel()}"
                )
            return flat.to(device=device, dtype=torch.get_default_dtype())
        return torch.full((n,), float(key), device=device)  # type: ignore[arg-type]

    def sample(self, t: Tensor, alt: Tensor, key: object) -> Tensor:
        """Wind vector ``[N, 3]`` (NED) at time ``t`` ``[N]`` and altitude ``alt`` ``[N]``."""
        t = _as_float(t)
        alt = _as_float(alt)
        n = t.shape[0]
        device = t.device
        if n == 0:
            return torch.zeros((0, 3), device=device, dtype=t.dtype)

        h = alt.clamp(0.0, self._h_max)
        if self._log_profile:
            speed = self._mean_speed * (1.0 + torch.log1p(h / self._gust_h))
        else:
            speed = torch.full_like(h, self._mean_speed)

        cos_d, sin_d = math.cos(self._dir), math.sin(self._dir)
        mean = torch.stack(
            (speed * cos_d, speed * sin_d, torch.zeros_like(speed)), dim=-1
        )

        if self._gust == 0.0:
            return mean

        seeds = self._seeds(key, n, device)
        amp = self._gust * torch.exp(-h / self._gust_h)
        # Along-wind distance proxy (frozen turbulence): x ~ speed * t, plus a
        # vertical wavenumber contribution from altitude.
        s = speed * t + h
        gust = torch.empty((n, 3), device=device, dtype=t.dtype)
        for c in range(3):
            phase = _hash_unit(seeds, salt=c) * _TWO_PI
            # Vertical component is weaker than the horizontal gusts.
            scale = 0.3 if c == 2 else 1.0
            gust[:, c] = scale * amp * torch.sin(self._k * s + phase)
        return mean + gust
