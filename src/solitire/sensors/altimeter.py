from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState

__all__ = ["AltimeterConfig", "AltimeterModel", "AltimeterReading"]

_TWO_PI = 2.0 * math.pi


@dataclass
class AltimeterConfig:
    """Radar altimeter error parameters.

    The radar altimeter is a low-noise terminal sensor: it only returns a valid
    fix below ``max_range_m`` (the radar horizon), so the ESKF uses it for the
    landing burn rather than the whole descent.  ``noise_std_m`` is the per-sample
    white noise standard deviation, ``bias_m`` a constant offset, and
    ``dropout_prob`` the per-fix invalid probability.
    """

    noise_std_m: float = 0.0
    bias_m: float = 0.0
    max_range_m: float = 5000.0
    dropout_prob: float = 0.0
    seed: int = 0


@dataclass
class AltimeterReading:
    """One radar-altimeter sample, batched over ``[N]``.

    ``altitude`` is height above the NED origin (up, metres); ``valid`` is
    ``False`` when the target is out of range or the fix is dropped.
    """

    altitude: Tensor  # (N,) m, up
    valid: Tensor  # (N,) bool

    @property
    def n(self) -> int:
        """Number of batched samples (``N``)."""
        return self.altitude.shape[0]

    def __len__(self) -> int:
        return self.n

    def to(self, device: str | torch.device) -> AltimeterReading:
        """Return a copy with every field moved to ``device``."""
        return AltimeterReading(
            altitude=self.altitude.to(device), valid=self.valid.to(device)
        )


def _hash_unit(seed: Tensor, salt: int | Tensor) -> Tensor:
    """Deterministic pseudo-random value in ``[0, 1)`` from a float seed.

    A GLSL-style sine hash (same construction as the IMU / GPS / baro / wind
    field) so the noise is a reproducible function of ``(seed, salt)`` rather
    than a draw from the global RNG.  ``salt`` may be a per-environment tensor.
    Formed in ``float64`` so distinct seeds stay injective in float32 (the
    default env dtype).
    """
    salt_term = salt.to(torch.float64) * 78.233 if torch.is_tensor(salt) else salt * 78.233
    x = seed.to(torch.float64) * 12.9898 + salt_term
    v = torch.sin(x) * 43758.5453
    return (v - torch.floor(v)).to(seed.dtype)


class AltimeterModel:
    """Batched radar altimeter with range gating, bias, noise and dropouts.

    ``sample`` is stateless apart from a per-episode call counter that
    decorrelates successive noise/dropout draws; ``reset`` clears it.  Sample at
    the altimeter rate (20 Hz, terminal only).
    """

    def __init__(self, cfg: AltimeterConfig | None = None) -> None:
        self._apply_config(cfg if cfg is not None else AltimeterConfig())
        self._call: Tensor | None = None

    def _apply_config(self, cfg: AltimeterConfig) -> None:
        """Cache the config scalars used on the hot path."""
        self.cfg = cfg
        self._std = float(cfg.noise_std_m)
        self._bias = float(cfg.bias_m)
        self._max_range = float(cfg.max_range_m)
        self._dropout = float(cfg.dropout_prob)
        self._seed = int(cfg.seed)

    @classmethod
    def from_config(cls, cfg: AltimeterConfig) -> AltimeterModel:
        """Construct from an :class:`AltimeterConfig`."""
        return cls(cfg)

    def reset(
        self,
        n: int | None = None,
        *,
        cfg: AltimeterConfig | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> AltimeterModel:
        """Clear the noise counter for a new episode.

        ``cfg`` optionally swaps in a fresh :class:`AltimeterConfig` (e.g.
        per-episode bias drawn by the dispersion sampler, T18).  ``n`` /
        ``device`` / ``dtype`` are accepted for API symmetry with the other
        batched models.
        """
        if cfg is not None:
            self._apply_config(cfg)
        self._call = (
            None
            if n is None
            else torch.zeros(int(n), dtype=torch.int64, device=device or "cpu")
        )
        return self

    def reset_indices(self, idx: Any) -> AltimeterModel:
        """Zero the noise counter for only the selected environments."""
        if self._call is not None:
            self._call[idx] = 0
        return self

    def _seeds(self, key: object, n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Resolve ``key`` into a per-environment float seed tensor ``[N]``."""
        if key is None:
            return torch.full((n,), float(self._seed), device=device, dtype=dtype)
        if isinstance(key, torch.Generator):
            return torch.randint(0, 2**31 - 1, (n,), generator=key, device=device).to(dtype)
        if isinstance(key, Tensor):
            flat = key.reshape(-1)
            if flat.numel() == 1:
                flat = flat.expand(n)
            elif flat.numel() != n:
                raise ValueError(f"key must have 1 or {n} entries, got {flat.numel()}")
            return flat.to(device=device, dtype=dtype)
        return torch.full((n,), float(key), device=device, dtype=dtype)  # type: ignore[arg-type]

    def _noise(self, seeds: Tensor, salt: int | Tensor) -> Tensor:
        """White Gaussian noise ``[N]`` from per-env ``seeds`` (Box-Muller)."""
        n = seeds.shape[0]
        if self._std == 0.0 or n == 0:
            return torch.zeros(n, device=seeds.device, dtype=seeds.dtype)
        u1 = _hash_unit(seeds, salt).clamp_min(1e-7)
        u2 = _hash_unit(seeds, salt + 1)
        return self._std * torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(_TWO_PI * u2)

    def sample(
        self, truth: TruthState, key: object = None, mask: Tensor | None = None
    ) -> AltimeterReading:
        """Return the radar-altimeter altitude for ``truth`` (batched ``[N]``).

        ``key`` may be ``None``, a scalar, a length-``N`` (or length-1) tensor of
        per-environment seeds, or a :class:`torch.Generator`.  The same key
        sequence reproduces the same samples.  ``mask`` optionally limits the
        call-counter advance to a subset of rows.
        """
        p = truth.p
        n = p.shape[0]
        device, dtype = p.device, p.dtype
        if n == 0:
            empty = torch.zeros((0,), device=device, dtype=dtype)
            valid = torch.zeros((0,), dtype=torch.bool, device=device)
            return AltimeterReading(altitude=empty, valid=valid)

        # NED z is down, so height above the origin is -p_z.
        alt = -p[:, 2]

        seeds = self._seeds(key, n, device, dtype)
        if self._call is None or self._call.shape[0] != n or self._call.device != device:
            self._call = torch.zeros(n, dtype=torch.int64, device=device)
        salt = self._call * 1009
        advance = (
            torch.ones(n, dtype=torch.int64, device=device)
            if mask is None
            else mask.to(device=device, dtype=torch.int64).reshape(n)
        )
        self._call = self._call + advance

        altitude = alt + self._bias + self._noise(seeds, 11 + salt)

        # Valid only within radar range; dropouts mark additional invalid fixes.
        valid = alt <= self._max_range
        if self._dropout > 0.0:
            valid = valid & (_hash_unit(seeds, salt + 7) >= self._dropout)

        return AltimeterReading(altitude=altitude, valid=valid)
