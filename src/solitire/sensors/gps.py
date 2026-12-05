from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState

__all__ = ["GPSConfig", "GPSModel", "GPSReading"]

_TWO_PI = 2.0 * math.pi


@dataclass
class GPSConfig:
    """GPS error parameters.

    ``position_noise_std_m`` / ``velocity_noise_std_m_s`` are per-axis white
    noise standard deviations.  ``position_bias_m`` / ``velocity_bias_m_s`` are
    constant (per-episode) offsets.  ``dropout_prob`` is the per-fix probability
    that the receiver reports an invalid solution (the ESKF gates these out via
    the ``valid`` flag rather than ingesting them).
    """

    position_noise_std_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    velocity_noise_std_m_s: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    position_bias_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    velocity_bias_m_s: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    dropout_prob: float = 0.0
    seed: int = 0


@dataclass
class GPSReading:
    """One GPS fix, batched over ``[N]``.

    All fields are on a common device/dtype.  ``position`` / ``velocity`` are
    NED (North, East, Down); ``valid`` is ``False`` for dropped fixes so the
    ESKF can reject them.
    """

    position: Tensor  # (N, 3) NED position, m
    velocity: Tensor  # (N, 3) NED velocity, m/s
    valid: Tensor  # (N,) bool

    @property
    def n(self) -> int:
        """Number of batched fixes (``N``)."""
        return self.position.shape[0]

    def __len__(self) -> int:
        return self.n

    def to(self, device: str | torch.device) -> GPSReading:
        """Return a copy with every field moved to ``device``."""
        return GPSReading(
            position=self.position.to(device),
            velocity=self.velocity.to(device),
            valid=self.valid.to(device),
        )


def _hash_unit(seed: Tensor, salt: int | Tensor) -> Tensor:
    """Deterministic pseudo-random value in ``[0, 1)`` from a float seed.

    A GLSL-style sine hash (same construction as the IMU / wind field) so the
    noise is a reproducible function of ``(seed, salt)`` rather than a draw from
    the global RNG.  ``salt`` may be a per-environment tensor.  The argument is
    formed in ``float64`` and only the final ``[0, 1)`` value is cast back: in
    ``float32`` the large pre-``sin`` argument loses so much precision that
    distinct seeds collide (the default env dtype is float32).
    """
    salt_term = salt.to(torch.float64) * 78.233 if torch.is_tensor(salt) else salt * 78.233
    x = seed.to(torch.float64) * 12.9898 + salt_term
    v = torch.sin(x) * 43758.5453
    return (v - torch.floor(v)).to(seed.dtype)


def _vec(values: list[float], device: torch.device, dtype: torch.dtype) -> Tensor:
    """Build a ``[3]`` tensor from a Python triple on ``device``/``dtype``."""
    return torch.tensor(values, device=device, dtype=dtype)


class GPSModel:
    """Batched GPS position/velocity receiver with bias, noise and dropouts.

    ``sample`` is stateless apart from a per-episode call counter that
    decorrelates successive noise/dropout draws; ``reset`` clears it.  The
    environment should call ``reset`` once per episode and then ``sample`` at the
    GPS rate (10 Hz).
    """

    def __init__(self, cfg: GPSConfig | None = None) -> None:
        self._apply_config(cfg if cfg is not None else GPSConfig())
        self._call: Tensor | None = None

    def _apply_config(self, cfg: GPSConfig) -> None:
        """Cache the config scalars used on the hot path."""
        self.cfg = cfg
        self._dropout = float(cfg.dropout_prob)
        self._seed = int(cfg.seed)

    @classmethod
    def from_config(cls, cfg: GPSConfig) -> GPSModel:
        """Construct from a :class:`GPSConfig`."""
        return cls(cfg)

    def reset(
        self,
        n: int | None = None,
        *,
        cfg: GPSConfig | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> GPSModel:
        """Clear the noise counter for a new episode.

        ``cfg`` optionally swaps in a fresh :class:`GPSConfig` (e.g. per-episode
        bias drawn by the dispersion sampler, T18); the cached scalars are
        re-extracted.  ``n`` / ``device`` / ``dtype`` are accepted for API
        symmetry with the other batched models.
        """
        if cfg is not None:
            self._apply_config(cfg)
        self._call = (
            None
            if n is None
            else torch.zeros(int(n), dtype=torch.int64, device=device or "cpu")
        )
        return self

    def reset_indices(self, idx: Any) -> GPSModel:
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

    def _noise(self, seeds: Tensor, std: float, salt: int | Tensor) -> Tensor:
        """White Gaussian noise ``[N, 3]`` from per-env ``seeds`` (Box-Muller)."""
        n = seeds.shape[0]
        if std == 0.0 or n == 0:
            return torch.zeros((n, 3), device=seeds.device, dtype=seeds.dtype)
        out = torch.empty((n, 3), device=seeds.device, dtype=seeds.dtype)
        for c in range(3):
            u1 = _hash_unit(seeds, salt + 2 * c).clamp_min(1e-7)
            u2 = _hash_unit(seeds, salt + 2 * c + 1)
            out[:, c] = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(_TWO_PI * u2)
        return std * out

    def sample(
        self, truth: TruthState, key: object = None, mask: Tensor | None = None
    ) -> GPSReading:
        """Return the GPS fix for ``truth`` (batched ``[N]``).

        ``key`` may be ``None``, a scalar, a length-``N`` (or length-1) tensor of
        per-environment seeds, or a :class:`torch.Generator`.  The same key
        sequence reproduces the same fixes.  ``mask`` optionally limits the
        call-counter advance to a subset of rows.
        """
        p = truth.p
        v = truth.v
        n = p.shape[0]
        device, dtype = p.device, p.dtype
        if n == 0:
            empty = torch.zeros((0, 3), device=device, dtype=dtype)
            valid = torch.zeros((0,), dtype=torch.bool, device=device)
            return GPSReading(position=empty, velocity=empty.clone(), valid=valid)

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

        pos_bias = _vec(self.cfg.position_bias_m, device, dtype)
        vel_bias = _vec(self.cfg.velocity_bias_m_s, device, dtype)
        # Per-axis noise scales (default to the scalar std cached above).
        pos_std = _vec(self.cfg.position_noise_std_m, device, dtype)
        vel_std = _vec(self.cfg.velocity_noise_std_m_s, device, dtype)
        pos_noise = self._noise(seeds, 1.0, 11 + salt) * pos_std
        vel_noise = self._noise(seeds, 1.0, 101 + salt) * vel_std

        position = p + pos_bias + pos_noise
        velocity = v + vel_bias + vel_noise

        if self._dropout > 0.0:
            valid = _hash_unit(seeds, salt + 7) >= self._dropout
        else:
            valid = torch.ones(n, dtype=torch.bool, device=device)

        return GPSReading(position=position, velocity=velocity, valid=valid)
