from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from .faults import fault_scalar, has_fault, infer_fault_batch

__all__ = ["BaroConfig", "BaroModel", "BaroReading"]

_TWO_PI = 2.0 * math.pi


@dataclass
class BaroConfig:
    """Barometric altimeter error parameters.

    The barometer reports geometric altitude (up, metres) derived from static
    pressure.  ``noise_std_m`` is the per-sample white noise standard deviation,
    ``bias_m`` a constant calibration offset, and ``drift_m_s`` a slow linear
    drift (e.g. a leaking static port).  ``dropout_prob`` marks a fix invalid so
    the ESKF can reject it.
    """

    noise_std_m: float = 0.0
    bias_m: float = 0.0
    drift_m_s: float = 0.0
    dropout_prob: float = 0.0
    seed: int = 0


@dataclass
class BaroReading:
    """One barometric altitude sample, batched over ``[N]``.

    ``altitude`` is height above the NED origin (up, metres); ``valid`` is
    ``False`` for dropped fixes.
    """

    altitude: Tensor  # (N,) m, up
    valid: Tensor  # (N,) bool

    @property
    def n(self) -> int:
        """Number of batched samples (``N``)."""
        return self.altitude.shape[0]

    def __len__(self) -> int:
        return self.n

    def to(self, device: str | torch.device) -> BaroReading:
        """Return a copy with every field moved to ``device``."""
        return BaroReading(altitude=self.altitude.to(device), valid=self.valid.to(device))


def _hash_unit(seed: Tensor, salt: int | Tensor) -> Tensor:
    """Deterministic pseudo-random value in ``[0, 1)`` from a float seed.

    A GLSL-style sine hash (same construction as the IMU / GPS / wind field) so
    the noise is a reproducible function of ``(seed, salt)`` rather than a draw
    from the global RNG.  ``salt`` may be a per-environment tensor.  Formed in
    ``float64`` so distinct seeds stay injective in float32 (the default env
    dtype).
    """
    salt_term = salt.to(torch.float64) * 78.233 if torch.is_tensor(salt) else salt * 78.233
    x = seed.to(torch.float64) * 12.9898 + salt_term
    v = torch.sin(x) * 43758.5453
    return (v - torch.floor(v)).to(seed.dtype)


class BaroModel:
    """Batched barometric altimeter with bias, noise, drift and dropouts.

    ``sample`` is stateless apart from a per-episode call counter that
    decorrelates successive noise/dropout draws; ``reset`` clears it.  Sample at
    the baro rate.
    """

    def __init__(self, cfg: BaroConfig | None = None) -> None:
        self._apply_config(cfg if cfg is not None else BaroConfig())
        self._call: Tensor | None = None
        # Per-environment drift fault; ``None`` uses the scalar config.
        self._drift_fault: Tensor | None = None

    def _apply_config(self, cfg: BaroConfig) -> None:
        """Cache the config scalars used on the hot path."""
        self.cfg = cfg
        self._std = float(cfg.noise_std_m)
        self._bias = float(cfg.bias_m)
        self._drift = float(cfg.drift_m_s)
        self._dropout = float(cfg.dropout_prob)
        self._seed = int(cfg.seed)

    @classmethod
    def from_config(cls, cfg: BaroConfig) -> BaroModel:
        """Construct from a :class:`BaroConfig`."""
        return cls(cfg)

    def _fault_drift(
        self, faults: Any, n: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """Extract the per-environment drift fault."""
        return fault_scalar(faults, "baro_drift_m_s", n, device, dtype, 0.0)

    def reset(
        self,
        n: int | None = None,
        *,
        cfg: BaroConfig | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        faults: Any = None,
    ) -> BaroModel:
        """Clear the noise counter for a new episode.

        ``cfg`` optionally swaps in a fresh :class:`BaroConfig` (e.g. per-episode
        bias/drift drawn by the dispersion sampler, T18).  ``faults`` optionally
        supplies a per-environment drift fault (``baro_drift_m_s``); when absent
        or neutral the scalar config is used unchanged.
        """
        if cfg is not None:
            self._apply_config(cfg)
        dev = torch.device(device or "cpu")
        dt = dtype if dtype is not None else torch.get_default_dtype()
        batch = n if n is not None else infer_fault_batch(faults)
        drift = (
            self._fault_drift(faults, int(batch), dev, dt)
            if faults is not None and batch is not None
            else torch.zeros(0, device=dev, dtype=dt)
        )
        self._drift_fault = drift if has_fault(drift) else None
        self._call = (
            None
            if n is None
            else torch.zeros(int(n), dtype=torch.int64, device=device or "cpu")
        )
        return self

    def reset_indices(self, idx: Any, faults: Any = None) -> BaroModel:
        """Zero the noise counter for only the selected environments."""
        if self._call is None:
            return self
        full_n = self._call.shape[0]
        pos = torch.arange(full_n, device=self._call.device)[idx]
        pos = pos.reshape(-1).to(torch.int64)
        self._call[pos] = 0
        if faults is not None and pos.numel() > 0:
            dev = self._call.device
            dt = (
                self._drift_fault.dtype
                if self._drift_fault is not None
                else torch.get_default_dtype()
            )
            fresh = self._fault_drift(faults, pos.numel(), dev, dt)
            base = (
                self._drift_fault
                if self._drift_fault is not None
                else torch.zeros((full_n,), device=dev, dtype=dt)
            )
            drift = base.clone()
            drift[pos] = fresh
            self._drift_fault = drift if has_fault(drift) else None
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
    ) -> BaroReading:
        """Return the barometric altitude for ``truth`` (batched ``[N]``).

        ``key`` may be ``None``, a scalar, a length-``N`` (or length-1) tensor of
        per-environment seeds, or a :class:`torch.Generator`.  The same key
        sequence reproduces the same samples.  ``mask`` optionally limits the
        call-counter advance to a subset of rows.
        """
        p = truth.p
        t = truth.t
        n = p.shape[0]
        device, dtype = p.device, p.dtype
        if n == 0:
            empty = torch.zeros((0,), device=device, dtype=dtype)
            valid = torch.zeros((0,), dtype=torch.bool, device=device)
            return BaroReading(altitude=empty, valid=valid)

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

        # ``t`` is episode time (seconds since reset); drift is a slow linear
        # ramp on top of the true altitude (e.g. a leaking static port).
        drift_rate = self._drift if self._drift_fault is None else self._drift_fault
        drift = drift_rate * t
        altitude = alt + self._bias + drift + self._noise(seeds, 11 + salt)

        if self._dropout > 0.0:
            valid = _hash_unit(seeds, salt + 7) >= self._dropout
        else:
            valid = torch.ones(n, dtype=torch.bool, device=device)

        return BaroReading(altitude=altitude, valid=valid)
