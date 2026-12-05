from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from .faults import fault_scalar, has_fault, infer_fault_batch

__all__ = ["GPSConfig", "GPSModel", "GPSReading"]

_TWO_PI = 2.0 * math.pi

#: Ring-buffer depth for delayed fixes (samples).  At the 10 Hz GPS rate this
#: covers roughly 25 s of latency; longer delays clamp to the oldest stored fix.
_HISTORY = 256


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
        # Per-environment faults; ``None`` means the scalar config is used.
        self._latency_fault: Tensor | None = None
        self._dropout_fault: Tensor | None = None
        # Delayed-fix history, allocated lazily when latency is configured.
        self._hist_t: Tensor | None = None
        self._hist_p: Tensor | None = None
        self._hist_v: Tensor | None = None
        self._hist_valid: Tensor | None = None
        self._hist_head: Tensor | None = None
        self._hist_len: Tensor | None = None

    def _apply_config(self, cfg: GPSConfig) -> None:
        """Cache the config scalars used on the hot path."""
        self.cfg = cfg
        self._dropout = float(cfg.dropout_prob)
        self._seed = int(cfg.seed)

    @classmethod
    def from_config(cls, cfg: GPSConfig) -> GPSModel:
        """Construct from a :class:`GPSConfig`."""
        return cls(cfg)

    def _fault_values(
        self, faults: Any, n: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Extract per-environment latency and dropout probability."""
        return (
            fault_scalar(faults, "gps_latency_s", n, device, dtype, 0.0),
            fault_scalar(faults, "gps_dropout_prob", n, device, dtype, 0.0),
        )

    def _set_faults(self, values: tuple[Tensor, Tensor]) -> None:
        """Store the fault tensors, dropping each one when it is neutral."""
        latency, dropout = values
        self._latency_fault = latency if has_fault(latency) else None
        self._dropout_fault = dropout if has_fault(dropout) else None

    def _reset_history(self, n: int, device: torch.device, dtype: torch.dtype) -> None:
        """Allocate (or clear) the delayed-fix ring buffer."""
        if self._latency_fault is None:
            self._hist_t = None
            self._hist_p = None
            self._hist_v = None
            self._hist_valid = None
            self._hist_head = None
            self._hist_len = None
            return
        self._hist_t = torch.zeros((n, _HISTORY), device=device, dtype=dtype)
        self._hist_p = torch.zeros((n, _HISTORY, 3), device=device, dtype=dtype)
        self._hist_v = torch.zeros((n, _HISTORY, 3), device=device, dtype=dtype)
        self._hist_valid = torch.ones((n, _HISTORY), device=device, dtype=torch.bool)
        self._hist_head = torch.zeros(n, device=device, dtype=torch.int64)
        self._hist_len = torch.zeros(n, device=device, dtype=torch.int64)

    def reset(
        self,
        n: int | None = None,
        *,
        cfg: GPSConfig | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        faults: Any = None,
    ) -> GPSModel:
        """Clear the noise counter for a new episode.

        ``cfg`` optionally swaps in a fresh :class:`GPSConfig` (e.g. per-episode
        bias drawn by the dispersion sampler, T18); the cached scalars are
        re-extracted.  ``faults`` optionally supplies per-environment latency
        and dropout faults (``gps_latency_s`` / ``gps_dropout_prob``); when
        absent or neutral the scalar config is used unchanged.
        """
        if cfg is not None:
            self._apply_config(cfg)
        dev = torch.device(device or "cpu")
        dt = dtype if dtype is not None else torch.get_default_dtype()
        batch = n if n is not None else infer_fault_batch(faults)
        if faults is not None and batch is not None:
            self._set_faults(self._fault_values(faults, int(batch), dev, dt))
        else:
            self._set_faults(
                (
                    torch.zeros(0, device=dev, dtype=dt),
                    torch.zeros(0, device=dev, dtype=dt),
                )
            )
        self._call = (
            None
            if n is None
            else torch.zeros(int(n), dtype=torch.int64, device=device or "cpu")
        )
        history_n = int(n) if n is not None else int(batch or 0)
        self._reset_history(history_n, dev, dt)
        return self

    def reset_indices(self, idx: Any, faults: Any = None) -> GPSModel:
        """Zero the noise counter and history for only the selected environments."""
        if self._call is None:
            return self
        full_n = self._call.shape[0]
        pos = torch.arange(full_n, device=self._call.device)[idx]
        pos = pos.reshape(-1).to(torch.int64)
        self._call[pos] = 0
        if self._hist_head is not None:
            self._hist_head[pos] = 0
            self._hist_len[pos] = 0
        if faults is not None and pos.numel() > 0:
            dev = self._call.device
            dt = (
                self._hist_p.dtype
                if self._hist_p is not None
                else torch.get_default_dtype()
            )
            fresh = self._fault_values(faults, pos.numel(), dev, dt)
            latency_base = (
                self._latency_fault
                if self._latency_fault is not None
                else torch.zeros((full_n,), device=dev, dtype=dt)
            )
            dropout_base = (
                self._dropout_fault
                if self._dropout_fault is not None
                else torch.zeros((full_n,), device=dev, dtype=dt)
            )
            latency = latency_base.clone()
            dropout = dropout_base.clone()
            latency[pos] = fresh[0]
            dropout[pos] = fresh[1]
            had_latency = self._latency_fault is not None
            self._set_faults((latency, dropout))
            if had_latency != (self._latency_fault is not None):
                self._reset_history(full_n, dev, dt)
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

    def _delay(
        self,
        t: Tensor,
        position: Tensor,
        velocity: Tensor,
        valid: Tensor,
        advance: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the fix from ``latency`` seconds ago, per environment."""
        if self._latency_fault is None or self._hist_t is None:
            return position, velocity, valid
        if (
            self._hist_t.shape[0] != t.shape[0]
            or self._hist_t.dtype != t.dtype
            or self._hist_t.device != t.device
        ):
            self._reset_history(t.shape[0], t.device, t.dtype)
        n = t.shape[0]
        rows = torch.arange(n, device=t.device)
        due = advance > 0

        # Store this fix only for rows that actually sampled.
        slot = self._hist_head
        write_rows = rows[due]
        write_slots = slot[due]
        self._hist_t[write_rows, write_slots] = t[due]
        self._hist_p[write_rows, write_slots] = position[due]
        self._hist_v[write_rows, write_slots] = velocity[due]
        self._hist_valid[write_rows, write_slots] = valid[due]
        self._hist_head = torch.where(due, (slot + 1) % _HISTORY, slot)
        self._hist_len = torch.where(
            due, (self._hist_len + 1).clamp_max(_HISTORY), self._hist_len
        )

        target = t - self._latency_fault
        out_p = position.clone()
        out_v = velocity.clone()
        out_valid = valid.clone()
        found = torch.zeros(n, dtype=torch.bool, device=t.device)
        for age in range(_HISTORY):
            slot = (self._hist_head - 1 - age) % _HISTORY
            available = age < self._hist_len
            stamp = self._hist_t[rows, slot]
            take = available & ~found & (stamp <= target)
            if bool(take.any()):
                chosen = rows[take]
                chosen_slot = slot[take]
                out_p[chosen] = self._hist_p[chosen, chosen_slot]
                out_v[chosen] = self._hist_v[chosen, chosen_slot]
                out_valid[chosen] = self._hist_valid[chosen, chosen_slot]
                found |= take
            if bool(found.all()):
                break
        # Before the buffer is old enough, clamp to the oldest stored fix.
        missing = ~found
        if bool(missing.any()):
            oldest_slot = (self._hist_head - self._hist_len) % _HISTORY
            take = missing & (self._hist_len > 0)
            if bool(take.any()):
                chosen = rows[take]
                chosen_slot = oldest_slot[take]
                out_p[chosen] = self._hist_p[chosen, chosen_slot]
                out_v[chosen] = self._hist_v[chosen, chosen_slot]
                out_valid[chosen] = self._hist_valid[chosen, chosen_slot]
        return out_p, out_v, out_valid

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

        if self._dropout_fault is not None:
            valid = _hash_unit(seeds, salt + 7) >= self._dropout_fault
        elif self._dropout > 0.0:
            valid = _hash_unit(seeds, salt + 7) >= self._dropout
        else:
            valid = torch.ones(n, dtype=torch.bool, device=device)

        position, velocity, valid = self._delay(
            truth.t, position, velocity, valid, advance
        )
        return GPSReading(position=position, velocity=velocity, valid=valid)
