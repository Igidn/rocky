from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from ..quat import conjugate, rotate
from .faults import fault_vector, has_fault, infer_fault_batch

__all__ = ["IMUConfig", "IMUModel", "IMUReading"]

_EPS = 1e-12
_TWO_PI = 2.0 * math.pi


@dataclass
class IMUConfig:
    """IMU error parameters.

    ``gyro_noise_std_rad_s`` / ``accel_noise_std_m_s2`` are the per-sample white
    noise standard deviations.  ``*_bias_*`` are constant (per-episode) offsets
    and ``*_scale`` are multiplicative scale-factor errors applied per axis.
    """

    gyro_noise_std_rad_s: float = 0.0
    accel_noise_std_m_s2: float = 0.0
    gyro_bias_rad_s: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    accel_bias_m_s2: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gyro_scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    accel_scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    gravity_m_s2: float = 9.80665
    seed: int = 0


@dataclass
class IMUReading:
    """One IMU sample, batched over ``[N]``.

    All fields are ``[N, 3]`` tensors on a common device/dtype.
    """

    gyro: Tensor  # body angular rate, rad/s
    accel: Tensor  # body specific force, m/s^2

    @property
    def n(self) -> int:
        """Number of batched samples (``N``)."""
        return self.gyro.shape[0]

    def __len__(self) -> int:
        return self.n

    def to(self, device: str | torch.device) -> IMUReading:
        """Return a copy with every field moved to ``device``."""
        return IMUReading(gyro=self.gyro.to(device), accel=self.accel.to(device))


def _hash_unit(seed: Tensor, salt: int | Tensor) -> Tensor:
    """Deterministic pseudo-random value in ``[0, 1)`` from a float seed.

    A GLSL-style sine hash (same construction as the wind field) so the noise is
    a reproducible function of ``(seed, salt)`` rather than a draw from the
    global RNG.  ``salt`` decorrelates the two Box-Muller inputs per axis; it may
    be a per-environment tensor so each row can carry its own call counter.

    The argument is formed in ``float64`` and only the final ``[0, 1)`` value is
    cast back: in ``float32`` the large pre-``sin`` argument loses so much
    precision that distinct seeds collide (the default env dtype is float32).
    """
    salt_term = salt.to(torch.float64) * 78.233 if torch.is_tensor(salt) else salt * 78.233
    x = seed.to(torch.float64) * 12.9898 + salt_term
    v = torch.sin(x) * 43758.5453
    return (v - torch.floor(v)).to(seed.dtype)


def _vec(values: list[float], device: torch.device, dtype: torch.dtype) -> Tensor:
    """Build a ``[3]`` tensor from a Python triple on ``device``/``dtype``."""
    return torch.tensor(values, device=device, dtype=dtype)


class IMUModel:
    """Batched gyro + accelerometer with bias, scale and white noise.

    See the module docstring for conventions and the stateful ``sample`` contract.
    """

    def __init__(self, cfg: IMUConfig | None = None) -> None:
        self._apply_config(cfg if cfg is not None else IMUConfig())
        # Previous sample used to finite-difference the inertial acceleration.
        self._prev_t: Tensor | None = None
        self._prev_v: Tensor | None = None
        # Per-environment call counter; decorrelates successive noise draws.
        self._call: Tensor | None = None
        # Per-environment fault offsets; ``None`` falls back to the scalar config.
        self._gyro_bias_fault: Tensor | None = None
        self._accel_bias_fault: Tensor | None = None
        self._gyro_scale_fault: Tensor | None = None
        self._accel_scale_fault: Tensor | None = None

    def _apply_config(self, cfg: IMUConfig) -> None:
        """Cache the config scalars used on the hot path."""
        self.cfg = cfg
        self._gyro_std = float(cfg.gyro_noise_std_rad_s)
        self._accel_std = float(cfg.accel_noise_std_m_s2)
        self._gravity = float(cfg.gravity_m_s2)
        self._seed = int(cfg.seed)

    @classmethod
    def from_config(cls, cfg: IMUConfig) -> IMUModel:
        """Construct from an :class:`IMUConfig`."""
        return cls(cfg)

    def _fault_values(
        self,
        faults: Any,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Extract the per-environment bias / scale tensors from ``faults``."""
        return (
            fault_vector(faults, "imu_gyro_bias_rad_s", n, device, dtype, 3, 0.0),
            fault_vector(faults, "imu_accel_bias_m_s2", n, device, dtype, 3, 0.0),
            fault_vector(faults, "imu_gyro_scale", n, device, dtype, 3, 1.0),
            fault_vector(faults, "imu_accel_scale", n, device, dtype, 3, 1.0),
        )

    def _set_faults(self, values: tuple[Tensor, Tensor, Tensor, Tensor]) -> None:
        """Store each fault tensor, dropping the ones that are neutral.

        The four errors are independent: an accel-only fault must not replace
        the configured gyro bias/scale with its neutral default.
        """
        gyro_bias, accel_bias, gyro_scale, accel_scale = values
        self._gyro_bias_fault = gyro_bias if has_fault(gyro_bias) else None
        self._accel_bias_fault = accel_bias if has_fault(accel_bias) else None
        self._gyro_scale_fault = gyro_scale if has_fault(gyro_scale, 1.0) else None
        self._accel_scale_fault = accel_scale if has_fault(accel_scale, 1.0) else None

    def reset(
        self,
        n: int | None = None,
        *,
        cfg: IMUConfig | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        faults: Any = None,
    ) -> IMUModel:
        """Clear the velocity history and noise counter for a new episode.

        ``cfg`` optionally swaps in a fresh :class:`IMUConfig` (e.g. per-episode
        bias/scale drawn by the dispersion sampler, T18); the cached scalars are
        re-extracted.  ``faults`` optionally supplies per-environment bias /
        scale errors (``imu_gyro_bias_rad_s``, ``imu_gyro_scale``, ...); when
        absent or neutral the scalar config is used unchanged.  The history is
        (re)built lazily on the next :meth:`sample` call.  The environment should
        prime the sensor by calling :meth:`sample` once on the initial truth
        after resetting.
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
                    torch.zeros((0, 3), device=dev, dtype=dt),
                    torch.zeros((0, 3), device=dev, dtype=dt),
                    torch.ones((0, 3), device=dev, dtype=dt),
                    torch.ones((0, 3), device=dev, dtype=dt),
                )
            )
        self._prev_t = None
        self._prev_v = None
        self._call = (
            None
            if n is None
            else torch.zeros(int(n), dtype=torch.int64, device=device or "cpu")
        )
        return self

    def reset_indices(
        self,
        idx: Any,
        state: TruthState | None = None,
        faults: Any = None,
    ) -> IMUModel:
        """Re-prime only the selected environments after a partial reset.

        The rows are given a fresh call counter (one, matching the priming
        sample a full :meth:`reset` performs) and their finite-difference
        history is set to ``state`` so the next sample sees zero acceleration
        instead of differencing against a stale pre-reset velocity.  ``faults``
        optionally replaces the selected rows' fault tensors.
        """
        if self._call is None:
            return self
        full_n = self._call.shape[0]
        pos = torch.arange(full_n, device=self._call.device)[idx]
        pos = pos.reshape(-1).to(torch.int64)
        self._call[pos] = 1
        if state is not None and self._prev_v is not None and self._prev_t is not None:
            dev, dt = self._prev_v.device, self._prev_v.dtype
            self._prev_v[pos] = state.v.to(device=dev, dtype=dt)
            self._prev_t[pos] = state.t.to(device=dev, dtype=dt)
        if faults is not None and pos.numel() > 0:
            dev = self._call.device
            dt = (
                self._prev_v.dtype
                if self._prev_v is not None
                else torch.get_default_dtype()
            )
            fresh = self._fault_values(faults, pos.numel(), dev, dt)
            base = (
                self._gyro_bias_fault,
                self._accel_bias_fault,
                self._gyro_scale_fault,
                self._accel_scale_fault,
            )
            neutral = (
                torch.zeros((full_n, 3), device=dev, dtype=dt),
                torch.zeros((full_n, 3), device=dev, dtype=dt),
                torch.ones((full_n, 3), device=dev, dtype=dt),
                torch.ones((full_n, 3), device=dev, dtype=dt),
            )
            merged = []
            for current, default, new in zip(base, neutral, fresh, strict=True):
                full = default if current is None else current.clone()
                full[pos] = new
                merged.append(full)
            self._set_faults((merged[0], merged[1], merged[2], merged[3]))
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
    ) -> IMUReading:
        """Return the IMU reading for ``truth`` (batched ``[N]``).

        ``key`` may be ``None``, a scalar, a length-``N`` (or length-1) tensor of
        per-environment seeds, or a :class:`torch.Generator`.  The same key
        sequence reproduces the same readings.  ``mask`` optionally restricts
        the call-counter advance to a subset of rows, so sampling for one
        environment does not perturb another's noise sequence.
        """
        v = truth.v
        t = truth.t
        n = v.shape[0]
        device, dtype = v.device, v.dtype
        if n == 0:
            empty = torch.zeros((0, 3), device=device, dtype=dtype)
            return IMUReading(gyro=empty, accel=empty.clone())

        # Inertial acceleration by backward difference of the true velocity.
        if (
            self._prev_v is not None
            and self._prev_v.shape == v.shape
            and self._prev_v.device == v.device
        ):
            dt = (t - self._prev_t).clamp_min(_EPS).unsqueeze(-1)  # type: ignore[operator]
            a_ned = (v - self._prev_v) / dt
        else:
            a_ned = torch.zeros_like(v)
        self._prev_t = t.detach().clone()
        self._prev_v = v.detach().clone()

        # Specific force in the body frame: f = R(q)^T (a_ned - g_ned).
        g_ned = torch.zeros_like(v)
        g_ned[:, 2] = self._gravity
        f_body = rotate(conjugate(truth.q), a_ned - g_ned)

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

        gyro_noise = self._noise(seeds, self._gyro_std, 11 + salt)
        accel_noise = self._noise(seeds, self._accel_std, 101 + salt)
        gyro_scale = (
            _vec(self.cfg.gyro_scale, device, dtype)
            if self._gyro_scale_fault is None
            else self._gyro_scale_fault
        )
        gyro_bias = (
            _vec(self.cfg.gyro_bias_rad_s, device, dtype)
            if self._gyro_bias_fault is None
            else self._gyro_bias_fault
        )
        accel_scale = (
            _vec(self.cfg.accel_scale, device, dtype)
            if self._accel_scale_fault is None
            else self._accel_scale_fault
        )
        accel_bias = (
            _vec(self.cfg.accel_bias_m_s2, device, dtype)
            if self._accel_bias_fault is None
            else self._accel_bias_fault
        )

        gyro = gyro_scale * truth.w + gyro_bias + gyro_noise
        accel = accel_scale * f_body + accel_bias + accel_noise
        return IMUReading(gyro=gyro, accel=accel)
