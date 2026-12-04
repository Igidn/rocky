from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ..config import NormalizationStats, ObsConfig
from ..plant.atmosphere import Atmosphere
from .phase import Mode, PhaseEvents
from .types import Obs

__all__ = [
    "OBS_BLOCKS",
    "OBS_DIM",
    "NormalizationStats",
    "ObservationBuilder",
    "default_stats",
]

#: Ordered ``(name, dim)`` feature blocks, mirroring SPEC §7.1.  The vector is
#: the concatenation of these blocks in order; :data:`OBS_DIM` is their sum.
OBS_BLOCKS: tuple[tuple[str, int], ...] = (
    ("position_est", 3),          # ESKF position, NED m (pad-relative)
    ("velocity_est", 3),          # ESKF velocity, NED m/s
    ("quaternion_est", 4),        # ESKF attitude, scalar-first
    ("rates_est", 3),             # ESKF body rates, rad/s
    ("mass_fraction", 1),         # total mass / liftoff mass
    ("propellant_fraction", 1),   # propellant mass / propellant capacity
    ("covariance_diag_sqrt", 15), # sqrt(diag(P)), log1p-scaled
    ("innovation", 6),            # ESKF measurement innovation (pos + vel)
    ("nis", 1),                   # normalized innovation squared (mismatch)
    ("prev_action", 5),           # action just applied (a_cmd, roll, aux)
    ("mode_onehot", 8),           # one-hot flight phase
    ("phase_timer", 1),           # seconds since mode entry
    ("event_flags", 4),           # boostback / entry / landing / deploy triggers
    ("altitude", 1),              # geometric altitude above the pad, m
    ("mach", 1),                  # Mach number from the air-relative speed
    ("dynamic_pressure", 1),      # q_dyn = 0.5 rho v^2, Pa
    ("wind_est", 3),              # wind estimate, NED m/s
)

#: Total observation dimension (sum of :data:`OBS_BLOCKS`).
OBS_DIM: int = sum(dim for _, dim in OBS_BLOCKS)

#: Number of flight phases (one-hot width); ``len(Mode) == 8``.
_NUM_MODES: int = len(Mode)

#: Event triggers surfaced as the ``event_flags`` block, in order.
_EVENT_NAMES: tuple[str, ...] = (
    "boostback_ignite",
    "entry_ignite",
    "landing_ignite",
    "deploy_legs",
)

_EPS: float = 1e-6


def _slices() -> dict[str, slice]:
    """Map each block name to its ``slice`` within the flat feature vector."""
    out: dict[str, slice] = {}
    start = 0
    for name, dim in OBS_BLOCKS:
        out[name] = slice(start, start + dim)
        start += dim
    return out


#: Block-name -> slice lookup (useful for tests / debugging individual blocks).
_SLICES: dict[str, slice] = _slices()


def default_stats(dim: int = OBS_DIM) -> NormalizationStats:
    """Identity normalization statistics (mean ``0``, std ``1``) of length ``dim``."""
    return NormalizationStats(mean=[0.0] * dim, std=[1.0] * dim)


def _resolve_stats(stats: NormalizationStats | None, dim: int) -> NormalizationStats:
    """Return length-``dim`` stats, falling back to identity when unusable.

    A ``None``, empty, or wrong-length ``stats`` (or non-positive ``std``) is
    replaced by :func:`default_stats` so normalization is always well defined.
    """
    mean = list(stats.mean) if stats is not None and stats.mean else []
    std = list(stats.std) if stats is not None and stats.std else []
    if len(mean) != dim or len(std) != dim or any(s <= 0.0 for s in std):
        return default_stats(dim)
    return NormalizationStats(mean=mean, std=std)


def _fit(value: Any, n: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Coerce ``value`` into a batched ``(n, dim)`` tensor (pad / truncate).

    ``None`` becomes zeros.  A 1-D input of length ``dim`` is treated as one
    feature row (broadcast over the batch), a 1-D input of length ``n`` as one
    feature column (``dim == 1`` blocks such as ``nis`` / event flags), anything
    else as a single row.  Higher-rank inputs are flattened to ``(batch, -1)``.
    A length-1 batch is broadcast.  The last dimension is padded with zeros or
    truncated to exactly ``dim``.
    """
    if value is None:
        return torch.zeros((n, dim), device=device, dtype=dtype)
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 0:
        t = t.reshape(1, 1)
    elif t.ndim == 1:
        if dim == 1 and t.shape[0] == n:
            t = t.reshape(n, 1)
        elif t.shape[0] == dim:
            t = t.reshape(1, dim)
        elif t.shape[0] == n:
            t = t.reshape(n, 1)
        else:
            t = t.reshape(1, -1)
    elif t.ndim > 2:
        t = t.reshape(t.shape[0], -1)
    if t.shape[0] != n:
        if t.shape[0] == 1:
            t = t.expand(n, -1)
        else:
            raise ValueError(f"expected batch {n}, got {t.shape[0]}")
    width = t.shape[1]
    if width == dim:
        return t
    if width > dim:
        return t[:, :dim]
    pad = torch.zeros((n, dim - width), device=device, dtype=dtype)
    return torch.cat((t, pad), dim=1)


def _diag15(value: Any, n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Extract the 15 error-state variances from a covariance diagonal / matrix.

    Accepts ``(N, 15)`` diagonals, ``(N, 225)`` flattened matrices and
    ``(N, 15, 15)`` matrices, plus a single ``(15,)`` / ``(225,)`` / ``(15, 15)``
    covariance broadcast over the batch.  Any other shape is padded / truncated
    to 15 columns.
    """
    if value is None:
        return torch.zeros((n, 15), device=device, dtype=dtype)
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 1 and t.numel() in (15, 225):
        t = t.reshape(1, -1)  # a single covariance, broadcast over the batch
    if t.ndim == 3 and t.shape[-2:] == (15, 15):
        diag = t.diagonal(dim1=-2, dim2=-1)
    elif t.ndim == 2 and t.shape[-1] == 225:
        diag = t.reshape(t.shape[0], 15, 15).diagonal(dim1=-2, dim2=-1)
    elif t.ndim == 2 and t.shape[-1] == 15:
        diag = t
    else:
        return _fit(t.reshape(t.shape[0] if t.ndim else 1, -1), n, 15, device, dtype)
    if diag.shape[0] != n:
        if diag.shape[0] == 1:
            diag = diag.expand(n, 15)
        else:
            raise ValueError(f"expected batch {n}, got {diag.shape[0]}")
    return diag


def _split_cfg(cfg: Any) -> tuple[Any, Any, Any, Any]:
    """Resolve ``(env_cfg, vehicle_cfg, aero_cfg, obs_cfg)`` from ``cfg``.

    Accepts an :class:`~solitire.config.AppConfig`, an
    :class:`~solitire.config.EnvConfig`, or an
    :class:`~solitire.config.ObsConfig` (or ``None``).
    """
    if cfg is None:
        return None, None, None, ObsConfig()
    if hasattr(cfg, "env") and hasattr(cfg, "vehicle"):
        env_cfg = cfg.env
        return env_cfg, cfg.vehicle, getattr(cfg, "aero", None), env_cfg.obs
    if hasattr(cfg, "obs"):
        return cfg, None, None, cfg.obs
    if hasattr(cfg, "norm"):
        return None, None, None, cfg
    return None, None, None, ObsConfig()


class ObservationBuilder:
    """Assemble the normalized policy observation from the ESKF posterior.

    Parameters
    ----------
    cfg:
        An :class:`~solitire.config.AppConfig` (preferred: also supplies the
        vehicle for mass fractions and the atmosphere for Mach / q_dyn), an
        :class:`~solitire.config.EnvConfig`, or an
        :class:`~solitire.config.ObsConfig`.  ``None`` uses defaults.
    atmosphere:
        Optional :class:`~solitire.plant.atmosphere.Atmosphere` override.  When
        omitted and an ``AppConfig`` was given, one is built from its aero
        config; otherwise Mach / dynamic pressure are reported as ``0``.
    stats:
        Optional :class:`~solitire.config.NormalizationStats` override for the
        frozen normalization (defaults to ``cfg.obs.norm``, else identity).
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        atmosphere: Atmosphere | None = None,
        stats: NormalizationStats | None = None,
    ) -> None:
        _env, vehicle, aero, obs_cfg = _split_cfg(cfg)
        self.dim: int = OBS_DIM
        self._vehicle = vehicle
        resolved = _resolve_stats(stats if stats is not None else obs_cfg.norm, OBS_DIM)
        self._mean = torch.tensor(resolved.mean, dtype=torch.float32)
        self._std = torch.tensor(resolved.std, dtype=torch.float32)
        if atmosphere is not None:
            self._atmosphere: Atmosphere | None = atmosphere
        elif aero is not None:
            self._atmosphere = Atmosphere(aero.atmosphere)
        else:
            self._atmosphere = None

    def build(
        self,
        truth: Any,
        nav: Any,
        events: PhaseEvents | None,
        prev_action: Any = None,
        cfg: Any = None,
    ) -> Obs:
        """Build the batched observation ``(N, OBS_DIM)`` for one policy step.

        ``truth`` supplies only the mass book-keeping (a deterministic known
        input, not an estimated state), the phase index, and the phase timer;
        every *state* feature comes from the ESKF posterior ``nav``.  ``events``
        are the current-step learned triggers, ``prev_action`` the action just
        applied (it is the "previous" action from the next decision's point of
        view).
        """
        ref = truth.t
        n = ref.shape[0]
        device, dtype = ref.device, ref.dtype

        p_est = _fit(getattr(nav, "p", None), n, 3, device, dtype)
        v_est = _fit(getattr(nav, "v", None), n, 3, device, dtype)
        q_est = _fit(getattr(nav, "q", None), n, 4, device, dtype)
        w_est = _fit(getattr(nav, "w", None), n, 3, device, dtype)

        m = truth.m.to(device=device, dtype=dtype)
        m_prop = truth.m_prop.to(device=device, dtype=dtype)
        mass_frac, prop_frac = self._mass_fractions(m, m_prop, n)

        sigma = torch.sqrt(_diag15(getattr(nav, "P_diag", None), n, device, dtype).clamp_min(0.0))
        cov_sqrt = torch.log1p(sigma)

        innovation = _fit(getattr(nav, "innovation", None), n, 6, device, dtype)
        nis = _fit(getattr(nav, "nis", None), n, 1, device, dtype)
        prev = _fit(prev_action, n, 5, device, dtype)

        mode = truth.mode.to(device=device).clamp(0, _NUM_MODES - 1)
        mode_oh = torch.nn.functional.one_hot(mode, _NUM_MODES).to(dtype=dtype)
        phase_timer = truth.t_phase.to(device=device, dtype=dtype).reshape(n, 1)
        event_flags = self._event_flags(events, n, device, dtype)

        altitude = -p_est[:, 2]
        wind = _fit(getattr(nav, "wind", None), n, 3, device, dtype)
        # Mach / q_dyn are air-relative: subtract the wind from the inertial
        # velocity before taking the magnitude (SPEC §5.4, §7.1).
        air_speed = (v_est - wind).norm(dim=-1)
        mach, q_dyn = self._air_kinematics(altitude, air_speed, device, dtype)

        raw = torch.cat(
            (
                p_est,
                v_est,
                q_est,
                w_est,
                mass_frac,
                prop_frac,
                cov_sqrt,
                innovation,
                nis,
                prev,
                mode_oh,
                phase_timer,
                event_flags,
                altitude.reshape(n, 1),
                mach.reshape(n, 1),
                q_dyn.reshape(n, 1),
                wind,
            ),
            dim=-1,
        )
        return Obs(obs=self._normalize(raw))

    def _mass_fractions(self, m: Tensor, m_prop: Tensor, n: int) -> tuple[Tensor, Tensor]:
        """Total-mass and propellant fractions (raw masses when no vehicle)."""
        if self._vehicle is not None:
            dry = float(getattr(self._vehicle, "dry_mass_kg", 0.0))
            cap = float(getattr(self._vehicle, "propellant_mass_kg", 0.0))
            m0 = max(dry + cap, _EPS)
            return (m / m0).reshape(n, 1), (m_prop / max(cap, _EPS)).reshape(n, 1)
        return m.reshape(n, 1), m_prop.reshape(n, 1)

    def _event_flags(
        self, events: PhaseEvents | None, n: int, device: torch.device, dtype: torch.dtype
    ) -> Tensor:
        """The four learned-trigger flags as a ``(n, 4)`` float block."""
        cols = [
            _fit(getattr(events, name, None) if events is not None else None, n, 1, device, dtype)
            for name in _EVENT_NAMES
        ]
        return torch.cat(cols, dim=1)

    def _air_kinematics(
        self, altitude: Tensor, air_speed: Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """Mach number and dynamic pressure from the air-relative speed.

        ``air_speed`` is ``|v_ground - v_wind|`` (not the inertial/ground speed):
        both Mach and ``q_dyn = 0.5 rho v^2`` are defined against the moving air
        mass, so the wind estimate must be removed first (SPEC §5.4).
        """
        if self._atmosphere is None:
            zero = torch.zeros_like(air_speed)
            return zero, zero
        air = self._atmosphere(altitude)
        rho = air.rho.to(device=device, dtype=dtype)
        sound = air.sound_speed.to(device=device, dtype=dtype).clamp_min(_EPS)
        mach = air_speed / sound
        q_dyn = 0.5 * rho * air_speed * air_speed
        return mach, q_dyn

    def _normalize(self, raw: Tensor) -> Tensor:
        """Apply the frozen ``(x - mean) / std`` normalization."""
        mean = self._mean.to(device=raw.device, dtype=raw.dtype)
        std = self._std.to(device=raw.device, dtype=raw.dtype)
        return (raw - mean) / std
