from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from torch import Tensor

from ..config import DispersionConfig, EnvConfig, FaultConfig, VehicleConfig
from ..plant.state import TruthState, zeros_state
from ..plant.vehicle import VehicleModel
from ..quat import from_euler, normalize
from .phase import Mode
from .types import InitialCondition

__all__ = ["DispersionSampler", "ENV_SEED_STRIDE", "EpisodeInit", "sample_dispersions"]

#: Draw salts keep every sampled quantity independent while staying stateless:
#: the same (seed, salt) pair always yields the same uniform.  Normal draws use
#: ``salt`` and ``salt + _NORMAL_OFFSET`` (Box-Muller), so the offset must not
#: collide with another field's salt.
_MASS, _THRUST, _ISP, _AERO = 1, 2, 3, 4
_WIND_SPEED, _WIND_DIR, _WIND_GUST = 5, 6, 7
_GIMBAL = 8
_POS_X, _POS_Y, _POS_Z = 10, 11, 12
_VEL_X, _VEL_Y, _VEL_Z = 13, 14, 15

# Fault draws live in their own salt block so enabling them never shifts the
# nominal dispersion sequence above.
_IMU_GYRO_BIAS, _IMU_ACCEL_BIAS = 30, 33
_IMU_GYRO_SCALE, _IMU_ACCEL_SCALE = 36, 39
_GPS_LATENCY, _GPS_DROPOUT = 42, 43
_BARO_DRIFT, _ALTIMETER_NOISE = 44, 45
_ACT_THROTTLE_BIAS, _ACT_THROTTLE_SCALE = 46, 47
_ACT_GIMBAL_BIAS, _ACT_GIMBAL_SCALE = 48, 50
_ACT_FIN_SCALE = 52

_NORMAL_OFFSET = 101

#: Gust amplitude as a fraction of the sampled mean wind speed.  The gust
#: fraction is itself drawn uniformly in ``[0, _GUST_FRACTION]``.
_GUST_FRACTION = 0.5

#: Stride between environment seeds when a single scalar key is broadcast over
#: the batch.  Without it every environment would draw the *same* dispersions,
#: which would defeat domain randomization in a batched rollout.
_ENV_STRIDE = 0x9E3779B1

#: Public alias of :data:`_ENV_STRIDE` for callers that need to reproduce one
#: environment's seed from a scalar key and its batch index.
ENV_SEED_STRIDE = _ENV_STRIDE

#: Upright attitude on the pad: body +X (nose) points along NED up (-Z).
_UPRIGHT_PITCH = 0.5 * math.pi

#: Neutral dispersion section: used when the caller passes a config object with
#: no environment section (e.g. a bare ``VehicleConfig``), so "no dispersion
#: configured" means nominal rather than the schema's non-zero defaults.
_NEUTRAL_DISPERSIONS = DispersionConfig(
    mass_fraction_pct=0.0,
    thrust_pct=0.0,
    isp_pct=0.0,
    aero_pct=0.0,
    wind_max_m_s=0.0,
    gimbal_misalignment_deg=0.0,
    initial_position_std_m=0.0,
    initial_velocity_std_m_s=0.0,
)

#: Neutral fault section: every range is zero, so no fault is injected.
_NEUTRAL_FAULTS = FaultConfig()


def _resolve_env(cfg: Any) -> EnvConfig | None:
    """Extract an :class:`EnvConfig` from an ``AppConfig`` / ``EnvConfig`` / None."""
    if isinstance(cfg, EnvConfig):
        return cfg
    env = getattr(cfg, "env", None)
    return env if isinstance(env, EnvConfig) else None


def _resolve_dispersions(cfg: Any) -> DispersionConfig:
    """Resolve the :class:`DispersionConfig` from any accepted config object."""
    if isinstance(cfg, DispersionConfig):
        return cfg
    env = _resolve_env(cfg)
    if env is not None and isinstance(env.dispersions, DispersionConfig):
        return env.dispersions
    return _NEUTRAL_DISPERSIONS


def _resolve_faults(cfg: Any) -> FaultConfig:
    """Resolve the :class:`FaultConfig` from any accepted config object."""
    if isinstance(cfg, FaultConfig):
        return cfg
    env = _resolve_env(cfg)
    if env is not None and isinstance(env.faults, FaultConfig):
        return env.faults
    return _NEUTRAL_FAULTS


def _validate_faults(faults: FaultConfig) -> None:
    """Reject negative fault ranges (they would flip the intended bound)."""
    for name in (
        "imu_gyro_bias_rad_s",
        "imu_accel_bias_m_s2",
        "imu_gyro_scale",
        "imu_accel_scale",
        "gps_latency_s",
        "gps_dropout_prob",
        "baro_drift_m_s",
        "altimeter_noise_std_m",
        "actuator_throttle_bias",
        "actuator_throttle_scale",
        "actuator_gimbal_bias_rad",
        "actuator_gimbal_scale",
        "actuator_fin_scale",
    ):
        if float(getattr(faults, name)) < 0.0:
            raise ValueError(f"fault {name} must be >= 0")
    if float(faults.gps_dropout_prob) > 1.0:
        raise ValueError("fault gps_dropout_prob must be <= 1")


def _validate_dispersions(disp: DispersionConfig) -> None:
    """Reject ranges that would produce non-physical draws (negative mass, ...)."""
    for name in (
        "mass_fraction_pct",
        "thrust_pct",
        "isp_pct",
        "aero_pct",
        "wind_max_m_s",
        "gimbal_misalignment_deg",
        "initial_position_std_m",
        "initial_velocity_std_m_s",
    ):
        if float(getattr(disp, name)) < 0.0:
            raise ValueError(f"dispersion {name} must be >= 0")
    for name in ("mass_fraction_pct", "thrust_pct", "isp_pct", "aero_pct"):
        if float(getattr(disp, name)) > 100.0:
            raise ValueError(f"dispersion {name} must be <= 100")


def _resolve_vehicle_config(cfg: Any) -> VehicleConfig:
    """Resolve the :class:`VehicleConfig` from an ``AppConfig`` / itself."""
    if isinstance(cfg, VehicleConfig):
        return cfg
    vehicle = getattr(cfg, "vehicle", None)
    return vehicle if isinstance(vehicle, VehicleConfig) else VehicleConfig()


def _resolve_device(cfg: Any) -> torch.device:
    env = _resolve_env(cfg)
    return torch.device(env.device) if env is not None else torch.device("cpu")


def _resolve_seed(cfg: Any) -> int:
    env = _resolve_env(cfg)
    return int(env.seed) if env is not None else 0


def _resolve_scale_height(cfg: Any) -> float:
    aero = getattr(cfg, "aero", None)
    atmosphere = getattr(aero, "atmosphere", None)
    return float(getattr(atmosphere, "scale_height_m", 8500.0))


def _resolve_seeds(key: object, n: int, device: torch.device, fallback: int) -> Tensor:
    """Resolve ``key`` into a per-environment integer seed tensor ``[N]``.

    Mirrors the key convention used by the sensors and the wind field (``None``,
    an ``int``, a per-environment tensor, or a :class:`torch.Generator`), with one
    addition: a *single* scalar key is spread across the batch with
    :data:`_ENV_STRIDE` so each environment draws independent dispersions.  A
    tensor with exactly ``N`` entries is taken as the explicit per-environment
    seeds.
    """
    if key is None:
        key = fallback
    if isinstance(key, torch.Generator):
        seeds = torch.randint(
            0,
            2**31 - 1,
            (n,),
            generator=key,
            device=key.device,
            dtype=torch.int64,
        )
        return seeds.to(device)
    if isinstance(key, Tensor):
        flat = key.reshape(-1).to(device=device, dtype=torch.int64)
        if flat.numel() == 1:
            return (
                int(flat.item()) + torch.arange(n, dtype=torch.int64, device=device) * _ENV_STRIDE
            )
        if flat.numel() != n:
            raise ValueError(f"key must have 1 or {n} entries, got {flat.numel()}")
        return flat
    # After the None / Generator / Tensor branches, ``key`` is a scalar seed.
    seed = int(cast("int | str", key))
    return seed + torch.arange(n, dtype=torch.int64, device=device) * _ENV_STRIDE


def _hash_unit(seeds: Tensor, salt: int) -> Tensor:
    """Deterministic uniform in ``[0, 1)`` per ``(seed, salt)``, as ``float64``.

    A GLSL-style sine hash (the same trick as the wind field) keeps the sampler
    stateless and vectorised: no global RNG, no per-environment generator, and
    identical keys reproduce identical draws bit-for-bit.
    """
    x = seeds.to(torch.float64) * 12.9898 + salt * 78.233
    v = torch.sin(x) * 43758.5453
    return v - torch.floor(v)


def _uniform(seeds: Tensor, salt: int, dtype: torch.dtype) -> Tensor:
    """Uniform draw in ``[0, 1)`` cast to ``dtype``."""
    return _hash_unit(seeds, salt).to(dtype)


def _symmetric(seeds: Tensor, salt: int, half_width: float, dtype: torch.dtype) -> Tensor:
    """Uniform draw in ``[-half_width, half_width]``."""
    return (2.0 * _uniform(seeds, salt, dtype) - 1.0) * float(half_width)


def _symmetric_axes(
    seeds: Tensor, salt: int, half_width: float, dtype: torch.dtype, axes: int
) -> Tensor:
    """Per-axis symmetric draw ``[N, axes]``, one salt per axis."""
    return torch.stack(
        [_symmetric(seeds, salt + c, half_width, dtype) for c in range(axes)], dim=-1
    )


def _normal(seeds: Tensor, salt: int, dtype: torch.dtype) -> Tensor:
    """Standard-normal draw via Box-Muller (two independent uniforms)."""
    tiny = torch.finfo(torch.float64).tiny
    u1 = _hash_unit(seeds, salt).clamp_min(tiny)
    u2 = _hash_unit(seeds, salt + _NORMAL_OFFSET)
    z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
    return z.to(dtype)


def _require_finite(name: str, value: float) -> float:
    """Coerce ``value`` to ``float`` and reject NaN / infinity."""
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {value}")
    return x


def _validate_initial_condition(init: InitialCondition) -> None:
    """Reject initial conditions that are physically or numerically invalid."""
    if init.altitude_m is not None and _require_finite("altitude_m", init.altitude_m) < 0.0:
        raise ValueError(f"altitude_m must be >= 0, got {init.altitude_m}")
    if init.speed_m_s is not None and _require_finite("speed_m_s", init.speed_m_s) < 0.0:
        raise ValueError(f"speed_m_s must be >= 0, got {init.speed_m_s}")
    if init.flight_path_deg is not None:
        gamma = _require_finite("flight_path_deg", init.flight_path_deg)
        if not -90.0 <= gamma <= 90.0:
            raise ValueError(
                f"flight_path_deg must lie in [-90, 90], got {init.flight_path_deg}"
            )
    if init.mode is not None:
        try:
            mode_value = float(init.mode)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"invalid mode {init.mode!r}") from exc
        if not mode_value.is_integer():
            raise ValueError(f"mode must be an integer, got {init.mode}")
        mode = int(mode_value)
        if not 0 <= mode < len(Mode):
            raise ValueError(f"mode must be in [0, {len(Mode) - 1}], got {mode}")
    if init.propellant_fraction is not None:
        fraction = _require_finite("propellant_fraction", init.propellant_fraction)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(
                f"propellant_fraction must lie in [0, 1], got {init.propellant_fraction}"
            )
    if init.engines is not None:
        engines = _require_finite("engines", init.engines)
        if engines < 1.0 or not engines.is_integer():
            raise ValueError(f"engines must be a positive integer, got {init.engines}")


def _apply_initial_condition(
    truth: TruthState,
    params: dict[str, Tensor],
    init: InitialCondition,
    vehicle: VehicleModel,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[TruthState, dict[str, Tensor]]:
    """Override the sampled pad start with a curriculum initial condition.

    Position and velocity are set from altitude plus speed and flight path in
    the NED frame (negative flight path descends).  A mode restarts the phase
    timer, a propellant fraction reloads the tank and recomputes mass from the
    vehicle mass model, and the position / velocity entries of ``params`` are
    kept in sync with the resulting truth.
    """
    _validate_initial_condition(init)
    updates: dict[str, Tensor] = {}

    if init.altitude_m is not None:
        position = truth.p.clone()
        position[:, 2] = -float(init.altitude_m)
        updates["p"] = position

    if init.speed_m_s is not None or init.flight_path_deg is not None:
        if init.speed_m_s is None:
            speed = truth.v.norm(dim=-1)
        else:
            speed = torch.full(
                (n,), float(init.speed_m_s), device=device, dtype=dtype
            )
        gamma = (
            math.radians(float(init.flight_path_deg))
            if init.flight_path_deg is not None
            else -0.5 * math.pi
        )
        horizontal = speed * math.cos(gamma)
        vertical = -speed * math.sin(gamma)
        updates["v"] = torch.stack(
            (horizontal, torch.zeros_like(horizontal), vertical), dim=-1
        )

    if init.mode is not None:
        updates["mode"] = torch.full(
            (n,), int(init.mode), dtype=torch.int64, device=device
        )
        updates["t_phase"] = torch.zeros(n, device=device, dtype=dtype)

    if init.propellant_fraction is not None:
        nominal = float(vehicle.params.propellant_mass_kg)
        tank = torch.full(
            (n,), nominal * float(init.propellant_fraction), device=device, dtype=dtype
        )
        mass_scale = params["mass_scale"]
        # Mirror the nominal path: the propellant load is scaled by the mass
        # draw (capped at the tank) while total mass scales from the same draw,
        # so the implied dry mass stays consistent across dispersions.
        updates["m_prop"] = (tank * mass_scale).clamp(0.0, nominal)
        updates["m"] = vehicle.mass(tank) * mass_scale

    applied = replace(truth, **updates)
    synced = dict(params)
    synced["initial_position_m"] = applied.p
    synced["initial_velocity_m_s"] = applied.v
    return applied, synced


@dataclass
class EpisodeInit:
    """Initial condition for one batched episode.

    ``truth`` is the plant state at reset (on the pad, upright, full tank, mode
    ``PRELAUNCH``).  ``params`` maps each sampled dispersion to an ``[N]``
    tensor (``[N, 3]`` for the initial position / velocity); index a row and
    feed it to :meth:`~solitire.env.types.EpisodeParams.from_dict` to recover a
    single environment's typed view.  ``seeds`` is the resolved per-environment
    integer seed actually used for the draws, so a caller can reproduce one row
    later without re-resolving (and re-consuming) the original key.
    """

    truth: TruthState
    params: dict[str, Tensor]
    seeds: Tensor | None = None

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.truth.n

    def __len__(self) -> int:
        return self.n

    def index(self, idx: Any) -> EpisodeInit:
        """Select a sub-batch of environments across truth, params and seeds."""
        return EpisodeInit(
            truth=self.truth.index(idx),
            params={name: value[idx] for name, value in self.params.items()},
            seeds=None if self.seeds is None else self.seeds[idx],
        )

    def to(self, device: str | torch.device) -> EpisodeInit:
        """Return a copy with truth, params and seeds moved to ``device``."""
        return EpisodeInit(
            truth=self.truth.to(device),
            params={name: value.to(device) for name, value in self.params.items()},
            seeds=None if self.seeds is None else self.seeds.to(device),
        )


def sample_dispersions(
    n: int,
    key: object = None,
    cfg: Any = None,
    *,
    vehicle: VehicleModel | None = None,
    init: InitialCondition | None = None,
) -> EpisodeInit:
    """Sample ``n`` dispersed initial conditions and vehicle parameters.

    Parameters
    ----------
    n:
        Batch size.
    key:
        PRNG key: ``None`` (configured seed), an ``int``, a per-environment seed
        tensor, or a :class:`torch.Generator`.  Identical keys reproduce
        identical draws.
    cfg:
        An :class:`~solitire.config.AppConfig`, ``EnvConfig``,
        ``DispersionConfig`` or ``VehicleConfig``.  Ranges come from the
        dispersion section (neutral when there is none), geometry/mass from the
        vehicle section, and the device/seed from the environment section.
        A config without vehicle mass properties is rejected unless ``vehicle``
        is supplied.
    vehicle:
        Optional pre-built :class:`VehicleModel`; it then owns geometry, mass,
        device and dtype.  Otherwise one is built from the resolved vehicle
        config.
    init:
        Optional :class:`~solitire.env.types.InitialCondition` that overrides
        the pad start (altitude, speed, flight path, mode, propellant and
        engine count).  ``None`` reproduces the nominal pad start exactly.

    Notes
    -----
    Every percentage range is symmetric (``±pct``) and drawn uniformly, wind
    speed is uniform in ``[0, wind_max_m_s]`` with a uniform direction and a
    gust amplitude up to half the mean speed, and the initial position / velocity
    offsets are zero-mean Gaussians with the configured standard deviation.

    ``mass_scale`` is a uniform multiplier on the initial *total* mass.  The
    propellant load is scaled with it but capped at the nominal tank capacity,
    so a positive mass draw behaves like extra dry mass rather than an overfill
    (inertia is a function of ``m_prop`` and the vehicle's mass table clamps at
    full tank anyway).

    Sensor and actuator faults come from the environment's
    :class:`~solitire.config.FaultConfig` section and are returned alongside
    the dispersions (``imu_*``, ``gps_*``, ``baro_*``, ``altimeter_*`` and
    ``actuator_*`` entries).  They land in ``EpisodeParams.extra`` when a row is
    rebuilt with :meth:`~solitire.env.types.EpisodeParams.from_dict`.  With a
    neutral fault section every entry is a no-op (zero offset, unit gain).
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")

    disp = _resolve_dispersions(cfg)
    _validate_dispersions(disp)
    faults = _resolve_faults(cfg)
    _validate_faults(faults)
    vehicle_cfg = _resolve_vehicle_config(cfg)

    if vehicle is not None:
        # A supplied model is the source of truth for device, dtype and geometry.
        reference = vehicle.params.mass_fraction
        device, dtype = reference.device, reference.dtype
    else:
        device = _resolve_device(cfg)
        dtype = torch.get_default_dtype()
        vehicle = VehicleModel.from_config(
            vehicle_cfg,
            scale_height_m=_resolve_scale_height(cfg),
            device=device,
            dtype=dtype,
        )

    if vehicle.params.dry_mass_kg <= 0.0 and vehicle.params.propellant_mass_kg <= 0.0:
        raise ValueError(
            "no vehicle mass properties: pass a VehicleModel or a config with a "
            "populated vehicle section"
        )

    seeds = _resolve_seeds(key, n, device, _resolve_seed(cfg))


    mass_scale = 1.0 + _symmetric(seeds, _MASS, disp.mass_fraction_pct / 100.0, dtype)
    thrust_scale = 1.0 + _symmetric(seeds, _THRUST, disp.thrust_pct / 100.0, dtype)
    isp_scale = 1.0 + _symmetric(seeds, _ISP, disp.isp_pct / 100.0, dtype)
    aero_scale = 1.0 + _symmetric(seeds, _AERO, disp.aero_pct / 100.0, dtype)
    gimbal_misalignment_deg = _symmetric(seeds, _GIMBAL, disp.gimbal_misalignment_deg, dtype)

    wind_speed = _uniform(seeds, _WIND_SPEED, dtype) * float(disp.wind_max_m_s)
    wind_direction_deg = _uniform(seeds, _WIND_DIR, dtype) * 360.0
    gust_intensity = _uniform(seeds, _WIND_GUST, dtype) * _GUST_FRACTION * wind_speed

    imu_gyro_bias = _symmetric_axes(
        seeds, _IMU_GYRO_BIAS, faults.imu_gyro_bias_rad_s, dtype, 3
    )
    imu_accel_bias = _symmetric_axes(
        seeds, _IMU_ACCEL_BIAS, faults.imu_accel_bias_m_s2, dtype, 3
    )
    imu_gyro_scale = 1.0 + _symmetric_axes(
        seeds, _IMU_GYRO_SCALE, faults.imu_gyro_scale, dtype, 3
    )
    imu_accel_scale = 1.0 + _symmetric_axes(
        seeds, _IMU_ACCEL_SCALE, faults.imu_accel_scale, dtype, 3
    )
    gps_latency = _uniform(seeds, _GPS_LATENCY, dtype) * float(faults.gps_latency_s)
    gps_dropout = _uniform(seeds, _GPS_DROPOUT, dtype) * float(faults.gps_dropout_prob)
    baro_drift = _symmetric(seeds, _BARO_DRIFT, faults.baro_drift_m_s, dtype)
    altimeter_noise = _uniform(seeds, _ALTIMETER_NOISE, dtype) * float(
        faults.altimeter_noise_std_m
    )
    actuator_throttle_bias = _symmetric(
        seeds, _ACT_THROTTLE_BIAS, faults.actuator_throttle_bias, dtype
    )
    actuator_throttle_scale = 1.0 + _symmetric(
        seeds, _ACT_THROTTLE_SCALE, faults.actuator_throttle_scale, dtype
    )
    actuator_gimbal_bias = _symmetric_axes(
        seeds, _ACT_GIMBAL_BIAS, faults.actuator_gimbal_bias_rad, dtype, 2
    )
    actuator_gimbal_scale = 1.0 + _symmetric_axes(
        seeds, _ACT_GIMBAL_SCALE, faults.actuator_gimbal_scale, dtype, 2
    )
    actuator_fin_scale = 1.0 + _symmetric_axes(
        seeds, _ACT_FIN_SCALE, faults.actuator_fin_scale, dtype, 2
    )


    pos_std = float(disp.initial_position_std_m)
    vel_std = float(disp.initial_velocity_std_m_s)
    position = torch.stack(
        (
            _normal(seeds, _POS_X, dtype) * pos_std,
            _normal(seeds, _POS_Y, dtype) * pos_std,
            _normal(seeds, _POS_Z, dtype) * pos_std,
        ),
        dim=-1,
    )
    # TruthState.p is the centre of mass, so an upright booster resting on its
    # tail sits half a body length above the pad (NED z is down -> negative z).
    position[:, 2] -= 0.5 * float(vehicle.params.length_m)
    velocity = torch.stack(
        (
            _normal(seeds, _VEL_X, dtype) * vel_std,
            _normal(seeds, _VEL_Y, dtype) * vel_std,
            _normal(seeds, _VEL_Z, dtype) * vel_std,
        ),
        dim=-1,
    )

    nominal_propellant = float(vehicle.params.propellant_mass_kg)
    propellant = torch.as_tensor(nominal_propellant, device=device, dtype=dtype).expand(n)
    m_prop = (propellant * mass_scale).clamp(0.0, nominal_propellant)
    mass = vehicle.mass(propellant) * mass_scale

    zero = torch.zeros(n, device=device, dtype=dtype)
    pitch = torch.full((n,), _UPRIGHT_PITCH, device=device, dtype=dtype)
    q = normalize(from_euler(zero, pitch, zero))

    truth = replace(
        zeros_state(n, device=device, dtype=dtype),
        p=position,
        v=velocity,
        q=q,
        m=mass,
        m_prop=m_prop,
        mode=torch.full((n,), int(Mode.PRELAUNCH), dtype=torch.int64, device=device),
    )

    params = {
        "mass_scale": mass_scale,
        "thrust_scale": thrust_scale,
        "isp_scale": isp_scale,
        "aero_scale": aero_scale,
        "wind_speed_m_s": wind_speed,
        "wind_direction_deg": wind_direction_deg,
        "gust_intensity": gust_intensity,
        "gimbal_misalignment_deg": gimbal_misalignment_deg,
        "initial_position_m": position,
        "initial_velocity_m_s": velocity,
        "imu_gyro_bias_rad_s": imu_gyro_bias,
        "imu_accel_bias_m_s2": imu_accel_bias,
        "imu_gyro_scale": imu_gyro_scale,
        "imu_accel_scale": imu_accel_scale,
        "gps_latency_s": gps_latency,
        "gps_dropout_prob": gps_dropout,
        "baro_drift_m_s": baro_drift,
        "altimeter_noise_std_m": altimeter_noise,
        "actuator_throttle_bias": actuator_throttle_bias,
        "actuator_throttle_scale": actuator_throttle_scale,
        "actuator_gimbal_bias_rad": actuator_gimbal_bias,
        "actuator_gimbal_scale": actuator_gimbal_scale,
        "actuator_fin_scale": actuator_fin_scale,
    }
    if init is not None:
        truth, params = _apply_initial_condition(
            truth, params, init, vehicle, n, device, dtype
        )
    return EpisodeInit(truth=truth, params=params, seeds=seeds)


class DispersionSampler:
    """Stateful wrapper around :func:`sample_dispersions`.

    Parameters
    ----------
    cfg:
        Optional default configuration (``AppConfig`` / ``EnvConfig`` /
        ``DispersionConfig`` / ``VehicleConfig``).  A per-call ``cfg`` passed to
        :meth:`reset` overrides it.
    vehicle:
        Optional pre-built :class:`VehicleModel`; otherwise one is built from
        the resolved vehicle config on every reset.
    """

    def __init__(self, cfg: Any = None, *, vehicle: VehicleModel | None = None) -> None:
        self.cfg = cfg
        self.vehicle = vehicle
        self.last: EpisodeInit | None = None

    def reset(
        self,
        n: int,
        key: object = None,
        cfg: Any = None,
        *,
        init: InitialCondition | None = None,
    ) -> EpisodeInit:
        """Sample a fresh batch of ``n`` initial conditions.

        ``init`` optionally overrides the pad start with a curriculum
        condition (see :func:`sample_dispersions`).  Returns the
        :class:`EpisodeInit` and caches it on :attr:`last`.
        """
        resolved = self.cfg if cfg is None else cfg
        episode = sample_dispersions(
            n, key, resolved, vehicle=self.vehicle, init=init
        )
        self.last = episode
        return episode
