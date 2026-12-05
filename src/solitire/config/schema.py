from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field

__all__ = [
    "AppConfig",
    "AeroConfig",
    "AtmosphereConfig",
    "BodyAeroConfig",
    "CdPoint",
    "BCConfig",
    "ContactConfig",
    "CurriculumConfig",
    "DispersionConfig",
    "DistillConfig",
    "EnvConfig",
    "EvalConfig",
    "FaultConfig",
    "GridFinConfig",
    "GridFinPoint",
    "MassPoint",
    "NormalizationStats",
    "ObsConfig",
    "PPOConfig",
    "PhaseWindow",
    "PolicyConfig",
    "RenderConfig",
    "KNOWN_PREDICATES",
    "RewardConfig",
    "RewardWeights",
    "TerminationConfig",
    "ThrustPoint",
    "TrainConfig",
    "VehicleConfig",
    "WindConfig",
]


def _is_dataclass_type(tp: object) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _convert(tp: object, value: object) -> object:
    """Convert ``value`` to the annotated type ``tp``.

    Unknown keys are dropped by :func:`build`, and nested dataclasses / lists /
    dicts are converted recursively.  ``None`` passes through untouched so
    optional sections can be omitted.
    """
    if value is None:
        return None

    origin = typing.get_origin(tp)

    # Optional[T] / T | None -> unwrap the non-None arm.
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _convert(args[0], value) if args else value

    if _is_dataclass_type(tp):
        return build(tp, value)  # type: ignore[arg-type]

    if origin is list:
        (inner,) = typing.get_args(tp) or (typing.Any,)
        return [_convert(inner, item) for item in value]  # type: ignore[union-attr]

    if origin is dict:
        args = typing.get_args(tp)
        if len(args) == 2:
            _, value_type = args
            return {k: _convert(value_type, v) for k, v in value.items()}  # type: ignore[union-attr]
        return dict(value)  # type: ignore[arg-type]

    if tp is float:
        return float(value)  # type: ignore[arg-type]
    if tp is int:
        return int(value)  # type: ignore[arg-type]
    if tp is bool:
        return bool(value)
    if tp is str:
        return str(value)
    return value


def build(cls: type, data: object):
    """Instantiate dataclass ``cls`` from a mapping, ignoring unknown keys."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"expected a mapping for {cls.__name__}, got {type(data).__name__}")

    hints = typing.get_type_hints(cls)
    kwargs: dict[str, object] = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            kwargs[f.name] = _convert(hints.get(f.name, f.type), data[f.name])
    return cls(**kwargs)

@dataclass
class MassPoint:
    """Mass-properties sample at a propellant fraction in [0, 1]."""

    propellant_fraction: float = 0.0
    mass_kg: float = 0.0
    ixx: float = 0.0
    iyy: float = 0.0
    izz: float = 0.0


@dataclass
class ThrustPoint:
    """Thrust sample at an altitude (metres)."""

    altitude_m: float = 0.0
    thrust_sl_n: float = 0.0
    thrust_vac_n: float = 0.0
    isp_s: float = 0.0


@dataclass
class VehicleConfig:
    """Reference RTLS booster (SPEC §5.9)."""

    name: str = "rtls_booster"
    diameter_m: float = 0.0
    length_m: float = 0.0
    dry_mass_kg: float = 0.0
    propellant_mass_kg: float = 0.0
    engines: int = 0

    thrust_sl_n: float = 0.0
    thrust_vac_n: float = 0.0
    isp_sl_s: float = 0.0
    isp_vac_s: float = 0.0
    min_throttle: float = 0.0
    max_throttle: float = 1.0
    throttle_spool_tau_s: float = 0.25
    thrust_misalignment_deg: float = 0.0

    gimbal_limit_rad: float = 0.0
    gimbal_slew_rad_s: float = 0.0
    gimbal_lag_tau_s: float = 0.05

    grid_fins: int = 0
    grid_fin_span_m: float = 0.0

    # Optional interpolation tables; empty means "use the scalar values above".
    mass_table: list[MassPoint] = field(default_factory=list)
    thrust_table: list[ThrustPoint] = field(default_factory=list)

@dataclass
class AtmosphereConfig:
    """ISA-style atmosphere parameters."""

    sea_level_pressure_pa: float = 101325.0
    sea_level_temp_k: float = 288.15
    temperature_lapse_k_m: float = 0.0065
    gravity_m_s2: float = 9.80665
    gas_constant: float = 287.05287
    gamma: float = 1.4
    scale_height_m: float = 8500.0
    max_altitude_m: float = 140_000.0


@dataclass
class WindConfig:
    """Mean wind profile plus Dryden-style gusts."""

    mean_speed_m_s: float = 0.0
    direction_deg: float = 0.0
    gust_intensity: float = 0.0
    gust_scale_height_m: float = 2000.0
    dryden_wavelength_m: float = 200.0
    max_altitude_m: float = 20_000.0
    log_profile: bool = True
    seed: int = 0


@dataclass
class CdPoint:
    """Body drag coefficient sample."""

    mach: float = 0.0
    alpha_deg: float = 0.0
    beta_deg: float = 0.0
    cd: float = 0.0


@dataclass
class BodyAeroConfig:
    """Body aerodynamics: tabulated Cd(Mach, alpha, beta) plus base drag."""

    reference_area_m2: float = 0.0
    base_drag_cd: float = 0.0
    cp_offset_m: float = 0.0
    cd_table: list[CdPoint] = field(default_factory=list)


@dataclass
class GridFinPoint:
    """Grid-fin lift/drag sample."""

    mach: float = 0.0
    deflection_deg: float = 0.0
    cl: float = 0.0
    cd: float = 0.0


@dataclass
class GridFinConfig:
    """Grid-fin geometry and authority tables.

    Geometry fields (``mount_x_m``, ``body_radius_m``, ``azimuth_offset_deg``)
    locate the fins relative to the centre of gravity so the model can turn the
    tabulated normal force into a body-frame moment.  They default to ``0.0`` /
    ``45.0`` so a bare config stays valid; the shipped ``aero.json`` sets the
    reference-vehicle values.
    """

    count: int = 0
    span_m: float = 0.0
    chord_m: float = 0.0
    area_m2: float = 0.0
    max_deflection_rad: float = 0.0
    hinge_torque_nm: float = 0.0
    # Axial CG -> fin centre-of-pressure distance along body +X (m).
    mount_x_m: float = 0.0
    # Body radius at the fin root (m); fin CP sits at body_radius + span/2.
    body_radius_m: float = 0.0
    # Clocking of the first fin about body +X, degrees (45 -> X-pattern).
    azimuth_offset_deg: float = 45.0
    cl_table: list[GridFinPoint] = field(default_factory=list)
    cd_table: list[GridFinPoint] = field(default_factory=list)


@dataclass
class AeroConfig:
    atmosphere: AtmosphereConfig = field(default_factory=AtmosphereConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    body: BodyAeroConfig = field(default_factory=BodyAeroConfig)
    grid_fin: GridFinConfig = field(default_factory=GridFinConfig)

#: Predicate names understood by :class:`~solitire.env.phase.PhaseMachine`.
#: A mode's schedule exit fires when its predicate holds (see SPEC §5.6); the
#: time window is only the *legal envelope* for the learned triggers.
KNOWN_PREDICATES = frozenset(
    {
        "liftoff",
        "speed_at_least",
        "speed_at_most",
        "downrange_at_most",
        "altitude_at_most",
        "touchdown",
    }
)


@dataclass
class PhaseWindow:
    """Legal time window + schedule-exit predicate for a mode (SPEC §5.6).

    ``min_time_s`` / ``max_time_s`` bound the *learned* triggers for the mode
    (the legal envelope; ``t_phase`` is seconds since the mode was entered).
    ``predicate`` / ``target`` define the *state* condition that drives the
    schedule transition out of the mode -- e.g. MECO when inertial speed
    reaches ``target``.  ``predicate is None`` means the mode has no
    schedule exit (learned triggers only, or terminal).

    A ``target`` of ``None`` means the numeric threshold has not been decided
    yet: the predicate is well-defined but *never fires*, so
    nothing can train against a placeholder value.  Predicates that need no
    threshold (``liftoff``, ``touchdown``) ignore ``target``.
    """

    mode: int = 0
    min_time_s: float = 0.0
    max_time_s: float = 600.0
    predicate: str | None = None
    target: float | None = None


@dataclass
class TerminationConfig:
    """Episode-end thresholds (SPEC §5.5, §5.8)."""

    max_tilt_deg: float = 15.0
    max_impact_speed_m_s: float = 5.0
    max_impact_horizontal_speed_m_s: float = 2.0
    min_propellant_fraction: float = 0.0
    max_episode_time_s: float = 600.0
    max_altitude_m: float = 200_000.0


@dataclass
class DispersionConfig:
    """Domain randomization ranges (SPEC §8.4)."""

    mass_fraction_pct: float = 5.0
    thrust_pct: float = 5.0
    isp_pct: float = 3.0
    aero_pct: float = 15.0
    wind_max_m_s: float = 20.0
    gimbal_misalignment_deg: float = 0.5
    initial_position_std_m: float = 0.0
    initial_velocity_std_m_s: float = 0.0


@dataclass
class FaultConfig:
    """Per-episode sensor and actuator fault ranges.

    Every field is a half-width (or an upper bound for the non-negative
    quantities).  A value of ``0.0`` disables that fault, so an all-default
    :class:`FaultConfig` reproduces the fault-free vehicle exactly.  The
    dispersion sampler draws one value per environment; biases, scale errors
    and drift are symmetric about their nominal value, while latency,
    dropout probabilities and noise levels are uniform in ``[0, bound]``.
    """

    # IMU: constant per-axis bias and multiplicative scale error.
    imu_gyro_bias_rad_s: float = 0.0
    imu_accel_bias_m_s2: float = 0.0
    imu_gyro_scale: float = 0.0
    imu_accel_scale: float = 0.0
    # GPS: age of the reported fix and probability of an invalid fix.
    gps_latency_s: float = 0.0
    gps_dropout_prob: float = 0.0
    # Barometer: slow linear altitude drift.
    baro_drift_m_s: float = 0.0
    # Radar altimeter: additional white-noise standard deviation.
    altimeter_noise_std_m: float = 0.0
    # Actuators: throttle offset/gain, gimbal offset/gain and fin gain.
    actuator_throttle_bias: float = 0.0
    actuator_throttle_scale: float = 0.0
    actuator_gimbal_bias_rad: float = 0.0
    actuator_gimbal_scale: float = 0.0
    actuator_fin_scale: float = 0.0


@dataclass
class NormalizationStats:
    """Frozen observation normalization statistics (SPEC §7.1)."""

    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)


@dataclass
class ObsConfig:
    dim: int = 80
    norm: NormalizationStats = field(default_factory=NormalizationStats)


@dataclass
class ContactConfig:
    """Ground-contact / landing-leg parameters.

    Geometry that duplicates the vehicle (``length_m``, ``body_radius_m``) is
    *not* stored here -- :class:`~solitire.plant.contact.ContactModel` reads it
    from :class:`VehicleConfig` so there is a single source of truth.  This
    section only holds contact-specific tuning: leg layout, penalty spring /
    damper constants, the crush stroke, friction, and the (optional) moving-deck
    motion of a drone ship.
    """

    num_legs: int = 4
    azimuth_offset_deg: float = 45.0
    # Radial foot extension beyond the body radius at full deployment (m).
    leg_span_m: float = 1.5
    # Extra aft (-body X) foot offset at full deployment (m).
    leg_drop_m: float = 0.5
    # Penalty contact spring in the crush region (N/m) and the much stiffer
    # bottom-out spring once the crush stroke is consumed (N/m).
    stiffness_n_m: float = 2.0e5
    bottomout_stiffness_n_m: float = 2.0e6
    # Viscous damping along the contact normal (N s/m).
    damping_n_s_m: float = 2.0e4
    # Crushable leg stroke before the leg bottoms out (m).
    crush_stroke_m: float = 0.4
    # Coulomb friction coefficient at the foot.
    friction_mu: float = 0.8
    # NED z of the flat pad surface (m); 0 == pad at the NED origin.
    ground_altitude_m: float = 0.0
    # "Stable touchdown" predicate thresholds (distinct from crash limits).
    landed_speed_m_s: float = 0.5
    landed_tilt_deg: float = 10.0
    # Optional drone-ship deck motion (disabled by default -> flat pad).
    deck_enabled: bool = False
    deck_roll_amp_deg: float = 0.0
    deck_pitch_amp_deg: float = 0.0
    deck_heave_amp_m: float = 0.0
    deck_period_s: float = 10.0


@dataclass
class EnvConfig:
    """Batched environment configuration."""

    n_envs: int = 1
    dt: float = 0.005
    policy_dt: float = 0.02
    substeps: int = 4
    max_episode_time_s: float = 600.0
    seed: int = 0
    device: str = "cpu"

    legal_windows: list[PhaseWindow] = field(default_factory=list)
    termination: TerminationConfig = field(default_factory=TerminationConfig)
    dispersions: DispersionConfig = field(default_factory=DispersionConfig)
    faults: FaultConfig = field(default_factory=FaultConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)
    contact: ContactConfig = field(default_factory=ContactConfig)

@dataclass
class RewardWeights:
    """Per-step reward weights (SPEC §7.4)."""

    position: float = 0.0
    velocity: float = 0.0
    attitude: float = 0.0
    rate: float = 0.0
    throttle: float = 0.0
    action_rate: float = 0.0


@dataclass
class RewardConfig:
    """Reward configuration, loaded from JSON."""

    weights: RewardWeights = field(default_factory=RewardWeights)
    terminal_bonus: float = 0.0
    crash_penalty: float = 0.0
    potential_shaping: bool = True
    discount: float = 0.99
    # Optional per-mode overrides keyed by Mode integer (as a string in JSON).
    mode_weights: dict[str, RewardWeights] = field(default_factory=dict)


@dataclass
class PolicyConfig:
    """Sequence-policy trunk and heads.

    ``trunk`` selects the memory mechanism (``mlp``, ``gru``, ``mamba`` or
    ``transformer``); ``context_window`` is the truncated-BPTT horizon and
    ``trigger_hz`` the rate of the discrete event-trigger head.
    """

    trunk: str = "gru"
    hidden_size: int = 128
    num_layers: int = 2
    context_window: int = 256
    trigger_hz: float = 5.0
    dropout: float = 0.0
    obs_dim: int = 80
    action_dim: int = 5
    mode_dim: int = 8


@dataclass
class PPOConfig:
    """PPO fine-tuning hyper-parameters."""

    learning_rate: float = 3.0e-4
    learning_rate_end: float = 1.0e-4
    clip: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    epochs: int = 10
    minibatch_size: int = 256
    rollout_steps: int = 512
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    kl_coef: float = 0.1
    target_kl: float = 0.02


@dataclass
class BCConfig:
    """Behaviour-cloning warm start on the expert library."""

    learning_rate: float = 3.0e-4
    epochs: int = 10
    batch_size: int = 256
    weight_decay: float = 1.0e-4
    kl_coef: float = 0.1


@dataclass
class DistillConfig:
    """Privileged-teacher to student distillation."""

    learning_rate: float = 1.0e-4
    epochs: int = 10
    batch_size: int = 256
    temperature: float = 1.0
    kl_weight: float = 1.0


@dataclass
class CurriculumConfig:
    """Curriculum stages and advancement rule."""

    stages: list[str] = field(default_factory=lambda: ["C0", "C1", "C2", "C3", "C4", "C5"])
    success_threshold: float = 0.9
    eval_episodes: int = 200
    min_steps_per_stage: int = 10_000


@dataclass
class EvalConfig:
    """Monte-Carlo evaluation settings and success gates."""

    episodes: int = 1000
    seeds: int = 3
    deterministic: bool = True
    max_vertical_speed_m_s: float = 2.0
    max_horizontal_speed_m_s: float = 1.0
    max_position_error_m: float = 5.0
    max_tilt_deg: float = 5.0


@dataclass
class RenderConfig:
    """Log-to-video rendering settings."""

    fps: int = 60
    resolution: list[int] = field(default_factory=lambda: [1920, 1080])
    output_dir: str = "outputs/render"
    camera: str = "chase"
    motion_blur: bool = True
    format: str = "mp4"


@dataclass
class TrainConfig:
    """Training, evaluation and rendering configuration."""

    seed: int = 0
    device: str = "cpu"
    total_steps: int = 1_000_000
    checkpoint_interval: int = 10_000
    output_dir: str = "outputs/train"

    policy: PolicyConfig = field(default_factory=PolicyConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    bc: BCConfig = field(default_factory=BCConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    render: RenderConfig = field(default_factory=RenderConfig)


@dataclass
class AppConfig:
    """Top-level configuration bundle returned by :func:`load_config`."""

    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    aero: AeroConfig = field(default_factory=AeroConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
