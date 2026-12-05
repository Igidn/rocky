from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from solitire.config import (
    AppConfig,
    DispersionConfig,
    EnvConfig,
    FaultConfig,
    VehicleConfig,
    load_config,
)
from solitire.control.inner_loop import ActuatorCommand
from solitire.env.booster_env import make_env
from solitire.env.dispersions import sample_dispersions
from solitire.env.types import EpisodeParams
from solitire.plant.state import zeros_state
from solitire.sensors.altimeter import AltimeterModel
from solitire.sensors.baro import BaroModel
from solitire.sensors.gps import GPSModel
from solitire.sensors.imu import IMUConfig, IMUModel

DRY_MASS = 1800.0
PROPELLANT = 18_000.0
LENGTH = 18.0

FAULT_NAMES = (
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
)


def _vehicle() -> VehicleConfig:
    return VehicleConfig(
        dry_mass_kg=DRY_MASS,
        propellant_mass_kg=PROPELLANT,
        length_m=LENGTH,
        diameter_m=2.2,
    )


def _nominal_dispersions() -> DispersionConfig:
    return DispersionConfig(
        mass_fraction_pct=0.0,
        thrust_pct=0.0,
        isp_pct=0.0,
        aero_pct=0.0,
        wind_max_m_s=0.0,
        gimbal_misalignment_deg=0.0,
        initial_position_std_m=0.0,
        initial_velocity_std_m_s=0.0,
    )


def _cfg(faults: FaultConfig | None = None, n_envs: int = 1) -> AppConfig:
    return AppConfig(
        vehicle=_vehicle(),
        env=EnvConfig(
            n_envs=n_envs,
            dispersions=_nominal_dispersions(),
            faults=faults or FaultConfig(),
        ),
    )


def _state(
    n: int,
    *,
    p=None,
    v=None,
    w=None,
    t=None,
    dtype=torch.float64,
):
    s = zeros_state(n, dtype=dtype)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype).expand(n, 3).clone()
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).expand(n, 3).clone()
    if w is not None:
        s.w = torch.as_tensor(w, dtype=dtype).expand(n, 3).clone()
    if t is not None:
        s.t = torch.as_tensor(t, dtype=dtype).expand(n).clone()
    return s


# -- configuration ------------------------------------------------------------


def test_fault_config_round_trips_through_the_loader() -> None:
    cfg = load_config(
        overrides={
            "env": {
                "faults": {
                    "imu_gyro_bias_rad_s": 0.01,
                    "gps_latency_s": 0.3,
                    "gps_dropout_prob": 0.25,
                    "baro_drift_m_s": 1.5,
                    "altimeter_noise_std_m": 2.0,
                    "actuator_throttle_scale": 0.1,
                }
            }
        }
    )
    faults = cfg.env.faults
    assert isinstance(faults, FaultConfig)
    assert faults.imu_gyro_bias_rad_s == pytest.approx(0.01)
    assert faults.gps_latency_s == pytest.approx(0.3)
    assert faults.gps_dropout_prob == pytest.approx(0.25)
    assert faults.baro_drift_m_s == pytest.approx(1.5)
    assert faults.altimeter_noise_std_m == pytest.approx(2.0)
    assert faults.actuator_throttle_scale == pytest.approx(0.1)


def test_default_fault_section_is_neutral() -> None:
    faults = EnvConfig().faults
    assert faults == FaultConfig()
    for name in (
        "imu_gyro_bias_rad_s",
        "gps_latency_s",
        "gps_dropout_prob",
        "baro_drift_m_s",
        "altimeter_noise_std_m",
        "actuator_throttle_bias",
    ):
        assert getattr(faults, name) == 0.0


def test_negative_fault_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="imu_gyro_bias_rad_s"):
        sample_dispersions(2, key=0, cfg=_cfg(FaultConfig(imu_gyro_bias_rad_s=-1.0)))


# -- sampling -----------------------------------------------------------------


def test_default_faults_sample_neutral_parameters() -> None:
    init = sample_dispersions(4, key=0, cfg=_cfg())
    p = init.params
    for name in (
        "imu_gyro_bias_rad_s",
        "imu_accel_bias_m_s2",
        "gps_latency_s",
        "gps_dropout_prob",
        "baro_drift_m_s",
        "altimeter_noise_std_m",
        "actuator_throttle_bias",
        "actuator_gimbal_bias_rad",
    ):
        assert torch.equal(p[name], torch.zeros_like(p[name])), name
    for name in (
        "imu_gyro_scale",
        "imu_accel_scale",
        "actuator_throttle_scale",
        "actuator_gimbal_scale",
        "actuator_fin_scale",
    ):
        assert torch.equal(p[name], torch.ones_like(p[name])), name


def test_fault_draws_respect_the_configured_bounds() -> None:
    faults = FaultConfig(
        imu_gyro_bias_rad_s=0.02,
        imu_accel_bias_m_s2=0.5,
        imu_gyro_scale=0.1,
        imu_accel_scale=0.2,
        gps_latency_s=0.5,
        gps_dropout_prob=0.4,
        baro_drift_m_s=2.0,
        altimeter_noise_std_m=3.0,
        actuator_throttle_bias=0.1,
        actuator_throttle_scale=0.2,
        actuator_gimbal_bias_rad=0.05,
        actuator_gimbal_scale=0.1,
        actuator_fin_scale=0.3,
    )
    p = sample_dispersions(64, key=123, cfg=_cfg(faults)).params

    assert (p["imu_gyro_bias_rad_s"].abs() <= 0.02).all()
    assert (p["imu_accel_bias_m_s2"].abs() <= 0.5).all()
    assert ((p["imu_gyro_scale"] - 1.0).abs() <= 0.1).all()
    assert ((p["imu_accel_scale"] - 1.0).abs() <= 0.2).all()
    assert ((p["gps_latency_s"] >= 0.0) & (p["gps_latency_s"] <= 0.5)).all()
    assert ((p["gps_dropout_prob"] >= 0.0) & (p["gps_dropout_prob"] <= 0.4)).all()
    assert (p["baro_drift_m_s"].abs() <= 2.0).all()
    assert ((p["altimeter_noise_std_m"] >= 0.0) & (p["altimeter_noise_std_m"] <= 3.0)).all()
    assert (p["actuator_throttle_bias"].abs() <= 0.1).all()
    assert ((p["actuator_throttle_scale"] - 1.0).abs() <= 0.2).all()
    assert (p["actuator_gimbal_bias_rad"].abs() <= 0.05).all()
    assert ((p["actuator_gimbal_scale"] - 1.0).abs() <= 0.1).all()
    assert ((p["actuator_fin_scale"] - 1.0).abs() <= 0.3).all()


def test_fault_draws_are_reproducible_under_a_fixed_key() -> None:
    faults = FaultConfig(
        imu_gyro_bias_rad_s=0.02,
        gps_latency_s=0.3,
        gps_dropout_prob=0.3,
        baro_drift_m_s=1.0,
        altimeter_noise_std_m=2.0,
        actuator_gimbal_bias_rad=0.05,
    )
    cfg = _cfg(faults)
    a = sample_dispersions(8, key=42, cfg=cfg)
    b = sample_dispersions(8, key=42, cfg=cfg)
    for name in FAULT_NAMES:
        assert torch.equal(a.params[name], b.params[name]), name


def test_fault_params_round_trip_through_episode_params() -> None:
    faults = FaultConfig(gps_dropout_prob=0.2, imu_accel_scale=0.1)
    init = sample_dispersions(2, key=9, cfg=_cfg(faults))
    row = {
        name: (tuple(value[0].tolist()) if value.ndim > 1 else float(value[0]))
        for name, value in init.params.items()
    }
    episode = EpisodeParams.from_dict(row)

    assert "gps_dropout_prob" in episode.extra
    assert "imu_accel_scale" in episode.extra
    assert set(episode.as_dict()) == set(init.params)
    assert episode.as_dict()["gps_dropout_prob"] == pytest.approx(row["gps_dropout_prob"])


# -- sensor consumption -------------------------------------------------------


def _neutral_faults(n: int) -> dict[str, torch.Tensor]:
    return sample_dispersions(n, key=0, cfg=_cfg()).params


def test_neutral_faults_leave_every_sensor_bit_identical() -> None:
    n = 3
    truth = _state(n, p=[1.0, -2.0, -100.0], v=[0.1, 0.2, 0.3], w=[0.4, -0.5, 0.6], t=0.0)
    key = torch.tensor([1.0, 2.0, 3.0])
    faults = _neutral_faults(n)

    for factory, fields in (
        (IMUModel, ("gyro", "accel")),
        (GPSModel, ("position", "velocity", "valid")),
        (BaroModel, ("altitude", "valid")),
        (AltimeterModel, ("altitude", "valid")),
    ):
        plain = factory()
        faulted = factory()
        faulted.reset(n, dtype=truth.p.dtype, faults=faults)
        for step in range(3):
            stepped = replace(truth, t=truth.t + step * 0.02)
            a = plain.sample(stepped, key)
            b = faulted.sample(stepped, key)
            for name in fields:
                assert torch.equal(getattr(a, name), getattr(b, name)), (factory, name)


def test_imu_bias_and_scale_faults_are_applied_per_axis() -> None:
    imu = IMUModel()
    imu.reset(
        1,
        faults={
            "imu_gyro_scale": torch.tensor([[2.0, 2.0, 2.0]]),
            "imu_gyro_bias_rad_s": torch.tensor([[1.0, 2.0, 3.0]]),
        },
    )
    reading = imu.sample(_state(1, w=[1.0, 1.0, 1.0]))
    assert torch.allclose(reading.gyro[0], torch.tensor([3.0, 4.0, 5.0], dtype=torch.float64))


def test_imu_fault_is_reproducible_for_a_fixed_key() -> None:
    faults = {
        "imu_accel_bias_m_s2": torch.tensor([[0.1, -0.2, 0.3]]),
        "imu_accel_scale": torch.tensor([[1.1, 0.9, 1.2]]),
    }
    truth = _state(2, v=[0.0, 0.0, 0.0], t=0.0)
    a = IMUModel()
    b = IMUModel()
    a.reset(2, faults=faults)
    b.reset(2, faults=faults)
    ra = a.sample(truth, torch.tensor([4.0, 5.0]))
    rb = b.sample(truth, torch.tensor([4.0, 5.0]))
    assert torch.equal(ra.accel, rb.accel)


def test_gps_dropout_fault_flags_invalid_fixes() -> None:
    gps = GPSModel()
    gps.reset(2, faults={"gps_dropout_prob": torch.tensor([1.0, 0.0])})
    reading = gps.sample(_state(2, p=[0.0, 0.0, -10.0]), torch.tensor([1.0, 2.0]))
    assert not bool(reading.valid[0])
    assert bool(reading.valid[1])


def test_gps_latency_reports_an_older_fix() -> None:
    gps = GPSModel()
    gps.reset(1, faults={"gps_latency_s": torch.tensor([0.25])})
    key = torch.tensor([7.0])
    for t in (0.0, 0.25, 0.5, 0.75):
        truth = _state(1, p=[t, 0.0, 0.0], v=[1.0, 0.0, 0.0], t=t)
        reading = gps.sample(truth, key)
        expected = max(t - 0.25, 0.0)
        assert reading.position[0, 0] == pytest.approx(expected)


def test_gps_latency_is_reproducible_for_a_fixed_key() -> None:
    faults = {"gps_latency_s": torch.tensor([0.2])}
    truth = _state(1, p=[5.0, 0.0, 0.0], t=0.5)
    a = GPSModel()
    b = GPSModel()
    a.reset(1, faults=faults)
    b.reset(1, faults=faults)
    assert torch.equal(a.sample(truth, 3.0).position, b.sample(truth, 3.0).position)


def test_baro_drift_fault_follows_its_sign() -> None:
    truth = _state(1, p=[0.0, 0.0, -100.0], t=10.0)
    positive = BaroModel()
    positive.reset(1, faults={"baro_drift_m_s": torch.tensor([2.0])})
    negative = BaroModel()
    negative.reset(1, faults={"baro_drift_m_s": torch.tensor([-2.0])})
    assert positive.sample(truth).altitude[0] == pytest.approx(120.0)
    assert negative.sample(truth).altitude[0] == pytest.approx(80.0)


def test_altimeter_noise_fault_scales_the_noise() -> None:
    truth = _state(4, p=[0.0, 0.0, -50.0])
    key = torch.arange(4, dtype=torch.float64)
    base = AltimeterModel()
    base.reset(4, faults={"altimeter_noise_std_m": torch.tensor(1.0)})
    doubled = AltimeterModel()
    doubled.reset(4, faults={"altimeter_noise_std_m": torch.tensor(2.0)})

    r1 = base.sample(truth, key).altitude
    r2 = doubled.sample(truth, key).altitude
    # NED z is down, so the true height above the origin is +50 m.
    assert torch.allclose(r2 - 50.0, 2.0 * (r1 - 50.0))


def test_actuator_faults_transform_the_command() -> None:
    env = make_env(_cfg(n_envs=2))
    env.reset(0)
    env._actuator_faults_active = True
    env._params.update(
        {
            "actuator_throttle_bias": torch.tensor([0.1, -0.2]),
            "actuator_throttle_scale": torch.tensor([0.5, 2.0]),
            "actuator_gimbal_bias_rad": torch.tensor([[0.01, -0.01], [0.02, 0.0]]),
            "actuator_gimbal_scale": torch.tensor([[1.0, 2.0], [0.5, 1.0]]),
            "actuator_fin_scale": torch.tensor([[2.0, 1.0], [1.0, 0.5]]),
        }
    )
    cmd = ActuatorCommand(
        throttle=torch.tensor([0.5, 0.5]),
        gimbal=torch.tensor([[0.1, 0.2], [0.2, 0.4]]),
        fin=torch.tensor([[0.1, 0.2], [0.2, 0.4]]),
    )
    out = env._apply_actuator_faults(cmd)

    assert torch.allclose(out.throttle, torch.tensor([0.35, 0.8]))
    assert torch.allclose(out.gimbal, torch.tensor([[0.11, 0.39], [0.12, 0.4]]))
    assert torch.allclose(out.fin, torch.tensor([[0.2, 0.2], [0.2, 0.2]]))


def test_default_actuator_faults_are_a_no_op() -> None:
    env = make_env(_cfg(n_envs=2))
    env.reset(0)
    cmd = ActuatorCommand(
        throttle=torch.tensor([0.2, 0.7]),
        gimbal=torch.tensor([[0.1, -0.2], [0.3, 0.4]]),
        fin=torch.tensor([[0.05, -0.05], [0.1, 0.2]]),
    )
    out = env._apply_actuator_faults(cmd)
    assert out is cmd


def test_imu_fault_does_not_discard_the_configured_gyro_error() -> None:
    cfg = IMUConfig(
        gyro_bias_rad_s=[1.0, 1.0, 1.0],
        gyro_scale=[2.0, 2.0, 2.0],
    )
    imu = IMUModel(cfg)
    # Only an accelerometer fault is configured; the gyro must keep using cfg.
    imu.reset(1, faults={"imu_accel_bias_m_s2": torch.tensor([[1.0, 1.0, 1.0]])})
    reading = imu.sample(_state(1, w=[1.0, 1.0, 1.0]))
    assert torch.allclose(reading.gyro[0], torch.tensor([3.0, 3.0, 3.0], dtype=torch.float64))


def test_gps_latency_without_an_explicit_batch_still_samples() -> None:
    gps = GPSModel()
    gps.reset(faults={"gps_latency_s": torch.tensor([0.25])})
    truth = _state(2, p=[1.0, 0.0, 0.0], t=0.5)
    reading = gps.sample(truth, torch.tensor([1.0, 2.0]))
    assert reading.position.shape == (2, 3)

