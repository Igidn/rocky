from __future__ import annotations

import math

import pytest
import torch

from solitire.config import AtmosphereConfig, WindConfig, load_config, validate_config
from solitire.plant.atmosphere import (
    TROPOPAUSE_M,
    AirState,
    Atmosphere,
    WindField,
    isa,
)

RTOL = 1e-9


@pytest.fixture
def atm_cfg() -> AtmosphereConfig:
    return load_config().aero.atmosphere


@pytest.fixture
def wind_cfg() -> WindConfig:
    return load_config().aero.wind


@pytest.fixture
def atm(atm_cfg: AtmosphereConfig) -> Atmosphere:
    return Atmosphere.from_config(atm_cfg)


# -- config -------------------------------------------------------------------


def test_aero_config_loads_and_validates() -> None:
    cfg = load_config()
    validate_config(cfg)  # must accept the shipped aero.json
    assert cfg.aero.atmosphere.sea_level_pressure_pa > 0.0
    assert cfg.aero.wind.mean_speed_m_s >= 0.0


# -- ISA sea level ------------------------------------------------------------


def test_sea_level_matches_standard(atm: Atmosphere) -> None:
    air = atm(torch.tensor([0.0], dtype=torch.float64))
    assert isinstance(air, AirState)
    assert air.rho.item() == pytest.approx(1.2250, abs=1e-4)
    assert air.pressure.item() == pytest.approx(101325.0, rel=1e-9)
    assert air.temperature.item() == pytest.approx(288.15, rel=1e-9)
    assert air.sound_speed.item() == pytest.approx(340.294, abs=1e-3)


def test_tropopause_temperature_and_pressure(atm: Atmosphere) -> None:
    air = atm(torch.tensor([TROPOPAUSE_M], dtype=torch.float64))
    assert air.temperature.item() == pytest.approx(216.65, abs=1e-6)
    # ISA pressure at 11 km is ~22632 Pa.
    assert air.pressure.item() == pytest.approx(22632.0, abs=0.5)


def test_temperature_isothermal_above_tropopause(atm: Atmosphere) -> None:
    alt = torch.tensor([TROPOPAUSE_M, 50_000.0, 100_000.0], dtype=torch.float64)
    temp = atm(alt).temperature
    assert torch.allclose(temp, torch.full_like(temp, temp[0]))


# -- monotonicity / clamping --------------------------------------------------


def test_density_and_pressure_decrease_with_altitude(atm: Atmosphere) -> None:
    alt = torch.linspace(0.0, 100_000.0, 21, dtype=torch.float64)
    air = atm(alt)
    assert (air.pressure.diff() < 0).all()
    assert (air.rho.diff() < 0).all()
    assert (air.temperature.diff() <= 0).all()


def test_altitude_clamped_to_range(atm: Atmosphere) -> None:
    # Below sea level clamps to sea level; above max clamps to max.
    low = atm(torch.tensor([-500.0], dtype=torch.float64))
    sea = atm(torch.tensor([0.0], dtype=torch.float64))
    assert low.rho.item() == pytest.approx(sea.rho.item())

    cfg = AtmosphereConfig(max_altitude_m=140_000.0)
    high = Atmosphere(cfg)(torch.tensor([500_000.0], dtype=torch.float64))
    top = Atmosphere(cfg)(torch.tensor([140_000.0], dtype=torch.float64))
    assert high.rho.item() == pytest.approx(top.rho.item())


# -- batching / dtype ---------------------------------------------------------


def test_batched_matches_scalar(atm: Atmosphere) -> None:
    alt = torch.tensor([0.0, 5_000.0, 11_000.0, 40_000.0], dtype=torch.float64)
    batched = atm(alt)
    for i in range(alt.numel()):
        single = atm(alt[i : i + 1])
        assert single.rho.item() == pytest.approx(batched.rho[i].item())
        assert single.sound_speed.item() == pytest.approx(batched.sound_speed[i].item())


def test_dtype_and_device_preserved(atm: Atmosphere) -> None:
    alt = torch.zeros(3, dtype=torch.float32)
    air = atm(alt)
    assert air.rho.dtype is torch.float32
    assert air.rho.device == alt.device
    assert air.n == 3 and len(air) == 3


def test_isa_convenience_matches_class(atm_cfg: AtmosphereConfig) -> None:
    alt = torch.tensor([0.0, 12_000.0, 30_000.0], dtype=torch.float64)
    via_fn = isa(alt, atm_cfg)
    via_cls = Atmosphere(atm_cfg)(alt)
    assert torch.allclose(via_fn.rho, via_cls.rho)
    assert torch.allclose(via_fn.sound_speed, via_cls.sound_speed)


def test_isa_accepts_array_like() -> None:
    air = isa([0.0, 1000.0], dtype=torch.float64)
    assert air.rho.shape == (2,)
    assert air.rho.dtype is torch.float64


def test_isothermal_when_lapse_disabled() -> None:
    cfg = AtmosphereConfig(temperature_lapse_k_m=0.0)
    air = Atmosphere(cfg)(torch.tensor([0.0, 30_000.0], dtype=torch.float64))
    assert air.temperature[0].item() == pytest.approx(air.temperature[1].item())
    expected = 101325.0 * math.exp(-9.80665 * 30_000.0 / (287.05287 * 288.15))
    assert air.pressure[1].item() == pytest.approx(expected, rel=1e-9)


# -- wind ---------------------------------------------------------------------


def test_wind_shape_and_determinism(wind_cfg: WindConfig) -> None:
    wf = WindField.from_config(wind_cfg)
    t = torch.zeros(4, dtype=torch.float64)
    alt = torch.tensor([0.0, 1000.0, 5000.0, 20000.0], dtype=torch.float64)
    key = torch.tensor([1, 2, 3, 4])
    w1 = wf.sample(t, alt, key)
    w2 = wf.sample(t, alt, key)
    assert w1.shape == (4, 3)
    assert torch.equal(w1, w2)  # pure function of (t, alt, key)


def test_wind_mean_direction_at_ground(wind_cfg: WindConfig) -> None:
    cfg = WindConfig(
        mean_speed_m_s=10.0,
        direction_deg=90.0,  # toward East (+y)
        gust_intensity=0.0,
        log_profile=False,
    )
    wf = WindField.from_config(cfg)
    w = wf.sample(torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), None)
    assert w[0, 0].item() == pytest.approx(0.0, abs=1e-9)  # no north
    assert w[0, 1].item() == pytest.approx(10.0)  # east
    assert w[0, 2].item() == pytest.approx(0.0)


def test_wind_log_profile_increases_with_altitude(wind_cfg: WindConfig) -> None:
    cfg = WindConfig(mean_speed_m_s=5.0, gust_intensity=0.0, log_profile=True)
    wf = WindField.from_config(cfg)
    alt = torch.tensor([0.0, 10_000.0], dtype=torch.float64)
    speed = wf.sample(torch.zeros(2, dtype=torch.float64), alt, None).norm(dim=-1)
    assert speed[1] > speed[0]


def test_wind_gusts_decay_with_altitude(wind_cfg: WindConfig) -> None:
    cfg = WindConfig(mean_speed_m_s=0.0, gust_intensity=3.0, log_profile=False)
    wf = WindField.from_config(cfg)
    t = torch.zeros(2, dtype=torch.float64)
    alt = torch.tensor([0.0, 20_000.0], dtype=torch.float64)
    key = torch.tensor([7, 7])
    w = wf.sample(t, alt, key)
    # Near the ground the gust is strong; high up it has decayed by exp(-10).
    assert w[0].norm().item() > 1.0
    assert w[1].norm().item() < 1e-3
    assert w[1].norm().item() < 1e-3 * w[0].norm().item()


def test_wind_different_keys_differ(wind_cfg: WindConfig) -> None:
    wf = WindField.from_config(wind_cfg)
    t = torch.zeros(2, dtype=torch.float64)
    alt = torch.zeros(2, dtype=torch.float64)
    a = wf.sample(t, alt, torch.tensor([1, 2]))
    b = wf.sample(t, alt, torch.tensor([3, 4]))
    assert not torch.allclose(a, b)


def test_wind_generator_key(wind_cfg: WindConfig) -> None:
    wf = WindField.from_config(wind_cfg)
    t = torch.zeros(3, dtype=torch.float64)
    alt = torch.zeros(3, dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    w = wf.sample(t, alt, gen)
    assert w.shape == (3, 3)


def test_wind_empty_batch(wind_cfg: WindConfig) -> None:
    wf = WindField.from_config(wind_cfg)
    w = wf.sample(torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64), None)
    assert w.shape == (0, 3)