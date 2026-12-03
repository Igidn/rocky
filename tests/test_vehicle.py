from __future__ import annotations

import math

import pytest
import torch

from solitire.config import MassPoint, VehicleConfig, load_config, validate_config
from solitire.plant.vehicle import G0, VehicleModel, VehicleParams


@pytest.fixture
def cfg() -> VehicleConfig:
    return load_config().vehicle


@pytest.fixture
def model(cfg: VehicleConfig) -> VehicleModel:
    return VehicleModel.from_config(cfg, dtype=torch.float64)


def _scalar_config(**overrides: float) -> VehicleConfig:
    base = dict(
        diameter_m=2.2,
        length_m=18.0,
        dry_mass_kg=1800.0,
        propellant_mass_kg=18000.0,
        thrust_sl_n=280_000.0,
        thrust_vac_n=320_000.0,
        isp_sl_s=250.0,
        isp_vac_s=285.0,
        min_throttle=0.5,
        max_throttle=1.0,
    )
    base.update(overrides)
    return VehicleConfig(**base)  # type: ignore[arg-type]

def test_config_loads_and_validates(cfg: VehicleConfig) -> None:
    assert cfg.name == "rtls_booster"
    assert cfg.mass_table and cfg.thrust_table
    # validate_config must accept the shipped file.
    validate_config(load_config())


def test_from_config_sorts_tables() -> None:
    cfg = _scalar_config()
    cfg.mass_table = [
        MassPoint(propellant_fraction=1.0, mass_kg=19800.0, ixx=1.0, iyy=2.0, izz=2.0),
        MassPoint(propellant_fraction=0.0, mass_kg=1800.0, ixx=3.0, iyy=4.0, izz=4.0),
    ]
    params = VehicleParams.from_config(cfg, dtype=torch.float64)
    assert params.mass_fraction.tolist() == [0.0, 1.0]
    assert params.mass_kg.tolist() == [1800.0, 19800.0]

def test_mass_table_interpolates(model: VehicleModel) -> None:
    m_prop = torch.tensor([0.0, 9000.0, 18000.0], dtype=torch.float64)
    mass = model.mass(m_prop)
    assert mass.shape == (3,)
    # Endpoints match the table; midpoint is the average of the 0.5 row.
    assert mass[0].item() == pytest.approx(1800.0)
    assert mass[2].item() == pytest.approx(19800.0)
    assert mass[1].item() == pytest.approx(10800.0)


def test_mass_clamps_out_of_range(model: VehicleModel) -> None:
    m_prop = torch.tensor([-500.0, 30000.0], dtype=torch.float64)
    mass = model.mass(m_prop)
    assert mass[0].item() == pytest.approx(1800.0)
    assert mass[1].item() == pytest.approx(19800.0)


def test_mass_fallback_without_table() -> None:
    model = VehicleModel.from_config(_scalar_config(), dtype=torch.float64)
    m_prop = torch.tensor([0.0, 4500.0, 18000.0], dtype=torch.float64)
    mass = model.mass(m_prop)
    assert mass.tolist() == pytest.approx([1800.0, 6300.0, 19800.0])

def test_inertia_shape_and_symmetry(model: VehicleModel) -> None:
    m_prop = torch.tensor([0.0, 9000.0, 18000.0], dtype=torch.float64)
    inertia = model.inertia(m_prop)
    assert inertia.shape == (3, 3, 3)
    # Symmetric and positive-definite diagonal.
    assert torch.allclose(inertia, inertia.transpose(-1, -2))
    diag = inertia.diagonal(dim1=-2, dim2=-1)
    assert (diag > 0).all()


def test_inertia_matches_table(model: VehicleModel) -> None:
    m_prop = torch.tensor([18000.0], dtype=torch.float64)
    inertia = model.inertia(m_prop)
    # Full-propellant row: ixx=11979, iyy=izz=540589.5.
    assert inertia[0, 0, 0].item() == pytest.approx(11979.0)
    assert inertia[0, 1, 1].item() == pytest.approx(540589.5)
    assert inertia[0, 2, 2].item() == pytest.approx(540589.5)


def test_inertia_fallback_is_uniform_cylinder() -> None:
    model = VehicleModel.from_config(_scalar_config(), dtype=torch.float64)
    m_prop = torch.tensor([18000.0], dtype=torch.float64)  # full mass 19800 kg
    inertia = model.inertia(m_prop)
    m, r, length = 19800.0, 1.1, 18.0
    ixx = 0.5 * m * r * r
    iyy = m * (3.0 * r * r + length * length) / 12.0
    assert inertia[0, 0, 0].item() == pytest.approx(ixx)
    assert inertia[0, 1, 1].item() == pytest.approx(iyy)

def test_thrust_endpoints(model: VehicleModel) -> None:
    alt = torch.tensor([0.0, 100_000.0], dtype=torch.float64)
    throttle = torch.ones(2, dtype=torch.float64)
    thrust = model.thrust(alt, throttle)
    assert thrust[0].item() == pytest.approx(280_000.0, rel=1e-6)
    assert thrust[1].item() == pytest.approx(320_000.0, rel=1e-3)


def test_thrust_scales_with_throttle(model: VehicleModel) -> None:
    alt = torch.zeros(1, dtype=torch.float64)
    full = model.thrust(alt, torch.tensor([1.0], dtype=torch.float64))
    half = model.thrust(alt, torch.tensor([0.5], dtype=torch.float64))
    assert half.item() == pytest.approx(0.5 * full.item())


def test_thrust_clamps_throttle(model: VehicleModel) -> None:
    alt = torch.zeros(1, dtype=torch.float64)
    over = model.thrust(alt, torch.tensor([2.0], dtype=torch.float64))
    full = model.thrust(alt, torch.tensor([1.0], dtype=torch.float64))
    assert over.item() == pytest.approx(full.item())


def test_isp_endpoints(model: VehicleModel) -> None:
    alt = torch.tensor([0.0, 100_000.0], dtype=torch.float64)
    isp = model.isp(alt)
    assert isp[0].item() == pytest.approx(250.0, rel=1e-6)
    assert isp[1].item() == pytest.approx(285.0, rel=1e-3)


def test_isp_monotonic_in_altitude(model: VehicleModel) -> None:
    alt = torch.linspace(0.0, 70_000.0, 9, dtype=torch.float64)
    isp = model.isp(alt)
    # Non-decreasing, and strictly increasing overall (SL -> near-vac).
    assert (isp.diff() >= 0).all()
    assert isp[-1] > isp[0]


def test_isp_fallback_matches_pressure_blend() -> None:
    model = VehicleModel.from_config(_scalar_config(), dtype=torch.float64)
    alt = torch.tensor([8500.0], dtype=torch.float64)  # one scale height
    # ratio = exp(-1); isp = 285 + (250-285)*exp(-1)
    expected = 285.0 + (250.0 - 285.0) * math.exp(-1.0)
    assert model.isp(alt)[0].item() == pytest.approx(expected)


def test_mdot_consistent_with_thrust_and_isp(model: VehicleModel) -> None:
    alt = torch.tensor([0.0, 30_000.0], dtype=torch.float64)
    throttle = torch.tensor([1.0, 0.7], dtype=torch.float64)
    mdot = model.mdot(alt, throttle)
    expected = model.thrust(alt, throttle) / (model.isp(alt) * G0)
    assert torch.allclose(mdot, expected)

def test_batched_matches_scalar(model: VehicleModel) -> None:
    m_prop = torch.tensor([3000.0, 9000.0, 15000.0], dtype=torch.float64)
    batched = model.mass(m_prop)
    for i in range(m_prop.numel()):
        single = model.mass(m_prop[i : i + 1])
        assert single.item() == pytest.approx(batched[i].item())


def test_empty_tables_produce_empty_tensors() -> None:
    params = VehicleParams.from_config(_scalar_config(), dtype=torch.float64)
    assert params.mass_fraction.numel() == 0
    assert params.thrust_altitude_m.numel() == 0
