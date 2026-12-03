from __future__ import annotations

import math

import pytest
import torch

from solitire.config import BodyAeroConfig, CdPoint, load_config, validate_config
from solitire.plant.aero import AeroCoefficients, AeroModel
from solitire.plant.atmosphere import isa
from solitire.plant.state import zeros_state


@pytest.fixture
def body_cfg() -> BodyAeroConfig:
    return load_config().aero.body


@pytest.fixture
def aero(body_cfg: BodyAeroConfig) -> AeroModel:
    return AeroModel.from_config(body_cfg, dtype=torch.float64)


def _state(n: int = 1, *, v=None, q=None, dtype: torch.dtype = torch.float64):
    s = zeros_state(n, dtype=dtype)
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).reshape(n, 3)
    if q is not None:
        s.q = torch.as_tensor(q, dtype=dtype).reshape(n, 4)
    return s

def test_config_loads_and_validates() -> None:
    cfg = load_config()
    validate_config(cfg)  # must accept the shipped aero.json (with body table)
    assert cfg.aero.body.reference_area_m2 > 0.0
    assert cfg.aero.body.cd_table


def test_coefficients_build_grid(body_cfg: BodyAeroConfig) -> None:
    c = AeroCoefficients.from_config(body_cfg, dtype=torch.float64)
    m, a, b = c.mach_grid.numel(), c.alpha_grid.numel(), c.beta_grid.numel()
    assert m * a * b == len(body_cfg.cd_table)
    assert c.cd_grid.shape == (m, a, b)
    # alpha/beta axes are stored in radians.
    assert c.alpha_grid.max().item() == pytest.approx(math.radians(10.0))


def test_incomplete_grid_raises() -> None:
    cfg = BodyAeroConfig(
        reference_area_m2=1.0,
        base_drag_cd=0.0,
        cp_offset_m=0.0,
        cd_table=[
            CdPoint(mach=0.0, alpha_deg=0.0, beta_deg=0.0, cd=0.1),
            CdPoint(mach=1.0, alpha_deg=0.0, beta_deg=0.0, cd=0.2),
            # missing the (mach=0, alpha=10) corner -> not a full grid
            CdPoint(mach=0.0, alpha_deg=10.0, beta_deg=0.0, cd=0.3),
        ],
    )
    with pytest.raises(ValueError):
        AeroCoefficients.from_config(cfg, dtype=torch.float64)


def test_empty_table_uses_base_drag() -> None:
    cfg = BodyAeroConfig(reference_area_m2=2.0, base_drag_cd=0.4, cp_offset_m=0.0)
    aero = AeroModel.from_config(cfg, dtype=torch.float64)
    mach = torch.tensor([0.0, 0.9, 2.5], dtype=torch.float64)
    zeros = torch.zeros(3, dtype=torch.float64)
    cd = aero.cd(mach, zeros, zeros)
    assert torch.allclose(cd, torch.full_like(cd, 0.4))

def test_cd_matches_table_at_nodes(aero: AeroModel) -> None:
    c = aero.coeffs
    # Sample a few grid nodes and confirm the trilinear lookup reproduces them.
    for i in (0, c.mach_grid.numel() // 2, c.mach_grid.numel() - 1):
        for j in (0, c.alpha_grid.numel() - 1):
            for k in (0, c.beta_grid.numel() - 1):
                mach = c.mach_grid[i : i + 1]
                alpha = c.alpha_grid[j : j + 1]
                beta = c.beta_grid[k : k + 1]
                expected = c.cd_grid[i, j, k].item() + c.base_drag_cd
                assert aero.cd(mach, alpha, beta).item() == pytest.approx(expected)


def test_cd_interpolates_midpoint(aero: AeroModel) -> None:
    c = aero.coeffs
    # Midpoint between two adjacent Mach samples at zero alpha/beta.
    i = 0
    mach_mid = 0.5 * (c.mach_grid[i] + c.mach_grid[i + 1])
    alpha0 = torch.zeros(1, dtype=torch.float64)
    got = aero.cd(mach_mid.reshape(1), alpha0, alpha0).item()
    j = c.alpha_grid.numel() // 2  # zero alpha index (grid is symmetric)
    k = c.beta_grid.numel() // 2
    expected = 0.5 * (c.cd_grid[i, j, k] + c.cd_grid[i + 1, j, k]).item() + c.base_drag_cd
    assert got == pytest.approx(expected)


def test_cd_clamps_out_of_range(aero: AeroModel) -> None:
    c = aero.coeffs
    z = torch.zeros(1, dtype=torch.float64)
    low = aero.cd(torch.tensor([-5.0], dtype=torch.float64), z, z)
    high = aero.cd(torch.tensor([50.0], dtype=torch.float64), z, z)
    j = c.alpha_grid.numel() // 2
    k = c.beta_grid.numel() // 2
    assert low.item() == pytest.approx(c.cd_grid[0, j, k].item() + c.base_drag_cd)
    last = c.mach_grid.numel() - 1
    assert high.item() == pytest.approx(c.cd_grid[last, j, k].item() + c.base_drag_cd)


def test_transonic_drag_rise(aero: AeroModel) -> None:
    z = torch.zeros(1, dtype=torch.float64)
    sub = aero.cd(torch.tensor([0.6], dtype=torch.float64), z, z).item()
    trans = aero.cd(torch.tensor([1.0], dtype=torch.float64), z, z).item()
    assert trans > sub

def test_zero_airspeed_is_zero_force(aero: AeroModel) -> None:
    state = _state(v=[0.0, 0.0, 0.0])
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, moment = aero.forces_moments(state, air, None)
    assert force.shape == (1, 3) and moment.shape == (1, 3)
    assert torch.allclose(force, torch.zeros_like(force))
    assert torch.allclose(moment, torch.zeros_like(moment))


def test_drag_opposes_motion(aero: AeroModel) -> None:
    # Moving forward (+body X) in still air -> drag points along -X.
    state = _state(v=[100.0, 0.0, 0.0])
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, moment = aero.forces_moments(state, air, None)
    assert force[0, 0].item() < 0.0
    assert force[0, 1].item() == pytest.approx(0.0, abs=1e-9)
    assert force[0, 2].item() == pytest.approx(0.0, abs=1e-9)
    # Zero alpha -> zero moment.
    assert torch.allclose(moment, torch.zeros_like(moment))


def test_drag_magnitude_matches_qcd_a(aero: AeroModel) -> None:
    v = 250.0
    state = _state(v=[v, 0.0, 0.0])
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, _ = aero.forces_moments(state, air, None)
    mach = v / air.sound_speed[0].item()
    z = torch.zeros(1, dtype=torch.float64)
    cd = aero.cd(torch.tensor([mach], dtype=torch.float64), z, z).item()
    q = 0.5 * air.rho[0].item() * v * v
    expected = q * cd * aero.reference_area_m2
    assert force[0, 0].item() == pytest.approx(-expected, rel=1e-9)


def test_wind_changes_relative_airspeed(aero: AeroModel) -> None:
    state = _state(v=[100.0, 0.0, 0.0])
    air = isa(torch.zeros(1, dtype=torch.float64))
    still = aero.forces_moments(state, air, None)[0]
    # A tailwind (+X, same direction as motion) reduces relative airspeed.
    wind = torch.tensor([[50.0, 0.0, 0.0]], dtype=torch.float64)
    windy = aero.forces_moments(state, air, wind)[0]
    assert windy[0, 0].abs().item() < still[0, 0].abs().item()


def test_angle_of_attack_produces_restoring_moment(aero: AeroModel) -> None:
    # Airflow with a downward (+body Z) component -> positive alpha.
    state = _state(v=[200.0, 0.0, 20.0])
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, moment = aero.forces_moments(state, air, None)
    # cp_offset < 0 (stable) and alpha > 0 -> restoring moment about +Y.
    assert aero.cp_offset_m < 0.0
    assert moment[0, 1].item() != pytest.approx(0.0)
    # r = [cp, 0, 0]; moment = r x force -> moment_y = -cp * force_z.
    assert moment[0, 1].item() == pytest.approx(-aero.cp_offset_m * force[0, 2].item())


def test_batched_matches_scalar(aero: AeroModel) -> None:
    v = torch.tensor(
        [[100.0, 0.0, 0.0], [150.0, 10.0, -5.0], [80.0, -20.0, 30.0]],
        dtype=torch.float64,
    )
    state = _state(n=3, v=v)
    air = isa(torch.zeros(3, dtype=torch.float64))
    wind = torch.zeros(3, 3, dtype=torch.float64)
    force, moment = aero.forces_moments(state, air, wind)
    for i in range(3):
        single_air = isa(torch.zeros(1, dtype=torch.float64))
        f_i, m_i = aero.forces_moments(
            state.index(torch.tensor([i])),
            single_air,
            wind[i : i + 1],
        )
        assert torch.allclose(f_i[0], force[i], rtol=1e-9)
        assert torch.allclose(m_i[0], moment[i], rtol=1e-9)


def test_empty_batch(aero: AeroModel) -> None:
    state = _state(n=0)
    air = isa(torch.zeros(0, dtype=torch.float64))
    force, moment = aero.forces_moments(state, air, None)
    assert force.shape == (0, 3) and moment.shape == (0, 3)


def test_deterministic(aero: AeroModel) -> None:
    state = _state(v=[123.0, 4.0, -7.0])
    air = isa(torch.zeros(1, dtype=torch.float64))
    a = aero.forces_moments(state, air, None)
    b = aero.forces_moments(state, air, None)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])