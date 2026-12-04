from __future__ import annotations

import math

import pytest
import torch

from solitire.config import GridFinConfig, GridFinPoint, load_config, validate_config
from solitire.plant.atmosphere import isa
from solitire.plant.grid_fin import GridFinCoefficients, GridFinModel
from solitire.plant.state import zeros_state


@pytest.fixture
def fin_cfg() -> GridFinConfig:
    return load_config().aero.grid_fin


@pytest.fixture
def model(fin_cfg: GridFinConfig) -> GridFinModel:
    return GridFinModel.from_config(fin_cfg, dtype=torch.float64)


def _state(n: int = 1, *, v=None, fin=None, dtype: torch.dtype = torch.float64):
    s = zeros_state(n, dtype=dtype)
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).reshape(n, 3)
    if fin is not None:
        s.fin = torch.as_tensor(fin, dtype=dtype).reshape(n, 2)
    return s


def _air(n: int = 1, dtype: torch.dtype = torch.float64):
    return isa(torch.zeros(n, dtype=dtype))


# -- config / coefficients ---------------------------------------------------


def test_config_loads_and_validates() -> None:
    cfg = load_config()
    validate_config(cfg)  # must accept the shipped aero.json (with grid_fin)
    gf = cfg.aero.grid_fin
    assert gf.count == 4
    assert gf.cl_table and gf.cd_table
    assert gf.max_deflection_rad > 0.0


def test_coefficients_build_grid(fin_cfg: GridFinConfig) -> None:
    c = GridFinCoefficients.from_config(fin_cfg, dtype=torch.float64)
    m, d = c.mach_grid.numel(), c.defl_grid.numel()
    assert m * d == len(fin_cfg.cl_table)
    assert c.cl_grid.shape == (m, d)
    # Deflection axis is stored in radians.
    assert c.defl_grid.max().item() == pytest.approx(math.radians(20.0))
    # Per-fin geometry is precomputed for `count` fins.
    assert c.t_hat.shape == (fin_cfg.count, 3)
    assert c.r_pos.shape == (fin_cfg.count, 3)
    assert c.fin_channel.shape == (fin_cfg.count,)


def test_incomplete_grid_raises() -> None:
    cfg = GridFinConfig(
        count=4,
        area_m2=0.2,
        max_deflection_rad=0.35,
        cl_table=[
            GridFinPoint(mach=0.5, deflection_deg=-10.0, cl=-0.3),
            GridFinPoint(mach=0.5, deflection_deg=10.0, cl=0.3),
            GridFinPoint(mach=1.0, deflection_deg=-10.0, cl=-0.28),
            # missing (mach=1.0, deflection=+10) corner -> not a full grid
        ],
    )
    with pytest.raises(ValueError):
        GridFinCoefficients.from_config(cfg, dtype=torch.float64)


def test_empty_tables_give_zero_force() -> None:
    cfg = GridFinConfig(count=4, area_m2=0.2, max_deflection_rad=0.35)
    model = GridFinModel.from_config(cfg, dtype=torch.float64)
    state = _state(v=[300.0, 0.0, 0.0], fin=[0.2, 0.0])
    force, moment = model.forces_moments(state, _air(), None)
    assert torch.allclose(force, torch.zeros_like(force))
    assert torch.allclose(moment, torch.zeros_like(moment))


def test_zero_count_gives_zero_force(fin_cfg: GridFinConfig) -> None:
    cfg = GridFinConfig(count=0)
    model = GridFinModel.from_config(cfg, dtype=torch.float64)
    state = _state(v=[300.0, 0.0, 0.0], fin=[0.2, 0.1])
    force, moment = model.forces_moments(state, _air(), None)
    assert force.shape == (1, 3) and moment.shape == (1, 3)
    assert torch.allclose(force, torch.zeros_like(force))


# -- coefficient lookups -----------------------------------------------------


def test_cl_matches_table_at_nodes(model: GridFinModel) -> None:
    c = model.coeffs
    for i in (0, c.mach_grid.numel() // 2, c.mach_grid.numel() - 1):
        for j in (0, c.defl_grid.numel() // 2, c.defl_grid.numel() - 1):
            mach = c.mach_grid[i : i + 1]
            defl = c.defl_grid[j : j + 1]
            assert model.cl(mach, defl).item() == pytest.approx(c.cl_grid[i, j].item())
            assert model.cd(mach, defl).item() == pytest.approx(c.cd_grid[i, j].item())


def test_cl_interpolates_midpoint(model: GridFinModel) -> None:
    c = model.coeffs
    i, j = 0, c.defl_grid.numel() // 2
    mach_mid = 0.5 * (c.mach_grid[i] + c.mach_grid[i + 1])
    defl_mid = 0.5 * (c.defl_grid[j] + c.defl_grid[j + 1])
    got = model.cl(mach_mid.reshape(1), defl_mid.reshape(1)).item()
    expected = 0.25 * (
        c.cl_grid[i, j] + c.cl_grid[i, j + 1] + c.cl_grid[i + 1, j] + c.cl_grid[i + 1, j + 1]
    ).item()
    assert got == pytest.approx(expected)


def test_cl_is_odd_in_deflection(model: GridFinModel) -> None:
    mach = torch.tensor([1.5], dtype=torch.float64)
    defl = torch.tensor([0.2], dtype=torch.float64)
    assert model.cl(mach, defl).item() == pytest.approx(-model.cl(mach, -defl).item())


def test_cd_is_even_in_deflection(model: GridFinModel) -> None:
    mach = torch.tensor([1.5], dtype=torch.float64)
    defl = torch.tensor([0.2], dtype=torch.float64)
    assert model.cd(mach, defl).item() == pytest.approx(model.cd(mach, -defl).item())


def test_cl_zero_at_zero_deflection(model: GridFinModel) -> None:
    mach = torch.tensor([0.5, 1.0, 3.0], dtype=torch.float64)
    defl = torch.zeros(3, dtype=torch.float64)
    assert torch.allclose(model.cl(mach, defl), torch.zeros(3, dtype=torch.float64))


def test_deflection_clamped_to_max(model: GridFinModel) -> None:
    c = model.coeffs
    mach = torch.tensor([1.5], dtype=torch.float64)
    over = torch.tensor([c.max_deflection_rad + 0.5], dtype=torch.float64)
    at_max = torch.tensor([c.max_deflection_rad], dtype=torch.float64)
    assert model.cl(mach, over).item() == pytest.approx(model.cl(mach, at_max).item())


# -- forces / moments --------------------------------------------------------


def test_zero_airspeed_is_zero_force(model: GridFinModel) -> None:
    state = _state(v=[0.0, 0.0, 0.0], fin=[0.2, 0.1])
    force, moment = model.forces_moments(state, _air(), None)
    assert force.shape == (1, 3) and moment.shape == (1, 3)
    assert torch.allclose(force, torch.zeros_like(force))
    assert torch.allclose(moment, torch.zeros_like(moment))


def test_zero_deflection_is_pure_drag_no_moment(model: GridFinModel) -> None:
    # Axial flow, fins centred -> only axial drag, resultant on the axis.
    state = _state(v=[300.0, 0.0, 0.0], fin=[0.0, 0.0])
    force, moment = model.forces_moments(state, _air(), None)
    assert force[0, 0].item() < 0.0  # drag opposes +X motion
    assert force[0, 1].item() == pytest.approx(0.0, abs=1e-9)
    assert force[0, 2].item() == pytest.approx(0.0, abs=1e-9)
    assert torch.allclose(moment, torch.zeros_like(moment), atol=1e-9)


def test_deflection_produces_side_force_and_moment(model: GridFinModel) -> None:
    state = _state(v=[300.0, 0.0, 0.0], fin=[0.2, 0.0])
    force, moment = model.forces_moments(state, _air(), None)
    # A deflected fin pair produces a side force (Y/Z) and a steering moment.
    assert force[0, 1].item() != pytest.approx(0.0)
    assert force[0, 2].item() != pytest.approx(0.0)
    assert moment[0, 1].item() != pytest.approx(0.0)
    assert moment[0, 2].item() != pytest.approx(0.0)


def test_single_channel_has_no_roll_moment(model: GridFinModel) -> None:
    # Opposing fins in a channel deflect oppositely -> roll cancels exactly.
    for fin in ([0.2, 0.0], [0.0, 0.2]):
        state = _state(v=[300.0, 0.0, 0.0], fin=fin)
        _, moment = model.forces_moments(state, _air(), None)
        assert moment[0, 0].item() == pytest.approx(0.0, abs=1e-9)


def test_channels_are_orthogonal(model: GridFinModel) -> None:
    v = [300.0, 0.0, 0.0]
    _, m0 = model.forces_moments(_state(v=v, fin=[0.2, 0.0]), _air(), None)
    _, m1 = model.forces_moments(_state(v=v, fin=[0.0, 0.2]), _air(), None)
    # The two steering moments are independent (not parallel).
    cross = torch.cross(m0[0], m1[0], dim=-1)
    assert cross.norm().item() > 1.0
    # ... and orthogonal.
    assert torch.dot(m0[0], m1[0]).item() == pytest.approx(0.0, abs=1e-6)


def test_force_grows_with_airspeed(model: GridFinModel) -> None:
    slow = model.forces_moments(_state(v=[150.0, 0.0, 0.0], fin=[0.2, 0.0]), _air(), None)[0]
    fast = model.forces_moments(_state(v=[300.0, 0.0, 0.0], fin=[0.2, 0.0]), _air(), None)[0]
    assert fast.norm().item() > slow.norm().item()


def test_wind_changes_relative_airspeed(model: GridFinModel) -> None:
    state = _state(v=[300.0, 0.0, 0.0], fin=[0.2, 0.0])
    still = model.forces_moments(state, _air(), None)[0]
    # A tailwind (+X, same direction as motion) reduces relative airspeed.
    wind = torch.tensor([[100.0, 0.0, 0.0]], dtype=torch.float64)
    windy = model.forces_moments(state, _air(), wind)[0]
    assert windy.norm().item() < still.norm().item()


def test_batched_matches_scalar(model: GridFinModel) -> None:
    v = torch.tensor(
        [[300.0, 0.0, 0.0], [250.0, 20.0, -10.0], [400.0, -30.0, 40.0]],
        dtype=torch.float64,
    )
    fin = torch.tensor([[0.2, 0.0], [0.0, -0.1], [0.15, 0.1]], dtype=torch.float64)
    state = _state(n=3, v=v, fin=fin)
    air = _air(3)
    wind = torch.zeros(3, 3, dtype=torch.float64)
    force, moment = model.forces_moments(state, air, wind)
    for i in range(3):
        f_i, m_i = model.forces_moments(
            state.index(torch.tensor([i])),
            isa(torch.zeros(1, dtype=torch.float64)),
            wind[i : i + 1],
        )
        assert torch.allclose(f_i[0], force[i], rtol=1e-9)
        assert torch.allclose(m_i[0], moment[i], rtol=1e-9)


def test_empty_batch(model: GridFinModel) -> None:
    state = _state(n=0)
    force, moment = model.forces_moments(state, _air(0), None)
    assert force.shape == (0, 3) and moment.shape == (0, 3)


def test_deterministic(model: GridFinModel) -> None:
    state = _state(v=[123.0, 4.0, -7.0], fin=[0.1, -0.2])
    air = _air()
    a = model.forces_moments(state, air, None)
    b = model.forces_moments(state, air, None)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_x_pattern_force_and_moment_directions(model: GridFinModel) -> None:
    # X-pattern (45 deg clocking): each channel's side force / steering moment
    # lies on a diagonal of the body Y-Z plane, with no roll.
    v = [300.0, 0.0, 0.0]
    f0, m0 = model.forces_moments(_state(v=v, fin=[0.2, 0.0]), _air(), None)
    f1, m1 = model.forces_moments(_state(v=v, fin=[0.0, 0.2]), _air(), None)
    # Channel 0 -> t0 = (0, -sin45, cos45): force_y = -force_z, moment_y = moment_z.
    assert f0[0, 1].item() == pytest.approx(-f0[0, 2].item(), rel=1e-9)
    assert m0[0, 1].item() == pytest.approx(m0[0, 2].item(), rel=1e-9)
    # Channel 1 -> t1 = (0, -sin135, cos135): force_y = force_z, moment_y = -moment_z.
    assert f1[0, 1].item() == pytest.approx(f1[0, 2].item(), rel=1e-9)
    assert m1[0, 1].item() == pytest.approx(-m1[0, 2].item(), rel=1e-9)