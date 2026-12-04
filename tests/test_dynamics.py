from __future__ import annotations

import math

import pytest
import torch

from solitire.config import AppConfig, load_config, validate_config
from solitire.plant.atmosphere import isa
from solitire.plant.dynamics import PlantModels, dynamics_rhs
from solitire.plant.state import zeros_state
from solitire.quat import from_euler, normalize


@pytest.fixture
def app_cfg() -> AppConfig:
    return load_config()


@pytest.fixture
def models(app_cfg: AppConfig) -> PlantModels:
    return PlantModels.from_config(app_cfg, dtype=torch.float64)


@pytest.fixture
def calm_cfg() -> AppConfig:
    """Config with wind disabled, for clean force-balance checks."""
    return load_config(
        overrides={"aero": {"wind": {"mean_speed_m_s": 0.0, "gust_intensity": 0.0}}}
    )


@pytest.fixture
def calm_models(calm_cfg: AppConfig) -> PlantModels:
    return PlantModels.from_config(calm_cfg, dtype=torch.float64)


def _broadcast(value, n: int, dtype: torch.dtype):
    t = torch.as_tensor(value, dtype=dtype)
    if t.ndim == 1 and t.shape[0] == 3 and n != 1:
        t = t.unsqueeze(0).expand(n, 3)
    return t.reshape(n, 3) if t.numel() == 3 * n else t


def _state(
    n: int = 1,
    *,
    m: float = 19_800.0,
    m_prop: float = 18_000.0,
    throttle: float = 0.0,
    p=None,
    v=None,
    q=None,
    dtype: torch.dtype = torch.float64,
):
    s = zeros_state(n, dtype=dtype)
    s.m = torch.full((n,), m, dtype=dtype)
    s.m_prop = torch.full((n,), m_prop, dtype=dtype)
    s.throttle = torch.full((n,), throttle, dtype=dtype)
    if p is not None:
        s.p = _broadcast(p, n, dtype)
    if v is not None:
        s.v = _broadcast(v, n, dtype)
    if q is not None:
        s.q = torch.as_tensor(q, dtype=dtype).reshape(n, 4)
    return s


def _upright_q(n: int, dtype: torch.dtype = torch.float64):
    """Body +X (nose) -> NED up (0, 0, -1)."""
    return from_euler(
        torch.zeros(n, dtype=dtype),
        torch.full((n,), math.pi / 2.0, dtype=dtype),
        torch.zeros(n, dtype=dtype),
    )

def test_config_loads_and_validates(app_cfg: AppConfig) -> None:
    validate_config(app_cfg)
    assert app_cfg.vehicle.thrust_sl_n > 0.0


def test_from_config_builds_every_model(models: PlantModels) -> None:
    assert models.vehicle is not None
    assert models.atmosphere is not None
    assert models.wind is not None
    assert models.propulsion is not None
    assert models.aero is not None
    assert models.grid_fin is not None
    assert models.contact is not None

def test_free_fall_is_gravity(calm_models: PlantModels, calm_cfg: AppConfig) -> None:
    # Zero throttle, high altitude (negligible aero), identity attitude, no wind.
    state = _state(p=[0.0, 0.0, -50_000.0], throttle=0.0)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    g = calm_cfg.aero.atmosphere.gravity_m_s2
    assert d.v[0, 0].item() == pytest.approx(0.0, abs=1e-9)
    assert d.v[0, 1].item() == pytest.approx(0.0, abs=1e-9)
    # NED z points down -> gravity is +z.
    assert d.v[0, 2].item() == pytest.approx(g, rel=1e-9)
    # Position derivative is the velocity.
    assert torch.allclose(d.p, state.v)


def test_thrust_accelerates_along_nose(calm_models: PlantModels, calm_cfg: AppConfig) -> None:
    # Upright, full throttle, sea level, no wind: thrust is up (NED -z).
    state = _state(p=[0.0, 0.0, -20.0], throttle=1.0)
    state.q = _upright_q(1)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    g = calm_cfg.aero.atmosphere.gravity_m_s2
    thrust = calm_models.vehicle.thrust(
        torch.tensor([20.0], dtype=torch.float64), state.throttle
    )
    a_up = thrust.item() / state.m.item() - g
    # Up is NED -z, so a_z = -a_up.
    assert d.v[0, 2].item() == pytest.approx(-a_up, rel=1e-6)


def test_thrust_magnitude_matches_vehicle(calm_models: PlantModels, calm_cfg: AppConfig) -> None:
    # Identity attitude at high altitude: thrust along +x, no gravity in x.
    state = _state(p=[0.0, 0.0, -60_000.0], throttle=0.8)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    thrust = calm_models.vehicle.thrust(
        torch.tensor([60_000.0], dtype=torch.float64), state.throttle
    )
    assert d.v[0, 0].item() == pytest.approx(thrust.item() / state.m.item(), rel=1e-6)

def test_mass_decreases_with_throttle(calm_models: PlantModels, calm_cfg: AppConfig) -> None:
    state = _state(p=[0.0, 0.0, -20.0], throttle=1.0)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    mdot = calm_models.vehicle.mdot(
        torch.tensor([20.0], dtype=torch.float64), state.throttle
    )
    assert d.m.item() == pytest.approx(-mdot.item(), rel=1e-9)
    assert d.m_prop.item() == pytest.approx(-mdot.item(), rel=1e-9)
    assert d.m.item() < 0.0


def test_mass_constant_when_engine_off(calm_models: PlantModels, calm_cfg: AppConfig) -> None:
    state = _state(p=[0.0, 0.0, -1.0], throttle=0.0)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    assert d.m.item() == pytest.approx(0.0, abs=1e-12)

def test_quaternion_derivative_matches_kinematics(
    calm_models: PlantModels, calm_cfg: AppConfig
) -> None:
    state = _state(p=[0.0, 0.0, -10_000.0])
    state.w = torch.tensor([[0.1, -0.2, 0.3]], dtype=torch.float64)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    # q_dot = 0.5 * q (x) [0, w]; build the same product independently.
    from solitire.quat import mul

    omega_quat = torch.cat(
        (torch.zeros(1, 1, dtype=torch.float64), state.w), dim=-1
    )
    expected = 0.5 * mul(state.q, omega_quat)
    assert torch.allclose(d.q, expected, rtol=1e-12)


def test_angular_acceleration_zero_for_symmetric_spin(
    calm_models: PlantModels, calm_cfg: AppConfig
) -> None:
    # Spin about a principal axis with no applied moment -> omega_dot = 0.
    state = _state(p=[0.0, 0.0, -40_000.0], throttle=0.0)
    state.w = torch.tensor([[0.0, 0.0, 0.5]], dtype=torch.float64)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    assert d.w.abs().max().item() == pytest.approx(0.0, abs=1e-9)


def test_gimbal_moment_changes_angular_acceleration(
    calm_models: PlantModels, calm_cfg: AppConfig
) -> None:
    state = _state(p=[0.0, 0.0, -20.0], throttle=1.0)
    state.gimbal = torch.tensor([[0.05, 0.0]], dtype=torch.float64)
    d = dynamics_rhs(state, None, calm_models, calm_cfg)
    assert d.w[0, 1].item() != pytest.approx(0.0)

def test_cmd_overrides_actuators(calm_models: PlantModels, calm_cfg: AppConfig) -> None:
    class Cmd:
        throttle = torch.tensor([1.0], dtype=torch.float64)
        gimbal = torch.zeros(1, 2, dtype=torch.float64)
        fin = torch.zeros(1, 2, dtype=torch.float64)

    state = _state(p=[0.0, 0.0, -1.0], throttle=0.0)
    state.q = _upright_q(1)
    d = dynamics_rhs(state, Cmd(), calm_models, calm_cfg)
    # Engine on via cmd -> non-zero upward acceleration despite state throttle 0.
    assert d.v[0, 2].item() < 0.0

def test_batched_matches_scalar(models: PlantModels, app_cfg: AppConfig) -> None:
    n = 3
    state = _state(n=n, p=[0.0, 0.0, -2_000.0], throttle=0.6)
    state.v = torch.tensor(
        [[1.0, 0.0, 2.0], [0.0, -1.0, 0.5], [-2.0, 0.3, 1.0]], dtype=torch.float64
    )
    state.q = normalize(
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.8, 0.0, 0.2, 0.0],
            ],
            dtype=torch.float64,
        )
    )
    d = dynamics_rhs(state, None, models, app_cfg)
    for i in range(n):
        d_i = dynamics_rhs(state.index(torch.tensor([i])), None, models, app_cfg)
        assert torch.allclose(d_i.v[0], d.v[i], rtol=1e-9)
        assert torch.allclose(d_i.w[0], d.w[i], rtol=1e-9)
        assert d_i.m.item() == pytest.approx(d.m[i].item(), rel=1e-9)


def test_deterministic(models: PlantModels, app_cfg: AppConfig) -> None:
    state = _state(p=[0.0, 0.0, -1_000.0], throttle=0.7)
    a = dynamics_rhs(state, None, models, app_cfg)
    b = dynamics_rhs(state, None, models, app_cfg)
    for field in ("p", "v", "q", "w", "m", "m_prop"):
        assert torch.equal(getattr(a, field), getattr(b, field))


def test_rhs_returns_truth_state(models: PlantModels, app_cfg: AppConfig) -> None:
    from solitire.plant.state import TruthState

    d = dynamics_rhs(_state(), None, models, app_cfg)
    assert isinstance(d, TruthState)
    assert d.t.shape == (1,) and d.v.shape == (1, 3) and d.q.shape == (1, 4)
    assert d.gimbal.shape == (1, 2) and d.fin.shape == (1, 2)


def test_empty_batch(models: PlantModels, app_cfg: AppConfig) -> None:
    d = dynamics_rhs(_state(n=0), None, models, app_cfg)
    assert d.v.shape == (0, 3)
    assert d.m.shape == (0,)


def test_isa_pressure_consistent_with_altitude(
    models: PlantModels, app_cfg: AppConfig
) -> None:
    # Sanity: the air model used by the RHS matches a direct ISA evaluation.
    alt = torch.tensor([0.0, 10_000.0, 50_000.0], dtype=torch.float64)
    air = models.atmosphere(alt)
    ref = isa(alt, app_cfg.aero.atmosphere)
    assert torch.allclose(air.rho, ref.rho, rtol=1e-12)