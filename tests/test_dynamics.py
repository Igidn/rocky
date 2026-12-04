from __future__ import annotations

import math

import pytest
import torch

from solitire.config import AppConfig, load_config, validate_config
from solitire.plant.atmosphere import isa
from solitire.plant.dynamics import PlantModels, dynamics_rhs
from solitire.plant.state import zeros_state
from solitire.quat import boxplus, from_euler, normalize


@pytest.fixture
def app_cfg() -> AppConfig:
    return load_config()


@pytest.fixture
def models(app_cfg: AppConfig) -> PlantModels:
    return PlantModels.from_config(app_cfg, dtype=torch.float64)


@pytest.fixture
def calm_cfg() -> AppConfig:
    """Config with wind disabled, for clean force-balance checks."""
    return load_config(overrides={"aero": {"wind": {"mean_speed_m_s": 0.0, "gust_intensity": 0.0}}})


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
    thrust = calm_models.vehicle.thrust(torch.tensor([20.0], dtype=torch.float64), state.throttle)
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
    mdot = calm_models.vehicle.mdot(torch.tensor([20.0], dtype=torch.float64), state.throttle)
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

    omega_quat = torch.cat((torch.zeros(1, 1, dtype=torch.float64), state.w), dim=-1)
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


def test_isa_pressure_consistent_with_altitude(models: PlantModels, app_cfg: AppConfig) -> None:
    # Sanity: the air model used by the RHS matches a direct ISA evaluation.
    alt = torch.tensor([0.0, 10_000.0, 50_000.0], dtype=torch.float64)
    air = models.atmosphere(alt)
    ref = isa(alt, app_cfg.aero.atmosphere)
    assert torch.allclose(air.rho, ref.rho, rtol=1e-12)


def test_gravity_resolution_order(calm_models: PlantModels) -> None:
    # The RHS accepts an AppConfig, a bare AtmosphereConfig or None.  A
    # non-standard gravity in the config must win for the first two, while None
    # falls back to standard gravity.
    cfg = load_config(overrides={"aero": {"atmosphere": {"gravity_m_s2": 3.72}}})
    state = _state(p=[0.0, 0.0, -50_000.0], throttle=0.0)

    g_app = dynamics_rhs(state, None, calm_models, cfg).v[0, 2].item()
    g_atm = dynamics_rhs(state, None, calm_models, cfg.aero.atmosphere).v[0, 2].item()
    g_none = dynamics_rhs(state, None, calm_models, None).v[0, 2].item()

    assert g_app == pytest.approx(3.72, rel=1e-9)
    assert g_atm == pytest.approx(3.72, rel=1e-9)
    assert g_none == pytest.approx(9.80665, rel=1e-9)


def test_wind_enters_as_relative_velocity() -> None:
    # Force a known horizontal wind, then fly exactly with it: the relative
    # airspeed seen by aero / grid fins is zero, leaving only gravity.
    cfg = load_config(overrides={"aero": {"wind": {"mean_speed_m_s": 20.0, "gust_intensity": 0.0}}})
    models = PlantModels.from_config(cfg, dtype=torch.float64)
    state = _state(p=[0.0, 0.0, -1_000.0], throttle=0.0)
    alt = torch.tensor([1_000.0], dtype=torch.float64)
    wind = models.wind.sample(state.t, alt, None)
    assert wind.abs().max().item() > 1.0

    state.v = wind.clone()
    d = dynamics_rhs(state, None, models, cfg)
    g = cfg.aero.atmosphere.gravity_m_s2
    assert d.v[0, 0].item() == pytest.approx(0.0, abs=1e-9)
    assert d.v[0, 1].item() == pytest.approx(0.0, abs=1e-9)
    assert d.v[0, 2].item() == pytest.approx(g, rel=1e-9)

    # Standing still in the same wind must feel a horizontal aerodynamic push.
    still = _state(p=[0.0, 0.0, -1_000.0], throttle=0.0)
    d0 = dynamics_rhs(still, None, models, cfg)
    assert d0.v[0, :2].abs().max().item() > 0.0


def test_contact_force_enters_translational_rhs(
    calm_models: PlantModels, calm_cfg: AppConfig
) -> None:
    # Upright on the pad with legs deployed: the normal force pushes up (NED -z)
    # hard enough to overcome gravity.
    ground = _state(p=[0.0, 0.0, 0.0], throttle=0.0)
    ground.legs[:] = 1.0
    ground.q = _upright_q(1)
    g = calm_cfg.aero.atmosphere.gravity_m_s2
    d_ground = dynamics_rhs(ground, None, calm_models, calm_cfg)
    assert d_ground.v[0, 2].item() < -g

    # The same attitude high above the pad sees only gravity (no contact).
    free = _state(p=[0.0, 0.0, -50_000.0], throttle=0.0)
    free.legs[:] = 1.0
    free.q = _upright_q(1)
    d_free = dynamics_rhs(free, None, calm_models, calm_cfg)
    assert d_free.v[0, 2].item() == pytest.approx(g, rel=1e-6)


def test_quaternion_kinematics_matches_known_rotation(
    models: PlantModels, app_cfg: AppConfig
) -> None:
    # A forward Euler step of q_dot must agree with the exact body-rate
    # rotation Exp(w dt) applied on the right of q.
    state = _state(p=[0.0, 0.0, -10_000.0], throttle=0.0)
    state.q = from_euler(
        torch.tensor([0.2], dtype=torch.float64),
        torch.tensor([0.1], dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
    )
    state.w = torch.tensor([[0.5, -0.3, 0.8]], dtype=torch.float64)
    d = dynamics_rhs(state, None, models, app_cfg)

    dt = 1e-6
    q_step = normalize(state.q + dt * d.q)
    q_exact = boxplus(state.q, state.w * dt)
    assert torch.allclose(q_step, q_exact, atol=1e-12)


def test_cmd_overrides_gimbal(models: PlantModels, app_cfg: AppConfig) -> None:
    # The gimbal moment comes from the command, not the (zero) state gimbal.
    class Cmd:
        throttle = torch.tensor([1.0], dtype=torch.float64)
        gimbal = torch.tensor([[0.05, 0.0]], dtype=torch.float64)
        fin = torch.zeros(1, 2, dtype=torch.float64)

    state = _state(p=[0.0, 0.0, -20.0], throttle=1.0)
    assert torch.count_nonzero(state.gimbal) == 0
    d = dynamics_rhs(state, Cmd(), models, app_cfg)
    assert d.w[0, 1].abs().item() > 0.0


def test_non_state_field_derivatives(models: PlantModels, app_cfg: AppConfig) -> None:
    # Contract: time and phase time advance at 1; mode / legs / actuators are
    # driven elsewhere and therefore have zero derivative.
    state = _state(p=[0.0, 0.0, -1_000.0], throttle=0.4)
    d = dynamics_rhs(state, None, models, app_cfg)
    assert torch.allclose(d.t, torch.ones(1, dtype=torch.float64))
    assert torch.allclose(d.t_phase, torch.ones(1, dtype=torch.float64))
    assert d.mode.tolist() == [0]
    for name in ("legs", "gimbal", "throttle", "fin"):
        assert torch.count_nonzero(getattr(d, name)) == 0
