from __future__ import annotations

import math

import pytest
import torch

from solitire.config import AppConfig, load_config
from solitire.control.inner_loop import ActuatorCommand, InnerLoop
from solitire.plant.state import TruthState, zeros_state
from solitire.plant.vehicle import VehicleModel
from solitire.quat import from_euler

G0 = 9.80665


@pytest.fixture
def cfg() -> AppConfig:
    return load_config()


@pytest.fixture
def vehicle(cfg: AppConfig) -> VehicleModel:
    return VehicleModel.from_config(cfg.vehicle, dtype=torch.float64)


@pytest.fixture
def loop() -> InnerLoop:
    return InnerLoop()


def _vertical_q(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Attitude with body +X pointing straight up (NED -Z): nose-up hover."""
    return from_euler(
        torch.zeros(n, dtype=dtype),
        torch.full((n,), math.pi / 2, dtype=dtype),
        torch.zeros(n, dtype=dtype),
    )


def _state(
    n: int = 1,
    *,
    mass: float = 18000.0,
    alt: float = 1000.0,
    q: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> TruthState:
    state = zeros_state(n, dtype=dtype)
    state.m = torch.full((n,), mass, dtype=dtype)
    state.p = torch.zeros(n, 3, dtype=dtype)
    state.p[:, 2] = -alt
    state.q = _vertical_q(n, dtype) if q is None else q
    return state


def _cmd(n: int, dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(n, 3, dtype=dtype), torch.zeros(n, dtype=dtype)


def _max_thrust(vehicle: VehicleModel, cfg: AppConfig, alt: float) -> torch.Tensor:
    a = torch.tensor([alt], dtype=torch.float64)
    return vehicle.thrust(a, torch.full_like(a, cfg.vehicle.max_throttle))


def test_output_shapes_and_dtype(loop: InnerLoop, cfg: AppConfig) -> None:
    n = 4
    a_cmd, roll_cmd = _cmd(n)
    out = loop(a_cmd, roll_cmd, _state(n), cfg)
    assert isinstance(out, ActuatorCommand)
    assert out.throttle.shape == (n,)
    assert out.gimbal.shape == (n, 2)
    assert out.fin.shape == (n, 2)
    for tensor in (out.throttle, out.gimbal, out.fin):
        assert tensor.dtype == torch.float64
        assert tensor.device == torch.device("cpu")


def test_hover_command_uses_weight_over_max_thrust(
    loop: InnerLoop, vehicle: VehicleModel, cfg: AppConfig
) -> None:
    mass, alt = 18000.0, 1000.0
    state = _state(1, mass=mass, alt=alt)
    a_cmd, roll_cmd = _cmd(1)
    out = loop(a_cmd, roll_cmd, state, cfg)

    expected = mass * G0 / _max_thrust(vehicle, cfg, alt)
    # Precondition: hover needs more than min throttle for this vehicle.
    assert expected.item() > cfg.vehicle.min_throttle
    assert out.throttle.item() == pytest.approx(expected.item(), rel=1e-6)
    assert out.gimbal.abs().max().item() == pytest.approx(0.0, abs=1e-9)


def test_lateral_command_tilts_gimbal_in_expected_direction(
    loop: InnerLoop, cfg: AppConfig
) -> None:
    state = _state(1, mass=18000.0)

    # +X (downrange) command: body X is up, so d_z > 0 -> pitch = -d_z/d_x < 0.
    a_x = torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.float64)
    out_x = loop(a_x, torch.zeros(1, dtype=torch.float64), state, cfg)
    assert out_x.gimbal[0, 0].item() < 0.0
    assert out_x.gimbal[0, 1].item() == pytest.approx(0.0, abs=1e-9)

    # +Y command -> yaw = d_y/d_x > 0, no pitch.
    a_y = torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float64)
    out_y = loop(a_y, torch.zeros(1, dtype=torch.float64), state, cfg)
    assert out_y.gimbal[0, 1].item() > 0.0
    assert out_y.gimbal[0, 0].item() == pytest.approx(0.0, abs=1e-9)

    # Larger lateral command -> larger tilt (until the gimbal limit).
    a_big = torch.tensor([[0.5, 0.0, 0.0]], dtype=torch.float64)
    out_big = loop(a_big, torch.zeros(1, dtype=torch.float64), state, cfg)
    assert out_big.gimbal[0, 0].item() < out_x.gimbal[0, 0].item()


def test_throttle_floor_buckets_excess(loop: InnerLoop, cfg: AppConfig) -> None:
    # 5 t needs ~0.17 throttle to hover, well below the 0.5 floor.
    state = _state(1, mass=5000.0)
    a_cmd, roll_cmd = _cmd(1)
    out = loop(a_cmd, roll_cmd, state, cfg)
    assert out.throttle.item() == pytest.approx(cfg.vehicle.min_throttle)
    # The excess magnitude is bled off by tilting, so the gimbal is not zero.
    assert out.gimbal.abs().max().item() > 0.0
    assert out.gimbal.abs().max().item() <= cfg.vehicle.gimbal_limit_rad + 1e-12


def test_throttle_ceiling_clamps_magnitude_only(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1, mass=18000.0)
    # Strong upward (NED -Z) command: direction stays along body +X.
    a_cmd = torch.tensor([[0.0, 0.0, -50.0]], dtype=torch.float64)
    out = loop(a_cmd, torch.zeros(1, dtype=torch.float64), state, cfg)
    assert out.throttle.item() == pytest.approx(cfg.vehicle.max_throttle)
    assert out.gimbal.abs().max().item() == pytest.approx(0.0, abs=1e-9)


def test_gimbal_clamped_to_limit(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1, mass=18000.0)
    a_cmd = torch.tensor([[1000.0, 0.0, 0.0]], dtype=torch.float64)
    out = loop(a_cmd, torch.zeros(1, dtype=torch.float64), state, cfg)
    limit = cfg.vehicle.gimbal_limit_rad
    assert out.gimbal.abs().max().item() <= limit + 1e-12
    assert out.gimbal[0, 0].item() == pytest.approx(-limit)


def test_roll_maps_to_opposite_fin_channels(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1)
    a_cmd, _ = _cmd(1)
    limit = cfg.aero.grid_fin.max_deflection_rad
    roll = torch.tensor([0.5], dtype=torch.float64)
    out = loop(a_cmd, roll, state, cfg)
    assert out.fin[0, 0].item() == pytest.approx(0.5 * limit)
    assert out.fin[0, 1].item() == pytest.approx(-0.5 * limit)

    # Saturated command clamps each channel to the max deflection.
    out_sat = loop(a_cmd, torch.tensor([10.0], dtype=torch.float64), state, cfg)
    assert out_sat.fin[0, 0].item() == pytest.approx(limit)
    assert out_sat.fin[0, 1].item() == pytest.approx(-limit)

    # Zero roll -> zero fins.
    out_zero = loop(a_cmd, torch.zeros(1, dtype=torch.float64), state, cfg)
    assert torch.allclose(out_zero.fin, torch.zeros_like(out_zero.fin))


def test_free_fall_command_turns_engine_off(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1)
    # a_cmd == g_ned -> zero required thrust -> engine off, gimbal zero.
    a_cmd = torch.tensor([[0.0, 0.0, G0]], dtype=torch.float64)
    out = loop(a_cmd, torch.zeros(1, dtype=torch.float64), state, cfg)
    assert out.throttle.item() == 0.0
    assert torch.allclose(out.gimbal, torch.zeros_like(out.gimbal))


def test_zero_mass_zero_command_is_engine_off(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1, mass=0.0)
    a_cmd, roll_cmd = _cmd(1)
    out = loop(a_cmd, roll_cmd, state, cfg)
    assert out.throttle.item() == 0.0
    assert torch.allclose(out.gimbal, torch.zeros_like(out.gimbal))


def test_batch_rows_are_independent(loop: InnerLoop, cfg: AppConfig) -> None:
    n = 3
    state = _state(n, mass=18000.0)
    a_cmd, roll_cmd = _cmd(n)
    base = loop(a_cmd, roll_cmd, state, cfg)

    changed = a_cmd.clone()
    changed[1, 0] = 2.0
    out = loop(changed, roll_cmd, state, cfg)

    rows = torch.tensor([0, 2])
    assert torch.allclose(out.throttle[rows], base.throttle[rows])
    assert torch.allclose(out.gimbal[rows], base.gimbal[rows])
    assert not torch.allclose(out.gimbal[1], base.gimbal[1])

    # Roll on one row only changes that row's fins.
    roll = torch.zeros(n, dtype=torch.float64)
    roll[2] = 0.5
    fin_out = loop(a_cmd, roll, state, cfg)
    assert torch.allclose(fin_out.fin[:2], torch.zeros_like(fin_out.fin[:2]))
    assert fin_out.fin[2].abs().sum().item() > 0.0


def test_empty_batch(loop: InnerLoop, cfg: AppConfig) -> None:
    out = loop(
        torch.zeros(0, 3, dtype=torch.float64),
        torch.zeros(0, dtype=torch.float64),
        _state(0),
        cfg,
    )
    assert out.throttle.shape == (0,)
    assert out.gimbal.shape == (0, 2)
    assert out.fin.shape == (0, 2)


def test_accepts_bare_vehicle_config(cfg: AppConfig) -> None:
    loop = InnerLoop()
    state = _state(1, mass=18000.0)
    a_cmd, roll_cmd = _cmd(1)
    out = loop(a_cmd, roll_cmd, state, cfg.vehicle)
    assert out.throttle.item() > 0.0
    # A bare VehicleConfig carries no grid-fin section -> no fin authority.
    assert torch.allclose(out.fin, torch.zeros_like(out.fin))


def test_accepts_explicit_vehicle_model(vehicle: VehicleModel, cfg: AppConfig) -> None:
    loop = InnerLoop(vehicle=vehicle)
    state = _state(1, mass=18000.0)
    a_cmd, roll_cmd = _cmd(1)
    out = loop(a_cmd, roll_cmd, state, cfg)
    expected = 18000.0 * G0 / _max_thrust(vehicle, cfg, 1000.0)
    assert out.throttle.item() == pytest.approx(expected.item(), rel=1e-6)


def test_constructor_overrides_config(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1, mass=18000.0)
    a_cmd, roll_cmd = _cmd(1)
    floored = InnerLoop(min_throttle=0.9)
    out = floored(a_cmd, roll_cmd, state, cfg)
    assert out.throttle.item() == pytest.approx(0.9)


def test_differentiable_wrt_a_cmd(loop: InnerLoop, cfg: AppConfig) -> None:
    state = _state(1, mass=18000.0)
    a_cmd = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    out = loop(a_cmd, torch.zeros(1, dtype=torch.float64), state, cfg)
    (out.throttle.sum() + out.gimbal.sum()).backward()
    assert a_cmd.grad is not None
    assert torch.isfinite(a_cmd.grad).all()
