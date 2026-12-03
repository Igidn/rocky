from __future__ import annotations

import math

import pytest
import torch

from solitire.config import VehicleConfig, load_config, validate_config
from solitire.plant.atmosphere import isa
from solitire.plant.propulsion import PropulsionModel, PropulsionState
from solitire.plant.state import zeros_state
from solitire.plant.vehicle import VehicleModel


@pytest.fixture
def cfg() -> VehicleConfig:
    return load_config().vehicle


@pytest.fixture
def vehicle(cfg: VehicleConfig) -> VehicleModel:
    return VehicleModel.from_config(cfg, dtype=torch.float64)


@pytest.fixture
def prop(vehicle: VehicleModel, cfg: VehicleConfig) -> PropulsionModel:
    return PropulsionModel(vehicle, cfg)


def _state(n: int = 1, *, throttle: float = 0.0, dtype: torch.dtype = torch.float64):
    s = zeros_state(n, dtype=dtype)
    s.throttle = torch.full((n,), throttle, dtype=dtype)
    return s

def test_config_loads_and_validates() -> None:
    cfg = load_config()
    validate_config(cfg)
    assert cfg.vehicle.throttle_spool_tau_s > 0.0
    assert cfg.vehicle.gimbal_limit_rad > 0.0


def test_from_config_matches_vehicle(prop: PropulsionModel, vehicle: VehicleModel) -> None:
    assert prop.min_throttle == pytest.approx(vehicle.min_throttle)
    assert prop.max_throttle == pytest.approx(vehicle.max_throttle)
    assert prop.gimbal_limit == pytest.approx(vehicle.params.gimbal_limit_rad)
    # Default moment arm is half the vehicle length (CG at centre).
    assert prop.cg_to_engine_m == pytest.approx(0.5 * vehicle.params.length_m)

def test_spool_moves_toward_command(prop: PropulsionModel) -> None:
    state = _state(throttle=0.0)
    cmd = torch.tensor([1.0], dtype=torch.float64)
    new = prop.step(cmd, state, dt=0.005)
    # First-order lag with tau=0.25s: alpha = 1 - exp(-0.005/0.25).
    alpha = 1.0 - math.exp(-0.005 / prop.vehicle.params.throttle_spool_tau_s)
    assert new.item() == pytest.approx(alpha, rel=1e-9)
    assert 0.0 < new.item() < 1.0


def test_spool_clamps_to_min_when_on(prop: PropulsionModel) -> None:
    state = _state(throttle=prop.min_throttle)
    # Command below min but positive -> target is min, so no change.
    cmd = torch.tensor([0.1], dtype=torch.float64)
    new = prop.step(cmd, state, dt=0.01)
    assert new.item() == pytest.approx(prop.min_throttle)


def test_spool_engine_off_targets_zero(prop: PropulsionModel) -> None:
    state = _state(throttle=0.8)
    new = prop.step(torch.zeros(1, dtype=torch.float64), state, dt=0.05)
    # Off command spools toward 0 (not toward min throttle).
    assert new.item() < 0.8
    assert new.item() >= 0.0


def test_spool_zero_dt_is_noop(prop: PropulsionModel) -> None:
    state = _state(throttle=0.3)
    new = prop.step(torch.tensor([1.0], dtype=torch.float64), state, dt=0.0)
    assert new.item() == pytest.approx(0.3)


def test_spool_converges_to_command(prop: PropulsionModel) -> None:
    state = _state(throttle=0.0)
    cmd = torch.tensor([0.7], dtype=torch.float64)
    for _ in range(2000):  # 10 s at 5 ms
        state.throttle = prop.step(cmd, state, 0.005)
    assert state.throttle.item() == pytest.approx(0.7, abs=1e-6)

def test_gimbal_clamps_to_limit(prop: PropulsionModel) -> None:
    state = _state()
    big = torch.full((1, 2), 10.0, dtype=torch.float64)
    new = prop.step_gimbal(big, state, dt=1.0)
    assert new.abs().max().item() <= prop.gimbal_limit + 1e-12


def test_gimbal_respects_slew_rate(prop: PropulsionModel) -> None:
    state = _state()
    cmd = torch.tensor([[prop.gimbal_limit, -prop.gimbal_limit]], dtype=torch.float64)
    dt = 0.005
    new = prop.step_gimbal(cmd, state, dt=dt)
    max_step = prop.vehicle.params.gimbal_slew_rad_s * dt
    assert new.abs().max().item() <= max_step + 1e-12


def test_gimbal_zero_dt_is_noop(prop: PropulsionModel) -> None:
    state = _state()
    cmd = torch.tensor([[0.05, 0.05]], dtype=torch.float64)
    new = prop.step_gimbal(cmd, state, dt=0.0)
    assert torch.allclose(new, state.gimbal)

def test_forces_zero_throttle_is_zero(prop: PropulsionModel) -> None:
    state = _state(throttle=0.0)
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, moment = prop.forces(state, air)
    assert force.shape == (1, 3) and moment.shape == (1, 3)
    assert torch.allclose(force, torch.zeros_like(force))
    assert torch.allclose(moment, torch.zeros_like(moment))


def test_forces_full_throttle_sea_level(prop: PropulsionModel) -> None:
    state = _state(throttle=1.0)
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, moment = prop.forces(state, air)
    # No gimbal / misalignment -> thrust along +body X at the SL thrust value.
    assert force[0, 0].item() == pytest.approx(prop.vehicle.params.thrust_sl_n, rel=1e-9)
    assert force[0, 1].item() == pytest.approx(0.0, abs=1e-9)
    assert force[0, 2].item() == pytest.approx(0.0, abs=1e-9)
    assert torch.allclose(moment, torch.zeros_like(moment))


def test_forces_gimbal_produces_moment(prop: PropulsionModel) -> None:
    state = _state(throttle=1.0)
    state.gimbal = torch.tensor([[0.02, 0.0]], dtype=torch.float64)  # pitch
    air = isa(torch.zeros(1, dtype=torch.float64))
    force, moment = prop.forces(state, air)
    # A pitch gimbal tilts thrust toward -Z and produces a moment about body Y.
    assert force[0, 2].item() < 0.0
    assert moment[0, 1].item() != pytest.approx(0.0)
    # r = [-cg, 0, 0] so moment = r x force -> moment_y = cg * force_z exactly.
    assert moment[0, 1].item() == pytest.approx(prop.cg_to_engine_m * force[0, 2].item())


def test_forces_misalignment_adds_bias(prop: PropulsionModel) -> None:
    state = _state(throttle=1.0)
    air = isa(torch.zeros(1, dtype=torch.float64))
    prop.set_misalignment(torch.tensor([[0.0, 0.03]], dtype=torch.float64))
    force, _ = prop.forces(state, air)
    assert force[0, 1].item() > 0.0  # yaw bias tilts thrust toward +Y

def test_misalignment_zero_when_disabled(prop: PropulsionModel) -> None:
    # Shipped config has 0 misalignment.
    mis = prop.sample_misalignment(4, key=0)
    assert mis.shape == (4, 2)
    assert torch.allclose(mis, torch.zeros_like(mis))


def test_misalignment_deterministic_and_sized() -> None:
    cfg = VehicleConfig(thrust_misalignment_deg=0.5)  # type: ignore[arg-type]
    model = PropulsionModel.from_config(cfg, dtype=torch.float64)
    a = model.sample_misalignment(8, key=torch.Generator().manual_seed(3))
    b = model.sample_misalignment(8, key=torch.Generator().manual_seed(3))
    assert a.shape == (8, 2)
    assert torch.equal(a, b)
    # sigma = radians(0.5) ~ 0.0087; samples are small.
    assert a.abs().max().item() < 0.1

def test_propulsion_state_roundtrip() -> None:
    truth = _state(n=3, throttle=0.5)
    truth.gimbal = torch.tensor([[0.01, 0.0], [0.0, 0.02], [0.0, 0.0]], dtype=torch.float64)
    ps = PropulsionState.from_truth(truth)
    assert ps.n == 3 and len(ps) == 3
    # from_truth shares the throttle/gimbal tensors, zeros misalignment.
    assert torch.equal(ps.throttle, truth.throttle)
    assert torch.allclose(ps.misalignment, torch.zeros_like(ps.misalignment))
    # apply writes the actuator state back into a truth state.
    ps.throttle = torch.full((3,), 0.9, dtype=torch.float64)
    applied = ps.apply(truth)
    assert torch.allclose(applied.throttle, torch.full((3,), 0.9, dtype=torch.float64))
    assert torch.equal(applied.gimbal, truth.gimbal)
    # original truth untouched
    assert torch.allclose(truth.throttle, torch.full((3,), 0.5, dtype=torch.float64))


def test_propulsion_state_index_and_to() -> None:
    ps = PropulsionState(
        throttle=torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
        gimbal=torch.zeros(3, 2, dtype=torch.float64),
        misalignment=torch.zeros(3, 2, dtype=torch.float64),
    )
    sub = ps.index(torch.tensor([0, 2]))
    assert sub.n == 2
    assert sub.throttle.tolist() == pytest.approx([0.1, 0.3])

def test_batched_matches_scalar(prop: PropulsionModel) -> None:
    state = _state(n=3, throttle=0.2)
    state.gimbal = torch.tensor(
        [[0.01, 0.0], [0.0, -0.01], [0.02, 0.01]], dtype=torch.float64
    )
    air = isa(torch.zeros(3, dtype=torch.float64))
    force, moment = prop.forces(state, air)
    for i in range(3):
        f_i, m_i = prop.forces(
            state.index(torch.tensor([i])),
            isa(torch.zeros(1, dtype=torch.float64)),
        )
        assert torch.allclose(f_i[0], force[i], rtol=1e-9)
        assert torch.allclose(m_i[0], moment[i], rtol=1e-9)


def test_step_is_deterministic(prop: PropulsionModel) -> None:
    state = _state(throttle=0.1)
    cmd = torch.tensor([0.9], dtype=torch.float64)
    a = prop.step(cmd, state, 0.005)
    b = prop.step(cmd, state, 0.005)
    assert torch.equal(a, b)
