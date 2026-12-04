from __future__ import annotations

import math

import pytest
import torch

from solitire.config import AppConfig, load_config
from solitire.control.shield import Shield, ShieldedAction
from solitire.plant.state import TruthState, zeros_state
from solitire.plant.vehicle import VehicleModel
from solitire.quat import conjugate, from_euler, rotate

G0 = 9.80665


@pytest.fixture
def cfg() -> AppConfig:
    return load_config()


@pytest.fixture
def vehicle(cfg: AppConfig) -> VehicleModel:
    return VehicleModel.from_config(cfg.vehicle, dtype=torch.float64)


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


def _gravity(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.tensor([0.0, 0.0, G0], dtype=dtype)


def _fallback(n: int, dtype: torch.dtype = torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.zeros(n, 3, dtype=dtype), torch.zeros(n, dtype=dtype)


def _body_direction(a_cmd: torch.Tensor, state: TruthState) -> torch.Tensor:
    """Body-frame thrust direction implied by a (shielded) acceleration command."""
    force = (a_cmd - _gravity(a_cmd.dtype)) * state.m.unsqueeze(-1)
    body = rotate(conjugate(state.q), force)
    return body / body.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _tilt(a_cmd: torch.Tensor, state: TruthState) -> torch.Tensor:
    return torch.acos(_body_direction(a_cmd, state)[..., 0].clamp(-1.0, 1.0))


def _permissive(cfg: AppConfig) -> Shield:
    """Shield with hard vetoes effectively disabled, for projection tests."""
    return Shield(cfg, hard_tilt_margin=math.pi, hard_magnitude_margin=math.inf)


def test_output_shapes_dtype_and_mask(cfg: AppConfig) -> None:
    n = 4
    state = _state(n)
    out = Shield(cfg).project(
        torch.zeros(n, 3, dtype=torch.float64),
        torch.zeros(n, dtype=torch.float64),
        state,
        _fallback(n),
    )
    assert isinstance(out, ShieldedAction)
    assert out.a_cmd.shape == (n, 3)
    assert out.roll_cmd.shape == (n,)
    assert out.intervened.shape == (n,)
    assert out.intervened.dtype == torch.bool
    for tensor in (out.a_cmd, out.roll_cmd):
        assert tensor.dtype == torch.float64
        assert tensor.device == torch.device("cpu")


def test_empty_batch(cfg: AppConfig) -> None:
    out = Shield(cfg).project(
        torch.zeros(0, 3, dtype=torch.float64),
        torch.zeros(0, dtype=torch.float64),
        _state(0),
        _fallback(0),
    )
    assert out.a_cmd.shape == (0, 3)
    assert out.roll_cmd.shape == (0,)
    assert out.intervened.shape == (0,)
    assert out.intervened.dtype == torch.bool


def test_feasible_hover_passes_through(cfg: AppConfig) -> None:
    state = _state(1)
    a_cmd = torch.zeros(1, 3, dtype=torch.float64)
    out = Shield(cfg).project(a_cmd, torch.zeros(1, dtype=torch.float64), state, _fallback(1))
    assert not out.intervened.any()
    assert torch.equal(out.a_cmd, a_cmd)
    assert torch.equal(out.roll_cmd, torch.zeros(1, dtype=torch.float64))


def test_magnitude_clamped_to_thrust_envelope(cfg: AppConfig, vehicle: VehicleModel) -> None:
    shield = _permissive(cfg)
    alt = torch.tensor([1000.0], dtype=torch.float64)
    thrust_full = vehicle.thrust(alt, torch.ones_like(alt))

    # Above the ceiling: a huge upward (NED -Z) acceleration request.
    state = _state(1, mass=18000.0)
    a_cmd = torch.tensor([[0.0, 0.0, -500.0]], dtype=torch.float64)
    out = shield.project(a_cmd, torch.zeros(1, dtype=torch.float64), state, _fallback(1))
    force = ((out.a_cmd - _gravity()) * state.m.unsqueeze(-1)).norm()
    assert out.intervened.item()
    assert force.item() == pytest.approx(
        (cfg.vehicle.max_throttle * thrust_full).item(), rel=1e-6
    )

    # Below the floor: a light vehicle hovering needs less than min throttle.
    light = _state(1, mass=5000.0)
    out_low = shield.project(
        torch.zeros(1, 3, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        light,
        _fallback(1),
    )
    force_low = ((out_low.a_cmd - _gravity()) * light.m.unsqueeze(-1)).norm()
    assert out_low.intervened.item()
    assert force_low.item() == pytest.approx(
        (cfg.vehicle.min_throttle * thrust_full).item(), rel=1e-6
    )


def test_constructor_override_changes_envelope(cfg: AppConfig, vehicle: VehicleModel) -> None:
    shield = Shield(cfg, min_throttle=0.9, hard_magnitude_margin=math.inf)
    state = _state(1, mass=5000.0)
    out = shield.project(
        torch.zeros(1, 3, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        state,
        _fallback(1),
    )
    alt = torch.tensor([1000.0], dtype=torch.float64)
    thrust_full = vehicle.thrust(alt, torch.ones_like(alt))
    force = ((out.a_cmd - _gravity()) * state.m.unsqueeze(-1)).norm()
    assert force.item() == pytest.approx((0.9 * thrust_full).item(), rel=1e-6)


def test_tilt_clamped_to_gimbal_cone(cfg: AppConfig) -> None:
    state = _state(1)
    a_cmd = torch.tensor([[1000.0, 0.0, 0.0]], dtype=torch.float64)
    out = _permissive(cfg).project(
        a_cmd, torch.zeros(1, dtype=torch.float64), state, _fallback(1)
    )
    limit = cfg.vehicle.gimbal_limit_rad
    assert out.intervened.item()
    assert _tilt(out.a_cmd, state).item() == pytest.approx(limit, abs=1e-6)


def test_rate_limit_across_calls() -> None:
    max_step = 0.1
    shield = Shield(
        None,
        gimbal_limit=math.pi / 2,
        gimbal_slew_rate=1.0,
        policy_dt=max_step,
        hard_tilt_margin=math.pi,
    )
    state = _state(1)
    zero_roll = torch.zeros(1, dtype=torch.float64)

    first = shield.project(
        torch.zeros(1, 3, dtype=torch.float64), zero_roll, state, _fallback(1)
    )
    assert not first.intervened.item()

    previous = _body_direction(first.a_cmd, state)
    target = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float64)
    for _ in range(5):
        out = shield.project(target, zero_roll, state, _fallback(1))
        assert out.intervened.item()
        current = _body_direction(out.a_cmd, state)
        step = torch.acos((previous * current).sum(-1).clamp(-1.0, 1.0))
        assert step.item() == pytest.approx(max_step, abs=1e-6)
        previous = current

    # Enough calls to reach the target exactly; then no more intervention.
    for _ in range(40):
        out = shield.project(target, zero_roll, state, _fallback(1))
    assert not out.intervened.item()
    assert torch.allclose(out.a_cmd, target)


def test_reset_clears_rate_state() -> None:
    shield = Shield(
        None,
        gimbal_limit=math.pi / 2,
        gimbal_slew_rate=1.0,
        policy_dt=0.01,
        hard_tilt_margin=math.pi,
    )
    state = _state(1)
    zero_roll = torch.zeros(1, dtype=torch.float64)
    target = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float64)

    shield.project(torch.zeros(1, 3, dtype=torch.float64), zero_roll, state, _fallback(1))
    limited = shield.project(target, zero_roll, state, _fallback(1))
    assert limited.intervened.item()

    shield.reset()
    fresh = shield.project(target, zero_roll, state, _fallback(1))
    assert not fresh.intervened.item()
    assert torch.equal(fresh.a_cmd, target)


def test_hard_veto_returns_fallback(cfg: AppConfig) -> None:
    state = _state(1)
    a_cmd = torch.tensor([[1000.0, 0.0, 0.0]], dtype=torch.float64)
    a_fb = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    roll_fb = torch.tensor([0.5], dtype=torch.float64)
    shield = Shield(cfg, hard_tilt_margin=0.0, hard_magnitude_margin=math.inf)

    out = shield.project(a_cmd, torch.zeros(1, dtype=torch.float64), state, (a_fb, roll_fb))
    assert out.intervened.item()
    assert torch.equal(out.a_cmd, a_fb)
    assert torch.equal(out.roll_cmd, roll_fb)

    # A ShieldedAction is accepted as the fallback too.
    fallback = ShieldedAction(a_fb, roll_fb, torch.ones(1, dtype=torch.bool))
    out2 = shield.project(a_cmd, torch.zeros(1, dtype=torch.float64), state, fallback)
    assert torch.equal(out2.a_cmd, a_fb)
    assert torch.equal(out2.roll_cmd, roll_fb)


def test_roll_clamped(cfg: AppConfig) -> None:
    state = _state(1)
    roll = torch.tensor([1.2], dtype=torch.float64)
    out = Shield(cfg).project(
        torch.zeros(1, 3, dtype=torch.float64), roll, state, _fallback(1)
    )
    assert out.intervened.item()
    assert out.roll_cmd.item() == pytest.approx(1.0)


def test_non_finite_raises_by_default(cfg: AppConfig) -> None:
    state = _state(1)
    bad = torch.tensor([[float("nan"), 0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError):
        Shield(cfg).project(bad, torch.zeros(1, dtype=torch.float64), state, _fallback(1))


def test_non_finite_veto_when_configured(cfg: AppConfig) -> None:
    state = _state(1)
    a_fb = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    shield = Shield(cfg, veto_non_finite=True)
    bad = torch.tensor([[float("inf"), 0.0, 0.0]], dtype=torch.float64)
    out = shield.project(
        bad, torch.zeros(1, dtype=torch.float64), state, (a_fb, torch.zeros(1, dtype=torch.float64))
    )
    assert out.intervened.item()
    assert torch.equal(out.a_cmd, a_fb)
    assert torch.equal(out.roll_cmd, torch.zeros(1, dtype=torch.float64))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_throttle": 0.9, "max_throttle": 0.1},
        {"gimbal_limit": -0.1},
        {"gimbal_slew_rate": -1.0},
        {"policy_dt": -0.1},
        {"roll_limit": -1.0},
        {"hard_tilt_margin": -0.1},
        {"min_throttle": -0.1},
        {"max_throttle": 1.5},
    ],
)
def test_invalid_limits_raise(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Shield(None, **kwargs)


@pytest.mark.parametrize("which", ["vehicle", "env", "none"])
def test_accepts_bare_configs(cfg: AppConfig, which: str) -> None:
    target = {"vehicle": cfg.vehicle, "env": cfg.env, "none": None}[which]
    state = _state(1)
    a_cmd = torch.zeros(1, 3, dtype=torch.float64)
    out = Shield(target).project(
        a_cmd, torch.zeros(1, dtype=torch.float64), state, _fallback(1)
    )
    assert torch.equal(out.a_cmd, a_cmd)
    assert not out.intervened.item()


def test_explicit_vehicle_model(cfg: AppConfig, vehicle: VehicleModel) -> None:
    shield = Shield(None, vehicle=vehicle)
    state = _state(1)
    a_cmd = torch.zeros(1, 3, dtype=torch.float64)
    out = shield.project(a_cmd, torch.zeros(1, dtype=torch.float64), state, _fallback(1))
    assert not out.intervened.item()


def test_batch_rows_are_independent(cfg: AppConfig) -> None:
    n = 3
    state = _state(n)
    a_cmd = torch.zeros(n, 3, dtype=torch.float64)
    a_cmd[1, 0] = 1000.0
    out = _permissive(cfg).project(
        a_cmd, torch.zeros(n, dtype=torch.float64), state, _fallback(n)
    )
    assert out.intervened.tolist() == [False, True, False]
    assert torch.equal(out.a_cmd[0], a_cmd[0])
    assert torch.equal(out.a_cmd[2], a_cmd[2])
    assert not torch.equal(out.a_cmd[1], a_cmd[1])


def test_deterministic(cfg: AppConfig) -> None:
    state = _state(2)
    a_cmd = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, -500.0]], dtype=torch.float64)
    roll = torch.tensor([0.2, -0.4], dtype=torch.float64)
    out1 = Shield(cfg).project(a_cmd, roll, state, _fallback(2))
    out2 = Shield(cfg).project(a_cmd, roll, state, _fallback(2))
    assert torch.equal(out1.a_cmd, out2.a_cmd)
    assert torch.equal(out1.roll_cmd, out2.roll_cmd)
    assert torch.equal(out1.intervened, out2.intervened)


def test_does_not_mutate_inputs(cfg: AppConfig) -> None:
    state = _state(1)
    a_cmd = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64)
    roll = torch.tensor([0.3], dtype=torch.float64)
    a0, r0 = a_cmd.clone(), roll.clone()
    p0, q0, m0 = state.p.clone(), state.q.clone(), state.m.clone()

    Shield(cfg).project(a_cmd, roll, state, _fallback(1))

    assert torch.equal(a_cmd, a0)
    assert torch.equal(roll, r0)
    assert torch.equal(state.p, p0)
    assert torch.equal(state.q, q0)
    assert torch.equal(state.m, m0)


def test_float32_preserves_dtype(cfg: AppConfig) -> None:
    state = _state(2, dtype=torch.float32)
    out = Shield(cfg).project(
        torch.zeros(2, 3, dtype=torch.float32),
        torch.zeros(2, dtype=torch.float32),
        state,
        _fallback(2, torch.float32),
    )
    assert out.a_cmd.dtype == torch.float32
    assert out.roll_cmd.dtype == torch.float32


def test_non_positive_mass_passes_through(cfg: AppConfig) -> None:
    state = _state(1, mass=0.0)
    a_cmd = torch.zeros(1, 3, dtype=torch.float64)
    out = Shield(cfg).project(
        a_cmd, torch.zeros(1, dtype=torch.float64), state, _fallback(1)
    )
    assert torch.equal(out.a_cmd, a_cmd)
    assert not out.intervened.item()


def test_mismatched_shape_raises(cfg: AppConfig) -> None:
    state = _state(2)
    with pytest.raises(ValueError):
        Shield(cfg).project(
            torch.zeros(1, 3, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            state,
            _fallback(1),
        )


def test_bad_fallback_type_raises(cfg: AppConfig) -> None:
    with pytest.raises(TypeError):
        Shield(cfg).project(
            torch.zeros(1, 3, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            _state(1),
            torch.zeros(1, 3, dtype=torch.float64),  # type: ignore[arg-type]
        )
