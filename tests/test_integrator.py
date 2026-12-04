from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from solitire.plant.dynamics import PlantModels
from solitire.plant.integrator import integrate_substeps, rk4_step
from solitire.plant.state import TruthState, zeros_state
from solitire.quat import boxplus, from_euler

G = 9.80665

# Fields of ``TruthState`` that carry real-valued dynamics.
_FLOAT_FIELDS = (
    "t",
    "p",
    "v",
    "q",
    "w",
    "m",
    "m_prop",
    "t_phase",
    "legs",
    "gimbal",
    "throttle",
    "fin",
)


class _StubAtmosphere:
    """Vacuum: zero density so no aerodynamic force is generated."""

    def __call__(self, alt: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(rho=torch.zeros_like(alt))


class _StubWind:
    def sample(self, t: torch.Tensor, alt: torch.Tensor, _args: object) -> torch.Tensor:
        return torch.zeros(t.shape[0], 3, dtype=t.dtype, device=t.device)


class _ZeroForce:
    """Force / moment model that contributes nothing (thrust, aero, fins, contact)."""

    def forces(self, state: TruthState, _air: object) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros(state.n, 3, dtype=state.p.dtype, device=state.p.device)
        return zero, zero.clone()

    def forces_moments(
        self, state: TruthState, _air: object = None, _wind: object = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros(state.n, 3, dtype=state.p.dtype, device=state.p.device)
        return zero, zero.clone()


class _StubVehicle:
    """Spherical inertia and no propellant consumption."""

    def inertia(self, m_prop: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(3, dtype=m_prop.dtype, device=m_prop.device)
        return eye.expand(m_prop.shape[0], 3, 3)

    def mdot(self, _alt: torch.Tensor, throttle: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(throttle)


def _stub_models() -> PlantModels:
    return PlantModels(
        vehicle=_StubVehicle(),
        atmosphere=_StubAtmosphere(),
        wind=_StubWind(),
        propulsion=_ZeroForce(),
        aero=_ZeroForce(),
        grid_fin=_ZeroForce(),
        contact=_ZeroForce(),
    )


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(gravity_m_s2=G)


def _state(
    n: int = 1,
    *,
    p=None,
    v=None,
    q=None,
    w=None,
    mode=None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> TruthState:
    s = zeros_state(n, dtype=dtype, device=device)
    s.m = torch.full((n,), 10.0, dtype=dtype, device=device)
    s.m_prop = torch.full((n,), 5.0, dtype=dtype, device=device)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype, device=device).reshape(n, 3)
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype, device=device).reshape(n, 3)
    if q is not None:
        s.q = torch.as_tensor(q, dtype=dtype, device=device).reshape(n, 4)
    if w is not None:
        s.w = torch.as_tensor(w, dtype=dtype, device=device).reshape(n, 3)
    if mode is not None:
        s.mode = torch.as_tensor(mode, dtype=torch.int64, device=device)
    return s


def test_free_fall_matches_analytic_solution() -> None:
    # With thrust / aero / contact all zero the motion is constant acceleration:
    # v = v0 + g t and p = p0 + v0 t + 0.5 g t^2, which RK4 reproduces exactly.
    models, cfg = _stub_models(), _cfg()
    p0 = [0.0, 0.0, -10_000.0]
    v0 = [3.0, -2.0, 1.0]
    state = _state(p=p0, v=v0)

    dt, n = 0.01, 10
    total = dt * n
    out = integrate_substeps(state, None, models, cfg, dt, n)

    p0_t = torch.tensor(p0, dtype=torch.float64)
    v0_t = torch.tensor(v0, dtype=torch.float64)
    expected_v = v0_t + torch.tensor([0.0, 0.0, G]) * total
    expected_p = (
        p0_t
        + v0_t * total
        + 0.5 * torch.tensor([0.0, 0.0, G]) * total**2
    )
    assert torch.allclose(out.v[0], expected_v, atol=1e-12)
    assert torch.allclose(out.p[0], expected_p, atol=1e-12)
    # Attitude, rates and mass are untouched while only gravity acts.
    assert torch.allclose(out.q[0], state.q[0], atol=1e-12)
    assert torch.allclose(out.w[0], state.w[0], atol=1e-12)
    assert out.m.item() == pytest.approx(state.m.item())
    # Time and phase time advance by the integrated span.
    assert out.t.item() == pytest.approx(total)
    assert out.t_phase.item() == pytest.approx(total)


def test_attitude_converges_at_fourth_order() -> None:
    # With constant body rate w, q(t) = q0 (x) Exp(w t) exactly.  The global
    # error of RK4 must shrink by ~2^4 when dt is halved.
    models, cfg = _stub_models(), _cfg()
    q0 = from_euler(
        torch.tensor([0.2], dtype=torch.float64),
        torch.tensor([-0.1], dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
    )
    w = torch.tensor([[0.4, -0.3, 0.6]], dtype=torch.float64)
    state = _state(p=[0.0, 0.0, -1_000.0], q=q0, w=w)
    total = 0.1
    exact = boxplus(q0, w * total)

    def error(dt: float) -> float:
        out = integrate_substeps(state, None, models, cfg, dt, int(round(total / dt)))
        return (out.q - exact).abs().max().item()

    err_coarse = error(0.02)
    err_fine = error(0.01)
    assert err_coarse > 0.0
    # Fourth order would give 16x; allow slack so the test is not brittle.
    assert err_coarse / err_fine > 10.0


def test_zero_substeps_is_identity() -> None:
    models, cfg = _stub_models(), _cfg()
    state = _state(p=[1.0, 2.0, -3.0], v=[0.5, -0.5, 1.0], mode=2)
    out = integrate_substeps(state, None, models, cfg, 0.005, 0)
    assert out is state or all(
        torch.equal(getattr(out, name), getattr(state, name)) for name in _FLOAT_FIELDS
    )
    assert torch.equal(out.mode, state.mode)


def test_substeps_equal_repeated_rk4() -> None:
    models, cfg = _stub_models(), _cfg()
    state = _state(
        n=2,
        p=[[0.0, 0.0, -500.0], [10.0, -5.0, -300.0]],
        v=[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]],
        w=[[0.1, 0.2, 0.3], [-0.2, 0.1, 0.05]],
        mode=[1, 3],
    )
    dt, n = 0.005, 4
    batched = integrate_substeps(state, None, models, cfg, dt, n)

    stepped = state
    for _ in range(n):
        stepped = rk4_step(stepped, None, models, cfg, dt)

    for name in _FLOAT_FIELDS:
        assert torch.equal(getattr(batched, name), getattr(stepped, name)), name
    assert torch.equal(batched.mode, stepped.mode)


def test_negative_substeps_raises() -> None:
    models, cfg = _stub_models(), _cfg()
    with pytest.raises(ValueError, match="n must be >= 0"):
        integrate_substeps(_state(), None, models, cfg, 0.005, -1)


def test_quaternion_stays_normalized_and_signed() -> None:
    models, cfg = _stub_models(), _cfg()
    state = _state(
        n=3,
        q=from_euler(
            torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64),
            torch.tensor([0.1, 0.4, -0.3], dtype=torch.float64),
            torch.tensor([0.2, 0.0, 0.5], dtype=torch.float64),
        ),
        w=[[0.5, -0.4, 0.3], [-0.2, 0.6, 0.1], [0.3, 0.3, -0.5]],
    )
    out = integrate_substeps(state, None, models, cfg, 0.005, 20)
    assert torch.allclose(out.q.norm(dim=-1), torch.ones(3, dtype=torch.float64), atol=1e-12)
    # SPEC §4 fixes the sign so the scalar part is non-negative.
    assert (out.q[:, 0] >= 0).all()


def test_non_floating_mode_preserved() -> None:
    models, cfg = _stub_models(), _cfg()
    state = _state(n=2, mode=[4, 7])
    out = rk4_step(state, None, models, cfg, 0.005)
    assert out.mode.dtype is torch.int64
    assert torch.equal(out.mode, state.mode)


def test_input_state_not_mutated() -> None:
    models, cfg = _stub_models(), _cfg()
    state = _state(
        n=2,
        p=[[0.0, 0.0, -100.0], [1.0, 2.0, -200.0]],
        w=[[0.1, 0.2, 0.3], [-0.3, 0.1, 0.2]],
        mode=[1, 2],
    )
    before = {name: getattr(state, name).clone() for name in (*_FLOAT_FIELDS, "mode")}
    rk4_step(state, None, models, cfg, 0.005)
    integrate_substeps(state, None, models, cfg, 0.005, 3)
    for name, value in before.items():
        assert torch.equal(getattr(state, name), value), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batched_shapes_and_dtype_preserved(dtype: torch.dtype) -> None:
    models, cfg = _stub_models(), _cfg()
    n = 4
    state = _state(n=n, p=[[0.0, 0.0, -100.0]] * n, w=[[0.1, 0.0, 0.0]] * n, dtype=dtype)
    out = rk4_step(state, None, models, cfg, 0.005)

    assert out.p.shape == (n, 3)
    assert out.v.shape == (n, 3)
    assert out.q.shape == (n, 4)
    assert out.w.shape == (n, 3)
    assert out.gimbal.shape == (n, 2)
    assert out.fin.shape == (n, 2)
    assert out.m.shape == (n,)
    for name in _FLOAT_FIELDS:
        assert getattr(out, name).dtype is dtype, name
    assert out.mode.dtype is torch.int64


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_preserved(device: str) -> None:
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip(f"{device} not available")
    models, cfg = _stub_models(), _cfg()
    state = _state(n=2, p=[[0.0, 0.0, -100.0]] * 2, w=[[0.1, 0.2, 0.3]] * 2, device=device)
    out = integrate_substeps(state, None, models, cfg, 0.005, 2)
    for name in _FLOAT_FIELDS:
        assert getattr(out, name).device.type == device, name
    assert out.mode.device.type == device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_empty_batch(device: str) -> None:
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip(f"{device} not available")
    models, cfg = _stub_models(), _cfg()
    out = rk4_step(_state(n=0, device=device), None, models, cfg, 0.005)
    assert out.p.shape == (0, 3)
    assert out.q.shape == (0, 4)
    assert out.m.shape == (0,)
