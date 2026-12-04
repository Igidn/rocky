from __future__ import annotations

import pytest
import torch

from solitire.config import RewardConfig, RewardWeights, load_config
from solitire.env.phase import Mode
from solitire.env.reward import RewardBreakdown, RewardModel
from solitire.plant.state import TruthState, zeros_state
from solitire.quat import from_euler

DTYPE = torch.float64


def _batch(value, n: int, dim: int) -> torch.Tensor:
    """A ``(n, dim)`` tensor, broadcasting a single ``dim``-vector across the batch."""
    t = torch.as_tensor(value, dtype=DTYPE)
    if t.numel() == dim:
        return t.reshape(1, dim).expand(n, dim).clone()
    return t.reshape(n, dim)


def _state(
    n: int = 1,
    *,
    mode: int = int(Mode.ASCENT),
    p=None,
    v=None,
    q=None,
    w=None,
    throttle=None,
) -> TruthState:
    s = zeros_state(n, dtype=DTYPE)
    s.mode = torch.full((n,), mode, dtype=torch.int64)
    if p is not None:
        s.p = _batch(p, n, 3)
    if v is not None:
        s.v = _batch(v, n, 3)
    if w is not None:
        s.w = _batch(w, n, 3)
    if q is not None:
        s.q = torch.as_tensor(q, dtype=DTYPE).reshape(n, 4)
    if throttle is not None:
        s.throttle = _batch(throttle, n, 1).squeeze(-1)
    return s


def _only(**weights: float) -> RewardModel:
    """A reward model with just the requested dense weight(s) and no shaping."""
    return RewardModel(
        RewardConfig(weights=RewardWeights(**weights), potential_shaping=False)
    )


class _RefProvider:
    """Duck-typed reference provider: ``reference(state) -> (p_ref, v_ref, a_ref)``."""

    def __init__(self, p_ref, v_ref, a_ref):
        self._p = p_ref
        self._v = v_ref
        self._a = a_ref

    def reference(self, state: TruthState):
        n = state.n
        return _batch(self._p, n, 3), _batch(self._v, n, 3), _batch(self._a, n, 3)


def _zeros_ref(n: int = 1):
    z = torch.zeros(n, 3, dtype=DTYPE)
    return z, z, z


# -- zero error ---------------------------------------------------------------


def test_zero_error_same_state_has_no_dense_cost() -> None:
    state = _state(p=[10.0, -5.0, -100.0], v=[3.0, 2.0, -4.0], throttle=0.0)
    a_ref = torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE)
    ref = _RefProvider(state.p, state.v, a_ref)
    model = RewardModel(
        RewardConfig(
            weights=RewardWeights(
                position=1.0, velocity=0.5, attitude=0.2, rate=0.05, throttle=0.01, action_rate=0.05
            ),
            potential_shaping=True,
            discount=0.99,
        )
    )
    cmd = torch.zeros(1, 5, dtype=DTYPE)
    out = model.breakdown(
        state, state, cmd, ref=ref, prev_action=torch.zeros(1, 5, dtype=DTYPE)
    )
    assert torch.allclose(out.total, torch.zeros(1, dtype=DTYPE))
    for name in ("position", "velocity", "attitude", "rate", "throttle", "action_rate", "shaping"):
        assert torch.allclose(getattr(out, name), torch.zeros(1, dtype=DTYPE)), name


# -- dense terms --------------------------------------------------------------


def test_position_term_grows_with_error() -> None:
    model = _only(position=2.0)
    near = _state(p=[1.0, 0.0, 0.0])
    far = _state(p=[3.0, 0.0, 0.0])
    a = model.breakdown(near, near, None, ref=_zeros_ref()).position.item()
    b = model.breakdown(far, far, None, ref=_zeros_ref()).position.item()
    assert a == -2.0
    assert b == -18.0
    assert b < a < 0.0


def test_velocity_term_grows_with_error() -> None:
    model = _only(velocity=0.5)
    slow = _state(v=[2.0, 0.0, 0.0])
    fast = _state(v=[4.0, 0.0, 0.0])
    a = model.breakdown(slow, slow, None, ref=_zeros_ref()).velocity.item()
    b = model.breakdown(fast, fast, None, ref=_zeros_ref()).velocity.item()
    assert a == -2.0
    assert b == -8.0
    assert b < a < 0.0


def test_attitude_term_grows_as_nose_leaves_reference() -> None:
    model = _only(attitude=1.0)
    a_ref = torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE)
    ref = (torch.zeros(1, 3, dtype=DTYPE), torch.zeros(1, 3, dtype=DTYPE), a_ref)
    zero = torch.zeros(1, dtype=DTYPE)

    def pitched(angle: float) -> TruthState:
        pitch = torch.full((1,), angle, dtype=DTYPE)
        return _state(q=from_euler(zero, pitch, zero))

    aligned = model.breakdown(pitched(0.0), pitched(0.0), None, ref=ref).attitude.item()
    tilted = model.breakdown(pitched(0.5), pitched(0.5), None, ref=ref).attitude.item()
    more = model.breakdown(pitched(1.0), pitched(1.0), None, ref=ref).attitude.item()
    assert aligned == 0.0
    assert more < tilted < aligned


def test_attitude_term_is_zero_for_zero_reference_direction() -> None:
    model = _only(attitude=1.0)
    state = _state(q=from_euler(*(torch.zeros(1, dtype=DTYPE),) * 3))
    out = model.breakdown(state, state, None, ref=_zeros_ref())
    assert out.attitude.item() == 0.0


def test_rate_term_grows_with_body_rate() -> None:
    model = _only(rate=0.5)
    slow = _state(w=[0.1, 0.0, 0.0])
    fast = _state(w=[0.4, 0.0, 0.0])
    a = model.breakdown(slow, slow, None).rate.item()
    b = model.breakdown(fast, fast, None).rate.item()
    assert a == pytest.approx(-0.5 * 0.01)
    assert b == pytest.approx(-0.5 * 0.16)
    assert b < a < 0.0


def test_throttle_term_is_linear_and_negative() -> None:
    model = _only(throttle=2.0)
    low = _state(throttle=0.25)
    high = _state(throttle=1.0)
    a = model.breakdown(low, low, None).throttle.item()
    b = model.breakdown(high, high, None).throttle.item()
    assert a == -0.5
    assert b == -2.0
    assert b < a < 0.0


def test_action_rate_term_uses_previous_action() -> None:
    model = _only(action_rate=1.0)
    cmd = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=DTYPE)
    same = model.breakdown(_state(), _state(), cmd, prev_action=cmd).action_rate.item()
    moved = model.breakdown(
        _state(), _state(), cmd, prev_action=torch.zeros(1, 5, dtype=DTYPE)
    ).action_rate.item()
    assert same == 0.0
    assert moved == -1.0
    assert moved < same


# -- per-mode weights ---------------------------------------------------------


def _mode_state(mode: Mode) -> TruthState:
    pitch = torch.full((1,), 0.5, dtype=DTYPE)
    zero = torch.zeros(1, dtype=DTYPE)
    return _state(mode=int(mode), p=[1.0, 0.0, 0.0], q=from_euler(zero, pitch, zero))


def test_mode_weight_overrides_change_relative_contribution() -> None:
    model = RewardModel(load_config().reward)
    ref = (
        torch.zeros(1, 3, dtype=DTYPE),
        torch.zeros(1, 3, dtype=DTYPE),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),
    )
    base_state = _mode_state(Mode.ASCENT)
    entry_state = _mode_state(Mode.ENTRY)
    landing_state = _mode_state(Mode.LANDING_BURN)

    base = model.breakdown(base_state, base_state, None, ref=ref)
    entry = model.breakdown(entry_state, entry_state, None, ref=ref)
    landing = model.breakdown(landing_state, landing_state, None, ref=ref)

    # Entry prioritises attitude and de-emphasises position.
    assert entry.attitude < base.attitude
    assert entry.position > base.position
    # Landing prioritises terminal accuracy.
    assert landing.position < base.position
    assert landing.velocity <= base.velocity


# -- terminal terms -----------------------------------------------------------


def _terminal_model() -> RewardModel:
    return RewardModel(
        RewardConfig(
            weights=RewardWeights(),
            terminal_bonus=100.0,
            crash_penalty=250.0,
            potential_shaping=False,
        )
    )


def test_terminal_bonus_and_crash_penalty_are_exact_and_mutually_exclusive() -> None:
    model = _terminal_model()
    state = _state(mode=Mode.TERMINAL)

    success = model.breakdown(state, state, None, success=True)
    crash = model.breakdown(state, state, None, crash=True)
    neither = model.breakdown(state, state, None)

    assert success.terminal.item() == 100.0
    assert success.crash.item() == 0.0
    assert success.total.item() == 100.0  # applied exactly once

    assert crash.crash.item() == -250.0
    assert crash.terminal.item() == 0.0
    assert crash.total.item() == -250.0

    # TERMINAL mode alone never implies success: the flags are inputs.
    assert neither.terminal.item() == 0.0
    assert neither.crash.item() == 0.0


def test_terminal_flags_apply_per_environment() -> None:
    model = _terminal_model()
    state = _state(n=3, mode=Mode.TERMINAL)
    out = model.breakdown(
        state,
        state,
        None,
        success=torch.tensor([True, False, False]),
        crash=torch.tensor([False, True, False]),
    )
    assert out.terminal.tolist() == [100.0, 0.0, 0.0]
    assert out.crash.tolist() == [0.0, -250.0, 0.0]


# -- potential-based shaping --------------------------------------------------


def test_potential_shaping_disabled_is_zero() -> None:
    model = RewardModel(
        RewardConfig(weights=RewardWeights(position=1.0), potential_shaping=False)
    )
    prev = _state(p=[10.0, 0.0, 0.0])
    state = _state(p=[1.0, 0.0, 0.0])
    assert model.breakdown(prev, state, None).shaping.item() == 0.0


def test_potential_shaping_rewards_progress_toward_reference() -> None:
    model = RewardModel(
        RewardConfig(
            weights=RewardWeights(position=1.0),
            potential_shaping=True,
            discount=0.9,
        )
    )
    prev = _state(p=[10.0, 0.0, 0.0])
    state = _state(p=[1.0, 0.0, 0.0])

    closer = model.breakdown(prev, state, None).shaping
    # phi = -||p||^2:  0.9 * (-1) - (-100)
    assert torch.allclose(closer, torch.tensor([99.1], dtype=DTYPE))

    farther = model.breakdown(state, prev, None).shaping
    assert farther.item() < 0.0

    # Same state is not zero for gamma < 1: F = (gamma - 1) * Phi(s).
    same = model.breakdown(state, state, None).shaping
    assert torch.allclose(same, torch.tensor([0.1], dtype=DTYPE))


def test_potential_shaping_uses_velocity_potential_too() -> None:
    model = RewardModel(
        RewardConfig(
            weights=RewardWeights(velocity=1.0),
            potential_shaping=True,
            discount=0.5,
        )
    )
    prev = _state(v=[4.0, 0.0, 0.0])
    state = _state(v=[1.0, 0.0, 0.0])
    # phi = -||v||^2:  0.5 * (-1) - (-16)
    assert torch.allclose(
        model.breakdown(prev, state, None).shaping, torch.tensor([15.5], dtype=DTYPE)
    )


# -- previous-action cache ----------------------------------------------------


def test_action_rate_uses_cache_and_reset_clears_it() -> None:
    model = RewardModel(
        RewardConfig(weights=RewardWeights(action_rate=1.0), potential_shaping=False)
    )
    state = _state()
    cmd = torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0]], dtype=DTYPE)

    first = model.breakdown(state, state, cmd).action_rate  # cache empty -> zeros
    assert first.item() == -5.0

    second = model.breakdown(state, state, cmd).action_rate  # cache == cmd
    assert second.item() == 0.0

    model.reset()
    third = model.breakdown(state, state, cmd).action_rate
    assert third.item() == -5.0


def test_explicit_prev_action_overrides_cache() -> None:
    model = RewardModel(
        RewardConfig(weights=RewardWeights(action_rate=1.0), potential_shaping=False)
    )
    state = _state()
    cmd = torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0]], dtype=DTYPE)
    model.breakdown(state, state, cmd)  # seed the cache with cmd

    out = model.breakdown(state, state, cmd, prev_action=torch.zeros(1, 5, dtype=DTYPE))
    assert out.action_rate.item() == -5.0


# -- batching -----------------------------------------------------------------


def test_batched_rewards_are_independent() -> None:
    model = RewardModel(load_config().reward)
    n = 3
    state = _state(
        n=n,
        p=[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
        v=[[1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 0.5]],
        w=[[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]],
        throttle=[0.2, 0.5, 1.0],
    )
    state.mode = torch.tensor(
        [int(Mode.ASCENT), int(Mode.ENTRY), int(Mode.LANDING_BURN)], dtype=torch.int64
    )
    state.q = from_euler(
        torch.zeros(n, dtype=DTYPE),
        torch.tensor([0.1, 0.4, -0.2], dtype=DTYPE),
        torch.zeros(n, dtype=DTYPE),
    )
    prev = state.index(torch.arange(n))
    prev.p = prev.p + 1.0
    cmd = torch.arange(1.0, 16.0, dtype=DTYPE).reshape(n, 5)
    prev_action = torch.arange(-5.0, 10.0, dtype=DTYPE).reshape(n, 5)

    full = model.breakdown(prev, state, cmd, ref=_zeros_ref(n), prev_action=prev_action)
    for i in range(n):
        sub = model.breakdown(
            prev.index([i]),
            state.index([i]),
            cmd[i : i + 1],
            ref=_zeros_ref(),
            prev_action=prev_action[i : i + 1],
        )
        for name, value in full.index([i]).as_dict().items():
            assert torch.allclose(value, sub.as_dict()[name]), f"env {i}: {name}"


# -- breakdown container ------------------------------------------------------


def test_breakdown_total_dict_index_and_to() -> None:
    model = RewardModel(
        RewardConfig(
            weights=RewardWeights(
                position=1.0, velocity=0.5, attitude=0.2, rate=0.05, throttle=0.01, action_rate=0.05
            ),
            terminal_bonus=10.0,
            crash_penalty=20.0,
            potential_shaping=True,
        )
    )
    n = 2
    state = _state(
        n=n,
        p=[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        v=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        w=[[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]],
        throttle=[0.3, 0.6],
    )
    prev = _state(n=n, p=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cmd = torch.arange(1.0, 11.0, dtype=DTYPE).reshape(n, 5)
    out = model.breakdown(
        prev,
        state,
        cmd,
        ref=_zeros_ref(n),
        prev_action=torch.zeros(n, 5, dtype=DTYPE),
        success=torch.tensor([True, False]),
        crash=torch.tensor([False, True]),
    )

    terms = [
        out.position,
        out.velocity,
        out.attitude,
        out.rate,
        out.throttle,
        out.action_rate,
        out.shaping,
        out.terminal,
        out.crash,
    ]
    assert torch.allclose(out.total, sum(terms))
    assert out.n == n
    assert len(out) == n

    d = out.as_dict()
    assert set(d) == {
        "position",
        "velocity",
        "attitude",
        "rate",
        "throttle",
        "action_rate",
        "shaping",
        "terminal",
        "crash",
        "total",
    }
    assert torch.allclose(d["total"], out.total)
    assert torch.equal(d["position"], out.position)

    sub = out.index(torch.tensor([1]))
    assert isinstance(sub, RewardBreakdown)
    assert sub.n == 1
    assert torch.equal(sub.position, out.position[1:2])

    moved = out.to("cpu")
    assert isinstance(moved, RewardBreakdown)
    assert torch.allclose(moved.total, out.total)


# -- reference providers ------------------------------------------------------


def test_duck_typed_reference_provider_matches_tuple_reference() -> None:
    cfg = RewardConfig(
        weights=RewardWeights(position=1.0, velocity=1.0, attitude=1.0),
        potential_shaping=False,
    )
    p_ref = torch.tensor([1.0, -2.0, 3.0], dtype=DTYPE)
    v_ref = torch.tensor([0.5, 0.0, -1.0], dtype=DTYPE)
    a_ref = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
    pitch = torch.full((1,), 0.3, dtype=DTYPE)
    zero = torch.zeros(1, dtype=DTYPE)
    state = _state(p=[2.0, 2.0, 2.0], v=[-1.0, 0.0, 1.0], q=from_euler(zero, pitch, zero))

    from_provider = RewardModel(cfg).breakdown(
        state, state, None, ref=_RefProvider(p_ref, v_ref, a_ref)
    )
    from_tuple = RewardModel(cfg).breakdown(state, state, None, ref=(p_ref, v_ref, a_ref))
    for name in ("position", "velocity", "attitude"):
        assert torch.allclose(getattr(from_provider, name), getattr(from_tuple, name)), name


def test_none_reference_is_treated_as_zero_reference() -> None:
    model = RewardModel(
        RewardConfig(weights=RewardWeights(position=1.0, attitude=1.0), potential_shaping=False)
    )
    state = _state(p=[3.0, 4.0, 0.0])
    out = model.breakdown(state, state, None, ref=None)
    assert out.position.item() == -25.0
    assert out.attitude.item() == 0.0


# -- config resolution --------------------------------------------------------


def test_app_config_and_reward_config_are_both_accepted() -> None:
    app = load_config()
    assert RewardModel(app).cfg is app.reward
    assert RewardModel(app.reward).cfg is app.reward


def test_per_call_config_overrides_constructor() -> None:
    model = RewardModel(RewardConfig(weights=RewardWeights()))
    state = _state(p=[2.0, 0.0, 0.0])
    assert model.breakdown(state, state, None).position.item() == 0.0

    override = RewardConfig(weights=RewardWeights(position=1.0), potential_shaping=False)
    assert model.breakdown(state, state, None, cfg=override).position.item() == -4.0
