from __future__ import annotations

import pytest
import torch

from solitire.config import PolicyConfig
from solitire.env.obs import OBS_DIM
from solitire.policy.sequence import TRIGGER_EVERY, SequencePolicy
from solitire.policy.types import TRIGGER_DIM, PolicyOutput

TRUNKS = ("mlp", "gru", "mamba", "transformer")
HIDDEN = 16


def _policy(trunk: str = "gru", **overrides: object) -> SequencePolicy:
    values: dict[str, object] = {
        "trunk": trunk,
        "hidden_size": HIDDEN,
        "num_layers": 2,
        "context_window": 8,
    }
    values.update(overrides)
    return SequencePolicy(PolicyConfig(**values))  # type: ignore[arg-type]


def _stack(outputs: list[PolicyOutput]) -> PolicyOutput:
    return PolicyOutput(
        a_mean=torch.stack([output.a_mean for output in outputs]),
        a_log_std=torch.stack([output.a_log_std for output in outputs]),
        trigger_logits=torch.stack([output.trigger_logits for output in outputs]),
        value=torch.stack([output.value for output in outputs]),
    )


def _assert_outputs_close(left: PolicyOutput, right: PolicyOutput) -> None:
    assert torch.allclose(left.a_mean, right.a_mean)
    assert torch.allclose(left.a_log_std, right.a_log_std)
    assert torch.allclose(left.trigger_logits, right.trigger_logits)
    assert torch.allclose(left.value, right.value)


@pytest.mark.parametrize("trunk", TRUNKS)
def test_act_returns_finite_hybrid_outputs(trunk: str) -> None:
    policy = _policy(trunk)
    obs = torch.randn(5, 3, OBS_DIM)

    output, state = policy.act(obs)

    assert output.a_mean.shape == (5, 3, policy.action_dim)
    assert output.a_log_std.shape == (5, 3, policy.action_dim)
    assert output.trigger_logits.shape == (5, 3, TRIGGER_DIM)
    assert output.value.shape == (5, 3)
    for tensor in (
        output.a_mean,
        output.a_log_std,
        output.trigger_logits,
        output.value,
    ):
        assert torch.isfinite(tensor).all()
    assert torch.equal(state.step, torch.full((3,), 5))


@pytest.mark.parametrize("trunk", TRUNKS)
def test_one_shot_and_stepwise_rollouts_match(trunk: str) -> None:
    policy = _policy(trunk)
    torch.manual_seed(0)
    obs = torch.randn(6, 2, OBS_DIM)

    batched, batched_state = policy.act(obs)

    state = policy.initial_state(2)
    steps = []
    for index in range(obs.shape[0]):
        output, state = policy.act(obs[index], state)
        steps.append(output)
    stepwise = _stack(steps)

    _assert_outputs_close(batched, stepwise)
    assert torch.equal(batched_state.step, state.step)


@pytest.mark.parametrize("trunk", TRUNKS)
def test_state_carry_is_deterministic(trunk: str) -> None:
    policy = _policy(trunk)
    torch.manual_seed(0)
    obs = torch.randn(4, 2, OBS_DIM)

    first, first_state = policy.act(obs, policy.initial_state(2))
    second, second_state = policy.act(obs, policy.initial_state(2))

    _assert_outputs_close(first, second)
    assert torch.equal(first_state.step, second_state.step)


@pytest.mark.parametrize("trunk", ["gru", "transformer"])
def test_evaluate_actions_matches_act(trunk: str) -> None:
    policy = _policy(trunk)
    torch.manual_seed(0)
    obs = torch.randn(4, 2, OBS_DIM)
    actions = torch.randn(4, 2, policy.action_dim)
    triggers = torch.rand(4, 2, TRIGGER_DIM) > 0.5

    acted, acted_state = policy.act(obs, policy.initial_state(2))
    scored, scored_state = policy.evaluate_actions(
        obs, actions, triggers, policy.initial_state(2)
    )

    _assert_outputs_close(acted, scored)
    assert torch.equal(acted_state.step, scored_state.step)


def test_trigger_logits_hold_for_three_steps_then_refresh() -> None:
    policy = _policy("gru", context_window=16)
    torch.manual_seed(0)
    obs = torch.randn(2 * TRIGGER_EVERY, 2, OBS_DIM)

    output, _ = policy.act(obs)
    logits = output.trigger_logits

    for step in range(1, TRIGGER_EVERY):
        assert torch.equal(logits[step], logits[0])
    assert not torch.allclose(logits[TRIGGER_EVERY], logits[0])
    for step in range(TRIGGER_EVERY + 1, 2 * TRIGGER_EVERY):
        assert torch.equal(logits[step], logits[TRIGGER_EVERY])


@pytest.mark.parametrize("trunk", ["gru", "mamba", "transformer"])
def test_carry_is_detached_at_the_context_window_boundary(trunk: str) -> None:
    window = 3
    policy = _policy(trunk, context_window=window, num_layers=1)
    torch.manual_seed(0)
    obs = torch.randn(window + 3, 2, OBS_DIM, requires_grad=True)

    output, _ = policy.act(obs)
    output.a_mean[-1].sum().backward()

    assert obs.grad is not None
    for step in range(window):
        assert torch.count_nonzero(obs.grad[step]) == 0
    assert torch.count_nonzero(obs.grad[-1]) > 0


def test_gradients_flow_within_a_context_window() -> None:
    policy = _policy("gru", context_window=8)
    torch.manual_seed(0)
    obs = torch.randn(4, 2, OBS_DIM, requires_grad=True)

    output, _ = policy.act(obs)
    output.a_mean[-1].sum().backward()

    assert obs.grad is not None
    assert torch.count_nonzero(obs.grad[0]) > 0


@pytest.mark.parametrize("trunk", ["gru", "transformer"])
def test_future_observation_does_not_change_earlier_policy_outputs(trunk: str) -> None:
    policy = _policy(trunk)
    torch.manual_seed(0)
    obs = torch.randn(6, 2, OBS_DIM)
    modified = obs.clone()
    modified[4:] = torch.randn(2, 2, OBS_DIM)

    base, _ = policy.act(obs)
    altered, _ = policy.act(modified)

    for field in ("a_mean", "a_log_std", "trigger_logits", "value"):
        for step in range(4):
            assert torch.allclose(getattr(base, field)[step], getattr(altered, field)[step])
