from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Bernoulli, Independent, Normal

from solitire.policy.types import (
    Actor,
    PolicyOutput,
    SequenceState,
    entropy,
    log_prob,
)

DTYPE = torch.float64


def _output(n: int = 4, *, logits_scale: float = 2.0) -> PolicyOutput:
    generator = torch.Generator().manual_seed(0)
    return PolicyOutput(
        a_mean=torch.randn(n, 5, generator=generator, dtype=DTYPE),
        a_log_std=0.5 * torch.randn(n, 5, generator=generator, dtype=DTYPE),
        trigger_logits=logits_scale * torch.randn(n, 4, generator=generator, dtype=DTYPE),
        value=torch.randn(n, generator=generator, dtype=DTYPE),
    )


def _gaussian(output: PolicyOutput) -> Independent:
    return Independent(Normal(output.a_mean, output.a_log_std.exp()), 1)


def _bernoulli(output: PolicyOutput) -> Independent:
    return Independent(Bernoulli(logits=output.trigger_logits), 1)


def test_log_prob_matches_distributions_for_hard_targets() -> None:
    output = _output()
    actions = torch.randn(4, 5, dtype=DTYPE)
    triggers = torch.rand(4, 4, dtype=DTYPE) > 0.5

    expected = _gaussian(output).log_prob(actions) + _bernoulli(output).log_prob(
        triggers.to(DTYPE)
    )

    assert torch.allclose(log_prob(output, actions, triggers), expected)


def test_log_prob_scores_soft_triggers_as_cross_entropy() -> None:
    output = _output()
    actions = torch.randn(4, 5, dtype=DTYPE)
    triggers = torch.rand(4, 4, dtype=DTYPE)

    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        output.trigger_logits, triggers, reduction="none"
    )
    expected = _gaussian(output).log_prob(actions) - bce.sum(-1)

    assert torch.allclose(log_prob(output, actions, triggers), expected)


def test_bool_and_float_triggers_agree() -> None:
    output = _output()
    actions = torch.randn(4, 5, dtype=DTYPE)
    triggers = torch.rand(4, 4, dtype=DTYPE) > 0.5

    assert torch.equal(
        log_prob(output, actions, triggers),
        log_prob(output, actions, triggers.to(DTYPE)),
    )


def test_entropy_matches_distributions() -> None:
    output = _output()

    expected = _gaussian(output).entropy() + _bernoulli(output).entropy()

    assert torch.allclose(entropy(output), expected)


def test_a_log_std_is_log_std_not_variance() -> None:
    output = PolicyOutput(
        a_mean=torch.zeros(1, 5, dtype=DTYPE),
        a_log_std=torch.full((1, 5), math.log(2.0), dtype=DTYPE),
        trigger_logits=torch.zeros(1, 4, dtype=DTYPE),
        value=torch.zeros(1, dtype=DTYPE),
    )

    # std = 2, so each Gaussian dimension contributes 0.5 * log(2*pi*e*4).
    expected = 5 * 0.5 * math.log(2 * math.pi * math.e * 4) + 4 * math.log(2)

    assert torch.allclose(entropy(output), torch.tensor([expected], dtype=DTYPE))


def test_saturated_logits_stay_finite() -> None:
    output = PolicyOutput(
        a_mean=torch.zeros(1, 5, dtype=DTYPE),
        a_log_std=torch.zeros(1, 5, dtype=DTYPE),
        trigger_logits=torch.tensor([[1000.0, -1000.0, 1000.0, -1000.0]], dtype=DTYPE),
        value=torch.zeros(1, dtype=DTYPE),
    )
    triggers = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=DTYPE)

    lp = log_prob(output, torch.zeros(1, 5, dtype=DTYPE), triggers)
    ent = entropy(output)

    assert torch.isfinite(lp).all()
    assert torch.isfinite(ent).all()
    # A saturated Bernoulli is deterministic, so only the Gaussian entropy remains.
    gaussian_entropy = 5 * 0.5 * math.log(2 * math.pi * math.e)
    assert torch.allclose(ent, torch.tensor([gaussian_entropy], dtype=DTYPE), atol=1e-6)


def test_broadcasts_leading_dimensions() -> None:
    output = PolicyOutput(
        a_mean=torch.zeros(3, 1, 5, dtype=DTYPE),
        a_log_std=torch.zeros(3, 1, 5, dtype=DTYPE),
        trigger_logits=torch.zeros(3, 1, 4, dtype=DTYPE),
        value=torch.zeros(3, 1, dtype=DTYPE),
    )

    result = log_prob(
        output,
        torch.zeros(1, 2, 5, dtype=DTYPE),
        torch.zeros(1, 2, 4, dtype=DTYPE),
    )

    assert result.shape == (3, 2)
    assert entropy(output).shape == (3, 1)


def test_gradients_flow_through_every_parameter() -> None:
    output = _output(2)
    parameters = (output.a_mean, output.a_log_std, output.trigger_logits)
    for tensor in parameters:
        tensor.requires_grad_(True)

    loss = log_prob(
        output,
        torch.randn(2, 5, dtype=DTYPE),
        torch.rand(2, 4, dtype=DTYPE),
    ).sum()
    loss = loss + entropy(output).sum()
    loss.backward()

    for tensor in parameters:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_rejects_bad_shapes_and_targets() -> None:
    output = _output(2)
    actions = torch.zeros(2, 5, dtype=DTYPE)
    triggers = torch.zeros(2, 4, dtype=DTYPE)

    with pytest.raises(ValueError, match="actions must have last dimension 5"):
        log_prob(output, torch.zeros(2, 4, dtype=DTYPE), triggers)
    with pytest.raises(ValueError, match="triggers must have last dimension 4"):
        log_prob(output, actions, torch.zeros(2, 3, dtype=DTYPE))
    with pytest.raises(ValueError, match=r"triggers must be bool or values in \[0, 1\]"):
        log_prob(output, actions, torch.full((2, 4), 1.5, dtype=DTYPE))
    with pytest.raises(ValueError, match="a_log_std must match a_mean shape"):
        entropy(
            PolicyOutput(
                output.a_mean,
                torch.zeros(3, 5, dtype=DTYPE),
                output.trigger_logits,
                output.value,
            )
        )
    with pytest.raises(ValueError, match="value must have shape"):
        entropy(
            PolicyOutput(
                output.a_mean,
                output.a_log_std,
                output.trigger_logits,
                torch.zeros(2, 1, dtype=DTYPE),
            )
        )


def test_actor_protocol_is_structural() -> None:
    class _Actor:
        def act(self, obs, state=None):
            return _output(obs.shape[0]), SequenceState(None, torch.zeros(obs.shape[0]))

        def evaluate_actions(self, obs, actions, triggers, state=None):
            return _output(obs.shape[0]), SequenceState(None, torch.zeros(obs.shape[0]))

    assert isinstance(_Actor(), Actor)
