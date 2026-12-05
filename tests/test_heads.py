from __future__ import annotations

import pytest
import torch

from solitire.config import PolicyConfig
from solitire.policy.heads import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    GaussianHead,
    HeadOutputs,
    TriggerHead,
    ValueHead,
)
from solitire.policy.types import ACTION_DIM, TRIGGER_DIM, PolicyOutput

HIDDEN = 8


def _cfg() -> PolicyConfig:
    return PolicyConfig(hidden_size=HIDDEN)


def _features(batch: int = 4) -> torch.Tensor:
    return torch.randn(batch, HIDDEN)


def test_gaussian_head_shapes_and_dtype() -> None:
    features = _features()
    mean, log_std = GaussianHead(_cfg())(features)

    assert mean.shape == (4, ACTION_DIM)
    assert log_std.shape == (4, ACTION_DIM)
    assert mean.dtype == features.dtype
    assert log_std.dtype == features.dtype
    assert torch.isfinite(mean).all()
    assert torch.isfinite(log_std).all()


def test_trigger_and_value_head_shapes_and_dtype() -> None:
    features = _features(3)
    logits = TriggerHead(_cfg())(features)
    value = ValueHead(_cfg())(features)

    assert logits.shape == (3, TRIGGER_DIM)
    assert value.shape == (3,)
    assert logits.dtype == features.dtype
    assert value.dtype == features.dtype
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()


def test_gaussian_log_std_is_clamped_to_documented_bounds() -> None:
    head = GaussianHead(_cfg())
    features = _features()

    with torch.no_grad():
        head.log_std.fill_(-100.0)
    _, low = head(features)
    assert torch.allclose(low, torch.full_like(low, LOG_STD_MIN))

    with torch.no_grad():
        head.log_std.fill_(100.0)
    _, high = head(features)
    assert torch.allclose(high, torch.full_like(high, LOG_STD_MAX))

    assert GaussianHead.LOG_STD_MIN == LOG_STD_MIN
    assert GaussianHead.LOG_STD_MAX == LOG_STD_MAX


@pytest.mark.parametrize("scale", [-1.0e4, 1.0e4])
def test_heads_stay_finite_for_extreme_features(scale: float) -> None:
    features = torch.full((3, HIDDEN), scale)

    mean, log_std = GaussianHead(_cfg())(features)
    logits = TriggerHead(_cfg())(features)
    value = ValueHead(_cfg())(features)

    for tensor in (mean, log_std, logits, value):
        assert torch.isfinite(tensor).all()


def test_heads_preserve_leading_dimensions() -> None:
    features = torch.randn(2, 3, HIDDEN)

    mean, log_std = GaussianHead(_cfg())(features)
    logits = TriggerHead(_cfg())(features)
    value = ValueHead(_cfg())(features)

    assert mean.shape == (2, 3, ACTION_DIM)
    assert log_std.shape == (2, 3, ACTION_DIM)
    assert logits.shape == (2, 3, TRIGGER_DIM)
    assert value.shape == (2, 3)


def test_head_outputs_round_trip_to_policy_output() -> None:
    outputs = HeadOutputs(
        a_mean=torch.randn(2, ACTION_DIM),
        a_log_std=torch.randn(2, ACTION_DIM),
        trigger_logits=torch.randn(2, TRIGGER_DIM),
        value=torch.randn(2),
    )

    policy_output = outputs.to_policy_output()

    assert isinstance(policy_output, PolicyOutput)
    assert policy_output.a_mean is outputs.a_mean
    assert policy_output.a_log_std is outputs.a_log_std
    assert policy_output.trigger_logits is outputs.trigger_logits
    assert policy_output.value is outputs.value


@pytest.mark.parametrize("head_cls", [GaussianHead, TriggerHead, ValueHead])
def test_heads_reject_invalid_feature_shapes(head_cls: type) -> None:
    head = head_cls(_cfg())

    with pytest.raises(ValueError, match="last dimension"):
        head(torch.randn(2, HIDDEN + 1))
    with pytest.raises(ValueError, match="last dimension"):
        head(torch.randn(()))
    with pytest.raises(TypeError, match="torch.Tensor"):
        head([[0.0] * HIDDEN])


def test_trigger_head_rejects_empty_trigger_dimension() -> None:
    with pytest.raises(ValueError, match="trigger dimension must be positive"):
        TriggerHead(_cfg(), trigger_dim=0)
