from __future__ import annotations

from typing import Any

import pytest
import torch

from solitire.config import PolicyConfig
from solitire.policy.trunks import build_trunk

TRUNKS = ("mlp", "gru", "mamba", "transformer")
OBS = 7
HIDDEN = 16


def _cfg(**overrides: object) -> PolicyConfig:
    values: dict[str, object] = {
        "hidden_size": HIDDEN,
        "num_layers": 2,
        "obs_dim": OBS,
        "context_window": 8,
    }
    values.update(overrides)
    return PolicyConfig(**values)  # type: ignore[arg-type]


def _run_sequence(trunk: Any, sequence: torch.Tensor) -> list[torch.Tensor]:
    state = trunk.init_state(sequence.shape[1])
    outputs = []
    for step in sequence:
        hidden, state = trunk(step, state)
        outputs.append(hidden)
    return outputs


@pytest.mark.parametrize("name", TRUNKS)
def test_build_trunk_maps_one_step_to_hidden_features(name: str) -> None:
    trunk = build_trunk(name, _cfg())
    x = torch.randn(3, OBS)
    state = trunk.init_state(3)

    hidden, next_state = trunk(x, state)
    carried, _ = trunk(x, next_state)

    assert hidden.shape == (3, HIDDEN)
    assert carried.shape == (3, HIDDEN)
    assert trunk.hidden_size == HIDDEN
    assert trunk.param_count() > 0
    assert torch.isfinite(hidden).all()
    assert torch.isfinite(carried).all()


@pytest.mark.parametrize("name", TRUNKS)
def test_carried_state_reproduces_the_same_outputs(name: str) -> None:
    trunk = build_trunk(name, _cfg())
    torch.manual_seed(0)
    sequence = torch.randn(5, 2, OBS)

    first = _run_sequence(trunk, sequence)
    second = _run_sequence(trunk, sequence)

    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("name", TRUNKS)
def test_future_input_does_not_change_earlier_outputs(name: str) -> None:
    trunk = build_trunk(name, _cfg())
    torch.manual_seed(0)
    sequence = torch.randn(6, 2, OBS)
    modified = sequence.clone()
    modified[4:] = torch.randn(2, 2, OBS)

    base = _run_sequence(trunk, sequence)
    altered = _run_sequence(trunk, modified)

    for step in range(4):
        assert torch.allclose(base[step], altered[step])
    assert not torch.allclose(base[4], altered[4])


@pytest.mark.parametrize("hidden", [32, 128])
def test_trunk_parameter_counts_agree_within_ten_percent(hidden: int) -> None:
    cfg = _cfg(hidden_size=hidden)
    counts = {name: build_trunk(name, cfg).param_count() for name in TRUNKS}

    smallest, largest = min(counts.values()), max(counts.values())
    assert (largest - smallest) / smallest <= 0.10


def test_mamba_runs_on_cpu_without_cuda_kernels() -> None:
    trunk = build_trunk("mamba", _cfg())
    x = torch.randn(2, OBS)
    state = trunk.init_state(2)

    hidden, _ = trunk(x, state)

    assert hidden.device.type == "cpu"
    assert torch.isfinite(hidden).all()


@pytest.mark.parametrize("name", TRUNKS)
def test_trunk_rejects_wrong_feature_width(name: str) -> None:
    trunk = build_trunk(name, _cfg())

    with pytest.raises(ValueError, match="last dimension"):
        trunk(torch.randn(2, OBS + 1), trunk.init_state(2))


def test_build_trunk_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown trunk"):
        build_trunk("rnn", _cfg())
