from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch
from torch import Tensor

from solitire.plant.state import TruthState, index_state, to_device, zeros_state


FIELD_SHAPES = {
    "t": (),
    "p": (3,),
    "v": (3,),
    "q": (4,),
    "w": (3,),
    "m": (),
    "m_prop": (),
    "mode": (),
    "t_phase": (),
    "legs": (),
    "gimbal": (2,),
    "throttle": (),
    "fin": (2,),
}


def _populated(n: int, *, dtype: torch.dtype = torch.float64) -> TruthState:
    """State whose fields differ per environment, for indexing checks."""
    base = torch.arange(n, dtype=dtype)
    return TruthState(
        t=base,
        p=base.unsqueeze(1) + torch.arange(3, dtype=dtype),
        v=base.unsqueeze(1) + 10 + torch.arange(3, dtype=dtype),
        q=base.unsqueeze(1) + 100 + torch.arange(4, dtype=dtype),
        w=base.unsqueeze(1) + 200 + torch.arange(3, dtype=dtype),
        m=base + 300,
        m_prop=base + 400,
        mode=torch.arange(n, dtype=torch.int64),
        t_phase=base + 500,
        legs=base + 600,
        gimbal=base.unsqueeze(1) + 700 + torch.arange(2, dtype=dtype),
        throttle=base + 800,
        fin=base.unsqueeze(1) + 900 + torch.arange(2, dtype=dtype),
    )


def _assert_same_state(a: TruthState, b: TruthState) -> None:
    for f in fields(TruthState):
        assert torch.equal(getattr(a, f.name), getattr(b, f.name)), f.name


def test_zeros_state_field_shapes() -> None:
    n = 3
    s = zeros_state(n)
    for f in fields(TruthState):
        expected = (n,) + FIELD_SHAPES[f.name]
        assert getattr(s, f.name).shape == expected, f.name


def test_zeros_state_identity_quaternion_and_mode() -> None:
    n = 4
    s = zeros_state(n)
    assert torch.equal(s.q[:, 0], torch.ones(n))
    assert torch.count_nonzero(s.q[:, 1:]) == 0
    assert torch.equal(s.mode, torch.zeros(n, dtype=torch.int64))
    assert int(s.mode[0]) == 0


def test_zeros_state_zero_values() -> None:
    s = zeros_state(5, dtype=torch.float64)
    for f in fields(TruthState):
        if f.name in {"q", "mode"}:
            continue
        assert torch.count_nonzero(getattr(s, f.name)) == 0, f.name


def test_zeros_state_n_and_len() -> None:
    s = zeros_state(7)
    assert s.n == 7
    assert len(s) == 7


def test_zeros_state_empty_batch() -> None:
    s = zeros_state(0)
    assert s.n == 0
    assert len(s) == 0
    for f in fields(TruthState):
        expected = (0,) + FIELD_SHAPES[f.name]
        assert getattr(s, f.name).shape == expected, f.name


def test_zeros_state_negative_n_raises() -> None:
    with pytest.raises(ValueError, match="n must be >= 0"):
        zeros_state(-1)


def test_zeros_state_defaults_to_float32() -> None:
    s = zeros_state(2)
    for f in fields(TruthState):
        if f.name == "mode":
            continue
        assert getattr(s, f.name).dtype == torch.float32, f.name
    assert s.mode.dtype == torch.int64


def test_zeros_state_honors_dtype_and_device(device: torch.device) -> None:
    s = zeros_state(3, device=device, dtype=torch.float64)
    for f in fields(TruthState):
        tensor = getattr(s, f.name)
        assert tensor.device == device, f.name
        expected = torch.int64 if f.name == "mode" else torch.float64
        assert tensor.dtype == expected, f.name


def test_truth_state_n_and_len() -> None:
    s = _populated(6)
    assert s.n == 6
    assert len(s) == 6


def test_post_init_coerces_float_mode_to_int64() -> None:
    s = zeros_state(2)
    coerced = replace(s, mode=torch.tensor([1.0, 2.0]))
    assert coerced.mode.dtype == torch.int64
    assert torch.equal(coerced.mode, torch.tensor([1, 2], dtype=torch.int64))


def test_post_init_leaves_int_mode_unchanged() -> None:
    s = zeros_state(2)
    mode = torch.tensor([3, 4], dtype=torch.int64)
    coerced = replace(s, mode=mode)
    assert coerced.mode is mode


@pytest.mark.parametrize(
    "idx",
    [
        slice(1, 4),
        slice(None, None, 2),
        torch.tensor([0, 2, 3]),
        torch.tensor([True, False, True, False, True]),
        [4, 1],
    ],
    ids=["slice", "strided-slice", "index-tensor", "bool-mask", "list"],
)
def test_index_preserves_every_field_and_batch_dim(idx) -> None:
    s = _populated(5)
    out = s.index(idx)
    for f in fields(TruthState):
        assert torch.equal(getattr(out, f.name), getattr(s, f.name)[idx]), f.name
    assert out.n == s.t[idx].shape[0]


def test_index_integer_drops_batch_dim() -> None:
    s = _populated(5)
    out = s.index(2)
    for f in fields(TruthState):
        expected = getattr(s, f.name)[2]
        assert torch.equal(getattr(out, f.name), expected), f.name
        assert getattr(out, f.name).shape == expected.shape, f.name


def test_index_leaves_original_untouched() -> None:
    s = _populated(5)
    snapshot = {f.name: getattr(s, f.name).clone() for f in fields(TruthState)}
    s.index(torch.tensor([4, 0]))
    for f in fields(TruthState):
        assert torch.equal(getattr(s, f.name), snapshot[f.name]), f.name


def test_index_state_matches_method() -> None:
    s = _populated(5)
    idx = torch.tensor([3, 1, 1])
    _assert_same_state(index_state(s, idx), s.index(idx))


def test_to_returns_new_object(device: torch.device) -> None:
    s = _populated(3)
    moved = s.to(device)
    assert moved is not s
    assert isinstance(moved, TruthState)


def test_to_device_honors_device(device: torch.device) -> None:
    s = _populated(3)
    moved = s.to(device)
    for f in fields(TruthState):
        assert getattr(moved, f.name).device == device, f.name


def test_to_round_trip(device: torch.device) -> None:
    s = _populated(3)
    round_tripped = s.to(device).to("cpu")
    _assert_same_state(round_tripped, s)


def test_to_device_matches_method(device: torch.device) -> None:
    s = _populated(3)
    _assert_same_state(to_device(s, device), s.to(device))
