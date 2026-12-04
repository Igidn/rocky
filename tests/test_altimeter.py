from __future__ import annotations

import torch

from solitire.plant.state import zeros_state
from solitire.sensors.altimeter import AltimeterConfig, AltimeterModel, AltimeterReading


def _state(n: int, *, p=None, dtype=torch.float64):
    s = zeros_state(n, dtype=dtype)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype).expand(n, 3).clone()
    return s


# -- construction / config ----------------------------------------------------


def test_defaults_are_ideal() -> None:
    alt = AltimeterModel()
    assert alt.cfg.noise_std_m == 0.0
    assert alt.cfg.bias_m == 0.0
    assert alt.cfg.max_range_m == 5000.0
    assert alt.cfg.dropout_prob == 0.0


def test_from_config() -> None:
    cfg = AltimeterConfig(noise_std_m=0.1)
    alt = AltimeterModel.from_config(cfg)
    assert alt.cfg is cfg


# -- ideal channel ------------------------------------------------------------


def test_altitude_matches_truth_in_range() -> None:
    alt = AltimeterModel()
    # NED z down: p_z = -1000 -> altitude 1000 m, within default 5 km range.
    reading = alt.sample(_state(4, p=[0.0, 0.0, -1000.0]))
    assert isinstance(reading, AltimeterReading)
    assert reading.altitude.shape == (4,)
    assert torch.allclose(reading.altitude, torch.full((4,), 1000.0, dtype=torch.float64))
    assert bool(reading.valid.all())


# -- range gating -------------------------------------------------------------


def test_out_of_range_is_invalid() -> None:
    alt = AltimeterModel(AltimeterConfig(max_range_m=2000.0))
    # 3000 m altitude > 2 km range -> invalid.
    reading = alt.sample(_state(2, p=[0.0, 0.0, -3000.0]))
    assert not bool(reading.valid.any())


def test_range_boundary_inclusive() -> None:
    alt = AltimeterModel(AltimeterConfig(max_range_m=2000.0))
    reading = alt.sample(_state(1, p=[0.0, 0.0, -2000.0]))
    assert bool(reading.valid.all())


def test_mixed_batch_range_mask() -> None:
    alt = AltimeterModel(AltimeterConfig(max_range_m=2000.0))
    truth = zeros_state(2, dtype=torch.float64)
    truth.p = torch.tensor([[0.0, 0.0, -1000.0], [0.0, 0.0, -3000.0]], dtype=torch.float64)
    reading = alt.sample(truth)
    assert reading.valid.tolist() == [True, False]


# -- bias ---------------------------------------------------------------------


def test_bias_applied() -> None:
    alt = AltimeterModel(AltimeterConfig(bias_m=2.0))
    reading = alt.sample(_state(1, p=[0.0, 0.0, -500.0]))
    assert torch.allclose(reading.altitude[0], torch.tensor(502.0, dtype=torch.float64))


# -- noise / determinism ------------------------------------------------------


def test_noise_changes_reading_and_is_deterministic() -> None:
    cfg = AltimeterConfig(noise_std_m=0.5)
    truth = _state(3, p=[0.0, 0.0, -100.0])

    a = AltimeterModel(cfg)
    b = AltimeterModel(cfg)
    key = torch.tensor([1, 2, 3])
    ra1 = a.sample(truth, key)
    ra2 = a.sample(truth, key)  # next call -> different noise
    rb1 = b.sample(truth, key)  # same sequence -> identical
    assert not torch.equal(ra1.altitude, ra2.altitude)
    assert torch.equal(ra1.altitude, rb1.altitude)


def test_different_keys_differ() -> None:
    alt = AltimeterModel(AltimeterConfig(noise_std_m=0.5))
    truth = _state(2, p=[0.0, 0.0, -100.0])
    a = alt.sample(truth, torch.tensor([1, 2]))
    b = alt.sample(truth, torch.tensor([3, 4]))
    assert not torch.allclose(a.altitude, b.altitude)


def test_generator_key() -> None:
    alt = AltimeterModel(AltimeterConfig(noise_std_m=0.5))
    reading = alt.sample(_state(3, p=[0.0, 0.0, -100.0]), torch.Generator().manual_seed(0))
    assert reading.altitude.shape == (3,)


def test_zero_noise_is_exact_even_with_key() -> None:
    alt = AltimeterModel()
    truth = _state(2, p=[0.0, 0.0, -100.0])
    a = alt.sample(truth, torch.tensor([1, 2]))
    b = alt.sample(truth, torch.tensor([3, 4]))
    assert torch.equal(a.altitude, b.altitude)


# -- dropout ------------------------------------------------------------------


def test_dropout_flags_invalid() -> None:
    alt = AltimeterModel(AltimeterConfig(dropout_prob=1.0))
    reading = alt.sample(_state(4, p=[0.0, 0.0, -100.0]), torch.arange(4))
    assert not bool(reading.valid.any())


def test_dropout_is_deterministic() -> None:
    cfg = AltimeterConfig(dropout_prob=0.5)
    truth = _state(16, p=[0.0, 0.0, -100.0])
    key = torch.arange(16)
    a = AltimeterModel(cfg).sample(truth, key)
    b = AltimeterModel(cfg).sample(truth, key)
    assert torch.equal(a.valid, b.valid)


# -- batching / reset / dtype -------------------------------------------------


def test_batched_matches_scalar() -> None:
    alt = AltimeterModel(AltimeterConfig(noise_std_m=0.5))
    truth = _state(3, p=[0.0, 0.0, -100.0])
    key = torch.tensor([7, 8, 9])
    batched = alt.sample(truth, key)
    for i in range(3):
        single = AltimeterModel(alt.cfg).sample(truth.index(torch.tensor([i])), key[i : i + 1])
        assert torch.allclose(single.altitude[0], batched.altitude[i])


def test_reset_clears_counter() -> None:
    cfg = AltimeterConfig(noise_std_m=1.0)
    truth = _state(2, p=[0.0, 0.0, -100.0])
    key = torch.tensor([1, 2])
    a = AltimeterModel(cfg)
    first = a.sample(truth, key)
    a.reset()
    again = a.sample(truth, key)
    assert torch.equal(first.altitude, again.altitude)


def test_reset_with_new_config() -> None:
    alt = AltimeterModel(AltimeterConfig(bias_m=0.0))
    alt.reset(cfg=AltimeterConfig(bias_m=1.0))
    reading = alt.sample(_state(1, p=[0.0, 0.0, -100.0]))
    assert torch.allclose(reading.altitude[0], torch.tensor(101.0, dtype=torch.float64))


def test_dtype_and_device_preserved() -> None:
    alt = AltimeterModel()
    truth = _state(2, p=[0.0, 0.0, -100.0], dtype=torch.float32)
    reading = alt.sample(truth)
    assert reading.altitude.dtype is torch.float32
    assert reading.altitude.device == truth.p.device
    assert reading.n == 2 and len(reading) == 2


def test_empty_batch() -> None:
    alt = AltimeterModel()
    reading = alt.sample(_state(0))
    assert reading.altitude.shape == (0,)
    assert reading.valid.shape == (0,)


def test_to_device() -> None:
    alt = AltimeterModel()
    reading = alt.sample(_state(2, p=[0.0, 0.0, -100.0]))
    moved = reading.to("cpu")
    assert moved.altitude.device == torch.device("cpu")
    assert moved.valid.device == torch.device("cpu")


# -- review follow-ups --------------------------------------------------------


def test_generator_key_is_deterministic() -> None:
    cfg = AltimeterConfig(noise_std_m=0.5)
    truth = _state(3, p=[0.0, 0.0, -100.0])
    a = AltimeterModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    b = AltimeterModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    assert torch.equal(a.altitude, b.altitude)


def test_none_and_scalar_keys_are_deterministic() -> None:
    cfg = AltimeterConfig(noise_std_m=0.5)
    truth = _state(2, p=[0.0, 0.0, -100.0])
    for key in (None, 123):
        a = AltimeterModel(cfg).sample(truth, key)
        b = AltimeterModel(cfg).sample(truth, key)
        assert torch.equal(a.altitude, b.altitude)


def test_float32_noise_diversity() -> None:
    cfg = AltimeterConfig(noise_std_m=1.0)
    alt = AltimeterModel(cfg)
    n = 32
    truth = _state(n, p=[0.0, 0.0, -100.0], dtype=torch.float32)
    reading = alt.sample(truth, torch.arange(n))
    assert torch.unique(reading.altitude).shape[0] == n