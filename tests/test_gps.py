from __future__ import annotations

import torch

from solitire.plant.state import zeros_state
from solitire.sensors.gps import GPSConfig, GPSModel, GPSReading


def _state(n: int, *, p=None, v=None, dtype=torch.float64):
    s = zeros_state(n, dtype=dtype)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype).expand(n, 3).clone()
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).expand(n, 3).clone()
    return s


# -- construction / config ----------------------------------------------------


def test_defaults_are_ideal() -> None:
    gps = GPSModel()
    assert gps.cfg.position_noise_std_m == [0.0, 0.0, 0.0]
    assert gps.cfg.velocity_noise_std_m_s == [0.0, 0.0, 0.0]
    assert gps.cfg.dropout_prob == 0.0


def test_from_config() -> None:
    cfg = GPSConfig(position_noise_std_m=[0.1, 0.1, 0.1])
    gps = GPSModel.from_config(cfg)
    assert gps.cfg is cfg


# -- ideal channels -----------------------------------------------------------


def test_position_and_velocity_match_truth() -> None:
    gps = GPSModel()
    truth = _state(4, p=[1.0, 2.0, 3.0], v=[0.1, -0.2, 0.3])
    reading = gps.sample(truth)
    assert isinstance(reading, GPSReading)
    assert reading.position.shape == (4, 3)
    assert reading.velocity.shape == (4, 3)
    assert torch.allclose(reading.position, truth.p)
    assert torch.allclose(reading.velocity, truth.v)
    assert bool(reading.valid.all())


# -- scale / bias -------------------------------------------------------------


def test_bias_applied() -> None:
    cfg = GPSConfig(
        position_bias_m=[1.0, 2.0, 3.0],
        velocity_bias_m_s=[0.1, 0.2, 0.3],
    )
    gps = GPSModel(cfg)
    reading = gps.sample(_state(1, p=[0.0, 0.0, 0.0], v=[0.0, 0.0, 0.0]))
    assert torch.allclose(reading.position[0], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert torch.allclose(
        reading.velocity[0], torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    )


def test_per_axis_noise_scales() -> None:
    cfg = GPSConfig(position_noise_std_m=[0.0, 0.0, 5.0])
    gps = GPSModel(cfg)
    reading = gps.sample(_state(8), torch.arange(8))
    # x/y exactly truth (zero noise); z varies.
    assert torch.allclose(reading.position[:, 0], torch.zeros(8, dtype=torch.float64))
    assert torch.allclose(reading.position[:, 1], torch.zeros(8, dtype=torch.float64))
    assert not torch.allclose(reading.position[:, 2], torch.zeros(8, dtype=torch.float64))


# -- noise / determinism ------------------------------------------------------


def test_noise_changes_reading_and_is_deterministic() -> None:
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0], velocity_noise_std_m_s=[1.0, 1.0, 1.0])
    truth = _state(3)

    a = GPSModel(cfg)
    b = GPSModel(cfg)
    key = torch.tensor([1, 2, 3])
    ra1 = a.sample(truth, key)
    ra2 = a.sample(truth, key)  # next call -> different noise
    rb1 = b.sample(truth, key)  # same sequence -> identical
    assert not torch.equal(ra1.position, ra2.position)
    assert torch.equal(ra1.position, rb1.position)
    assert torch.equal(ra1.velocity, rb1.velocity)


def test_different_keys_differ() -> None:
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0])
    gps = GPSModel(cfg)
    truth = _state(2)
    a = gps.sample(truth, torch.tensor([1, 2]))
    b = gps.sample(truth, torch.tensor([3, 4]))
    assert not torch.allclose(a.position, b.position)


def test_generator_key() -> None:
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0])
    gps = GPSModel(cfg)
    reading = gps.sample(_state(3), torch.Generator().manual_seed(0))
    assert reading.position.shape == (3, 3)


def test_zero_noise_is_exact_even_with_key() -> None:
    gps = GPSModel()
    truth = _state(2, p=[1.0, 2.0, 3.0])
    a = gps.sample(truth, torch.tensor([1, 2]))
    b = gps.sample(truth, torch.tensor([3, 4]))
    assert torch.equal(a.position, b.position)
    assert torch.equal(a.velocity, b.velocity)


# -- dropout ------------------------------------------------------------------


def test_dropout_flags_invalid() -> None:
    cfg = GPSConfig(dropout_prob=1.0)
    gps = GPSModel(cfg)
    reading = gps.sample(_state(4), torch.arange(4))
    assert not bool(reading.valid.any())


def test_no_dropout_all_valid() -> None:
    gps = GPSModel()
    reading = gps.sample(_state(4), torch.arange(4))
    assert bool(reading.valid.all())


def test_dropout_is_deterministic() -> None:
    cfg = GPSConfig(dropout_prob=0.5)
    truth = _state(16)
    key = torch.arange(16)
    a = GPSModel(cfg).sample(truth, key)
    b = GPSModel(cfg).sample(truth, key)
    assert torch.equal(a.valid, b.valid)


# -- batching / reset / dtype -------------------------------------------------


def test_batched_matches_scalar() -> None:
    gps = GPSModel(GPSConfig(position_noise_std_m=[0.1, 0.1, 0.1]))
    truth = _state(3)
    key = torch.tensor([7, 8, 9])
    batched = gps.sample(truth, key)
    for i in range(3):
        single = GPSModel(gps.cfg).sample(truth.index(torch.tensor([i])), key[i : i + 1])
        assert torch.allclose(single.position[0], batched.position[i])
        assert torch.allclose(single.velocity[0], batched.velocity[i])


def test_reset_clears_counter() -> None:
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0])
    truth = _state(2)
    key = torch.tensor([1, 2])
    a = GPSModel(cfg)
    first = a.sample(truth, key)
    a.reset()
    again = a.sample(truth, key)
    assert torch.equal(first.position, again.position)


def test_reset_with_new_config() -> None:
    gps = GPSModel(GPSConfig(position_bias_m=[0.0, 0.0, 0.0]))
    gps.reset(cfg=GPSConfig(position_bias_m=[1.0, 2.0, 3.0]))
    reading = gps.sample(_state(1))
    assert torch.allclose(reading.position[0], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))


def test_dtype_and_device_preserved() -> None:
    gps = GPSModel()
    truth = _state(2, dtype=torch.float32)
    reading = gps.sample(truth)
    assert reading.position.dtype is torch.float32
    assert reading.velocity.dtype is torch.float32
    assert reading.position.device == truth.p.device
    assert reading.n == 2 and len(reading) == 2


def test_empty_batch() -> None:
    gps = GPSModel()
    reading = gps.sample(_state(0))
    assert reading.position.shape == (0, 3)
    assert reading.velocity.shape == (0, 3)
    assert reading.valid.shape == (0,)


def test_to_device() -> None:
    gps = GPSModel()
    reading = gps.sample(_state(2))
    moved = reading.to("cpu")
    assert moved.position.device == torch.device("cpu")
    assert moved.valid.device == torch.device("cpu")


# -- review follow-ups --------------------------------------------------------


def test_generator_key_is_deterministic() -> None:
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0], velocity_noise_std_m_s=[1.0, 1.0, 1.0])
    truth = _state(3)
    a = GPSModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    b = GPSModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    assert torch.equal(a.position, b.position)
    assert torch.equal(a.velocity, b.velocity)


def test_none_and_scalar_keys_are_deterministic() -> None:
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0])
    truth = _state(2)
    for key in (None, 123):
        a = GPSModel(cfg).sample(truth, key)
        b = GPSModel(cfg).sample(truth, key)
        assert torch.equal(a.position, b.position)


def test_float32_noise_diversity() -> None:
    # The hash must stay injective in float32: distinct seeds -> distinct rows.
    cfg = GPSConfig(position_noise_std_m=[1.0, 1.0, 1.0])
    gps = GPSModel(cfg)
    n = 32
    reading = gps.sample(_state(n, dtype=torch.float32), torch.arange(n))
    assert torch.unique(reading.position, dim=0).shape[0] == n


def test_key_length_mismatch_raises() -> None:
    gps = GPSModel()
    truth = _state(3)
    try:
        gps.sample(truth, torch.tensor([1, 2]))
    except ValueError:
        return
    raise AssertionError("expected ValueError for key length mismatch")