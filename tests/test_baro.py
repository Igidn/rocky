from __future__ import annotations

import torch

from solitire.plant.state import zeros_state
from solitire.sensors.baro import BaroConfig, BaroModel, BaroReading


def _state(n: int, *, p=None, t=None, dtype=torch.float64):
    s = zeros_state(n, dtype=dtype)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype).expand(n, 3).clone()
    if t is not None:
        s.t = torch.as_tensor(t, dtype=dtype).expand(n).clone()
    return s


# -- construction / config ----------------------------------------------------


def test_defaults_are_ideal() -> None:
    baro = BaroModel()
    assert baro.cfg.noise_std_m == 0.0
    assert baro.cfg.bias_m == 0.0
    assert baro.cfg.drift_m_s == 0.0
    assert baro.cfg.dropout_prob == 0.0


def test_from_config() -> None:
    cfg = BaroConfig(noise_std_m=0.5)
    baro = BaroModel.from_config(cfg)
    assert baro.cfg is cfg


# -- ideal channel ------------------------------------------------------------


def test_altitude_matches_truth() -> None:
    baro = BaroModel()
    # NED z down: p_z = -1000 -> altitude 1000 m.
    reading = baro.sample(_state(4, p=[0.0, 0.0, -1000.0]))
    assert isinstance(reading, BaroReading)
    assert reading.altitude.shape == (4,)
    assert torch.allclose(reading.altitude, torch.full((4,), 1000.0, dtype=torch.float64))
    assert bool(reading.valid.all())


# -- bias / drift -------------------------------------------------------------


def test_bias_applied() -> None:
    baro = BaroModel(BaroConfig(bias_m=10.0))
    reading = baro.sample(_state(1, p=[0.0, 0.0, -500.0]))
    assert torch.allclose(reading.altitude[0], torch.tensor(510.0, dtype=torch.float64))


def test_drift_applied_over_time() -> None:
    baro = BaroModel(BaroConfig(drift_m_s=2.0))
    reading = baro.sample(_state(1, p=[0.0, 0.0, 0.0], t=10.0))
    # altitude 0 + drift 2 m/s * 10 s = 20 m.
    assert torch.allclose(reading.altitude[0], torch.tensor(20.0, dtype=torch.float64))


# -- noise / determinism ------------------------------------------------------


def test_noise_changes_reading_and_is_deterministic() -> None:
    cfg = BaroConfig(noise_std_m=1.0)
    truth = _state(3, p=[0.0, 0.0, -100.0])

    a = BaroModel(cfg)
    b = BaroModel(cfg)
    key = torch.tensor([1, 2, 3])
    ra1 = a.sample(truth, key)
    ra2 = a.sample(truth, key)  # next call -> different noise
    rb1 = b.sample(truth, key)  # same sequence -> identical
    assert not torch.equal(ra1.altitude, ra2.altitude)
    assert torch.equal(ra1.altitude, rb1.altitude)


def test_different_keys_differ() -> None:
    baro = BaroModel(BaroConfig(noise_std_m=1.0))
    truth = _state(2, p=[0.0, 0.0, -100.0])
    a = baro.sample(truth, torch.tensor([1, 2]))
    b = baro.sample(truth, torch.tensor([3, 4]))
    assert not torch.allclose(a.altitude, b.altitude)


def test_generator_key() -> None:
    baro = BaroModel(BaroConfig(noise_std_m=1.0))
    reading = baro.sample(_state(3, p=[0.0, 0.0, -100.0]), torch.Generator().manual_seed(0))
    assert reading.altitude.shape == (3,)


def test_zero_noise_is_exact_even_with_key() -> None:
    baro = BaroModel()
    truth = _state(2, p=[0.0, 0.0, -100.0])
    a = baro.sample(truth, torch.tensor([1, 2]))
    b = baro.sample(truth, torch.tensor([3, 4]))
    assert torch.equal(a.altitude, b.altitude)


# -- dropout ------------------------------------------------------------------


def test_dropout_flags_invalid() -> None:
    baro = BaroModel(BaroConfig(dropout_prob=1.0))
    reading = baro.sample(_state(4, p=[0.0, 0.0, -100.0]), torch.arange(4))
    assert not bool(reading.valid.any())


def test_no_dropout_all_valid() -> None:
    baro = BaroModel()
    reading = baro.sample(_state(4, p=[0.0, 0.0, -100.0]), torch.arange(4))
    assert bool(reading.valid.all())


def test_dropout_is_deterministic() -> None:
    cfg = BaroConfig(dropout_prob=0.5)
    truth = _state(16, p=[0.0, 0.0, -100.0])
    key = torch.arange(16)
    a = BaroModel(cfg).sample(truth, key)
    b = BaroModel(cfg).sample(truth, key)
    assert torch.equal(a.valid, b.valid)


# -- batching / reset / dtype -------------------------------------------------


def test_batched_matches_scalar() -> None:
    baro = BaroModel(BaroConfig(noise_std_m=0.5))
    truth = _state(3, p=[0.0, 0.0, -100.0])
    key = torch.tensor([7, 8, 9])
    batched = baro.sample(truth, key)
    for i in range(3):
        single = BaroModel(baro.cfg).sample(truth.index(torch.tensor([i])), key[i : i + 1])
        assert torch.allclose(single.altitude[0], batched.altitude[i])


def test_reset_clears_counter() -> None:
    cfg = BaroConfig(noise_std_m=1.0)
    truth = _state(2, p=[0.0, 0.0, -100.0])
    key = torch.tensor([1, 2])
    a = BaroModel(cfg)
    first = a.sample(truth, key)
    a.reset()
    again = a.sample(truth, key)
    assert torch.equal(first.altitude, again.altitude)


def test_reset_with_new_config() -> None:
    baro = BaroModel(BaroConfig(bias_m=0.0))
    baro.reset(cfg=BaroConfig(bias_m=5.0))
    reading = baro.sample(_state(1, p=[0.0, 0.0, -100.0]))
    assert torch.allclose(reading.altitude[0], torch.tensor(105.0, dtype=torch.float64))


def test_dtype_and_device_preserved() -> None:
    baro = BaroModel()
    truth = _state(2, p=[0.0, 0.0, -100.0], dtype=torch.float32)
    reading = baro.sample(truth)
    assert reading.altitude.dtype is torch.float32
    assert reading.altitude.device == truth.p.device
    assert reading.n == 2 and len(reading) == 2


def test_empty_batch() -> None:
    baro = BaroModel()
    reading = baro.sample(_state(0))
    assert reading.altitude.shape == (0,)
    assert reading.valid.shape == (0,)


def test_to_device() -> None:
    baro = BaroModel()
    reading = baro.sample(_state(2, p=[0.0, 0.0, -100.0]))
    moved = reading.to("cpu")
    assert moved.altitude.device == torch.device("cpu")
    assert moved.valid.device == torch.device("cpu")


# -- review follow-ups --------------------------------------------------------


def test_generator_key_is_deterministic() -> None:
    cfg = BaroConfig(noise_std_m=1.0)
    truth = _state(3, p=[0.0, 0.0, -100.0])
    a = BaroModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    b = BaroModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    assert torch.equal(a.altitude, b.altitude)


def test_none_and_scalar_keys_are_deterministic() -> None:
    cfg = BaroConfig(noise_std_m=1.0)
    truth = _state(2, p=[0.0, 0.0, -100.0])
    for key in (None, 123):
        a = BaroModel(cfg).sample(truth, key)
        b = BaroModel(cfg).sample(truth, key)
        assert torch.equal(a.altitude, b.altitude)


def test_float32_noise_diversity() -> None:
    cfg = BaroConfig(noise_std_m=1.0)
    baro = BaroModel(cfg)
    n = 32
    truth = _state(n, p=[0.0, 0.0, -100.0], dtype=torch.float32)
    reading = baro.sample(truth, torch.arange(n))
    assert torch.unique(reading.altitude).shape[0] == n