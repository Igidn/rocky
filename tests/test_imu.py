from __future__ import annotations

import math

import torch

from solitire.plant.state import zeros_state
from solitire.sensors.imu import IMUConfig, IMUModel, IMUReading

G = 9.80665


def _state(n: int, *, v=None, w=None, q=None, t=None, dtype=torch.float64):
    s = zeros_state(n, dtype=dtype)
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).expand(n, 3).clone()
    if w is not None:
        s.w = torch.as_tensor(w, dtype=dtype).expand(n, 3).clone()
    if q is not None:
        s.q = torch.as_tensor(q, dtype=dtype).expand(n, 4).clone()
    if t is not None:
        s.t = torch.as_tensor(t, dtype=dtype).expand(n).clone()
    return s


# -- construction / config ----------------------------------------------------


def test_defaults_are_ideal() -> None:
    imu = IMUModel()
    assert imu.cfg.gyro_noise_std_rad_s == 0.0
    assert imu.cfg.accel_noise_std_m_s2 == 0.0
    assert imu.cfg.gyro_scale == [1.0, 1.0, 1.0]


def test_from_config() -> None:
    cfg = IMUConfig(gyro_noise_std_rad_s=0.01)
    imu = IMUModel.from_config(cfg)
    assert imu.cfg is cfg


# -- ideal channels -----------------------------------------------------------


def test_gyro_matches_body_rates() -> None:
    imu = IMUModel()
    truth = _state(4, w=[0.1, -0.2, 0.3])
    reading = imu.sample(truth)
    assert isinstance(reading, IMUReading)
    assert reading.gyro.shape == (4, 3)
    assert torch.allclose(reading.gyro, truth.w)


def test_accel_at_rest_is_reaction_against_gravity() -> None:
    imu = IMUModel()
    reading = imu.sample(_state(2))
    expected = torch.tensor([0.0, 0.0, -G], dtype=torch.float64)
    assert torch.allclose(reading.accel, expected.expand(2, 3))


def test_accel_rotates_specific_force_into_body_frame() -> None:
    # 90 deg roll about body X: body z maps to NED -y... build a rotation and
    # check the body-frame reading is R(q)^T (a - g).
    imu = IMUModel()
    q = torch.tensor([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0], dtype=torch.float64)
    truth = _state(1, q=q)
    reading = imu.sample(truth)
    # a = 0 -> f_ned = [0, 0, -g]; R^T for +90 deg roll about x sends
    # [0, 0, -g] to [0, -g, 0].
    expected = torch.tensor([0.0, -G, 0.0], dtype=torch.float64)
    assert torch.allclose(reading.accel[0], expected, atol=1e-9)


def test_accel_from_velocity_change() -> None:
    imu = IMUModel()
    imu.sample(_state(1, t=0.0, v=[0.0, 0.0, 0.0]))  # prime history
    reading = imu.sample(_state(1, t=0.01, v=[1.0, 0.0, 0.0]))
    # a_ned = [100, 0, 0]; f = a - g = [100, 0, -g].
    expected = torch.tensor([100.0, 0.0, -G], dtype=torch.float64)
    assert torch.allclose(reading.accel[0], expected, atol=1e-9)


# -- scale / bias -------------------------------------------------------------


def test_scale_and_bias_applied() -> None:
    cfg = IMUConfig(
        gyro_scale=[2.0, 2.0, 2.0],
        gyro_bias_rad_s=[0.01, 0.02, 0.03],
        accel_scale=[1.5, 1.5, 1.5],
        accel_bias_m_s2=[0.1, 0.2, 0.3],
    )
    imu = IMUModel(cfg)
    truth = _state(1, w=[1.0, 1.0, 1.0])
    reading = imu.sample(truth)
    assert torch.allclose(reading.gyro[0], torch.tensor([2.01, 2.02, 2.03], dtype=torch.float64))
    expected = 1.5 * torch.tensor([0.0, 0.0, -G], dtype=torch.float64) + torch.tensor(
        [0.1, 0.2, 0.3], dtype=torch.float64
    )
    assert torch.allclose(reading.accel[0], expected)


# -- noise / determinism ------------------------------------------------------


def test_noise_changes_reading_and_is_deterministic() -> None:
    cfg = IMUConfig(gyro_noise_std_rad_s=0.5, accel_noise_std_m_s2=0.5)
    truth = _state(3, w=[0.0, 0.0, 0.0])

    a = IMUModel(cfg)
    b = IMUModel(cfg)
    key = torch.tensor([1, 2, 3])
    ra1 = a.sample(truth, key)
    ra2 = a.sample(truth, key)  # next call -> different noise
    rb1 = b.sample(truth, key)  # same sequence -> identical
    assert not torch.equal(ra1.gyro, ra2.gyro)
    assert torch.equal(ra1.gyro, rb1.gyro)
    assert torch.equal(ra1.accel, rb1.accel)


def test_different_keys_differ() -> None:
    cfg = IMUConfig(gyro_noise_std_rad_s=0.5)
    imu = IMUModel(cfg)
    truth = _state(2)
    a = imu.sample(truth, torch.tensor([1, 2]))
    b = imu.sample(truth, torch.tensor([3, 4]))
    assert not torch.allclose(a.gyro, b.gyro)


def test_generator_key() -> None:
    cfg = IMUConfig(gyro_noise_std_rad_s=0.5)
    imu = IMUModel(cfg)
    truth = _state(3)
    gen = torch.Generator().manual_seed(0)
    reading = imu.sample(truth, gen)
    assert reading.gyro.shape == (3, 3)


def test_zero_noise_is_exact_even_with_key() -> None:
    imu = IMUModel()
    truth = _state(2, w=[0.1, 0.2, 0.3])
    a = imu.sample(truth, torch.tensor([1, 2]))
    b = imu.sample(truth, torch.tensor([3, 4]))
    assert torch.equal(a.gyro, b.gyro)


# -- batching / reset / dtype -------------------------------------------------


def test_batched_matches_scalar() -> None:
    imu = IMUModel(IMUConfig(gyro_noise_std_rad_s=0.1))
    truth = _state(3, w=[0.1, 0.2, 0.3])
    key = torch.tensor([7, 8, 9])
    batched = imu.sample(truth, key)
    for i in range(3):
        single = IMUModel(imu.cfg).sample(truth.index(torch.tensor([i])), key[i : i + 1])
        assert torch.allclose(single.gyro[0], batched.gyro[i])
        assert torch.allclose(single.accel[0], batched.accel[i])


def test_reset_clears_history() -> None:
    imu = IMUModel()
    imu.sample(_state(1, t=0.0, v=[0.0, 0.0, 0.0]))
    imu.reset()
    # After reset the first sample has no history -> a = 0 (not a huge jump).
    reading = imu.sample(_state(1, t=1.0, v=[5.0, 0.0, 0.0]))
    assert torch.allclose(reading.accel[0], torch.tensor([0.0, 0.0, -G], dtype=torch.float64))


def test_dtype_and_device_preserved() -> None:
    imu = IMUModel()
    truth = _state(2, dtype=torch.float32)
    reading = imu.sample(truth)
    assert reading.gyro.dtype is torch.float32
    assert reading.accel.dtype is torch.float32
    assert reading.gyro.device == truth.v.device
    assert reading.n == 2 and len(reading) == 2


def test_empty_batch() -> None:
    imu = IMUModel()
    reading = imu.sample(_state(0))
    assert reading.gyro.shape == (0, 3)
    assert reading.accel.shape == (0, 3)


def test_to_device() -> None:
    imu = IMUModel()
    reading = imu.sample(_state(2))
    moved = reading.to("cpu")
    assert moved.gyro.device == torch.device("cpu")


# -- review follow-ups --------------------------------------------------------


def test_generator_key_is_deterministic() -> None:
    cfg = IMUConfig(gyro_noise_std_rad_s=0.5, accel_noise_std_m_s2=0.5)
    truth = _state(3, w=[0.1, 0.2, 0.3])
    a = IMUModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    b = IMUModel(cfg).sample(truth, torch.Generator().manual_seed(0))
    assert torch.equal(a.gyro, b.gyro)
    assert torch.equal(a.accel, b.accel)


def test_none_and_scalar_keys_are_deterministic() -> None:
    cfg = IMUConfig(gyro_noise_std_rad_s=0.5)
    truth = _state(2)
    for key in (None, 123):
        a = IMUModel(cfg).sample(truth, key)
        b = IMUModel(cfg).sample(truth, key)
        assert torch.equal(a.gyro, b.gyro)


def test_multi_step_backward_difference() -> None:
    imu = IMUModel()
    imu.sample(_state(1, t=0.0, v=[0.0, 0.0, 0.0]))  # prime
    imu.sample(_state(1, t=0.01, v=[1.0, 0.0, 0.0]))  # a = 100
    reading = imu.sample(_state(1, t=0.02, v=[2.0, 0.0, 0.0]))  # a = 100 again
    expected = torch.tensor([100.0, 0.0, -G], dtype=torch.float64)
    assert torch.allclose(reading.accel[0], expected, atol=1e-9)


def test_batch_size_change_drops_history() -> None:
    imu = IMUModel()
    imu.sample(_state(2, t=0.0, v=[0.0, 0.0, 0.0]))
    # Batch grows 2 -> 3; history is discarded so a = 0 for the new batch.
    reading = imu.sample(_state(3, t=0.01, v=[5.0, 0.0, 0.0]))
    expected = torch.tensor([0.0, 0.0, -G], dtype=torch.float64)
    assert torch.allclose(reading.accel, expected.expand(3, 3))


def test_reset_with_new_config() -> None:
    imu = IMUModel(IMUConfig(gyro_bias_rad_s=[0.0, 0.0, 0.0]))
    imu.reset(cfg=IMUConfig(gyro_bias_rad_s=[1.0, 2.0, 3.0]))
    reading = imu.sample(_state(1))
    assert torch.allclose(reading.gyro[0], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))


def test_float32_noise_diversity() -> None:
    # The hash must stay injective in float32 (the default env dtype): distinct
    # seeds -> distinct noise rows, no collisions.
    cfg = IMUConfig(gyro_noise_std_rad_s=1.0)
    imu = IMUModel(cfg)
    n = 32
    truth = _state(n, dtype=torch.float32)
    reading = imu.sample(truth, torch.arange(n))
    assert torch.unique(reading.gyro, dim=0).shape[0] == n