from __future__ import annotations

import torch

from solitire.nav.eskf import ESKF, ESKFConfig, NavState
from solitire.plant.state import zeros_state
from solitire.sensors.altimeter import AltimeterReading
from solitire.sensors.baro import BaroReading
from solitire.sensors.gps import GPSConfig, GPSModel, GPSReading
from solitire.sensors.imu import IMUConfig, IMUModel, IMUReading

G = 9.80665


def _state(n: int, *, p=None, v=None, q=None, dtype=torch.float64):
    s = zeros_state(n, dtype=dtype)
    if p is not None:
        s.p = torch.as_tensor(p, dtype=dtype).expand(n, 3).clone()
    if v is not None:
        s.v = torch.as_tensor(v, dtype=dtype).expand(n, 3).clone()
    if q is not None:
        s.q = torch.as_tensor(q, dtype=dtype).expand(n, 4).clone()
    return s


def _imu(n: int, *, gyro=None, accel=None, dtype=torch.float64) -> IMUReading:
    g = torch.zeros((n, 3), dtype=dtype) if gyro is None else torch.as_tensor(
        gyro, dtype=dtype
    ).expand(n, 3).clone()
    a = torch.zeros((n, 3), dtype=dtype) if accel is None else torch.as_tensor(
        accel, dtype=dtype
    ).expand(n, 3).clone()
    return IMUReading(gyro=g, accel=a)


def _rest_imu(n: int, dtype=torch.float64) -> IMUReading:
    """Specific force at rest (a=0): f_body = R^T(0 - g) = [0, 0, -g]."""
    return _imu(n, accel=[0.0, 0.0, -G], dtype=dtype)


def _filter(n: int, **cfg_kw) -> ESKF:
    return ESKF(ESKFConfig(**cfg_kw), n=n, dtype=torch.float64)


# -- construction / config ----------------------------------------------------


def test_defaults_are_neutral() -> None:
    cfg = ESKFConfig()
    assert cfg.gate is True
    assert cfg.gravity_m_s2 == G
    assert cfg.gps_position_noise_std_m == [1.0, 1.0, 1.0]


def test_chi2_threshold_grows_with_dof() -> None:
    cfg = ESKFConfig()
    assert cfg.chi2_threshold(1) < cfg.chi2_threshold(3) < cfg.chi2_threshold(6)


def test_initial_state_is_identity_attitude() -> None:
    ekf = _filter(4)
    assert ekf.n == 4 and len(ekf) == 4
    assert torch.allclose(ekf.q[:, 0], torch.ones(4, dtype=torch.float64))
    assert torch.allclose(ekf.p, torch.zeros(4, 3, dtype=torch.float64))


# -- reset --------------------------------------------------------------------


def test_reset_from_truth_state() -> None:
    ekf = _filter(3)
    st = _state(3, p=[1.0, 2.0, -1000.0], v=[0.5, 0.0, -3.0])
    ekf.reset(state=st)
    assert torch.allclose(ekf.p, st.p)
    assert torch.allclose(ekf.v, st.v)


def test_reset_from_explicit_tensors() -> None:
    ekf = _filter(2)
    ekf.reset(p=[[0.0, 0.0, -10.0], [0.0, 0.0, -20.0]])
    assert torch.allclose(ekf.p[:, 2], torch.tensor([-10.0, -20.0], dtype=torch.float64))


def test_reset_restores_initial_covariance() -> None:
    ekf = _filter(1)
    ekf.predict(_rest_imu(1), None, 0.005)
    grown = ekf.P.diagonal(dim1=-2, dim2=-1).clone()
    ekf.reset(n=1)
    fresh = ekf.P.diagonal(dim1=-2, dim2=-1)
    # Position variance returns to its configured initial value.
    assert torch.allclose(fresh[0, 0], torch.tensor(1.0, dtype=torch.float64))
    assert not torch.allclose(grown[0, 0], fresh[0, 0])


# -- propagation --------------------------------------------------------------


def test_predict_at_rest_keeps_state() -> None:
    ekf = _filter(3)
    ekf.reset(state=_state(3, p=[0.0, 0.0, -500.0]))
    ekf.predict(_rest_imu(3), None, 0.005)
    assert torch.allclose(ekf.p[:, 2], torch.full((3,), -500.0, dtype=torch.float64))
    assert torch.allclose(ekf.v, torch.zeros(3, 3, dtype=torch.float64))


def test_predict_with_accelerometer_kinematics() -> None:
    # Identity attitude, a = [1, 0, 0] -> f_body = a - g = [1, 0, -g].
    ekf = _filter(1)
    ekf.reset(n=1)
    ekf.predict(_imu(1, accel=[1.0, 0.0, -G]), None, 0.01)
    assert torch.allclose(ekf.v[0, 0], torch.tensor(0.01, dtype=torch.float64))
    assert torch.allclose(ekf.p[0, 0], torch.tensor(5e-5, dtype=torch.float64))


def test_predict_uses_commanded_acceleration() -> None:
    class Cmd:
        accel_ned = torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float64)

    ekf = _filter(1)
    ekf.reset(n=1)
    ekf.predict(_rest_imu(1), Cmd(), 0.02)
    assert torch.allclose(ekf.v[0, 1], torch.tensor(0.04, dtype=torch.float64))
    assert torch.allclose(ekf.p[0, 1], torch.tensor(4e-4, dtype=torch.float64))


def test_predict_zero_dt_is_noop() -> None:
    ekf = _filter(2)
    ekf.reset(state=_state(2, v=[1.0, 0.0, 0.0]))
    before = (ekf.p.clone(), ekf.v.clone())
    ekf.predict(_imu(2, accel=[1.0, 0.0, -G]), None, 0.0)
    assert torch.equal(ekf.p, before[0]) and torch.equal(ekf.v, before[1])


def test_predict_grows_covariance() -> None:
    ekf = _filter(2)
    ekf.reset(n=2)
    p0 = ekf.P.diagonal(dim1=-2, dim2=-1).clone()
    ekf.predict(_rest_imu(2), None, 0.01)
    p1 = ekf.P.diagonal(dim1=-2, dim2=-1)
    assert torch.all(p1[:, 3:6] > p0[:, 3:6])  # velocity variance grows


def test_predict_keeps_covariance_symmetric() -> None:
    ekf = _filter(3)
    ekf.reset(n=3)
    for _ in range(5):
        ekf.predict(_rest_imu(3), None, 0.005)
    asym = (ekf.P - ekf.P.transpose(-1, -2)).abs().max()
    assert asym < 1e-12


# -- updates ------------------------------------------------------------------


def test_gps_exact_update_has_zero_innovation() -> None:
    ekf = _filter(2)
    st = _state(2, p=[1.0, 2.0, -100.0], v=[0.0, 0.0, -5.0])
    ekf.reset(state=st)
    gps = GPSReading(
        position=st.p.clone(), velocity=st.v.clone(), valid=torch.ones(2, dtype=torch.bool)
    )
    ekf.update(gps)
    ns = ekf.nav_state()
    assert torch.allclose(ns.innovation, torch.zeros(2, 6, dtype=torch.float64))
    assert torch.allclose(ns.nis, torch.zeros(2, dtype=torch.float64))


def test_gps_update_reduces_position_variance() -> None:
    ekf = _filter(1)
    ekf.reset(n=1)
    ekf.predict(_rest_imu(1), None, 0.01)
    before = ekf.P[0, 0, 0].clone()
    gps = GPSReading(
        position=ekf.p.clone(), velocity=ekf.v.clone(), valid=torch.ones(1, dtype=torch.bool)
    )
    ekf.update(gps)
    assert ekf.P[0, 0, 0] < before


def test_gps_update_pulls_position_toward_measurement() -> None:
    # Gating off so the (deliberately large) 10 m correction is accepted.
    ekf = _filter(1, gate=False)
    ekf.reset(n=1)
    truth_p = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float64)
    gps = GPSReading(
        position=truth_p.clone(),
        velocity=torch.zeros(1, 3, dtype=torch.float64),
        valid=torch.ones(1, dtype=torch.bool),
    )
    ekf.update(gps)
    # Estimate moves from 0 toward the measured 10 m.
    assert 0.0 < ekf.p[0, 0] <= 10.0


def test_baro_exact_altitude_has_zero_innovation() -> None:
    ekf = _filter(2)
    ekf.reset(state=_state(2, p=[0.0, 0.0, -1000.0]))
    baro = BaroReading(
        altitude=torch.full((2,), 1000.0, dtype=torch.float64),
        valid=torch.ones(2, dtype=torch.bool),
    )
    ekf.update(baro)
    assert torch.allclose(ekf._nis, torch.zeros(2, dtype=torch.float64))
    # Altitude innovation is recorded in the z position slot.
    assert torch.allclose(ekf._innovation[:, 2], torch.zeros(2, dtype=torch.float64))


def test_baro_innovation_lands_in_z_slot() -> None:
    ekf = _filter(1)
    ekf.reset(state=_state(1, p=[0.0, 0.0, -1000.0]))  # true altitude 1000
    # Report 1010 m -> 10 m high.
    ekf.update(
        BaroReading(
            altitude=torch.tensor([1010.0], dtype=torch.float64),
            valid=torch.ones(1, dtype=torch.bool),
        )
    )
    ns = ekf.nav_state()
    assert torch.allclose(ns.innovation[0, 2], torch.tensor(10.0, dtype=torch.float64))
    assert torch.allclose(ns.innovation[0, 0:2], torch.zeros(2, dtype=torch.float64))


def test_altimeter_update_corrects_altitude() -> None:
    # Gating off so the 10 m correction is accepted.
    ekf = _filter(1, gate=False)
    ekf.reset(state=_state(1, p=[0.0, 0.0, -100.0]))  # altitude 100
    # Radar reports 90 m (10 m low).
    ekf.update(
        AltimeterReading(
            altitude=torch.tensor([90.0], dtype=torch.float64),
            valid=torch.ones(1, dtype=torch.bool),
        )
    )
    # NED z is down: a low reading means the estimate altitude decreases toward 90.
    assert ekf.p[0, 2] > -100.0


def test_invalid_fix_is_skipped() -> None:
    ekf = _filter(2)
    ekf.reset(state=_state(2, p=[0.0, 0.0, -100.0]))
    before = ekf.p.clone()
    gps = GPSReading(
        position=torch.full((2, 3), 5000.0, dtype=torch.float64),
        velocity=torch.zeros(2, 3, dtype=torch.float64),
        valid=torch.zeros(2, dtype=torch.bool),
    )
    ekf.update(gps)
    assert torch.equal(ekf.p, before)
    assert torch.allclose(ekf._nis, torch.zeros(2, dtype=torch.float64))


def test_outlier_is_gated_and_state_unchanged() -> None:
    ekf = _filter(3)
    ekf.reset(state=_state(3, p=[0.0, 0.0, -100.0]))
    before = ekf.p.clone()
    gps = GPSReading(
        position=ekf.p + torch.tensor([1.0e6, 0.0, 0.0], dtype=torch.float64),
        velocity=ekf.v.clone(),
        valid=torch.ones(3, dtype=torch.bool),
    )
    ekf.update(gps)
    assert bool(ekf._rejected.all())
    assert torch.equal(ekf.p, before)


def test_gating_can_be_disabled() -> None:
    ekf = _filter(1, gate=False)
    ekf.reset(state=_state(1, p=[0.0, 0.0, -100.0]))
    gps = GPSReading(
        position=torch.tensor([[1.0e6, 0.0, 0.0]], dtype=torch.float64),
        velocity=torch.zeros(1, 3, dtype=torch.float64),
        valid=torch.ones(1, dtype=torch.bool),
    )
    ekf.update(gps)
    assert not bool(ekf._rejected.any())
    assert ekf.p[0, 0] > 0.0  # accepted the (huge) correction


def test_mixed_batch_gates_per_environment() -> None:
    ekf = _filter(2)
    ekf.reset(state=_state(2, p=[0.0, 0.0, -100.0]))
    gps = GPSReading(
        position=torch.tensor([[0.0, 0.0, -100.0], [1.0e6, 0.0, 0.0]], dtype=torch.float64),
        velocity=torch.zeros(2, 3, dtype=torch.float64),
        valid=torch.ones(2, dtype=torch.bool),
    )
    ekf.update(gps)
    assert ekf._rejected.tolist() == [False, True]


def test_update_keeps_covariance_positive_semi_definite() -> None:
    ekf = _filter(2)
    ekf.reset(n=2)
    for _ in range(3):
        ekf.predict(_rest_imu(2), None, 0.005)
        ekf.update(
            GPSReading(
                position=ekf.p.clone(),
                velocity=ekf.v.clone(),
                valid=torch.ones(2, dtype=torch.bool),
            )
        )
    eigs = torch.linalg.eigvalsh(ekf.P)
    assert eigs.min() > -1e-9


def test_unsupported_measurement_raises() -> None:
    ekf = _filter(1)
    ekf.reset(n=1)
    try:
        ekf.update(object())
    except TypeError:
        return
    raise AssertionError("expected TypeError for unsupported measurement")


def test_reject_total_accumulates() -> None:
    ekf = _filter(1)
    ekf.reset(state=_state(1, p=[0.0, 0.0, -100.0]))
    spike = GPSReading(
        position=torch.tensor([[1.0e6, 0.0, 0.0]], dtype=torch.float64),
        velocity=torch.zeros(1, 3, dtype=torch.float64),
        valid=torch.ones(1, dtype=torch.bool),
    )
    ekf.update(spike)
    ekf.update(spike)
    assert int(ekf.reject_total[0]) == 2
    ekf.reset(n=1)
    assert int(ekf.reject_total[0]) == 0


def test_fault_injection_altimeter_spike_and_gps_dropout() -> None:
    # SPEC §6.4: an altimeter spike is gated out and a GPS dropout is ignored,
    # so neither corrupts the estimate.
    n = 2
    ekf = _filter(n)
    ekf.reset(state=_state(n, p=[0.0, 0.0, -500.0]))
    before = ekf.p.clone()

    # Altimeter spike (out of range, huge) -> rejected.
    ekf.update(
        AltimeterReading(
            altitude=torch.full((n,), 1.0e6, dtype=torch.float64),
            valid=torch.ones(n, dtype=torch.bool),
        )
    )
    assert bool(ekf._rejected.all())
    assert torch.equal(ekf.p, before)

    # GPS dropout (valid=False) -> no change.
    ekf.update(
        GPSReading(
            position=torch.full((n, 3), 9.0e5, dtype=torch.float64),
            velocity=torch.zeros(n, 3, dtype=torch.float64),
            valid=torch.zeros(n, dtype=torch.bool),
        )
    )
    assert torch.equal(ekf.p, before)


# -- output -------------------------------------------------------------------


def test_nav_state_shapes() -> None:
    ekf = _filter(4)
    ekf.reset(n=4)
    ekf.predict(_rest_imu(4), None, 0.005)
    ns = ekf.nav_state()
    assert isinstance(ns, NavState)
    assert ns.p.shape == (4, 3)
    assert ns.v.shape == (4, 3)
    assert ns.q.shape == (4, 4)
    assert ns.w.shape == (4, 3)
    assert ns.P_diag.shape == (4, 15)
    assert ns.innovation.shape == (4, 6)
    assert ns.nis.shape == (4,)
    assert ns.wind.shape == (4, 3)
    assert ns.n == 4 and len(ns) == 4


def test_nav_state_wind_set_and_get() -> None:
    ekf = _filter(2)
    ekf.reset(n=2)
    ekf.set_wind([3.0, 0.0, 0.0])
    assert torch.allclose(ekf.nav_state().wind[:, 0], torch.full((2,), 3.0, dtype=torch.float64))


def test_nav_state_index_and_to() -> None:
    ekf = _filter(3)
    ekf.reset(n=3)
    ns = ekf.nav_state()
    sub = ns.index(torch.tensor([0, 2]))
    assert sub.n == 2
    moved = ns.to("cpu")
    assert moved.p.device == torch.device("cpu")


# -- batching / determinism / dtype ------------------------------------------


def _run_sequence(ekf: ESKF, n: int) -> None:
    ekf.reset(state=_state(n, p=[0.0, 0.0, -100.0], v=[1.0, 0.0, 0.0]))
    for _ in range(4):
        ekf.predict(_imu(n, accel=[0.5, 0.0, -G]), None, 0.01)
        ekf.update(
            GPSReading(
                position=ekf.p + torch.tensor([0.1, 0.0, 0.0], dtype=torch.float64),
                velocity=ekf.v.clone(),
                valid=torch.ones(n, dtype=torch.bool),
            )
        )


def test_deterministic() -> None:
    a, b = _filter(3), _filter(3)
    _run_sequence(a, 3)
    _run_sequence(b, 3)
    na, nb = a.nav_state(), b.nav_state()
    for field in ("p", "v", "q", "w", "P_diag", "innovation", "nis"):
        assert torch.equal(getattr(na, field), getattr(nb, field))


def test_batched_matches_scalar() -> None:
    batched = _filter(3)
    _run_sequence(batched, 3)
    nb = batched.nav_state()
    for i in range(3):
        single = _filter(1)
        _run_sequence(single, 1)
        ns = single.nav_state()
        assert torch.allclose(ns.p[0], nb.p[i])
        assert torch.allclose(ns.v[0], nb.v[i])
        assert torch.allclose(ns.P_diag[0], nb.P_diag[i])


def test_dtype_and_device_preserved() -> None:
    ekf = ESKF(ESKFConfig(), n=2, dtype=torch.float32)
    ekf.reset(state=_state(2, dtype=torch.float32))
    ekf.predict(_imu(2, dtype=torch.float32), None, 0.005)
    ns = ekf.nav_state()
    assert ns.p.dtype is torch.float32
    assert ns.P_diag.dtype is torch.float32


def test_empty_batch() -> None:
    ekf = _filter(0)
    ekf.reset(n=0)
    ekf.predict(_imu(0), None, 0.005)
    ekf.update(
        GPSReading(
            position=torch.zeros(0, 3),
            velocity=torch.zeros(0, 3),
            valid=torch.zeros(0, dtype=torch.bool),
        )
    )
    ns = ekf.nav_state()
    assert ns.p.shape == (0, 3)
    assert ns.P_diag.shape == (0, 15)


# -- integration with the real sensor models ---------------------------------


def test_closed_loop_with_ideal_sensors() -> None:
    # A perfect IMU/GPS pair should keep the estimate locked to the truth.
    n = 4
    imu = IMUModel(IMUConfig())
    gps = GPSModel(GPSConfig())
    ekf = _filter(n)
    truth = _state(n, p=[0.0, 0.0, -1000.0], v=[0.0, 0.0, 0.0])
    ekf.reset(state=truth)
    imu.reset(n=n)
    gps.reset(n=n)
    imu.sample(truth)  # prime the backward difference
    for _ in range(10):
        reading = imu.sample(truth)
        ekf.predict(reading, None, 0.005)
        ekf.update(gps.sample(truth))
    assert torch.allclose(ekf.p, truth.p, atol=1e-6)
    assert torch.allclose(ekf.v, truth.v, atol=1e-6)


def test_nav_state_feeds_observation_builder() -> None:
    # The observation builder (built before A3) must consume a real NavState
    # without modification: every field it reads is present and well shaped.
    from solitire.config import load_config
    from solitire.env.obs import OBS_DIM, ObservationBuilder

    n = 3
    ekf = _filter(n)
    ekf.reset(state=_state(n, p=[0.0, 0.0, -2000.0]))
    ekf.predict(_rest_imu(n), None, 0.005)
    ekf.update(
        GPSReading(
            position=ekf.p.clone(),
            velocity=ekf.v.clone(),
            valid=torch.ones(n, dtype=torch.bool),
        )
    )
    ekf.set_wind([5.0, 0.0, 0.0])

    builder = ObservationBuilder(load_config())
    obs = builder.build(_state(n), ekf.nav_state(), events=None)
    assert obs.obs.shape == (n, OBS_DIM)
    assert torch.isfinite(obs.obs).all()