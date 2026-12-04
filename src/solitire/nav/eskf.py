"""Error-state (multiplicative) Kalman filter for navigation (SPEC §6).

The filter is a deterministic, batched 15-state error-state ESKF:

* **Nominal state** (per environment): position ``p``, velocity ``v``,
  body->NED quaternion ``q`` and the two sensor biases ``b_g`` / ``b_a``.
* **Error state** (15): ``[δp, δv, δθ, δb_g, δb_a]``.  The attitude error is
  *multiplicative* (right-multiplicative, ``q_true = q ⊗ Exp(δθ)``), so the
  quaternion always stays on the unit sphere.
* **Propagation** (:meth:`ESKF.predict`) is strapdown INS mechanisation driven
  by the IMU.  When the caller supplies a *known* commanded specific force
  (``cmd.specific_force_ned`` -- the non-gravitational, thrust-derived specific
  force, NED) it is used as the propagation input, realising SPEC §6.3 "use
  commanded thrust as a known input in propagation to subtract the dominant
  specific force".  Gravity is added internally, so ``specific_force_ned`` is
  *not* an inertial acceleration (do not include gravity in it).
* **Updates** (:meth:`ESKF.update`) accept any aiding reading -- ``GPSReading``
  (position + velocity), ``BaroReading`` or ``AltimeterReading`` (both report
  geometric **altitude** directly, matching the SPEC §6.2 measurement column).
  The covariance update is Joseph form, innovations are chi-square gated, and
  the covariance is symmetrised and clamped every step.

Everything is a single batched tensor op over ``[N]`` environments and is fully
deterministic for a fixed sequence of calls (no hidden RNG).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from ..quat import boxplus, conjugate, normalize, rotate, skew, to_matrix
from ..sensors.altimeter import AltimeterReading
from ..sensors.baro import BaroReading
from ..sensors.gps import GPSReading
from ..sensors.imu import IMUReading

__all__ = ["ESKF", "ESKFConfig", "NavState"]

#: Error-state layout: index ranges within the 15-vector.
_N = 15
_P = slice(0, 3)
_V = slice(3, 6)
_TH = slice(6, 9)
_BG = slice(9, 12)
_BA = slice(12, 15)

_EPS = 1e-9

#: 99.9% chi-square acceptance thresholds keyed by measurement dimension.  Used
#: to gate innovations (SPEC §6.3); a fix whose NIS exceeds the threshold for
#: its dimension is rejected and logged rather than corrupting the state.
_CHI2_999: dict[int, float] = {
    1: 10.8276,
    2: 13.8155,
    3: 16.2662,
    4: 18.4668,
    5: 20.9752,
    6: 22.4577,
}


@dataclass
class ESKFConfig:
    """Tuning for the error-state ESKF.

    The ``*_noise_std`` fields are the *measurement* noise used to build the
    update covariance ``R``; they should match the corresponding sensor configs
    (``GPSConfig`` / ``BaroConfig`` / ``AltimeterConfig``).  The ``*_density``
    fields are continuous process-noise spectral densities used to build ``Q``
    (discrete ``Q = density**2 * dt``).  ``gate`` toggles chi-square gating and
    ``gate_prob`` selects the acceptance probability (default 99.9%).
    """

    # Measurement noise (per axis for GPS, scalar for the altimeters).
    gps_position_noise_std_m: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    gps_velocity_noise_std_m_s: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    baro_noise_std_m: float = 1.0
    altimeter_noise_std_m: float = 0.2

    # Continuous process-noise densities.
    accel_noise_density_m_s2: float = 1.0e-2
    gyro_noise_density_rad_s: float = 1.0e-4
    accel_bias_density_m_s2: float = 1.0e-3
    gyro_bias_density_rad_s: float = 1.0e-5

    # Initial 1-sigma (square-root of the initial covariance diagonal).
    initial_position_std_m: float = 1.0
    initial_velocity_std_m_s: float = 1.0
    initial_attitude_std_rad: float = 1.0e-2
    initial_gyro_bias_std_rad_s: float = 1.0e-3
    initial_accel_bias_std_m_s2: float = 1.0e-2

    gravity_m_s2: float = 9.80665
    gate: bool = True
    gate_prob: float = 0.999

    def chi2_threshold(self, dof: int) -> float:
        """Acceptance threshold for a ``dof``-dimensional innovation.

        Uses the exact 99.9% table when ``gate_prob == 0.999`` (the default),
        otherwise a Wilson-Hilferty approximation of the chi-square quantile so
        that ``gate_prob`` is a meaningful tuning knob.
        """
        if self.gate_prob == 0.999 and dof in _CHI2_999:
            return _CHI2_999[dof]
        z = float(torch.special.ndtri(torch.tensor(self.gate_prob, dtype=torch.float64)))
        k = float(dof)
        t = 1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))
        return k * t**3


@dataclass
class NavState:
    """Navigation posterior exposed to the policy / logger (SPEC §6, §7.1).

    All fields are batched ``[N]`` tensors on a common device/dtype.  ``P_diag``
    is the 15-vector ``diag(P)`` of the error-state covariance; ``innovation`` is
    the last aiding innovation mapped into ``[δp, δv]`` space (a baro/altimeter
    altitude fix lands in the ``z`` position slot); ``nis`` is the last
    normalized innovation squared; ``wind`` is the (externally supplied) wind
    estimate.
    """

    p: Tensor  # (N, 3) NED position, m
    v: Tensor  # (N, 3) NED velocity, m/s
    q: Tensor  # (N, 4) body->NED quaternion, scalar-first
    w: Tensor  # (N, 3) bias-corrected body rates, rad/s
    P_diag: Tensor  # (N, 15) diag of the error-state covariance
    innovation: Tensor  # (N, 6) last innovation [δp, δv]
    nis: Tensor  # (N,) last normalized innovation squared
    wind: Tensor  # (N, 3) wind estimate, NED m/s

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.p.shape[0]

    def __len__(self) -> int:
        return self.n

    def index(self, idx: Any) -> NavState:
        """Select a sub-batch of environments."""
        return NavState(
            p=self.p[idx],
            v=self.v[idx],
            q=self.q[idx],
            w=self.w[idx],
            P_diag=self.P_diag[idx],
            innovation=self.innovation[idx],
            nis=self.nis[idx],
            wind=self.wind[idx],
        )

    def to(self, device: str | torch.device) -> NavState:
        """Return a copy with every field moved to ``device``."""
        return NavState(
            p=self.p.to(device),
            v=self.v.to(device),
            q=self.q.to(device),
            w=self.w.to(device),
            P_diag=self.P_diag.to(device),
            innovation=self.innovation.to(device),
            nis=self.nis.to(device),
            wind=self.wind.to(device),
        )


def _eye(n: int, d: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Batched identity ``(n, d, d)``."""
    return torch.eye(d, device=device, dtype=dtype).expand(n, d, d)


def _diag(vals: Tensor) -> Tensor:
    """Batched diagonal matrix from a ``(n, d)`` tensor -> ``(n, d, d)``."""
    return torch.diag_embed(vals)


class ESKF:
    """Batched multiplicative error-state Kalman filter.

    See the module docstring for the state layout and conventions.  The filter
    is stateful: :meth:`reset` initialises the nominal state and covariance,
    then :meth:`predict` / :meth:`update` advance them.  Call :meth:`nav_state`
    to snapshot the posterior.
    """

    def __init__(
        self,
        cfg: ESKFConfig | None = None,
        *,
        n: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.cfg = cfg if cfg is not None else ESKFConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self._n = int(n)
        self._init_empty()

    # -- lifecycle ---------------------------------------------------------

    def _init_empty(self) -> None:
        """Allocate zeroed nominal state / covariance for ``self._n`` envs."""
        n, dev, d = self._n, self.device, self.dtype
        self.p = torch.zeros((n, 3), device=dev, dtype=d)
        self.v = torch.zeros((n, 3), device=dev, dtype=d)
        q = torch.zeros((n, 4), device=dev, dtype=d)
        q[:, 0] = 1.0
        self.q = q
        self.w = torch.zeros((n, 3), device=dev, dtype=d)
        self.b_g = torch.zeros((n, 3), device=dev, dtype=d)
        self.b_a = torch.zeros((n, 3), device=dev, dtype=d)
        self.P = _eye(n, _N, dev, d) * 1.0e-6
        self._innovation = torch.zeros((n, 6), device=dev, dtype=d)
        self._nis = torch.zeros((n,), device=dev, dtype=d)
        self._rejected = torch.zeros((n,), dtype=torch.bool, device=dev)
        self._reject_total = torch.zeros((n,), dtype=torch.int64, device=dev)
        self._wind = torch.zeros((n, 3), device=dev, dtype=d)

    def reset(
        self,
        n: int | None = None,
        *,
        state: TruthState | None = None,
        p: Any = None,
        v: Any = None,
        q: Any = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> ESKF:
        """Initialise the filter for a new episode.

        The nominal state is seeded from ``state`` (a :class:`TruthState`, used
        to prime the filter at t=0) or from the explicit ``p`` / ``v`` / ``q``
        tensors; anything omitted defaults to zero / identity attitude.  The
        covariance is reset to the configured initial diagonal.
        """
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        if state is not None:
            n = state.n
            p, v, q = state.p, state.v, state.q
        if n is None:
            n = self._n
        self._n = int(n)
        self._init_empty()

        dev, dt = self.device, self.dtype
        if p is not None:
            self.p = torch.as_tensor(p, device=dev, dtype=dt).reshape(self._n, 3).clone()
        if v is not None:
            self.v = torch.as_tensor(v, device=dev, dtype=dt).reshape(self._n, 3).clone()
        if q is not None:
            self.q = normalize(
                torch.as_tensor(q, device=dev, dtype=dt).reshape(self._n, 4).clone()
            )

        c = self.cfg
        diag = torch.empty((self._n, _N), device=dev, dtype=dt)
        diag[:, _P] = c.initial_position_std_m**2
        diag[:, _V] = c.initial_velocity_std_m_s**2
        diag[:, _TH] = c.initial_attitude_std_rad**2
        diag[:, _BG] = c.initial_gyro_bias_std_rad_s**2
        diag[:, _BA] = c.initial_accel_bias_std_m_s2**2
        self.P = _diag(diag)
        return self

    # -- propagation -------------------------------------------------------

    def predict(self, imu: IMUReading, cmd: Any = None, dt: float = 0.0) -> None:
        """Advance the nominal state and covariance one IMU step.

        ``imu`` supplies the body-frame gyro / specific-force measurement.
        ``cmd`` may carry a known commanded **specific force**
        (``cmd.specific_force_ned``, ``(N, 3)`` NED, non-gravitational -- gravity
        is added internally, so do *not* include it).  When present it is used as
        the propagation input (SPEC §6.3), otherwise the accelerometer
        mechanisation ``a_ned = R(q)(f - b_a) + g`` is used.  ``dt`` is the
        propagation interval (s).
        """
        n = self._n
        if n == 0:
            return
        dev, dt_ = self.device, self.dtype
        if dt <= 0.0:
            return

        gyro = imu.gyro.to(device=dev, dtype=dt_)
        accel = imu.accel.to(device=dev, dtype=dt_)
        omega = gyro - self.b_g  # bias-corrected body rate
        f = accel - self.b_a  # bias-corrected specific force (body)

        g_ned = torch.zeros((n, 3), device=dev, dtype=dt_)
        g_ned[:, 2] = self.cfg.gravity_m_s2

        known = getattr(cmd, "specific_force_ned", None) if cmd is not None else None
        if known is not None:
            specific_force_ned = torch.as_tensor(known, device=dev, dtype=dt_).reshape(n, 3)
            a_ned = specific_force_ned + g_ned
            # Keep the linearisation consistent with the nominal input.
            f = rotate(conjugate(self.q), specific_force_ned)
        else:
            a_ned = rotate(self.q, f) + g_ned

        # Nominal strapdown integration (exact for constant a / omega over dt).
        self.p = self.p + self.v * dt + 0.5 * a_ned * dt * dt
        self.v = self.v + a_ned * dt
        self.q = boxplus(self.q, omega * dt)
        self.w = omega

        # Error-state transition Phi = I + F dt (first order).
        R = to_matrix(self.q)  # (N,3,3)
        F = torch.zeros((n, _N, _N), device=dev, dtype=dt_)
        F[:, _P, _V] = torch.eye(3, device=dev, dtype=dt_)
        F[:, _V, _TH] = -R @ skew(f)
        F[:, _V, _BA] = -R
        F[:, _TH, _TH] = -skew(omega)
        F[:, _TH, _BG] = -torch.eye(3, device=dev, dtype=dt_)
        Phi = _eye(n, _N, dev, dt_) + F * dt

        # Discrete process noise Q = density^2 * dt (per-axis, diagonal).
        q = torch.empty((n, _N), device=dev, dtype=dt_)
        q[:, _P] = 0.0
        q[:, _V] = self.cfg.accel_noise_density_m_s2**2 * dt
        q[:, _TH] = self.cfg.gyro_noise_density_rad_s**2 * dt
        q[:, _BG] = self.cfg.gyro_bias_density_rad_s**2 * dt
        q[:, _BA] = self.cfg.accel_bias_density_m_s2**2 * dt
        Q = _diag(q)

        self.P = Phi @ self.P @ Phi.transpose(-1, -2) + Q
        self._symmetrize()

    # -- updates -----------------------------------------------------------

    def update(self, meas: Any) -> None:
        """Fuse one aiding reading (GPS / baro / altimeter).

        The reading type selects the measurement model.  Invalid fixes
        (``reading.valid`` false) and chi-square outliers are skipped; the
        accepted sub-batch gets a Joseph-form covariance update and the error
        state is injected into the nominal state.
        """
        n = self._n
        if n == 0:
            return
        if isinstance(meas, GPSReading):
            self._update_gps(meas)
        elif isinstance(meas, BaroReading):
            self._update_altitude(meas, self.cfg.baro_noise_std_m, source="baro")
        elif isinstance(meas, AltimeterReading):
            self._update_altitude(meas, self.cfg.altimeter_noise_std_m, source="altimeter")
        else:
            raise TypeError(f"unsupported measurement type {type(meas).__name__}")

    def _update_gps(self, meas: GPSReading) -> None:
        """Joint position + velocity GPS update (6-dimensional)."""
        n, dev, dt_ = self._n, self.device, self.dtype
        pos = meas.position.to(device=dev, dtype=dt_).reshape(n, 3)
        vel = meas.velocity.to(device=dev, dtype=dt_).reshape(n, 3)
        valid = meas.valid.to(device=dev).reshape(n)

        H = torch.zeros((6, _N), device=dev, dtype=dt_)
        H[0:3, _P] = torch.eye(3, device=dev, dtype=dt_)
        H[3:6, _V] = torch.eye(3, device=dev, dtype=dt_)
        r = torch.cat(
            (
                torch.tensor(self.cfg.gps_position_noise_std_m, device=dev, dtype=dt_),
                torch.tensor(self.cfg.gps_velocity_noise_std_m_s, device=dev, dtype=dt_),
            )
        )
        R = _diag((r * r).reshape(1, 6)).expand(n, 6, 6)
        y = torch.cat((pos - self.p, vel - self.v), dim=-1)  # (N,6)

        innovation = torch.zeros((n, 6), device=dev, dtype=dt_)
        innovation[:, 0:3] = y[:, 0:3]
        innovation[:, 3:6] = y[:, 3:6]
        self._apply_update(H, R, y, valid, innovation, dof=6)

    def _update_altitude(self, meas: Any, noise_std: float, *, source: str) -> None:
        """Scalar geometric-altitude update (baro / radar altimeter).

        Both sensors report altitude (up, metres) directly, so the measurement
        model is ``z = -p_z`` and the innovation is ``z + p_z`` (SPEC §6.2).
        """
        n, dev, dt_ = self._n, self.device, self.dtype
        z = meas.altitude.to(device=dev, dtype=dt_).reshape(n)
        valid = meas.valid.to(device=dev).reshape(n)

        H = torch.zeros((1, _N), device=dev, dtype=dt_)
        H[0, 2] = -1.0  # d(altitude)/d(p_z) = -1
        R = (noise_std * noise_std) * torch.ones((n, 1, 1), device=dev, dtype=dt_)
        y = (z + self.p[:, 2]).reshape(n, 1)  # z - (-p_z)

        innovation = torch.zeros((n, 6), device=dev, dtype=dt_)
        innovation[:, 2] = y[:, 0]  # altitude lands in the z position slot
        self._apply_update(H, R, y, valid, innovation, dof=1)

    def _apply_update(
        self,
        H: Tensor,
        R: Tensor,
        y: Tensor,
        valid: Tensor,
        innovation: Tensor,
        *,
        dof: int,
    ) -> None:
        """Shared Joseph-form update + gating for a linear measurement.

        ``H`` is ``(m, 15)`` (broadcast over the batch), ``R`` is ``(N, m, m)``,
        ``y`` is ``(N, m)``.  ``innovation`` is the ``(N, 6)`` block recorded on
        the :class:`NavState`.
        """
        n, dev, dt_ = self._n, self.device, self.dtype
        m = H.shape[0]
        Ht = H.transpose(-1, -2)  # (15, m)
        eye = _eye(n, _N, dev, dt_)

        PHt = self.P @ Ht  # (N,15,m)
        S = H @ PHt + R  # (N,m,m)
        S = S + _EPS * _eye(n, m, dev, dt_)  # jitter for invertibility
        S_inv = torch.linalg.inv(S)
        K = PHt @ S_inv  # (N,15,m)

        # Innovation and NIS.
        nis = (y.unsqueeze(1) @ S_inv @ y.unsqueeze(-1)).squeeze(-1).squeeze(-1)  # (N,)
        dx = (K @ y.unsqueeze(-1)).squeeze(-1)  # (N,15)

        # Joseph-form covariance update.
        IKH = eye - K @ H  # (N,15,15)
        P_new = IKH @ self.P @ IKH.transpose(-1, -2) + K @ R @ K.transpose(-1, -2)

        # Chi-square gate.
        accept = valid
        if self.cfg.gate:
            accept = accept & (nis <= self.cfg.chi2_threshold(dof))
        self._rejected = valid & ~accept
        self._reject_total = self._reject_total + self._rejected.to(self._reject_total.dtype)

        # Commit accepted environments only.
        self.P = torch.where(accept.reshape(n, 1, 1), P_new, self.P)
        dx = torch.where(accept.reshape(n, 1), dx, torch.zeros_like(dx))
        self._inject(dx)
        self._symmetrize()

        # Record the last innovation / NIS (zeroed for invalid fixes).
        zero_inn = torch.zeros_like(innovation)
        self._innovation = torch.where(valid.reshape(n, 1), innovation, zero_inn)
        self._nis = torch.where(valid, nis, torch.zeros_like(nis))

    def _inject(self, dx: Tensor) -> None:
        """Apply the a-posteriori error state to the nominal state."""
        self.p = self.p + dx[:, _P]
        self.v = self.v + dx[:, _V]
        self.q = boxplus(self.q, dx[:, _TH])
        self.b_g = self.b_g + dx[:, _BG]
        self.b_a = self.b_a + dx[:, _BA]
        self.w = self.w  # body rate is refreshed on the next predict

    def _symmetrize(self) -> None:
        """Symmetrise ``P`` and clamp its diagonal to a small positive floor."""
        self.P = 0.5 * (self.P + self.P.transpose(-1, -2))
        diag = self.P.diagonal(dim1=-2, dim2=-1).clamp_min(_EPS)
        # Rebuild with the clamped diagonal while keeping off-diagonals.
        P = self.P.clone()
        idx = torch.arange(_N, device=self.device)
        P[:, idx, idx] = diag
        self.P = P

    # -- output ------------------------------------------------------------

    def nav_state(self) -> NavState:
        """Snapshot the current posterior as a :class:`NavState`."""
        return NavState(
            p=self.p,
            v=self.v,
            q=self.q,
            w=self.w,
            P_diag=self.P.diagonal(dim1=-2, dim2=-1),
            innovation=self._innovation,
            nis=self._nis,
            wind=self._wind,
        )

    def set_wind(self, wind: Any) -> None:
        """Set the wind estimate carried on the :class:`NavState`.

        ``wind`` may be a single ``(3,)`` NED vector (broadcast to every
        environment) or a batched ``(N, 3)`` tensor.
        """
        t = torch.as_tensor(wind, device=self.device, dtype=self.dtype)
        if t.ndim == 1 and t.shape[0] == 3:
            t = t.reshape(1, 3).expand(self._n, 3)
        self._wind = t.reshape(self._n, 3).clone()

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self._n

    @property
    def reject_total(self) -> Tensor:
        """Cumulative count of gated-out fixes per environment (for logging)."""
        return self._reject_total

    def __len__(self) -> int:
        return self._n