from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from ..plant.vehicle import VehicleModel
from ..quat import conjugate, rotate

__all__ = ["Shield", "ShieldedAction"]

_G0 = 9.80665
_EPS = 1e-9
# Tolerances used to decide whether a projection actually changed a command.
# They keep a feasible request reported as un-intervened despite float round-off.
_ANGLE_TOL = 1e-7
_REL_TOL = 1e-6


@dataclass
class ShieldedAction:
    """A guidance command after the action shield, batched over ``[N]``.

    Attributes
    ----------
    a_cmd:
        ``(N, 3)`` desired inertial acceleration in NED (m/s^2), gravity
        included -- the same convention :class:`~solitire.control.inner_loop.InnerLoop`
        consumes.
    roll_cmd:
        ``(N,)`` normalized roll command, clamped to ``[-roll_limit, roll_limit]``.
    intervened:
        ``(N,)`` bool tensor, ``True`` for every row where any component was
        clamped, rate-limited or vetoed.
    """

    a_cmd: Tensor  # (N, 3)
    roll_cmd: Tensor  # (N,)
    intervened: Tensor  # (N,) bool


#: Anything accepted as a fallback action: either a fully formed
#: :class:`ShieldedAction` or an ``(a_cmd, roll_cmd)`` pair.
Fallback = ShieldedAction | tuple[Tensor, Tensor]


def _vehicle_section(cfg: Any) -> Any:
    """Return the ``VehicleConfig``-like section of ``cfg``, or ``None``.

    Accepts an ``AppConfig`` (``cfg.vehicle``), a bare ``VehicleConfig`` (which
    has vehicle-only attributes such as ``gimbal_limit_rad``) or ``None``.  An
    ``EnvConfig`` deliberately resolves to ``None``: it carries no vehicle
    parameters even though it is a valid shield config.
    """
    if cfg is None:
        return None
    section = getattr(cfg, "vehicle", None)
    if section is not None:
        return section
    if hasattr(cfg, "gimbal_limit_rad") or hasattr(cfg, "thrust_sl_n"):
        return cfg
    return None


def _env_section(cfg: Any) -> Any:
    """Return the ``EnvConfig``-like section of ``cfg``, or ``None``.

    Accepts an ``AppConfig`` (``cfg.env``), a bare ``EnvConfig`` (recognised by
    its ``policy_dt`` / ``dt`` attributes) or ``None``.
    """
    if cfg is None:
        return None
    section = getattr(cfg, "env", None)
    if section is not None:
        return section
    if hasattr(cfg, "policy_dt") or hasattr(cfg, "dt"):
        return cfg
    return None


def _gravity(cfg: Any) -> float:
    """Resolve gravitational acceleration (m/s^2) from ``cfg``.

    Mirrors :func:`solitire.plant.dynamics._gravity`: an ``AppConfig`` is read
    through ``cfg.aero.atmosphere.gravity_m_s2``, a bare config through
    ``cfg.gravity_m_s2``, and anything else falls back to ``9.80665``.
    """
    aero = getattr(cfg, "aero", None)
    atmosphere = getattr(aero, "atmosphere", None)
    g = getattr(atmosphere, "gravity_m_s2", None)
    if g is None:
        g = getattr(cfg, "gravity_m_s2", None)
    return _G0 if g is None else float(g)


def _resolve(override: float | None, section: Any, name: str, default: float) -> float:
    """Pick ``override``, else ``section.<name>``, else ``default``."""
    if override is not None:
        return float(override)
    value = getattr(section, name, None)
    return default if value is None else float(value)


def _as_tensor(
    value: Any, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, name: str
) -> Tensor:
    """Cast ``value`` to ``device``/``dtype`` and check its shape."""
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    return tensor


def _fallback_pair(
    fallback: Fallback,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Normalise either accepted fallback form to ``(a_cmd, roll_cmd)`` tensors."""
    if isinstance(fallback, ShieldedAction):
        a_cmd, roll_cmd = fallback.a_cmd, fallback.roll_cmd
    elif isinstance(fallback, (tuple, list)) and len(fallback) == 2:
        a_cmd, roll_cmd = fallback
    else:
        raise TypeError(
            "fallback must be a ShieldedAction or an (a_cmd, roll_cmd) pair, "
            f"got {type(fallback).__name__}"
        )
    return (
        _as_tensor(a_cmd, (n, 3), device, dtype, "fallback.a_cmd"),
        _as_tensor(roll_cmd, (n,), device, dtype, "fallback.roll_cmd"),
    )


def _body_direction(force_ned: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
    """Unit body-frame direction of ``force_ned`` and its magnitude.

    Degenerate (near-zero) forces map to body +X, the only direction the engine
    can thrust along without gimbal authority.
    """
    body = rotate(conjugate(q), force_ned)
    norm = body.norm(dim=-1, keepdim=True)
    axis = torch.zeros_like(body)
    axis[..., 0] = 1.0
    direction = torch.where(norm > _EPS, body / norm.clamp_min(_EPS), axis)
    return direction, norm.squeeze(-1)


def _clamp_cone(direction: Tensor, limit: float) -> tuple[Tensor, Tensor]:
    """Clamp unit ``direction`` into a cone of half-angle ``limit`` about +X.

    Returns the clamped direction and the *pre-clamp* angle from +X (radians).
    The cone is the conservative circular envelope of the square gimbal box,
    which is what the engine can physically realize.
    """
    x = direction[..., :1]
    angle = torch.acos(x.clamp(-1.0, 1.0))
    if limit >= math.pi:
        return direction, angle.squeeze(-1)

    cos_l, sin_l = math.cos(limit), math.sin(limit)
    lateral = direction.clone()
    lateral[..., 0] = 0.0
    lat_norm = lateral.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(direction)
    fallback[..., 1] = 1.0
    perp = torch.where(lat_norm > _EPS, lateral / lat_norm.clamp_min(_EPS), fallback)

    axis = torch.zeros_like(direction)
    axis[..., 0] = 1.0
    clamped = cos_l * axis + sin_l * perp
    over = angle > limit + _ANGLE_TOL
    return torch.where(over, clamped, direction), angle.squeeze(-1)


class Shield:
    """Project guidance commands onto the feasible thrust set.

    Three limits are enforced on ``a_cmd`` -- the total inertial acceleration,
    gravity included, that the INDI inner loop will later invert:

    * **Magnitude** -- the implied thrust force ``m (a_cmd - g_ned)`` is clamped
      to ``[min_throttle, max_throttle] * thrust_full(altitude)``.
    * **Tilt** -- the body-frame thrust direction is clamped into a cone of
      half-angle ``gimbal_limit`` about body +X.
    * **Rate** -- the body-frame direction may move at most
      ``gimbal_slew_rad_s * policy_dt`` radians per call (a small-angle
      approximation of gimbal slew).  The previous direction is remembered
      internally; call :meth:`reset` at episode boundaries.

    A **hard veto** replaces the command with ``fallback`` (and sets
    ``intervened``) when the request is grossly infeasible: beyond the maximum
    thrust by ``hard_magnitude_margin``, beyond the gimbal cone by
    ``hard_tilt_margin`` radians, beyond the roll limit by
    ``hard_roll_margin``, or non-finite (only when ``veto_non_finite`` is set;
    otherwise non-finite input raises :class:`ValueError`).

    Parameters
    ----------
    cfg:
        ``AppConfig``, a bare ``VehicleConfig`` or ``EnvConfig``, or ``None``.
        Scalar limits are resolved at construction; ``project`` takes no config.
    vehicle:
        Optional :class:`VehicleModel` used for the thrust envelope.  When
        omitted it is built lazily from the vehicle section of ``cfg`` (if any).
    min_throttle, max_throttle, gimbal_limit, gimbal_slew_rate, policy_dt, roll_limit:
        Optional overrides; each falls back to ``cfg`` and then to a default.
    hard_magnitude_margin, hard_tilt_margin, hard_roll_margin:
        How far past the soft envelope a request may stray before the hard veto
        fires.  ``math.inf`` disables a veto.
    veto_non_finite:
        When true, non-finite commands are vetoed to ``fallback`` instead of
        raising.

    Notes
    -----
    Rate limiting is disabled when ``gimbal_slew_rate * policy_dt == 0``.  The
    first call (or the first call after :meth:`reset`) initialises the rate
    state without limiting.
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        vehicle: VehicleModel | None = None,
        min_throttle: float | None = None,
        max_throttle: float | None = None,
        gimbal_limit: float | None = None,
        gimbal_slew_rate: float | None = None,
        policy_dt: float | None = None,
        roll_limit: float | None = None,
        hard_magnitude_margin: float = 0.5,
        hard_tilt_margin: float = 0.5,
        hard_roll_margin: float = 0.5,
        veto_non_finite: bool = False,
    ) -> None:
        self._cfg = cfg
        self._vehicle = vehicle
        self._vehicle_cfg = _vehicle_section(cfg)
        env_cfg = _env_section(cfg)

        self._min_throttle = _resolve(min_throttle, self._vehicle_cfg, "min_throttle", 0.0)
        self._max_throttle = _resolve(max_throttle, self._vehicle_cfg, "max_throttle", 1.0)
        self._gimbal_limit = _resolve(gimbal_limit, self._vehicle_cfg, "gimbal_limit_rad", 0.0)
        self._gimbal_slew_rate = _resolve(
            gimbal_slew_rate, self._vehicle_cfg, "gimbal_slew_rad_s", 0.0
        )
        if policy_dt is not None:
            self._policy_dt = float(policy_dt)
        else:
            dt = getattr(env_cfg, "policy_dt", None)
            if dt is None:
                dt = getattr(env_cfg, "dt", 0.02)
            self._policy_dt = float(dt)
        self._roll_limit = 1.0 if roll_limit is None else float(roll_limit)

        self._hard_magnitude_margin = float(hard_magnitude_margin)
        self._hard_tilt_margin = float(hard_tilt_margin)
        self._hard_roll_margin = float(hard_roll_margin)
        self._veto_non_finite = bool(veto_non_finite)
        self._gravity = _gravity(cfg)
        self._validate()

        self._prev_direction: Tensor | None = None
        self._fresh: Tensor | None = None
        self._cached_key: tuple[torch.device, torch.dtype] | None = None
        self._cached_vehicle: VehicleModel | None = None

    def _validate(self) -> None:
        """Reject nonsensical limits early with a clear message."""
        if not (
            math.isfinite(self._min_throttle)
            and math.isfinite(self._max_throttle)
            and math.isfinite(self._gimbal_limit)
            and math.isfinite(self._gimbal_slew_rate)
            and math.isfinite(self._policy_dt)
            and math.isfinite(self._roll_limit)
        ):
            raise ValueError("Shield limits must be finite")
        if self._min_throttle < 0.0 or self._max_throttle > 1.0:
            raise ValueError(
                f"throttle limits must lie in [0, 1], got "
                f"[{self._min_throttle}, {self._max_throttle}]"
            )
        if self._min_throttle > self._max_throttle:
            raise ValueError(
                f"min_throttle ({self._min_throttle}) must be <= "
                f"max_throttle ({self._max_throttle})"
            )
        if not 0.0 <= self._gimbal_limit <= math.pi:
            raise ValueError(f"gimbal_limit must lie in [0, pi], got {self._gimbal_limit}")
        if self._gimbal_slew_rate < 0.0:
            raise ValueError(f"gimbal_slew_rate must be >= 0, got {self._gimbal_slew_rate}")
        if self._policy_dt < 0.0:
            raise ValueError(f"policy_dt must be >= 0, got {self._policy_dt}")
        if self._roll_limit < 0.0:
            raise ValueError(f"roll_limit must be >= 0, got {self._roll_limit}")
        for name, value in (
            ("hard_magnitude_margin", self._hard_magnitude_margin),
            ("hard_tilt_margin", self._hard_tilt_margin),
            ("hard_roll_margin", self._hard_roll_margin),
        ):
            if math.isnan(value) or value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")

    def reset(self) -> None:
        """Forget the previous command, e.g. at an episode boundary."""
        self._prev_direction = None
        self._fresh = None

    def reset_indices(self, idx: Any, n: int | None = None) -> None:
        """Forget the rate-limit history for only the selected environments.

        The next :meth:`project` treats those rows like a first call (no slew
        limit) while every other row keeps its previous direction.  ``n``
        defaults to the current batch size carried by the last projection.
        """
        prev = self._prev_direction
        if prev is None:
            return
        size = prev.shape[0] if n is None else int(n)
        fresh = (
            self._fresh
            if self._fresh is not None and self._fresh.shape == (size,)
            else torch.zeros(size, dtype=torch.bool, device=prev.device)
        )
        fresh = fresh.clone()
        fresh[torch.arange(size, device=prev.device)[idx]] = True
        self._fresh = fresh

    def _resolve_vehicle(self, state: TruthState) -> VehicleModel | None:
        """Return the configured vehicle or build/cache one from ``cfg``."""
        if self._vehicle is not None:
            return self._vehicle
        if self._vehicle_cfg is None:
            return None
        key = (state.p.device, state.p.dtype)
        if self._cached_key == key and self._cached_vehicle is not None:
            return self._cached_vehicle
        vehicle = VehicleModel.from_config(
            self._vehicle_cfg, device=state.p.device, dtype=state.p.dtype
        )
        self._cached_key = key
        self._cached_vehicle = vehicle
        return vehicle

    def _rate_limit(
        self, direction: Tensor, max_step: float, active: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Slew ``direction`` toward the previous command by at most ``max_step``.

        ``active`` masks rows that may be rate-limited (vetoed rows are not).
        Returns the limited direction and a bool mask of rows that were limited.
        """
        n = direction.shape[0]
        none = torch.zeros(n, dtype=torch.bool, device=direction.device)
        prev = self._prev_direction
        fresh = self._fresh
        if fresh is not None and (
            fresh.shape != (n,) or fresh.device != direction.device
        ):
            fresh = None
        if (
            prev is None
            or prev.shape != direction.shape
            or prev.device != direction.device
            or prev.dtype != direction.dtype
        ):
            self._prev_direction = direction.clone()
            self._fresh = None
            return direction, none

        dot = (prev * direction).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        angle = torch.acos(dot)
        over = (angle.squeeze(-1) > max_step + _ANGLE_TOL) & active
        if fresh is not None:
            over = over & ~fresh

        perp = direction - dot * prev
        perp_norm = perp.norm(dim=-1, keepdim=True)
        # Deterministic perpendicular for (near) parallel/anti-parallel rows.
        least = prev.abs().argmin(dim=-1, keepdim=True)
        axis = torch.zeros_like(prev).scatter_(-1, least, 1.0)
        fallback = torch.cross(prev, axis, dim=-1)
        fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        perp = torch.where(perp_norm > _EPS, perp / perp_norm.clamp_min(_EPS), fallback)

        limited = prev * math.cos(max_step) + perp * math.sin(max_step)
        limited = limited / limited.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        new = torch.where(over.unsqueeze(-1), limited, direction)
        # Inactive rows (vetoed or invalid mass) must not seed the rate state
        # with an unvalidated fallback direction; keep their previous entry.
        new = torch.where(active.unsqueeze(-1), new, prev)
        # Freshly reset rows start a new history from the current command.
        if fresh is not None:
            new = torch.where(fresh.unsqueeze(-1), direction, new)
            self._fresh = None
        self._prev_direction = new
        return new, over

    def project(
        self,
        a_cmd: Tensor,
        roll_cmd: Tensor,
        state: TruthState,
        fallback: Fallback,
    ) -> ShieldedAction:
        """Project a guidance command onto the feasible set.

        Parameters
        ----------
        a_cmd:
            ``(N, 3)`` desired inertial acceleration in NED, m/s^2.
        roll_cmd:
            ``(N,)`` normalized roll command.
        state:
            Current plant :class:`TruthState` (uses ``p``, ``q`` and ``m``).
        fallback:
            Classical guidance command used when the hard veto fires, either a
            :class:`ShieldedAction` or an ``(a_cmd, roll_cmd)`` pair, batched
            over the same ``N``.  It is sanitized before use: non-finite
            entries are zeroed, its tilt is clamped into the gimbal cone and its
            roll into the roll limit (a feasible fallback is returned exactly).

        Returns
        -------
        ShieldedAction
            The feasible command and the ``(N,)`` intervention mask.

        Raises
        ------
        ValueError
            For non-finite commands (unless ``veto_non_finite`` was set) or
            mismatched shapes.
        """
        n = state.p.shape[0]
        device, dtype = state.p.device, state.p.dtype
        a_cmd = _as_tensor(a_cmd, (n, 3), device, dtype, "a_cmd")
        roll_cmd = _as_tensor(roll_cmd, (n,), device, dtype, "roll_cmd")
        a_fb, roll_fb = _fallback_pair(fallback, n, device, dtype)

        if n == 0:
            # No rows to carry rate history forward; drop it so a later batch
            # cannot be limited against a stale previous command.
            self._prev_direction = None
            return ShieldedAction(
                a_cmd=torch.zeros(0, 3, device=device, dtype=dtype),
                roll_cmd=torch.zeros(0, device=device, dtype=dtype),
                intervened=torch.zeros(0, dtype=torch.bool, device=device),
            )

        finite = torch.isfinite(a_cmd).all(dim=-1) & torch.isfinite(roll_cmd)
        if not bool(finite.all()) and not self._veto_non_finite:
            raise ValueError("Shield commands must be finite (a_cmd and roll_cmd)")
        bad = ~finite
        # Sanitize non-finite rows for the arithmetic; they are vetoed below.
        a_math = torch.where(finite.unsqueeze(-1), a_cmd, torch.zeros_like(a_cmd))
        roll_math = torch.where(finite, roll_cmd, torch.zeros_like(roll_cmd))

        gravity = torch.as_tensor([0.0, 0.0, self._gravity], device=device, dtype=dtype)
        valid_mass = state.m > 0
        # Non-positive mass rows are passed through unchanged; use a safe
        # placeholder mass so the batched arithmetic never produces NaN/inf.
        mass = torch.where(valid_mass, state.m, torch.ones_like(state.m))

        force = (a_math - gravity) * mass.unsqueeze(-1)
        direction, force_mag = _body_direction(force, state.q)

        vehicle = self._resolve_vehicle(state)
        if vehicle is not None:
            alt = (-state.p[:, 2]).clamp_min(0.0)
            thrust_full = vehicle.thrust(alt, torch.ones_like(alt)).clamp_min(0.0)
            envelope = (thrust_full > _EPS) & valid_mass
            f_min = self._min_throttle * thrust_full
            f_max = self._max_throttle * thrust_full
            scale = f_max.clamp_min(1.0)
            mag_violation = envelope & (
                (force_mag < f_min - _REL_TOL * scale)
                | (force_mag > f_max + _REL_TOL * scale)
            )
            magnitude = torch.where(envelope, force_mag.clamp(min=f_min, max=f_max), force_mag)
            hard_max = f_max * (1.0 + self._hard_magnitude_margin)
            mag_veto = envelope & (force_mag > hard_max + _REL_TOL * scale)
        else:
            mag_violation = torch.zeros(n, dtype=torch.bool, device=device)
            magnitude = force_mag
            mag_veto = torch.zeros(n, dtype=torch.bool, device=device)

        tilt_dir, tilt_angle = _clamp_cone(direction, self._gimbal_limit)
        tilt_violation = tilt_angle > self._gimbal_limit + _ANGLE_TOL

        roll_clamped = roll_math.clamp(-self._roll_limit, self._roll_limit)
        roll_violation = roll_math.abs() > self._roll_limit + _REL_TOL
        roll_hard = self._roll_limit * (1.0 + self._hard_roll_margin)
        roll_veto = roll_math.abs() > roll_hard + _REL_TOL

        veto = bad | mag_veto | roll_veto
        veto |= tilt_angle > self._gimbal_limit + self._hard_tilt_margin + _ANGLE_TOL

        # The fallback is the last line of defence, so never trust it blindly:
        # drop non-finite entries, clamp the tilt into the gimbal cone and the
        # roll into the roll limit.  A feasible fallback is left bit-exact.
        a_fb = torch.where(torch.isfinite(a_fb), a_fb, torch.zeros_like(a_fb))
        roll_fb = torch.where(torch.isfinite(roll_fb), roll_fb, torch.zeros_like(roll_fb))
        roll_fb = roll_fb.clamp(-self._roll_limit, self._roll_limit)
        fb_force = (a_fb - gravity) * mass.unsqueeze(-1)
        fb_direction, fb_magnitude = _body_direction(fb_force, state.q)
        fb_clamped, fb_angle = _clamp_cone(fb_direction, self._gimbal_limit)
        fb_tilt_over = fb_angle > self._gimbal_limit + _ANGLE_TOL
        fb_force_clamped = rotate(state.q, fb_clamped) * fb_magnitude.unsqueeze(-1)
        a_fb_clamped = fb_force_clamped / mass.unsqueeze(-1) + gravity
        a_fb = torch.where(fb_tilt_over.unsqueeze(-1), a_fb_clamped, a_fb)

        # Rate-limit the already feasible direction; vetoed rows are inactive
        # and keep their previous rate state.  Re-clamp for belt and braces.
        active = ~veto & valid_mass
        max_step = self._gimbal_slew_rate * self._policy_dt
        if max_step > 0.0:
            rate_dir, rate_violation = self._rate_limit(tilt_dir, max_step, active)
            rate_dir, _ = _clamp_cone(rate_dir, self._gimbal_limit)
        else:
            rate_dir = tilt_dir
            rate_violation = torch.zeros(n, dtype=torch.bool, device=device)

        thrust_ned = rotate(state.q, rate_dir) * magnitude.unsqueeze(-1)
        a_out = thrust_ned / mass.unsqueeze(-1) + gravity
        a_out = torch.where(valid_mass.unsqueeze(-1), a_out, a_cmd)

        roll_out = torch.where(veto, roll_fb, roll_clamped)

        intervened = mag_violation | tilt_violation | rate_violation | roll_violation | veto
        a_out = torch.where(veto.unsqueeze(-1), a_fb, a_out)

        # Exact pass-through where nothing changed, avoiding reconstruction round-off.
        untouched = ~intervened
        a_out = torch.where(untouched.unsqueeze(-1), a_cmd, a_out)
        roll_out = torch.where(untouched, roll_cmd, roll_out)

        return ShieldedAction(a_cmd=a_out, roll_cmd=roll_out, intervened=intervened)
