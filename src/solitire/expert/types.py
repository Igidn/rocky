"""Shared data types for the expert/guidance stack.

The expert produces a reference trajectory plus the controls that generated
it.  Training code consumes that trajectory either densely (for behaviour
cloning) or as a live reference provider (for reward shaping).  Keeping the
container types here lets the environment depend on the interface without
importing the expert implementation, or the plant state module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from torch import Tensor

if TYPE_CHECKING:  # avoids an expert -> plant import cycle at runtime
    from ..plant.state import TruthState

__all__ = [
    "ExpertSample",
    "ExpertTrajectory",
    "GuidanceCommand",
    "GuidancePolicy",
]

_INT_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


def _require_tensor(name: str, value: Any) -> Tensor:
    """Return ``value`` if it is a tensor, else raise a descriptive error."""
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _require_float(name: str, value: Any) -> Tensor:
    """Return ``value`` if it is a floating-point tensor."""
    tensor = _require_tensor(name, value)
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got dtype {tensor.dtype}")
    return tensor


def _require_shape(name: str, value: Tensor, shape: tuple[int, ...]) -> None:
    """Raise if ``value`` does not have exactly ``shape``."""
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")


def _require_same(name: str, value: Tensor, ref: Tensor) -> None:
    """Raise if ``value`` differs from ``ref`` in dtype or device."""
    if value.dtype != ref.dtype:
        raise TypeError(f"{name} dtype {value.dtype} does not match {ref.dtype}")
    if value.device != ref.device:
        raise TypeError(f"{name} device {value.device} does not match {ref.device}")


def _require_finite(name: str, value: Tensor) -> None:
    """Raise if ``value`` contains NaN or +/-inf."""
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _require_scalar(name: str, value: Any) -> Tensor:
    """Return ``value`` as a 0-dim floating tensor."""
    tensor = _require_float(name, value)
    if tensor.ndim != 0:
        raise ValueError(f"{name} must be a scalar tensor, got shape {tuple(tensor.shape)}")
    return tensor


def _as_mode(name: str, value: Any) -> Tensor:
    """Validate an integer phase tensor and normalise it to ``int64``."""
    tensor = _require_tensor(name, value)
    if tensor.dtype not in _INT_DTYPES:
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}")
    return tensor.to(torch.int64)


@dataclass
class GuidanceCommand:
    """Batched guidance output for ``N`` environments.

    Attributes
    ----------
    a_cmd:
        ``(N, 3)`` commanded inertial acceleration in NED, m/s^2.
    roll_cmd:
        ``(N,)`` commanded roll angle, rad.
    aux:
        ``(N,)`` auxiliary command channel (for example throttle or a
        phase-trigger request); its meaning is defined by the policy that
        produced it.
    """

    a_cmd: Tensor  # (N, 3) NED inertial acceleration, m/s^2
    roll_cmd: Tensor  # (N,)
    aux: Tensor  # (N,)

    def __post_init__(self) -> None:
        a_cmd = _require_float("a_cmd", self.a_cmd)
        if a_cmd.ndim != 2 or a_cmd.shape[1] != 3:
            raise ValueError(f"a_cmd must have shape (N, 3), got {tuple(a_cmd.shape)}")
        n = a_cmd.shape[0]
        for name in ("roll_cmd", "aux"):
            value = _require_float(name, getattr(self, name))
            _require_shape(name, value, (n,))
            _require_same(name, value, a_cmd)


@dataclass
class ExpertTrajectory:
    """Full reference trajectory produced by an expert solver.

    All time-indexed fields share the same leading length ``T`` and are stored
    on a common device/dtype (except ``mode``, which is ``int64``).

    Attributes
    ----------
    t:
        ``(T,)`` time since T-0, s.  Strictly increasing.
    p, v, a:
        ``(T, 3)`` NED position [m], velocity [m/s] and acceleration [m/s^2].
    u:
        ``(T, A)`` control history in the solver's own channel layout.
    mode:
        ``(T,)`` int64 flight-phase index.
    cost:
        Scalar objective value of the solution.
    converged:
        Whether the solver met its convergence criterion.
    meta:
        Free-form solver metadata (iteration count, settings, ...).
    """

    t: Tensor  # (T,) seconds from T-0
    p: Tensor  # (T, 3) NED position
    v: Tensor  # (T, 3) NED velocity
    a: Tensor  # (T, 3) NED acceleration
    u: Tensor  # (T, A) control history
    mode: Tensor  # (T,) int64 flight phase
    cost: float = 0.0
    converged: bool = True
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = _require_float("t", self.t)
        if t.ndim != 1 or t.numel() == 0:
            raise ValueError(f"t must be a non-empty 1-D tensor, got shape {tuple(t.shape)}")
        _require_finite("t", t)
        if t.numel() > 1 and not bool((t[1:] > t[:-1]).all()):
            raise ValueError("t must be strictly increasing")

        length = t.numel()
        for name in ("p", "v", "a"):
            value = _require_float(name, getattr(self, name))
            _require_shape(name, value, (length, 3))
            _require_same(name, value, t)
            _require_finite(name, value)

        u = _require_float("u", self.u)
        if u.ndim != 2 or u.shape[0] != length or u.shape[1] == 0:
            raise ValueError(
                f"u must have shape ({length}, A) with A >= 1, got {tuple(u.shape)}"
            )
        _require_same("u", u, t)
        _require_finite("u", u)

        mode = _as_mode("mode", self.mode)
        if mode.ndim != 1 or mode.shape[0] != length:
            raise ValueError(f"mode must have shape ({length},), got {tuple(mode.shape)}")
        if mode.device != t.device:
            raise TypeError(f"mode device {mode.device} does not match {t.device}")
        self.mode = mode

        if not math.isfinite(float(self.cost)):
            raise ValueError(f"cost must be finite, got {self.cost}")
        if not isinstance(self.converged, bool):
            raise TypeError(f"converged must be a bool, got {type(self.converged).__name__}")
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")

    def _query(self, t: float | Tensor) -> Tensor:
        """Normalise a scalar/tensor time query to the trajectory's dtype/device."""
        if isinstance(t, Tensor):
            return t.to(dtype=self.t.dtype, device=self.t.device)
        if isinstance(t, (int, float)):
            return torch.as_tensor(float(t), dtype=self.t.dtype, device=self.t.device)
        raise TypeError(f"t must be a float or torch.Tensor, got {type(t).__name__}")

    def _interp(self, values: Tensor, query: Tensor) -> Tensor:
        """Linearly interpolate ``values`` at ``query``, clamping to the ends.

        Works for any query shape: the result has shape ``query.shape + (C,)``
        where ``C`` is the trailing dimension of ``values``.
        """
        times = self.t.contiguous()
        if times.numel() == 1:
            return values[0].expand(*query.shape, values.shape[-1])

        q = query.clamp(min=times[0].item(), max=times[-1].item())
        # First knot at or after the query; clamp so both segment ends exist.
        upper = torch.searchsorted(times, q, right=False).clamp(1, times.numel() - 1)
        lower = upper - 1
        t0 = times[lower]
        t1 = times[upper]
        weight = ((q - t0) / (t1 - t0)).unsqueeze(-1)
        return values[lower] + weight * (values[upper] - values[lower])

    def at(self, t: float | Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Interpolate ``(p, v, a)`` at time(s) ``t``.

        ``t`` may be a Python scalar or a tensor of any shape.  Times outside
        the stored range clamp to the first/last sample.  Each returned tensor
        has shape ``t.shape + (3,)``.
        """
        query = self._query(t)
        return (
            self._interp(self.p, query),
            self._interp(self.v, query),
            self._interp(self.a, query),
        )

    def reference(self, state: TruthState) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(p_ref, v_ref, a_ref)``, each ``(N, 3)``, for ``state``.

        The trajectory is evaluated at each environment's elapsed time
        ``state.t`` (a ``(N,)`` tensor), so the result lines up with the
        batched truth state used by the environment and reward.
        """
        return self.at(state.t)


@runtime_checkable
class GuidancePolicy(Protocol):
    """Anything that maps a batched truth state to a guidance command."""

    def __call__(self, state: TruthState) -> GuidanceCommand: ...


@dataclass
class ExpertSample:
    """One supervised ``(state, action)`` record cut from a trajectory.

    This is the unbatched unit a behaviour-cloning dataset stores per time
    step.  ``p``/``v``/``q`` are the state at ``t``; ``a_cmd``/``roll_cmd``/
    ``aux`` mirror :class:`GuidanceCommand` without the batch dimension;
    ``trigger`` is a multi-hot vector of event flags active at this step
    (phase changes, guidance switches, ...) whose length is fixed by the
    dataset schema.

    Attributes
    ----------
    t:
        0-dim time since T-0, s.
    p, v:
        ``(3,)`` NED position [m] and velocity [m/s].
    q:
        ``(4,)`` body-to-NED quaternion, scalar-first.
    a_cmd:
        ``(3,)`` expert commanded NED acceleration, m/s^2.
    roll_cmd:
        0-dim expert commanded roll, rad.
    aux:
        0-dim auxiliary command channel.
    mode:
        0-dim int64 flight phase.
    trigger:
        ``(K,)`` multi-hot event/trigger flags.
    cost:
        Cost-to-go or episode cost associated with the sample.
    meta:
        Free-form per-sample annotations.
    """

    t: Tensor  # scalar seconds from T-0
    p: Tensor  # (3,) NED position
    v: Tensor  # (3,) NED velocity
    q: Tensor  # (4,) body->NED quaternion, scalar-first
    a_cmd: Tensor  # (3,) NED acceleration command
    roll_cmd: Tensor  # scalar roll command
    aux: Tensor  # scalar auxiliary command
    mode: Tensor  # scalar int64 flight phase
    trigger: Tensor  # (K,) multi-hot trigger flags
    cost: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = _require_scalar("t", self.t)
        _require_finite("t", t)

        for name in ("p", "v", "a_cmd"):
            value = _require_float(name, getattr(self, name))
            _require_shape(name, value, (3,))
            _require_same(name, value, t)
            _require_finite(name, value)

        q = _require_float("q", self.q)
        _require_shape("q", q, (4,))
        _require_same("q", q, t)
        _require_finite("q", q)

        for name in ("roll_cmd", "aux"):
            value = _require_scalar(name, getattr(self, name))
            _require_same(name, value, t)
            _require_finite(name, value)

        trigger = _require_float("trigger", self.trigger)
        if trigger.ndim != 1:
            raise ValueError(f"trigger must be 1-D, got shape {tuple(trigger.shape)}")
        _require_same("trigger", trigger, t)
        _require_finite("trigger", trigger)

        mode = _as_mode("mode", self.mode)
        if mode.ndim != 0:
            raise ValueError(f"mode must be a scalar tensor, got shape {tuple(mode.shape)}")
        if mode.device != t.device:
            raise TypeError(f"mode device {mode.device} does not match {t.device}")
        self.mode = mode

        if not math.isfinite(float(self.cost)):
            raise ValueError(f"cost must be finite, got {self.cost}")
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")

    def as_command(self) -> GuidanceCommand:
        """Return this sample's action as a length-1 :class:`GuidanceCommand`."""
        return GuidanceCommand(
            a_cmd=self.a_cmd.unsqueeze(0),
            roll_cmd=self.roll_cmd.reshape(1),
            aux=self.aux.reshape(1),
        )
