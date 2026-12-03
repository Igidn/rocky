from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "boxminus",
    "boxplus",
    "conjugate",
    "from_euler",
    "mul",
    "normalize",
    "rotate",
    "slerp",
    "skew",
    "to_euler",
    "to_matrix",
]

_EPS = 1e-12


def normalize(q: Tensor, *, fix_sign: bool = True) -> Tensor:
    """Return ``q`` scaled to unit length.

    When ``fix_sign`` is true the sign is chosen so that ``w >= 0`` (SPEC §4),
    which removes the double cover ambiguity for downstream comparisons.
    """
    n = q.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(q.dtype).tiny)
    q = q / n
    if fix_sign:
        neg = -torch.ones_like(q[..., :1])
        pos = torch.ones_like(q[..., :1])
        q = q * torch.where(q[..., :1] < 0, neg, pos)
    return q


def mul(q1: Tensor, q2: Tensor) -> Tensor:
    """Hamilton product ``q1 (x) q2`` (scalar-first)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def conjugate(q: Tensor) -> Tensor:
    """Conjugate ``[w, -x, -y, -z]`` (inverse for unit quaternions)."""
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)


def to_matrix(q: Tensor) -> Tensor:
    """Direction-cosine matrix ``R(q)`` mapping body vectors into NED."""
    w, x, y, z = normalize(q, fix_sign=False).unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1),
            torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1),
            torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1),
        ),
        dim=-2,
    )


def rotate(q: Tensor, v: Tensor) -> Tensor:
    """Rotate body-frame vector(s) ``v`` into NED by ``q`` (``R(q) @ v``)."""
    return (to_matrix(q) @ v.unsqueeze(-1)).squeeze(-1)


def from_euler(roll: Tensor, pitch: Tensor, yaw: Tensor) -> Tensor:
    """Quaternion from aerospace 3-2-1 Euler angles (radians)."""
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        dim=-1,
    )


def to_euler(q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Aerospace 3-2-1 Euler angles ``(roll, pitch, yaw)`` in radians."""
    w, x, y, z = normalize(q, fix_sign=False).unbind(-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def skew(v: Tensor) -> Tensor:
    """Skew-symmetric matrix ``[v]_x`` such that ``[v]_x @ u == v x u``."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((zero, -z, y), dim=-1),
            torch.stack((z, zero, -x), dim=-1),
            torch.stack((-y, x, zero), dim=-1),
        ),
        dim=-2,
    )


def slerp(q0: Tensor, q1: Tensor, t: Tensor | float) -> Tensor:
    """Shortest-arc spherical linear interpolation from ``q0`` to ``q1``."""
    q0 = normalize(q0)
    q1 = normalize(q1)
    if not torch.is_tensor(t):
        t = torch.tensor(t, dtype=q0.dtype, device=q0.device)
    t = t.to(dtype=q0.dtype, device=q0.device)
    if t.ndim < q0.ndim:
        t = t.reshape(t.shape + (1,) * (q0.ndim - t.ndim))

    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    # Take the short way round the double cover.
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)

    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    # Fall back to normalised lerp when the arc is tiny (sin(theta) -> 0).
    degenerate = sin_theta.abs() < _EPS
    w0 = torch.where(degenerate, 1.0 - t, torch.sin((1.0 - t) * theta) / sin_theta.clamp_min(_EPS))
    w1 = torch.where(degenerate, t, torch.sin(t * theta) / sin_theta.clamp_min(_EPS))
    return normalize(w0 * q0 + w1 * q1)


def _exp(delta: Tensor) -> Tensor:
    """Rotation-vector -> unit quaternion (exponential map)."""
    angle = delta.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    # sin(angle/2) / angle -> 1/2 as angle -> 0.
    scale = torch.where(
        angle < _EPS,
        torch.full_like(angle, 0.5),
        torch.sin(half) / angle.clamp_min(_EPS),
    )
    return torch.cat((torch.cos(half), delta * scale), dim=-1)


def _log(q: Tensor) -> Tensor:
    """Unit quaternion -> rotation vector (logarithm map), principal branch."""
    q = normalize(q, fix_sign=False)
    q = torch.where(q[..., :1] < 0, -q, q)  # principal branch: w >= 0
    w = q[..., :1]
    xyz = q[..., 1:]
    norm = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, w)
    # angle / norm -> 2 as norm -> 0.
    scale = torch.where(
        norm < _EPS,
        torch.full_like(norm, 2.0),
        angle / norm.clamp_min(_EPS),
    )
    return xyz * scale


def boxplus(q: Tensor, delta: Tensor) -> Tensor:
    """Right-multiplicative update ``q (x) Exp(delta)``; returns a unit quaternion."""
    return normalize(mul(q, _exp(delta)))


def boxminus(q1: Tensor, q0: Tensor) -> Tensor:
    """Log of the relative rotation: ``Log(conj(q0) (x) q1)`` as a rotation vector."""
    return _log(mul(conjugate(q0), q1))
