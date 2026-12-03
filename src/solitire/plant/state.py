from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor

__all__ = ["TruthState", "index_state", "to_device", "zeros_state"]


@dataclass
class TruthState:
    t: Tensor  # (N,) simulation time, s
    p: Tensor  # (N, 3) NED position, m
    v: Tensor  # (N, 3) NED velocity, m/s
    q: Tensor  # (N, 4) body->NED quaternion, scalar-first
    w: Tensor  # (N, 3) body angular rates, rad/s
    m: Tensor  # (N,) total mass, kg
    m_prop: Tensor  # (N,) propellant mass, kg
    mode: Tensor  # (N,) int64 phase index
    t_phase: Tensor  # (N,) seconds since mode entry
    legs: Tensor  # (N,) leg deployment in [0, 1]
    gimbal: Tensor  # (N, 2) actual gimbal angles, rad
    throttle: Tensor  # (N,) actual throttle in [0, 1]
    fin: Tensor  # (N, 2) actual grid-fin deflections, rad

    def __post_init__(self) -> None:
        # ``mode`` is a phase index used for masking/indexing, so keep it
        # integral even if a caller hands us a float tensor.
        if self.mode.dtype is not torch.int64:
            self.mode = self.mode.to(torch.int64)

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.t.shape[0]

    def __len__(self) -> int:
        return self.n

    def index(self, idx: Any) -> TruthState:
        """Return a new state holding the environments selected by ``idx``.

        ``idx`` is applied to the leading batch dimension of every field, so it
        may be an int, slice, boolean mask, list, or index tensor.  An integer
        drops the batch dimension (standard tensor indexing); pass a length-1
        tensor such as ``tensor([i])`` to keep it.
        """
        return index_state(self, idx)

    def to(self, device: str | torch.device) -> TruthState:
        """Return a copy of this state with every tensor moved to ``device``."""
        return to_device(self, device)


def zeros_state(
    n: int,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> TruthState:
    """Build a batch of ``n`` zeroed states with identity attitude.

    The quaternion is initialised to ``[1, 0, 0, 0]`` (no rotation) and
    ``mode`` to ``0`` (PRELAUNCH); every other field is zero.
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")

    def zeros(*shape: int) -> Tensor:
        return torch.zeros(shape, device=device, dtype=dtype)

    q = zeros(n, 4)
    q[:, 0] = 1.0
    return TruthState(
        t=zeros(n),
        p=zeros(n, 3),
        v=zeros(n, 3),
        q=q,
        w=zeros(n, 3),
        m=zeros(n),
        m_prop=zeros(n),
        mode=torch.zeros(n, dtype=torch.int64, device=device),
        t_phase=zeros(n),
        legs=zeros(n),
        gimbal=zeros(n, 2),
        throttle=zeros(n),
        fin=zeros(n, 2),
    )


def index_state(state: TruthState, idx: Any) -> TruthState:
    """Select a subset of environments from ``state``.

    ``idx`` is applied to the leading batch dimension of every field, so it may
    be an int, slice, boolean mask, list, or index tensor.  The result is a new
    :class:`TruthState`; the original is left untouched.
    """
    return replace(state, **{f.name: getattr(state, f.name)[idx] for f in fields(state)})


def to_device(state: TruthState, device: str | torch.device) -> TruthState:
    """Return a copy of ``state`` with every tensor moved to ``device``."""
    return replace(state, **{f.name: getattr(state, f.name).to(device) for f in fields(state)})
