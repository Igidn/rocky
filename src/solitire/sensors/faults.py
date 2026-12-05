from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

__all__ = ["fault_scalar", "fault_vector", "has_fault", "infer_fault_batch"]


def _lookup(params: Mapping[str, Any] | Any | None, name: str) -> Any:
    """Read ``name`` from a mapping or an attribute-carrying object."""
    if params is None:
        return None
    if isinstance(params, Mapping):
        return params.get(name)
    return getattr(params, name, None)


def _flat(value: Any, n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Normalise a scalar / length-1 / length-``n`` value to ``[N]``."""
    if torch.is_tensor(value):
        flat = value.reshape(-1).to(device=device, dtype=dtype)
        if flat.numel() == 1:
            return flat.expand(n)
        if flat.numel() != n:
            raise ValueError(f"fault must have 1 or {n} entries, got {flat.numel()}")
        return flat
    return torch.full((n,), float(value), device=device, dtype=dtype)


def fault_scalar(
    params: Mapping[str, Any] | Any | None,
    name: str,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    default: float = 0.0,
) -> Tensor:
    """Per-environment ``[N]`` fault value, ``default`` when not configured."""
    value = _lookup(params, name)
    if value is None:
        return torch.full((n,), float(default), device=device, dtype=dtype)
    return _flat(value, n, device, dtype)


def fault_vector(
    params: Mapping[str, Any] | Any | None,
    name: str,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    axes: int = 3,
    default: float = 0.0,
) -> Tensor:
    """Per-environment ``[N, axes]`` fault value, ``default`` when absent."""
    value = _lookup(params, name)
    if value is None:
        return torch.full((n, axes), float(default), device=device, dtype=dtype)
    if torch.is_tensor(value):
        tensor = value.to(device=device, dtype=dtype)
        if tensor.ndim == 0:
            return tensor.expand(n, axes)
        if tensor.ndim == 1:
            if tensor.numel() == 1:
                return tensor.expand(n, axes)
            if tensor.numel() == axes:
                return tensor.expand(n, axes)
            if tensor.numel() == n:
                return tensor.unsqueeze(-1).expand(n, axes)
            raise ValueError(
                f"fault {name!r} must have 1, {axes} or {n} entries, got {tensor.numel()}"
            )
        if tensor.shape == (n, axes):
            return tensor
        if tensor.shape == (1, axes):
            return tensor.expand(n, axes)
        raise ValueError(
            f"fault {name!r} must have shape ({n}, {axes}), got {tuple(tensor.shape)}"
        )
    values = torch.as_tensor(value, device=device, dtype=dtype).reshape(-1)
    if values.numel() != axes:
        raise ValueError(f"fault {name!r} must have {axes} entries")
    return values.expand(n, axes)


def has_fault(tensor: Tensor, neutral: float = 0.0) -> bool:
    """Whether any entry differs from ``neutral``."""
    return bool(tensor.ne(neutral).any())


def infer_fault_batch(params: Mapping[str, Any] | Any | None) -> int | None:
    """Best-effort batch size from the first batched tensor in ``params``."""
    if not isinstance(params, Mapping):
        return None
    for value in params.values():
        if torch.is_tensor(value) and value.ndim >= 1:
            return int(value.shape[0])
    return None
