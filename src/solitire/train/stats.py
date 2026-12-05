from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor

from ..config import NormalizationStats

__all__ = ["RunningStats", "apply_stats", "compute_norm_stats"]

#: Default floor applied to the standard deviation so near-constant features do
#: not explode when normalized.
_DEFAULT_EPS: float = 1e-6

#: Accumulation dtype for the streaming moments.  Float64 keeps the merge and
#: serialization error negligible even for long streams.
_ACC_DTYPE: torch.dtype = torch.float64


class RunningStats:
    """Streaming per-feature mean and variance.

    The moments are accumulated with Welford's online algorithm (the batched
    form of Chan et al.), so a single pass over a stream is enough and the
    variance never suffers from catastrophic cancellation.  Leading dimensions
    of an update are treated as independent samples; every trailing dimension
    is a feature.  A 1-D update is therefore *one* observation vector, while a
    ``(N, D)`` update is ``N`` observations of ``D`` features.  Reshape scalar
    streams to ``(-1, 1)`` before updating.

    Accumulation happens in float64 regardless of the input dtype; the exposed
    tensors are float64 as well.  :func:`apply_stats` casts them back to the
    observation dtype.  Statistics live on the device of the first update.

    Parameters
    ----------
    feature_shape:
        Optional trailing feature shape.  When omitted it is inferred from the
        first non-empty update.  Supplying it makes an empty instance usable
        for normalization (identity) before any data arrives.
    eps:
        Standard-deviation floor used by :attr:`std`.

    Notes
    -----
    :attr:`std` is the population standard deviation (divided by ``count``),
    which is the quantity used for normalization.
    """

    def __init__(
        self,
        feature_shape: tuple[int, ...] | None = None,
        *,
        eps: float = _DEFAULT_EPS,
    ) -> None:
        self._feature_shape: tuple[int, ...] | None = (
            None if feature_shape is None else tuple(int(d) for d in feature_shape)
        )
        self.eps: float = float(eps)
        self._count: int = 0
        self._mean: Tensor | None = None
        self._m2: Tensor | None = None

    # -- read-only state ---------------------------------------------------
    @property
    def count(self) -> int:
        """Number of samples folded into the statistics."""
        return self._count

    @property
    def feature_shape(self) -> tuple[int, ...]:
        """Trailing feature shape (``()`` when not yet known)."""
        return () if self._feature_shape is None else self._feature_shape

    @property
    def mean(self) -> Tensor:
        """Per-feature mean, shaped like the feature shape."""
        if self._mean is None:
            shape = self.feature_shape
            return torch.zeros(shape if self._feature_shape is not None else (0,), dtype=_ACC_DTYPE)
        return self._mean.reshape(self._feature_shape)

    @property
    def var(self) -> Tensor:
        """Per-feature population variance."""
        if self._count == 0 or self._m2 is None:
            shape = self.feature_shape
            return torch.zeros(shape if self._feature_shape is not None else (0,), dtype=_ACC_DTYPE)
        return (self._m2 / self._count).reshape(self._feature_shape)

    @property
    def std(self) -> Tensor:
        """Per-feature standard deviation, floored at :attr:`eps`.

        An empty instance reports ones so that normalizing with it is the
        identity.
        """
        if self._count == 0:
            shape = self.feature_shape
            return torch.ones(shape if self._feature_shape is not None else (0,), dtype=_ACC_DTYPE)
        return self.var.sqrt().clamp_min(self.eps)

    # -- accumulation ------------------------------------------------------
    def update(self, tensor: Tensor) -> RunningStats:
        """Fold a batch of samples into the statistics and return ``self``.

        ``tensor`` is anything :func:`torch.as_tensor` accepts.  Its leading
        dimension indexes samples and the trailing dimensions are features.
        Empty batches are ignored.
        """
        t = torch.as_tensor(tensor)
        if not t.is_floating_point():
            t = t.to(_ACC_DTYPE)
        t = t.to(dtype=_ACC_DTYPE)
        if t.numel() == 0:
            return self

        if t.ndim == 0:
            feature_shape: tuple[int, ...] = ()
            t = t.reshape(1, 1)
        elif t.ndim == 1:
            feature_shape = (t.shape[0],)
            t = t.reshape(1, -1)
        else:
            feature_shape = tuple(t.shape[1:])
            t = t.reshape(t.shape[0], -1)

        n = t.shape[0]
        if n == 0:
            return self

        self._check_shape(feature_shape)
        if self._mean is not None and self._mean.device != t.device:
            t = t.to(self._mean.device)

        batch_mean = t.mean(dim=0)
        batch_m2 = (t - batch_mean).square().sum(dim=0)

        if self._count == 0:
            self._mean = batch_mean
            self._m2 = batch_m2
            self._count = n
        else:
            total = self._count + n
            delta = batch_mean - self._mean
            self._mean = self._mean + delta * (n / total)
            self._m2 = self._m2 + batch_m2 + delta.square() * ((self._count * n) / total)
            self._count = total
        return self

    def merge(self, other: RunningStats) -> RunningStats:
        """Combine another set of statistics into this one and return ``self``.

        Merging is associative and order-independent up to floating-point
        rounding, so chunked or parallel streams produce the same moments as a
        single pass.
        """
        if not isinstance(other, RunningStats):
            raise TypeError(f"expected RunningStats, got {type(other).__name__}")
        if other.count == 0:
            return self

        if self._count == 0:
            self._check_shape(other.feature_shape)
            assert other._m2 is not None
            self._mean = other.mean.reshape(-1).clone()
            self._m2 = other._m2.reshape(-1).clone()
            self._count = other.count
            return self

        if self.feature_shape != other.feature_shape:
            raise ValueError(
                f"feature shape mismatch: {self.feature_shape} vs {other.feature_shape}"
            )

        assert self._mean is not None and self._m2 is not None
        assert other._m2 is not None
        other_mean = other.mean.reshape(-1).to(device=self._mean.device)
        other_m2 = other._m2.reshape(-1).to(device=self._mean.device)
        n_a, n_b = self._count, other.count
        total = n_a + n_b
        delta = other_mean - self._mean
        self._mean = self._mean + delta * (n_b / total)
        self._m2 = self._m2 + other_m2 + delta.square() * ((n_a * n_b) / total)
        self._count = total
        return self

    # -- utilities ---------------------------------------------------------
    def clone(self) -> RunningStats:
        """Return an independent copy."""
        out = RunningStats(self._feature_shape, eps=self.eps)
        out._count = self._count
        out._mean = None if self._mean is None else self._mean.clone()
        out._m2 = None if self._m2 is None else self._m2.clone()
        return out

    def to_normalization_stats(self) -> NormalizationStats:
        """Flatten to the config-level :class:`NormalizationStats` container."""
        return NormalizationStats(
            mean=self.mean.reshape(-1).tolist(),
            std=self.std.reshape(-1).tolist(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain Python containers for checkpointing.

        Flat lists are used for the moments so the payload is JSON friendly for
        any feature shape; ``feature_shape`` restores the tensor layout.
        """
        return {
            "count": int(self._count),
            "mean": [] if self._mean is None else self._mean.reshape(-1).tolist(),
            "m2": [] if self._m2 is None else self._m2.reshape(-1).tolist(),
            "std": self.std.reshape(-1).tolist(),
            "feature_shape": None if self._feature_shape is None else list(self._feature_shape),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunningStats:
        """Rebuild statistics from :meth:`to_dict` output.

        A plain ``{"mean": ..., "std": ...}`` mapping is also accepted: the
        variance is reconstructed as ``std**2`` with a count of one, which
        makes the object directly usable by :func:`apply_stats`.
        """
        feature_shape = data.get("feature_shape")
        out = cls(
            None if feature_shape is None else tuple(int(d) for d in feature_shape),
            eps=float(data.get("eps", _DEFAULT_EPS)),
        )
        count = int(data.get("count", 1 if "mean" in data else 0))
        if count <= 0:
            return out

        mean = torch.as_tensor(data["mean"], dtype=_ACC_DTYPE).reshape(-1)
        m2_raw = data.get("m2")
        m2 = (
            torch.as_tensor(m2_raw, dtype=_ACC_DTYPE).reshape(-1)
            if m2_raw is not None
            else torch.empty(0, dtype=_ACC_DTYPE)
        )
        if m2.numel() == 0:
            std = torch.as_tensor(data.get("std", ()), dtype=_ACC_DTYPE).reshape(-1)
            m2 = std.square() * count
        if mean.numel() != m2.numel():
            raise ValueError(
                f"mean has {mean.numel()} features but variance has {m2.numel()}"
            )

        if out._feature_shape is None:
            out._feature_shape = (mean.numel(),)
        elif math.prod(out._feature_shape) != mean.numel():
            raise ValueError(
                f"feature shape {out._feature_shape} does not match {mean.numel()} features"
            )
        out._mean = mean
        out._m2 = m2
        out._count = count
        return out

    def _check_shape(self, feature_shape: tuple[int, ...]) -> None:
        if self._feature_shape is None:
            self._feature_shape = feature_shape
        elif self._feature_shape != feature_shape:
            raise ValueError(
                f"feature shape mismatch: expected {self._feature_shape}, got {feature_shape}"
            )

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(count={self._count}, "
            f"feature_shape={self.feature_shape}, eps={self.eps:g})"
        )


def compute_norm_stats(
    observations: Tensor | Iterable[Tensor],
    *,
    feature_shape: tuple[int, ...] | None = None,
    eps: float = _DEFAULT_EPS,
    chunk_size: int | None = None,
) -> RunningStats:
    """Build frozen normalization statistics from observations.

    Parameters
    ----------
    observations:
        A tensor, or an iterable of tensors (chunks).  Only one chunk is held at
        a time, so arbitrarily large streams fit in memory.
    feature_shape:
        Optional trailing feature shape, inferred from the data when omitted.
    eps:
        Standard-deviation floor stored on the result for near-constant
        features.
    chunk_size:
        When ``observations`` is a tensor with a leading sample dimension, fold
        it in slices of this many samples instead of in one go.  Ignored for
        iterables, which are already consumed chunk by chunk.

    Returns
    -------
    RunningStats
        Deterministic statistics; no random state is involved.
    """
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if not torch.is_tensor(observations) and hasattr(observations, "__array__"):
        observations = torch.as_tensor(observations)

    stats = RunningStats(feature_shape, eps=eps)
    if torch.is_tensor(observations):
        n = observations.shape[0] if observations.ndim else 1
        if chunk_size is not None and observations.ndim >= 2 and n > chunk_size:
            for start in range(0, n, chunk_size):
                stats.update(observations[start : start + chunk_size])
        else:
            stats.update(observations)
    else:
        for chunk in observations:
            stats.update(chunk)
    return stats


def apply_stats(
    x: Tensor,
    stats: RunningStats | NormalizationStats | Mapping[str, Any],
    *,
    inverse: bool = False,
    eps: float | None = None,
) -> Tensor:
    """Normalize ``x`` with frozen statistics, or undo it with ``inverse``.

    ``stats`` may be a :class:`RunningStats`, a
    :class:`~solitire.config.NormalizationStats`, or a plain mapping with
    ``mean`` / ``std`` (optionally ``count`` / ``m2`` / ``feature_shape`` as
    produced by :meth:`RunningStats.to_dict`).  The statistics broadcast over
    any leading batch dimensions, and the result keeps the shape and, for
    floating inputs, the dtype and device of ``x``.  Non-floating inputs are
    promoted to float32.

    ``eps`` optionally floors the standard deviation at call time; a
    :class:`RunningStats` already carries its own floor.
    """
    t = torch.as_tensor(x)
    mean, std, feature_shape = _resolve_stats(stats, eps=eps)
    if mean.numel() == 0:
        return t.clone()

    rank = len(feature_shape)
    if t.ndim < rank:
        raise ValueError(
            f"input has {t.ndim} dimensions but statistics need {rank} trailing features"
        )
    shape = (1,) * (t.ndim - rank) + tuple(feature_shape)

    out_dtype = t.dtype if t.is_floating_point() else torch.float32
    work = t.to(out_dtype)
    mean = mean.reshape(shape).to(device=t.device, dtype=out_dtype)
    std = std.reshape(shape).to(device=t.device, dtype=out_dtype)
    if inverse:
        return work * std + mean
    return (work - mean) / std


def _resolve_stats(
    stats: RunningStats | NormalizationStats | Mapping[str, Any],
    *,
    eps: float | None = None,
) -> tuple[Tensor, Tensor, tuple[int, ...]]:
    """Return ``(mean, std, feature_shape)`` as flat float64 tensors."""
    if isinstance(stats, RunningStats):
        std = stats.std.reshape(-1)
        if eps is not None:
            std = std.clamp_min(float(eps))
        return stats.mean.reshape(-1), std, stats.feature_shape

    if isinstance(stats, NormalizationStats):
        mean = torch.as_tensor(stats.mean, dtype=_ACC_DTYPE)
        std = torch.as_tensor(stats.std, dtype=_ACC_DTYPE)
        feature_shape = tuple(mean.shape) if mean.ndim else ()
        mean, std = mean.reshape(-1), std.reshape(-1)
    elif isinstance(stats, Mapping):
        if "count" in stats or "m2" in stats:
            running = RunningStats.from_dict(stats)
            return _resolve_stats(running, eps=eps)
        mean = torch.as_tensor(stats.get("mean", ()), dtype=_ACC_DTYPE)
        std = torch.as_tensor(stats.get("std", ()), dtype=_ACC_DTYPE)
        feature_shape = tuple(mean.shape) if mean.ndim else ()
        mean, std = mean.reshape(-1), std.reshape(-1)
    else:
        raise TypeError(f"unsupported stats type: {type(stats).__name__}")

    if mean.numel() != std.numel():
        raise ValueError(f"mean has {mean.numel()} features but std has {std.numel()}")
    if eps is not None:
        std = std.clamp_min(float(eps))
    return mean, std, feature_shape
