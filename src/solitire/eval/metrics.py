"""Evaluation metrics and failure taxonomy for landing episodes.

The module is deliberately dependency-light: only the standard library and the
plain-dataclass configuration schema are imported, so it can be used from
training loops, offline analysis, and report writers alike.  Every record has a
``to_dict`` method that returns plain JSON-compatible values (enums become their
string values), and :func:`aggregate_metrics` / :func:`success_rate` accept
empty input without raising.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from statistics import NormalDist
from typing import Any

from ..config import EvalConfig

__all__ = [
    "EpisodeMetrics",
    "FailureTaxonomy",
    "TouchdownMetrics",
    "aggregate_metrics",
    "success_rate",
]

#: Two-sided 95% normal quantile, used for the default Wilson interval.
_Z95 = NormalDist().inv_cdf(0.975)

#: Episode labels that :func:`aggregate_metrics` can group on.
_LABEL_FIELDS = ("condition", "tier", "agent")


def _jsonable(value: Any) -> Any:
    """Recursively convert enums / dataclasses / containers to JSON values."""
    if isinstance(value, StrEnum):
        return value.value
    if hasattr(value, "name") and hasattr(value, "value") and not isinstance(value, (str, bytes)):
        # Any other Enum-like member (e.g. an IntEnum from a neighbouring module).
        return _jsonable(value.value)
    if hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(_jsonable(k)): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    return value


class FailureTaxonomy(StrEnum):
    """Why an episode ended, as a JSON-friendly string.

    ``SUCCESS`` is the only non-failure member.  The remaining members cover
    the ways a landing episode can go wrong: the engine lighting too late, an
    impact that is too fast or too lateral, the booster tipping over, running
    out of propellant, the controller or state estimate diverging, the control
    shield saturating, leaving the legal mode window or altitude envelope, and
    simply running out of time.
    """

    SUCCESS = "success"
    LATE_IGNITION = "late_ignition"
    HARD_TOUCHDOWN = "hard_touchdown"
    TIP_OVER = "tip_over"
    FUEL_EXHAUSTION = "fuel_exhaustion"
    DIVERGENCE = "divergence"
    SHIELD_SATURATION = "shield_saturation"
    MODE_VIOLATION = "mode_violation"
    OUT_OF_BOUNDS = "out_of_bounds"
    TIMEOUT = "timeout"
    OTHER = "other"

    @property
    def is_failure(self) -> bool:
        """True for every member except :attr:`SUCCESS`."""
        return self is not FailureTaxonomy.SUCCESS

    @classmethod
    def classify(
        cls,
        *,
        touchdown: bool = False,
        crash: bool = False,
        tip_over: bool = False,
        hard_touchdown: bool = False,
        fuel_exhausted: bool = False,
        late_ignition: bool = False,
        diverged: bool = False,
        shield_saturated: bool = False,
        out_of_bounds: bool = False,
        out_of_window: bool = False,
        timed_out: bool = False,
    ) -> FailureTaxonomy:
        """Pick the most specific cause from a set of episode-end flags.

        The first matching cause wins in this order: tip-over, hard touchdown,
        fuel exhaustion, late ignition, divergence, shield saturation,
        out-of-bounds, mode violation, timeout.  A clean touchdown is
        :attr:`SUCCESS`; a crash without a more specific cause is a
        :attr:`HARD_TOUCHDOWN`; anything else is :attr:`OTHER`.

        Parameters
        ----------
        touchdown:
            Stable contact in the terminal phase.
        crash:
            Hard impact or tip-over reported by the termination checker.
        tip_over:
            Attitude exceeded the tilt limit on the ground.
        hard_touchdown:
            Impact speed exceeded the vertical or horizontal limit.
        fuel_exhausted:
            Propellant dropped below the configured minimum.
        late_ignition:
            The landing burn lit outside its legal window.
        diverged:
            The controller or state estimate diverged.
        shield_saturated:
            The control shield stayed saturated.
        out_of_bounds:
            The altitude envelope was exceeded.
        out_of_window:
            A phase overran its legal time window.
        timed_out:
            The episode time limit was reached.

        All flags default to ``False``.
        """
        if tip_over:
            return cls.TIP_OVER
        if hard_touchdown:
            return cls.HARD_TOUCHDOWN
        if fuel_exhausted:
            return cls.FUEL_EXHAUSTION
        if late_ignition:
            return cls.LATE_IGNITION
        if diverged:
            return cls.DIVERGENCE
        if shield_saturated:
            return cls.SHIELD_SATURATION
        if out_of_bounds:
            return cls.OUT_OF_BOUNDS
        if out_of_window:
            return cls.MODE_VIOLATION
        if timed_out:
            return cls.TIMEOUT
        if touchdown and not crash:
            return cls.SUCCESS
        if crash:
            return cls.HARD_TOUCHDOWN
        return cls.OTHER


@dataclass
class TouchdownMetrics:
    """State at (or nearest to) touchdown.

    Every value is optional in the sense that an unmeasured quantity keeps its
    zero default; callers that do not have a sensor or counter simply leave it
    out.  Units are encoded in the field names so the records are unambiguous
    when flattened into a report.

    Attributes
    ----------
    vertical_speed_m_s:
        Vertical (descent) speed magnitude at contact.
    horizontal_speed_m_s:
        Horizontal speed magnitude at contact.
    position_error_m:
        Distance from the target landing point.
    tilt_deg:
        Angle between the body nose axis and local vertical, in degrees.
    propellant_fraction:
        Remaining propellant as a fraction of the current wet mass.
    peak_dynamic_pressure_pa:
        Maximum dynamic pressure seen during the episode.
    tracking_error_m:
        Mean guidance-command tracking error.
    shield_rate:
        Fraction of steps with the control shield active.
    latency_ms:
        Mean policy inference latency.
    """

    vertical_speed_m_s: float = 0.0
    horizontal_speed_m_s: float = 0.0
    position_error_m: float = 0.0
    tilt_deg: float = 0.0
    propellant_fraction: float = 0.0
    peak_dynamic_pressure_pa: float = 0.0
    tracking_error_m: float = 0.0
    shield_rate: float = 0.0
    latency_ms: float = 0.0

    def within_limits(self, cfg: EvalConfig) -> bool:
        """True when every touchdown gate in ``cfg`` is satisfied.

        Checks vertical speed, horizontal speed, position error, and tilt
        against the corresponding ``EvalConfig`` thresholds.  Propellant and
        structural limits are not part of ``EvalConfig`` and are therefore not
        checked here.
        """
        return (
            self.vertical_speed_m_s <= cfg.max_vertical_speed_m_s
            and self.horizontal_speed_m_s <= cfg.max_horizontal_speed_m_s
            and self.position_error_m <= cfg.max_position_error_m
            and self.tilt_deg <= cfg.max_tilt_deg
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON-compatible values."""
        return _jsonable(self)


@dataclass
class EpisodeMetrics:
    """One episode's outcome, combining touchdown quality and bookkeeping.

    Attributes
    ----------
    success:
        Whether the episode met every success gate (touchdown limits and a
        clean termination).
    taxonomy:
        Detailed cause of the outcome.  When omitted it is derived from
        ``success``: :attr:`FailureTaxonomy.SUCCESS` on success and
        :attr:`FailureTaxonomy.OTHER` otherwise.  A plain string is accepted
        and converted to the enum.
    episode_return:
        Total undiscounted reward.
    duration_s:
        Wall-clock (simulated) episode duration.
    touchdown:
        Touchdown quality record.
    condition, tier, agent:
        Optional labels used by :func:`aggregate_metrics` for grouping.
    seed:
        Episode seed, when known.
    mode_stats:
        Free-form per-flight-mode scalars (for example time spent or mean
        tracking error keyed by mode name).
    """

    success: bool = False
    taxonomy: FailureTaxonomy | str | None = None
    episode_return: float = 0.0
    duration_s: float = 0.0
    touchdown: TouchdownMetrics = field(default_factory=TouchdownMetrics)
    condition: str | None = None
    tier: str | None = None
    agent: str | None = None
    seed: int | None = None
    mode_stats: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.taxonomy is None:
            self.taxonomy = (
                FailureTaxonomy.SUCCESS if self.success else FailureTaxonomy.OTHER
            )
        elif not isinstance(self.taxonomy, FailureTaxonomy):
            self.taxonomy = FailureTaxonomy(self.taxonomy)

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON-compatible values."""
        return _jsonable(self)


def _finite(value: Any) -> float | None:
    """Coerce ``value`` to a finite float, or return ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    """Return ``count`` / ``mean`` / ``std`` / ``min`` / ``max`` for values.

    ``std`` is the population standard deviation (``ddof=0``).  Empty input
    yields a zero-filled record with ``count == 0`` so consumers get a stable
    schema instead of a special case.
    """
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": n,
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _binomial_stats(
    successes: int, n: int, z: float = _Z95
) -> tuple[float, float, float, float]:
    """Return ``(rate, std_error, ci_low, ci_high)`` with a Wilson interval.

    ``std_error`` is ``sqrt(p * (1 - p) / n)``.  With ``n == 0`` everything is
    zero.
    """
    if n <= 0:
        return 0.0, 0.0, 0.0, 0.0
    p = successes / n
    std_error = math.sqrt(p * (1.0 - p) / n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return p, std_error, max(0.0, centre - half), min(1.0, centre + half)


def _success_flags(episodes: Iterable[EpisodeMetrics | bool]) -> list[bool]:
    """Normalise a mix of episode records and bare booleans to flags."""
    return [
        bool(e.success) if isinstance(e, EpisodeMetrics) else bool(e) for e in episodes
    ]


def success_rate(
    episodes: Iterable[EpisodeMetrics | bool],
    *,
    confidence: float | None = None,
) -> float | dict[str, float | int]:
    """Fraction of successful episodes.

    Parameters
    ----------
    episodes:
        Episode records or plain booleans.
    confidence:
        Optional confidence level in ``(0, 1)``.  When given, a dict is
        returned instead of a float, with keys ``rate``, ``std_error``,
        ``ci_low``, ``ci_high`` (Wilson interval), ``count`` and ``successes``.

    Returns
    -------
    float or dict
        The success fraction, or the interval record described above.  Empty
        input gives ``0.0`` (or an all-zero record).
    """
    flags = _success_flags(episodes)
    n = len(flags)
    successes = sum(flags)
    if confidence is None:
        return successes / n if n else 0.0
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    rate, std_error, low, high = _binomial_stats(successes, n, z)
    return {
        "rate": rate,
        "std_error": std_error,
        "ci_low": low,
        "ci_high": high,
        "count": n,
        "successes": successes,
    }


def _episode_scalars(episode: EpisodeMetrics) -> dict[str, float]:
    """Flatten one episode into named scalars for aggregation."""
    values = {
        "success": 1.0 if episode.success else 0.0,
        "episode_return": float(episode.episode_return),
        "duration_s": float(episode.duration_s),
    }
    for f in fields(TouchdownMetrics):
        values[f.name] = float(getattr(episode.touchdown, f.name))
    return values


def _summarise(episodes: Sequence[EpisodeMetrics]) -> dict[str, Any]:
    """Aggregate a list of episodes into one summary record."""
    n = len(episodes)
    successes = sum(1 for e in episodes if e.success)
    rate, std_error, low, high = _binomial_stats(successes, n)

    taxonomy_counts = {member.value: 0 for member in FailureTaxonomy}
    for episode in episodes:
        taxonomy_counts[episode.taxonomy.value] += 1  # type: ignore[union-attr]

    # Prime every known metric so the schema is stable even when a value was
    # never measured (for example an episode that never touched down).
    metric_values: dict[str, list[float]] = {
        name: [] for name in _episode_scalars(EpisodeMetrics())
    }
    mode_values: dict[str, list[float]] = {}
    for episode in episodes:
        for name, value in _episode_scalars(episode).items():
            number = _finite(value)
            if number is not None:
                metric_values[name].append(number)
        for name, value in episode.mode_stats.items():
            number = _finite(value)
            if number is not None:
                mode_values.setdefault(str(name), []).append(number)

    return {
        "count": n,
        "successes": successes,
        "success_rate": rate,
        "success_rate_std_error": std_error,
        "success_rate_ci": [low, high],
        "taxonomy_counts": taxonomy_counts,
        "metrics": {name: _summary(vals) for name, vals in metric_values.items()},
        "mode_stats": {
            name: _summary(vals) for name, vals in sorted(mode_values.items())
        },
    }


def _group_labels(episode: EpisodeMetrics, group_by: Sequence[str]) -> str:
    """Build a stable string key from the requested label fields."""
    parts = []
    for name in group_by:
        value = getattr(episode, name, None)
        parts.append(f"{name}={value if value is not None else 'none'}")
    return "|".join(parts)


def aggregate_metrics(
    episodes: Iterable[EpisodeMetrics] | Mapping[str, Iterable[EpisodeMetrics]],
    group_by: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate episodes into mean / std / min / max / count summaries.

    Parameters
    ----------
    episodes:
        A flat iterable of episodes, or a mapping whose keys are group labels
        and whose values are episode iterables (for example the per-condition
        dict produced by a Monte Carlo run).
    group_by:
        One or more of ``"condition"``, ``"tier"``, ``"agent"``.  Ignored when
        ``episodes`` is a mapping, because the mapping keys already group the
        data.  When omitted, only the overall summary is produced.

    Returns
    -------
    dict
        ``{"overall": summary, "groups": {label: summary}}``.  Each summary
        carries the episode count, success count / rate / standard error / 95%
        interval, failure-taxonomy counts, per-metric statistics, and
        aggregated per-mode statistics.  Empty input produces a zero-filled
        overall summary and no groups.
    """
    groups: dict[str, list[EpisodeMetrics]] = {}
    all_episodes: list[EpisodeMetrics] = []

    if isinstance(episodes, Mapping):
        for label, items in episodes.items():
            group = list(items)
            groups[str(label)] = group
            all_episodes.extend(group)
    else:
        all_episodes = list(episodes)
        if group_by is not None:
            names = (group_by,) if isinstance(group_by, str) else tuple(group_by)
            unknown = [name for name in names if name not in _LABEL_FIELDS]
            if unknown:
                raise ValueError(
                    f"unknown group_by field(s) {unknown}; expected {list(_LABEL_FIELDS)}"
                )
            for episode in all_episodes:
                groups.setdefault(_group_labels(episode, names), []).append(episode)

    return {
        "overall": _summarise(all_episodes),
        "groups": {label: _summarise(group) for label, group in groups.items()},
    }
