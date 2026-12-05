from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor

from ..plant.state import TruthState
from .phase import Mode

__all__ = [
    "EnvInfo",
    "EpisodeParams",
    "InitialCondition",
    "Obs",
    "ReferenceProvider",
    "StepResult",
]


def _index_any(value: Any, idx: Any) -> Any:
    """Best-effort batch selection for a value carried inside ``info``.

    Opaque containers (``dict`` / ``list`` / ``str`` / ...) are returned as-is;
    tensors and objects exposing ``.index`` (e.g. :class:`TruthState`) are
    subset.  This keeps ``debug`` payloads untouched.
    """
    if value is None or isinstance(value, (dict, list, tuple, str, bytes)):
        return value
    if isinstance(value, Tensor):
        return value[idx]
    index = getattr(value, "index", None)
    if callable(index):
        return index(idx)
    return value


def _to_any(value: Any, device: str | torch.device) -> Any:
    """Best-effort device move for a value carried inside ``info``."""
    if value is None or isinstance(value, (dict, list, tuple, str, bytes)):
        return value
    if isinstance(value, Tensor):
        return value.to(device)
    move = getattr(value, "to", None)
    if callable(move):
        return move(device)
    return value


def _index_info(info: Any, idx: Any) -> Any:
    """Select a sub-batch from ``StepResult.info`` (an :class:`EnvInfo` or dict)."""
    if isinstance(info, EnvInfo):
        return info.index(idx)
    if isinstance(info, dict):
        return {key: _index_any(value, idx) for key, value in info.items()}
    return info


def _to_info(info: Any, device: str | torch.device) -> Any:
    """Move ``StepResult.info`` (an :class:`EnvInfo` or dict) to ``device``."""
    if isinstance(info, EnvInfo):
        return info.to(device)
    if isinstance(info, dict):
        return {key: _to_any(value, device) for key, value in info.items()}
    return info


@dataclass
class Obs:
    """Policy observation for a batch of environments.

    ``obs`` is the normalized, frozen-statistics feature vector of shape
    ``(N, ~80)``.  The policy is the only consumer; ground truth and the ESKF
    posterior never appear here (they travel in :class:`EnvInfo`).
    """

    obs: Tensor  # (N, ~80), normalized with frozen stats

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.obs.shape[0]

    def __len__(self) -> int:
        return self.n

    def index(self, idx: Any) -> Obs:
        """Select a subset of environments along the batch dimension."""
        return replace(self, obs=self.obs[idx])

    def to(self, device: str | torch.device) -> Obs:
        """Return a copy with the observation tensor moved to ``device``."""
        return replace(self, obs=self.obs.to(device))


@dataclass
class StepResult:
    """Everything one :meth:`BoosterEnv.step` returns.

    ``terminated`` marks a true episode end (touchdown, crash, max time);
    ``truncated`` marks an artificial cut (mode violation, out-of-envelope).
    ``info`` is a plain dict carrying truth / ESKF / mode / debug for reward
    and logging -- the policy only ever receives ``obs`` (see :class:`EnvInfo`).
    """

    obs: Obs
    reward: Tensor  # (N,)
    terminated: Tensor  # (N,) bool
    truncated: Tensor  # (N,) bool
    info: dict = field(default_factory=dict)  # truth/ekf/mode/debug only

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.obs.n

    def __len__(self) -> int:
        return self.n

    def index(self, idx: Any) -> StepResult:
        """Select a sub-batch of environments across obs, tensors, and info."""
        return StepResult(
            obs=self.obs.index(idx),
            reward=self.reward[idx],
            terminated=self.terminated[idx],
            truncated=self.truncated[idx],
            info=_index_info(self.info, idx),
        )

    def to(self, device: str | torch.device) -> StepResult:
        """Move obs, reward/terminated/truncated, and info to ``device``."""
        return StepResult(
            obs=self.obs.to(device),
            reward=self.reward.to(device),
            terminated=self.terminated.to(device),
            truncated=self.truncated.to(device),
            info=_to_info(self.info, device),
        )


@dataclass
class EnvInfo:
    """Structured form of :attr:`StepResult.info`.

    The environment builds one of these per step and exposes it as a dict via
    :meth:`to_dict`.  ``truth`` is the plant state, ``ekf`` the navigation
    posterior (a :class:`~solitire.nav.eskf.NavState`, duck-typed so ``env``
    does not import ``nav``), ``mode`` the current phase index, and ``debug``
    any extra per-step diagnostics (shield flags, NIS, etc.).
    """

    truth: TruthState
    ekf: Any = None  # NavState, duck-typed to avoid an env -> nav import
    mode: Tensor | None = None  # (N,) int64, mirrors ``truth.mode``
    debug: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        """Number of batched environments (``N``)."""
        return self.truth.n

    def __len__(self) -> int:
        return self.n

    def to_dict(self) -> dict:
        """Flatten into the ``StepResult.info`` mapping."""
        return {
            "truth": self.truth,
            "ekf": self.ekf,
            "mode": self.mode,
            "debug": self.debug,
        }

    def index(self, idx: Any) -> EnvInfo:
        """Select a sub-batch of environments (truth / ekf / mode).

        ``debug`` is a free-form per-step payload and is passed through as-is.
        """
        return replace(
            self,
            truth=self.truth.index(idx),
            ekf=_index_any(self.ekf, idx),
            mode=None if self.mode is None else self.mode[idx],
        )

    def to(self, device: str | torch.device) -> EnvInfo:
        """Move truth / ekf / mode to ``device``; ``debug`` is left as-is."""
        return replace(
            self,
            truth=self.truth.to(device),
            ekf=_to_any(self.ekf, device),
            mode=None if self.mode is None else self.mode.to(device),
        )


@dataclass
class InitialCondition:
    """Optional curriculum override for the start of an episode.

    Every field is ``None`` by default, which leaves the sampled pad-start
    condition untouched.  Providing a field replaces that part of the reset
    state:

    - ``altitude_m``: geometric altitude above the pad, metres.  The NED
      vertical position becomes ``-altitude_m``.
    - ``speed_m_s``: inertial speed, m/s.
    - ``flight_path_deg``: flight-path angle in the NED frame, degrees.
      ``0`` is horizontal, positive climbs and negative descends, so ``-90``
      is straight down.
    - ``mode``: flight phase to start in.  The phase timer restarts at zero.
    - ``propellant_fraction``: remaining propellant as a fraction of the
      nominal tank, in ``[0, 1]``.
    - ``engines``: requested engine count.  The plant's propulsion model is a
      single aggregate engine with no per-engine state, so this is validated
      for interface completeness but does not change the dynamics.

    The condition is applied on top of the sampled dispersions, so wind,
    mass/thrust/Isp/aero multipliers and sensor seeds still vary per episode.
    """

    altitude_m: float | None = None
    speed_m_s: float | None = None
    flight_path_deg: float | None = None
    mode: Mode | None = None
    propellant_fraction: float | None = None
    engines: int | None = None


@dataclass
class EpisodeParams:
    """Per-episode dispersion draws.

    A single environment's sampled multipliers and fault settings.  The
    dispersion sampler may store these directly or as the equivalent flat
    dict (``EpisodeInit.params``); :meth:`as_dict` / :meth:`from_dict` bridge
    the two.  Neutral defaults (``1.0`` scales, no wind/faults) describe the
    nominal vehicle.
    """

    mass_scale: float = 1.0
    thrust_scale: float = 1.0
    isp_scale: float = 1.0
    aero_scale: float = 1.0
    wind_speed_m_s: float = 0.0
    wind_direction_deg: float = 0.0
    gust_intensity: float = 0.0
    gimbal_misalignment_deg: float = 0.0
    initial_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_velocity_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Anything not modelled above (sensor faults, per-model overrides, ...).
    # Keys must not collide with the declared fields above (see __post_init__).
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # ``extra`` is for keys with no typed field.  A collision would let
        # ``as_dict`` silently shadow the typed value and break the round-trip,
        # so reject it loudly at construction rather than corrupt data later.
        clashes = set(self.extra) & {f.name for f in fields(self)}
        if clashes:
            raise ValueError(
                "EpisodeParams.extra keys collide with declared fields: "
                f"{sorted(clashes)}"
            )

    def as_dict(self) -> dict[str, Any]:
        """Flatten to a plain ``params`` dict, folding ``extra`` in at the top.

        ``extra`` keys are guaranteed not to shadow a declared field (enforced
        in :meth:`__post_init__`), so the typed values always win.
        """
        out: dict[str, Any] = {f.name: getattr(self, f.name) for f in fields(self)}
        extra = out.pop("extra")
        out.update(extra)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeParams:
        """Rebuild from a ``params`` dict; unknown keys land in ``extra``."""
        known = {f.name for f in fields(cls)} - {"extra"}
        kwargs = {k: v for k, v in data.items() if k in known}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**kwargs, extra=extra)


@runtime_checkable
class ReferenceProvider(Protocol):
    """Supplies the guidance reference the reward is measured against.

    Implemented by the expert / guidance stack and *injected* into the
    environment -- ``env`` never imports ``expert``.  All three outputs are
    batched ``(N, 3)`` NED tensors: reference position, velocity, and
    acceleration.
    """

    def reference(self, state: TruthState) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(p_ref, v_ref, a_ref)``, each ``(N, 3)``."""
        ...
