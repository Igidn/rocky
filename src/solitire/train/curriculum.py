"""Staged curriculum scheduling for policy training.

The scheduler walks an ordered list of stages.  Each stage pins an optional
initial condition for the environment (so an episode can start at a landing
burn, an entry interface, or on the pad), optional dispersion / fault
overrides, and an optional success threshold.  A stage is left once the
observed success rate clears the gate over enough evaluated episodes and the
stage has consumed its minimum number of steps.

Everything here is deterministic and free of global random state: the
scheduler only accumulates counters, so its full state round-trips through
:meth:`CurriculumScheduler.state_dict` / :meth:`CurriculumScheduler.load_state_dict`
and a resumed run continues from exactly the same stage and progress.

Typical use::

    scheduler = CurriculumScheduler(train_cfg)
    obs = env.reset(key, init=scheduler.env_init())
    ...
    if scheduler.observe(success_rate, n_eval_episodes, steps=steps):
        env.reset(key, init=scheduler.env_init())
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral, Real
from typing import Any

from ..config import CurriculumConfig, DispersionConfig, FaultConfig
from ..env.phase import Mode
from ..env.types import InitialCondition

__all__ = ["CurriculumScheduler", "CurriculumStage", "default_stages"]

#: Version tag stored in :meth:`CurriculumScheduler.state_dict` payloads.
_STATE_VERSION = 1

#: Tolerance used when checking that accumulated successes never exceed the
#: number of episodes they were averaged over (they can differ by float noise).
_SUCCESS_TOL = 1e-6


def _nominal_dispersions() -> DispersionConfig:
    """All-zero dispersion ranges: the nominal vehicle, no wind, no offsets."""
    return DispersionConfig(
        mass_fraction_pct=0.0,
        thrust_pct=0.0,
        isp_pct=0.0,
        aero_pct=0.0,
        wind_max_m_s=0.0,
        gimbal_misalignment_deg=0.0,
        initial_position_std_m=0.0,
        initial_velocity_std_m_s=0.0,
    )


def _light_wind_dispersions() -> DispersionConfig:
    """Nominal dispersions plus a light mean wind."""
    return replace(_nominal_dispersions(), wind_max_m_s=5.0)


def _no_faults() -> FaultConfig:
    """All-zero fault ranges: no sensor or actuator fault is injected."""
    return FaultConfig()


def _full_dispersions() -> DispersionConfig:
    """The default domain-randomization ranges (mass, thrust, aero, wind)."""
    return DispersionConfig()


def _representative_faults() -> FaultConfig:
    """Modest sensor and actuator fault bounds for the fully dispersed stage.

    These are half-widths (or upper bounds) in the units of
    :class:`~solitire.config.FaultConfig`; they enable every supported fault at
    a level that biases or degrades a sensor/actuator without dominating the
    dynamics.  Callers can supply custom stages for different severities.
    """
    return FaultConfig(
        imu_gyro_bias_rad_s=0.005,
        imu_accel_bias_m_s2=0.05,
        imu_gyro_scale=0.01,
        imu_accel_scale=0.01,
        gps_latency_s=0.2,
        gps_dropout_prob=0.1,
        baro_drift_m_s=0.5,
        altimeter_noise_std_m=1.0,
        actuator_throttle_bias=0.02,
        actuator_throttle_scale=0.02,
        actuator_gimbal_bias_rad=0.01,
        actuator_gimbal_scale=0.02,
        actuator_fin_scale=0.05,
    )


@dataclass(frozen=True)
class CurriculumStage:
    """One rung of the curriculum.

    Parameters
    ----------
    id:
        Short stable identifier used in configuration and checkpoints
        (``"C0"`` ... ``"C5"`` for the built-in stages).
    name:
        Human-readable name for logs.
    init:
        Optional :class:`~solitire.env.types.InitialCondition` handed to
        ``env.reset(init=...)``.  ``None`` starts the episode on the pad.
    dispersions:
        Optional per-stage dispersion ranges.  ``None`` means "keep the
        environment's configured ranges", while an explicit (possibly all-zero)
        :class:`~solitire.config.DispersionConfig` pins them for the stage.
    faults:
        Optional per-stage fault ranges, with the same ``None`` semantics as
        ``dispersions``.
    success_threshold:
        Optional stage-specific success gate.  ``None`` inherits
        :attr:`CurriculumConfig.success_threshold`.
    metadata:
        Free-form, JSON-friendly annotations (scope, starting mode, engine
        sequence, ...) for logging and inspection.  The scheduler never reads
        them.
    """

    id: str
    name: str
    init: InitialCondition | None = None
    dispersions: DispersionConfig | None = None
    faults: FaultConfig | None = None
    success_threshold: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"stage id must be a non-empty string, got {self.id!r}")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"stage name must be a non-empty string, got {self.name!r}")
        if self.success_threshold is not None:
            threshold = float(self.success_threshold)
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    "stage success_threshold must be finite and in [0, 1], "
                    f"got {self.success_threshold!r}"
                )
        if not isinstance(self.metadata, dict):
            raise TypeError(
                f"stage metadata must be a dict, got {type(self.metadata).__name__}"
            )

    @property
    def initial_condition(self) -> InitialCondition | None:
        """Alias for :attr:`init` (the condition passed to ``env.reset``)."""
        return self.init

    @property
    def scope(self) -> str:
        """Short description from ``metadata["scope"]``, falling back to the name."""
        scope = self.metadata.get("scope")
        return scope if isinstance(scope, str) and scope else self.name

    def __repr__(self) -> str:
        mode = None if self.init is None else self.init.mode
        mode_name = None if mode is None else getattr(mode, "name", str(mode))
        return (
            f"{type(self).__name__}(id={self.id!r}, name={self.name!r}, "
            f"mode={mode_name}, has_dispersions={self.dispersions is not None}, "
            f"has_faults={self.faults is not None})"
        )


def default_stages() -> tuple[CurriculumStage, ...]:
    """The built-in six-stage curriculum, easiest first.

    The conditions are representative training starts, not exact vehicle
    states: each stage pins the flight mode it begins in together with a
    plausible altitude, speed, flight-path angle and propellant load.  Later
    stages hand more of the flight to the policy; the final stage enables the
    full dispersion, gust and sensor/actuator fault envelope.

    ======  ===============================================================
    Stage   Focus
    ======  ===============================================================
    ``C0``  landing burn from 2 km, one engine, no wind, nominal
    ``C1``  landing burn from 5 km, two-to-one engine, light wind
    ``C2``  entry burn followed by landing
    ``C3``  boostback, entry and landing
    ``C4``  full ascent-to-landing profile from the pad
    ``C5``  full profile with dispersions, gusts and sensor/actuator faults
    ======  ===============================================================
    """
    return (
        CurriculumStage(
            id="C0",
            name="landing-burn-2km",
            init=InitialCondition(
                altitude_m=2_000.0,
                speed_m_s=80.0,
                flight_path_deg=-90.0,
                mode=Mode.LANDING_BURN,
                propellant_fraction=0.15,
                engines=1,
            ),
            dispersions=_nominal_dispersions(),
            faults=_no_faults(),
            metadata={
                "scope": "landing burn from 2 km, one engine, no wind",
                "start_mode": Mode.LANDING_BURN.name,
                "engine_sequence": "1",
            },
        ),
        CurriculumStage(
            id="C1",
            name="landing-burn-5km",
            init=InitialCondition(
                altitude_m=5_000.0,
                speed_m_s=150.0,
                flight_path_deg=-90.0,
                mode=Mode.LANDING_BURN,
                propellant_fraction=0.25,
                engines=2,
            ),
            dispersions=_light_wind_dispersions(),
            faults=_no_faults(),
            metadata={
                "scope": "landing burn from 5 km, two-to-one engine, light wind",
                "start_mode": Mode.LANDING_BURN.name,
                "engine_sequence": "2->1",
            },
        ),
        CurriculumStage(
            id="C2",
            name="entry-and-landing",
            init=InitialCondition(
                altitude_m=25_000.0,
                speed_m_s=900.0,
                flight_path_deg=-45.0,
                mode=Mode.ENTRY,
                propellant_fraction=0.45,
                engines=1,
            ),
            dispersions=_nominal_dispersions(),
            faults=_no_faults(),
            metadata={
                "scope": "entry burn followed by landing",
                "start_mode": Mode.ENTRY.name,
                "engine_sequence": "1",
            },
        ),
        CurriculumStage(
            id="C3",
            name="boostback-entry-landing",
            init=InitialCondition(
                altitude_m=60_000.0,
                speed_m_s=700.0,
                flight_path_deg=-20.0,
                mode=Mode.BOOSTBACK,
                propellant_fraction=0.55,
                engines=1,
            ),
            dispersions=_nominal_dispersions(),
            faults=_no_faults(),
            metadata={
                "scope": "boostback, entry and landing",
                "start_mode": Mode.BOOSTBACK.name,
                "engine_sequence": "1",
            },
        ),
        CurriculumStage(
            id="C4",
            name="full-profile",
            init=None,
            dispersions=_nominal_dispersions(),
            faults=_no_faults(),
            metadata={
                "scope": "full ascent-to-landing profile from the pad",
                "start_mode": Mode.PRELAUNCH.name,
                "engine_sequence": "1",
            },
        ),
        CurriculumStage(
            id="C5",
            name="full-profile-dispersed",
            init=None,
            dispersions=_full_dispersions(),
            faults=_representative_faults(),
            metadata={
                "scope": "full profile with dispersions, gusts and faults",
                "start_mode": Mode.PRELAUNCH.name,
                "engine_sequence": "1",
                "randomization": "full",
            },
        ),
    )


def _resolve_curriculum_config(cfg: Any) -> CurriculumConfig:
    """Extract a :class:`CurriculumConfig` from an app / train / curriculum config."""
    if cfg is None:
        return CurriculumConfig()
    if isinstance(cfg, CurriculumConfig):
        return cfg
    train = getattr(cfg, "train", None)
    curriculum = getattr(train, "curriculum", None)
    if isinstance(curriculum, CurriculumConfig):
        return curriculum
    curriculum = getattr(cfg, "curriculum", None)
    if isinstance(curriculum, CurriculumConfig):
        return curriculum
    raise TypeError(
        "cfg must be a CurriculumConfig, TrainConfig, AppConfig or None, "
        f"got {type(cfg).__name__}"
    )


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Coerce ``value`` to an int, rejecting bools, non-integers and bad ranges."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _require_rate(name: str, value: Any) -> float:
    """Coerce ``value`` to a finite success rate in ``[0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not 0.0 <= out <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {out}")
    return out


class CurriculumScheduler:
    """Walk a curriculum stage by stage as the policy succeeds.

    Parameters
    ----------
    cfg:
        A :class:`~solitire.config.CurriculumConfig`, a ``TrainConfig`` (its
        ``curriculum`` section is used), an ``AppConfig`` (its
        ``train.curriculum`` section), or ``None`` for the defaults.
    stages:
        Optional explicit stage sequence.  When omitted, the stage ids listed
        in ``cfg.stages`` select (and order) the stages of :func:`default_stages`;
        an empty list means all built-in stages in their canonical order.

    Notes
    -----
    Advancement needs three things at once, checked on every
    :meth:`observe` call:

    1. at least ``eval_episodes`` evaluated episodes in the current stage,
    2. a success rate (averaged over those episodes) at or above the stage's
       threshold, and
    3. at least ``min_steps_per_stage`` training steps in the current stage.

    The counters reset on advancement.  The final stage never advances, but it
    still accumulates progress so callers can log it.
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        stages: Sequence[CurriculumStage] | None = None,
    ) -> None:
        self.cfg = _resolve_curriculum_config(cfg)

        self.success_threshold = _require_rate(
            "success_threshold", self.cfg.success_threshold
        )
        self.eval_episodes = _require_int(
            "eval_episodes", self.cfg.eval_episodes, minimum=0
        )
        self.min_steps_per_stage = _require_int(
            "min_steps_per_stage", self.cfg.min_steps_per_stage, minimum=0
        )

        table = {stage.id: stage for stage in default_stages()}
        if stages is None:
            self._stages = self._ordered_from_ids(self.cfg.stages, table)
        else:
            self._stages = self._explicit_stages(stages)
        if not self._stages:
            raise ValueError("curriculum must contain at least one stage")

        self._stage_index = 0
        self._episodes = 0
        self._successes = 0.0
        self._steps = 0
        self._last_success_rate: float | None = None
        self._history: list[dict[str, Any]] = []

    # -- construction helpers ---------------------------------------------

    @staticmethod
    def _ordered_from_ids(
        ids: Sequence[str], table: Mapping[str, CurriculumStage]
    ) -> tuple[CurriculumStage, ...]:
        """Select and order table stages by id, rejecting duplicates / unknowns."""
        wanted = list(ids) if ids else list(table)
        seen: set[str] = set()
        ordered: list[CurriculumStage] = []
        for raw in wanted:
            stage_id = str(raw)
            if stage_id in seen:
                raise ValueError(f"duplicate curriculum stage id {stage_id!r}")
            if stage_id not in table:
                raise ValueError(
                    f"unknown curriculum stage {stage_id!r}; "
                    f"known stages: {sorted(table)}"
                )
            seen.add(stage_id)
            ordered.append(table[stage_id])
        return tuple(ordered)

    @staticmethod
    def _explicit_stages(stages: Sequence[CurriculumStage]) -> tuple[CurriculumStage, ...]:
        """Validate an explicit stage sequence."""
        if isinstance(stages, (str, bytes)):
            raise TypeError("stages must be a sequence of CurriculumStage, not a string")
        seen: set[str] = set()
        out: list[CurriculumStage] = []
        for stage in stages:
            if not isinstance(stage, CurriculumStage):
                raise TypeError(
                    f"stages must contain CurriculumStage objects, got {type(stage).__name__}"
                )
            if stage.id in seen:
                raise ValueError(f"duplicate curriculum stage id {stage.id!r}")
            seen.add(stage.id)
            out.append(stage)
        return tuple(out)

    # -- stage access ------------------------------------------------------

    @property
    def stages(self) -> tuple[CurriculumStage, ...]:
        """The ordered stage sequence."""
        return self._stages

    @property
    def stage_index(self) -> int:
        """Index of the current stage in :attr:`stages`."""
        return self._stage_index

    @property
    def stage_id(self) -> str:
        """Identifier of the current stage."""
        return self._stages[self._stage_index].id

    @property
    def n_stages(self) -> int:
        """Total number of stages."""
        return len(self._stages)

    @property
    def is_final_stage(self) -> bool:
        """True when the scheduler sits on the last stage."""
        return self._stage_index == len(self._stages) - 1

    def stage(self) -> CurriculumStage:
        """The current stage."""
        return self._stages[self._stage_index]

    def env_init(self) -> InitialCondition | None:
        """Initial condition for the current stage, or ``None`` for a pad start.

        A fresh copy is returned so callers cannot mutate the stage table.
        """
        init = self.stage().init
        return None if init is None else replace(init)

    def overrides(self) -> dict[str, Any]:
        """Per-stage dispersion / fault overrides for the current stage.

        Keys are present only when the stage pins a value: ``"dispersions"``
        and/or ``"faults"``.  An absent key means the environment's configured
        setting stays in force.  Values are copies, ready for
        ``dataclasses.replace(env_cfg, **overrides)``.
        """
        stage = self.stage()
        out: dict[str, Any] = {}
        if stage.dispersions is not None:
            out["dispersions"] = replace(stage.dispersions)
        if stage.faults is not None:
            out["faults"] = replace(stage.faults)
        return out

    def dispersions(self) -> DispersionConfig | None:
        """The current stage's dispersion override (a copy), or ``None``."""
        value = self.stage().dispersions
        return None if value is None else replace(value)

    def faults(self) -> FaultConfig | None:
        """The current stage's fault override (a copy), or ``None``."""
        value = self.stage().faults
        return None if value is None else replace(value)

    # -- progress ----------------------------------------------------------

    @property
    def episodes(self) -> int:
        """Evaluated episodes accumulated in the current stage."""
        return self._episodes

    @property
    def steps(self) -> int:
        """Training steps accumulated in the current stage."""
        return self._steps

    @property
    def success_rate(self) -> float:
        """Success rate averaged over the current stage's episodes (0 if none)."""
        return self._successes / self._episodes if self._episodes > 0 else 0.0

    @property
    def last_success_rate(self) -> float | None:
        """Success rate reported by the most recent :meth:`observe` call."""
        return self._last_success_rate

    @property
    def stage_success_threshold(self) -> float:
        """Effective success gate for the current stage."""
        threshold = self.stage().success_threshold
        return self.success_threshold if threshold is None else float(threshold)

    @property
    def history(self) -> list[dict[str, Any]]:
        """One record per completed stage, oldest first (copies)."""
        return [dict(record) for record in self._history]

    def progress(self) -> dict[str, Any]:
        """Snapshot of the current stage's progress, suitable for logging."""
        return {
            "stage": self.stage_id,
            "stage_index": self._stage_index,
            "n_stages": len(self._stages),
            "episodes": self._episodes,
            "success_rate": self.success_rate,
            "steps": self._steps,
            "success_threshold": self.stage_success_threshold,
            "eval_episodes": self.eval_episodes,
            "min_steps": self.min_steps_per_stage,
            "ready": self._can_advance(),
            "final": self.is_final_stage,
        }

    def record_steps(self, n: int) -> int:
        """Account for ``n`` training steps without an evaluation result.

        Useful when the training loop knows its environment-step count but
        evaluates success in a separate pass.  Returns the stage's new step
        total.  Advancement is only ever decided by :meth:`observe`.
        """
        self._steps += _require_int("steps", n, minimum=0)
        return self._steps

    def observe(
        self,
        success_rate: float,
        n_episodes: int,
        *,
        steps: int | None = None,
    ) -> bool:
        """Fold in one evaluation batch and advance if the stage gate is met.

        Parameters
        ----------
        success_rate:
            Fraction of the batch's episodes that succeeded, in ``[0, 1]``.
        n_episodes:
            Number of evaluated episodes in the batch (``>= 0``).
        steps:
            Optional training steps covered by the batch.  When omitted each
            evaluated episode counts as one step, so a caller that only has the
            pinned two-argument API still makes progress toward
            ``min_steps_per_stage``; pass the real count when it is known.

        Returns
        -------
        bool
            ``True`` exactly when this call advanced the scheduler to the next
            stage.  The final stage never advances.

        Raises
        ------
        TypeError
            If ``success_rate`` is not a real number or ``n_episodes`` / ``steps``
            are not integers (bools are rejected).
        ValueError
            If ``success_rate`` is non-finite or outside ``[0, 1]``, or a count
            is negative.
        """
        rate = _require_rate("success_rate", success_rate)
        episodes = _require_int("n_episodes", n_episodes, minimum=0)
        step_count = episodes if steps is None else _require_int("steps", steps, minimum=0)

        self._last_success_rate = rate
        self._episodes += episodes
        self._successes += rate * episodes
        self._steps += step_count

        if self.is_final_stage or not self._can_advance():
            return False

        self._history.append(
            {
                "stage": self.stage_id,
                "stage_index": self._stage_index,
                "episodes": self._episodes,
                "success_rate": self.success_rate,
                "steps": self._steps,
            }
        )
        self._stage_index += 1
        self._episodes = 0
        self._successes = 0.0
        self._steps = 0
        return True

    def _can_advance(self) -> bool:
        """Whether the current stage's gate is satisfied right now."""
        if self.is_final_stage or self._episodes <= 0:
            return False
        return (
            self._episodes >= self.eval_episodes
            and self.success_rate >= self.stage_success_threshold
            and self._steps >= self.min_steps_per_stage
        )

    def reset(self, stage: int | str | None = None) -> CurriculumScheduler:
        """Clear progress, optionally jumping to another stage.

        ``stage`` is a stage index or id; ``None`` keeps the current stage.
        The completed-stage history is cleared as well.  Returns ``self``.
        """
        if stage is not None:
            self._stage_index = self._resolve_stage_index(stage)
        self._episodes = 0
        self._successes = 0.0
        self._steps = 0
        self._last_success_rate = None
        self._history.clear()
        return self

    def _resolve_stage_index(self, stage: int | str) -> int:
        """Map a stage id or index to a validated index."""
        if isinstance(stage, str):
            ids = [s.id for s in self._stages]
            if stage not in ids:
                raise ValueError(f"unknown curriculum stage {stage!r}; known stages: {ids}")
            return ids.index(stage)
        index = _require_int("stage", stage, minimum=0)
        if index >= len(self._stages):
            raise ValueError(
                f"stage index must be in [0, {len(self._stages) - 1}], got {index}"
            )
        return index

    # -- checkpointing -----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Serialize the stage cursor and progress to plain Python containers."""
        return {
            "version": _STATE_VERSION,
            "stage": self.stage_id,
            "stage_index": self._stage_index,
            "stage_ids": [stage.id for stage in self._stages],
            "episodes": self._episodes,
            "successes": self._successes,
            "steps": self._steps,
            "last_success_rate": self._last_success_rate,
            "history": [dict(record) for record in self._history],
        }

    def load_state_dict(
        self, state: Mapping[str, Any], *, strict: bool = True
    ) -> CurriculumScheduler:
        """Restore a payload produced by :meth:`state_dict`.

        With ``strict`` the saved stage list must match this scheduler's stage
        list exactly, and an unknown stage id is an error.  Without it a
        mismatched stage list is tolerated: the stage is looked up by id when
        possible and otherwise clamped to a valid index.  Returns ``self``.
        """
        if not isinstance(state, Mapping):
            raise TypeError(f"state must be a mapping, got {type(state).__name__}")
        version = _require_int("version", state.get("version", _STATE_VERSION), minimum=0)
        if version != _STATE_VERSION:
            raise ValueError(
                f"unsupported curriculum state version {version} "
                f"(expected {_STATE_VERSION})"
            )

        current_ids = [stage.id for stage in self._stages]
        saved_ids = state.get("stage_ids")
        if saved_ids is not None:
            if isinstance(saved_ids, (str, bytes)):
                raise TypeError("stage_ids must be a sequence of stage ids")
            saved = [str(stage_id) for stage_id in saved_ids]
            if saved != current_ids:
                if strict:
                    raise ValueError(
                        f"curriculum stage mismatch: checkpoint has {saved}, "
                        f"scheduler has {current_ids}"
                    )

        self._stage_index = self._restore_stage_index(state, current_ids, strict)

        episodes = _require_int("episodes", state.get("episodes", 0), minimum=0)
        raw_successes = state.get("successes", 0.0)
        if isinstance(raw_successes, bool) or not isinstance(raw_successes, Real):
            raise TypeError(
                f"successes must be a real number, got {type(raw_successes).__name__}"
            )
        successes = float(raw_successes)
        if not math.isfinite(successes) or successes < 0.0:
            raise ValueError(f"successes must be finite and >= 0, got {successes!r}")
        if successes > episodes + _SUCCESS_TOL:
            raise ValueError(
                f"successes ({successes}) cannot exceed episodes ({episodes})"
            )
        steps = _require_int("steps", state.get("steps", 0), minimum=0)

        last = state.get("last_success_rate")
        last_rate = None if last is None else _require_rate("last_success_rate", last)

        history_raw = state.get("history", [])
        if not isinstance(history_raw, Sequence) or isinstance(history_raw, (str, bytes)):
            raise TypeError("history must be a sequence of mappings")
        history: list[dict[str, Any]] = []
        for record in history_raw:
            if not isinstance(record, Mapping):
                raise TypeError("history entries must be mappings")
            history.append(dict(record))

        self._episodes = episodes
        self._successes = successes
        self._steps = steps
        self._last_success_rate = last_rate
        self._history = history
        return self

    def _restore_stage_index(
        self, state: Mapping[str, Any], current_ids: list[str], strict: bool
    ) -> int:
        """Resolve the stage cursor from a checkpoint payload."""
        stage_id = state.get("stage")
        if stage_id is not None:
            sid = str(stage_id)
            if sid in current_ids:
                return current_ids.index(sid)
            if strict:
                raise ValueError(
                    f"unknown curriculum stage {sid!r}; known stages: {current_ids}"
                )
        raw_index = state.get("stage_index")
        if raw_index is None:
            return 0
        index = _require_int("stage_index", raw_index, minimum=0)
        if index >= len(self._stages):
            if strict:
                raise ValueError(
                    f"stage_index must be in [0, {len(self._stages) - 1}], got {index}"
                )
            return len(self._stages) - 1
        return index

    # -- misc --------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._stages)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(stage={self.stage_id!r}, "
            f"index={self._stage_index}/{len(self._stages) - 1}, "
            f"episodes={self._episodes}, success_rate={self.success_rate:.3f}, "
            f"steps={self._steps})"
        )
