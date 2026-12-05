from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from torch import Tensor

from ..config import load_config
from ..control.inner_loop import ActuatorCommand, InnerLoop
from ..control.shield import Shield, ShieldedAction
from ..nav.eskf import ESKF, ESKFConfig
from ..plant.dynamics import PlantModels
from ..plant.integrator import integrate_substeps
from ..plant.state import TruthState
from ..sensors.altimeter import AltimeterConfig, AltimeterModel
from ..sensors.baro import BaroConfig, BaroModel
from ..sensors.gps import GPSConfig, GPSModel
from ..sensors.imu import IMUConfig, IMUModel
from .dispersions import (
    ENV_SEED_STRIDE,
    DispersionSampler,
    EpisodeInit,
    sample_dispersions,
)
from .obs import ObservationBuilder
from .phase import PhaseEvents, PhaseMachine
from .reward import RewardBreakdown, RewardModel
from .termination import TerminationChecker, TerminationFlags
from .types import InitialCondition, Obs, StepResult

__all__ = ["BoosterEnv", "make_env", "ACTION_DIM"]

#: Guidance columns of a policy action: ``[a_cmd(3), roll_cmd, aux]``.
ACTION_DIM = 5

#: Trigger columns appended after the guidance block when the action has them.
_TRIGGER_NAMES = ("boostback_ignite", "entry_ignite", "landing_ignite", "deploy_legs")

#: Aiding-sensor sample periods (s) -- GPS 10 Hz, baro 50 Hz, altimeter 20 Hz.
_GPS_PERIOD = 0.1
_BARO_PERIOD = 0.02
_ALTIMETER_PERIOD = 0.05

#: Trigger requests are thresholded from the policy's continuous outputs.
_TRIGGER_THRESHOLD = 0.5


@dataclass
class _TriggerRequest:
    """Learned trigger requests handed to the phase machine."""

    boostback_ignite: Tensor
    entry_ignite: Tensor
    landing_ignite: Tensor
    deploy_legs: Tensor

    @classmethod
    def none(cls, n: int, device: torch.device) -> _TriggerRequest:
        """No request anywhere in the batch."""
        zero = torch.zeros(n, dtype=torch.bool, device=device)
        return cls(zero, zero.clone(), zero.clone(), zero.clone())

    @classmethod
    def from_action(cls, action: Tensor) -> _TriggerRequest:
        """Read the four trigger columns when the action carries them."""
        n, width = action.shape[0], action.shape[1]
        if width < ACTION_DIM + len(_TRIGGER_NAMES):
            return cls.none(n, action.device)
        cols = ((action[:, ACTION_DIM + i] > _TRIGGER_THRESHOLD) for i in range(4))
        return cls(*cols)


class BoosterEnv:
    """Batched booster-landing environment that wires the simulator together.

    The environment owns the plant truth, the navigation filter, the phase
    machine and the reward / termination bookkeeping.  One :meth:`step` is one
    policy decision: the action is shielded, inverted to actuators, integrated
    over ``cfg.env.substeps`` RK4 steps, sensed and fused, then scored.

    Parameters
    ----------
    cfg:
        An :class:`~solitire.config.AppConfig`.  ``None`` loads the shipped
        configuration via :func:`~solitire.config.load_config`.
    reference:
        Optional duck-typed guidance reference (anything exposing
        ``reference(state) -> (p, v, a)``).  It is only consumed by the reward.
    device, dtype:
        Override the compute device / dtype (defaults: ``cfg.env.device`` and
        ``float32``).
    models:
        Optional pre-built :class:`~solitire.plant.dynamics.PlantModels`.
    imu_cfg, gps_cfg, baro_cfg, altimeter_cfg, eskf_cfg:
        Optional sensor / filter configuration overrides.
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        reference: Any = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = torch.float32,
        models: PlantModels | None = None,
        imu_cfg: IMUConfig | None = None,
        gps_cfg: GPSConfig | None = None,
        baro_cfg: BaroConfig | None = None,
        altimeter_cfg: AltimeterConfig | None = None,
        eskf_cfg: ESKFConfig | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        self.device = torch.device(device if device is not None else self.cfg.env.device)
        self.dtype = torch.get_default_dtype() if dtype is None else dtype
        self.reference_provider = reference

        self.models = (
            models
            if models is not None
            else PlantModels.from_config(self.cfg, device=self.device, dtype=self.dtype)
        )
        self.vehicle = self.models.vehicle

        self.imu = IMUModel(imu_cfg if imu_cfg is not None else IMUConfig())
        self.gps = GPSModel(gps_cfg if gps_cfg is not None else GPSConfig())
        self.baro = BaroModel(baro_cfg if baro_cfg is not None else BaroConfig())
        self.altimeter = AltimeterModel(
            altimeter_cfg if altimeter_cfg is not None else AltimeterConfig()
        )

        self.eskf = ESKF(
            eskf_cfg if eskf_cfg is not None else ESKFConfig(),
            device=self.device,
            dtype=self.dtype,
        )
        self.inner_loop = InnerLoop(self.vehicle)
        self.shield = Shield(self.cfg, vehicle=self.vehicle)
        self.phase = PhaseMachine.from_config(self.cfg)
        self.obs = ObservationBuilder(self.cfg, atmosphere=self.models.atmosphere)
        self.reward = RewardModel(self.cfg)
        self.termination = TerminationChecker(self.cfg)
        self.sampler = DispersionSampler(self.cfg, vehicle=self.vehicle)

        self._n = 0
        self._key: Any = None
        self._sample_key: Any = None
        self._seeds: Tensor | None = None
        self._truth: Any = None
        self._prev_state: Any = None
        self._prev_action: Tensor | None = None
        self._params: dict[str, Tensor] = {}
        self._aid_acc: dict[str, Tensor] = {}
        self._actuator_faults_active = False

    # -- lifecycle ---------------------------------------------------------

    @torch.no_grad()
    def reset(
        self,
        key: Any = None,
        init: InitialCondition | None = None,
    ) -> Obs:
        """Start a fresh batch of episodes and return the initial observation.

        ``key`` is a seed (``int`` / tensor / generator); ``None`` uses
        ``cfg.env.seed``.  Every stochastic component is keyed from it, so an
        identical key reproduces an identical episode batch.

        ``init`` optionally starts the batch from a curriculum condition
        (altitude, speed, flight path, mode, propellant fraction, engine
        count) instead of the pad.  ``None`` keeps the nominal pad start
        bit-for-bit.
        """
        cfg = self.cfg
        n = int(cfg.env.n_envs)
        self._n = n
        self._key = int(cfg.env.seed) if key is None else key
        self._sample_key = self._key

        episode: EpisodeInit = self.sampler.reset(n, self._key, cfg, init=init)
        truth = episode.truth
        self._truth = truth
        self._prev_state = truth
        self._params = episode.params
        self._seeds = episode.seeds
        self._actuator_faults_active = self._any_actuator_fault(self._params)

        self.imu.reset(n, device=self.device, dtype=self.dtype, faults=self._params)
        self.gps.reset(n, device=self.device, dtype=self.dtype, faults=self._params)
        self.baro.reset(n, device=self.device, dtype=self.dtype, faults=self._params)
        self.altimeter.reset(
            n, device=self.device, dtype=self.dtype, faults=self._params
        )
        self.eskf.reset(state=truth, device=self.device, dtype=self.dtype)
        self.shield.reset()
        self.reward.reset()
        self.phase.reset(n, cfg.env)

        self._aid_acc = {
            name: torch.zeros(n, device=truth.p.device, dtype=truth.p.dtype)
            for name in ("gps", "baro", "altimeter")
        }
        self._prev_action = torch.zeros(
            (n, ACTION_DIM), device=truth.p.device, dtype=truth.p.dtype
        )

        # Prime the IMU so the first step can finite-difference against reset.
        self.imu.sample(truth, self._sample_key)
        self._set_wind_estimate(truth)
        return self.obs.build(
            truth, self.eskf.nav_state(), None, self._prev_action, cfg
        )

    @torch.no_grad()
    def reset_indices(self, idx: Any, key: Any = None) -> Obs:
        """Restart only the selected environments and return the full observation.

        The rows named by ``idx`` (tensor / list / slice / boolean mask) get a
        fresh episode: truth, dispersion parameters, sensors, ESKF, phase state,
        shield history, previous action and aiding timers are reset for those
        rows only.  Every other row is left bit-for-bit untouched.

        ``key`` follows the sensor / dispersion conventions.  ``None`` reuses
        the per-environment seed resolved at the last :meth:`reset`, so the same
        call reproduces the same rows and different rows stay independent.  A
        scalar is spread over the selected rows with the usual environment
        stride, while a length-``N`` or length-``len(idx)`` tensor supplies the
        seeds directly.
        """
        if self._truth is None or self._prev_action is None:
            raise RuntimeError("reset() must be called before reset_indices()")

        pos = self._positions(idx)
        seeds = self._reset_seeds(key, pos)
        init = sample_dispersions(
            pos.numel(), seeds, self.cfg, vehicle=self.vehicle
        )
        truth = init.truth
        self._update_sample_key(pos, seeds)

        self._truth = self._scatter_state(self._truth, truth, pos)
        self._params = {
            name: self._scatter(self._params[name], value, pos)
            for name, value in init.params.items()
        }
        self._actuator_faults_active = self._any_actuator_fault(self._params)
        if self._prev_state is not None:
            self._prev_state = self._scatter_state(self._prev_state, truth, pos)
        # Clone before writing: the last action may be a view of the caller's
        # tensor, and a partial reset must not mutate it.
        prev_action = self._prev_action.clone()
        prev_action[pos] = 0.0
        self._prev_action = prev_action

        faults = {name: value[pos] for name, value in self._params.items()}
        self.eskf.reset_indices(pos, state=truth)
        self.imu.reset_indices(pos, state=truth, faults=faults)
        self.gps.reset_indices(pos, faults=faults)
        self.baro.reset_indices(pos, faults=faults)
        self.altimeter.reset_indices(pos, faults=faults)
        self.shield.reset_indices(pos, self._n)
        for acc in self._aid_acc.values():
            acc[pos] = 0.0
        # The reward caches the last action; keep it consistent with the zeroed
        # previous action of the reset rows.
        cached = getattr(self.reward, "_u_prev", None)
        if cached is not None:
            cached[pos] = 0.0

        altitude = (-truth.p[:, 2]).clamp_min(0.0)
        wind = self.models.wind.sample(truth.t, altitude, seeds)
        self.eskf.set_wind(wind, pos)

        return self.obs.build(
            self._truth, self.eskf.nav_state(), None, self._prev_action, self.cfg
        )

    @torch.no_grad()
    def step(self, action: Tensor) -> StepResult:
        """Advance one policy step for every environment in the batch.

        ``action`` is ``(N, A)``: columns ``0..2`` are the NED inertial
        acceleration command, column ``3`` the roll command and column ``4`` the
        auxiliary channel.  With ``A >= 9`` columns ``5..8`` request the
        boostback / entry / landing ignitions and leg deployment.
        """
        action = self._validate_action(action)
        truth = self._truth
        prev_state = self._prev_state
        prev_action = self._prev_action

        a_cmd = action[:, 0:3]
        roll_cmd = action[:, 3]
        action_vector = action[:, :ACTION_DIM]
        triggers = _TriggerRequest.from_action(action)

        fallback = (torch.zeros_like(a_cmd), torch.zeros_like(roll_cmd))
        shielded: ShieldedAction = self.shield.project(a_cmd, roll_cmd, truth, fallback)
        actuator: ActuatorCommand = self.inner_loop(
            shielded.a_cmd, shielded.roll_cmd, truth, self.cfg
        )
        actuator = self._apply_actuator_faults(actuator)

        # Advance the physical actuators (throttle spool, gimbal slew + lag)
        # and write the *actual* positions back onto the truth state before
        # integrating.  The plant then sees the lagged values (``cmd=None``)
        # rather than the instantaneous demand, and the same actual actuator
        # state feeds the reward (throttle penalty) and the logs.
        policy_dt = float(self.cfg.env.policy_dt)
        truth = replace(
            truth,
            throttle=self.models.propulsion.step(actuator.throttle, truth, policy_dt),
            gimbal=self.models.propulsion.step_gimbal(actuator.gimbal, truth, policy_dt),
            fin=actuator.fin,
        )

        truth = integrate_substeps(
            truth,
            None,
            self.models,
            self.cfg,
            float(self.cfg.env.dt),
            int(self.cfg.env.substeps),
        )
        self._truth = truth
        self._advance_sensors(truth, actuator)

        # The plant integrator already advances ``t_phase`` at 1 s/s, so the
        # phase machine is asked only to gate triggers and resolve transitions.
        touchdown = self.models.contact.landed(truth)
        events: PhaseEvents = self.phase.step(truth, triggers, 0.0, touchdown=touchdown)
        truth.legs = torch.where(
            events.deploy_legs, torch.ones_like(truth.legs), truth.legs
        )

        flags: TerminationFlags = self.termination.flags(truth, events, self.cfg)
        breakdown: RewardBreakdown = self.reward.breakdown(
            prev_state,
            truth,
            shielded,
            ref=self.reference_provider,
            events=events,
            cfg=self.cfg,
            success=flags.touchdown,
            crash=flags.crash,
            prev_action=prev_action,
        )

        self._set_wind_estimate(truth)
        nav = self.eskf.nav_state()
        obs = self.obs.build(truth, nav, events, action_vector, self.cfg)

        self._prev_state = truth
        self._prev_action = action_vector
        debug = {
            "intervened": shielded.intervened,
            "termination": flags.as_dict(),
            "reward": breakdown.as_dict(),
            "episode_params": self._params,
        }
        return StepResult(
            obs=obs,
            reward=breakdown.total,
            terminated=flags.terminated,
            truncated=flags.truncated,
            info={"truth": truth, "ekf": nav, "mode": truth.mode, "debug": debug},
        )

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _any_actuator_fault(params: dict[str, Tensor]) -> bool:
        """Whether any actuator fault parameter departs from neutral."""
        neutral = {
            "actuator_throttle_bias": 0.0,
            "actuator_throttle_scale": 1.0,
            "actuator_gimbal_bias_rad": 0.0,
            "actuator_gimbal_scale": 1.0,
            "actuator_fin_scale": 1.0,
        }
        for name, value in neutral.items():
            tensor = params.get(name)
            if tensor is not None and bool(tensor.ne(value).any()):
                return True
        return False

    def _apply_actuator_faults(self, actuator: ActuatorCommand) -> ActuatorCommand:
        """Apply per-environment throttle/gimbal/fin faults to a command."""
        if not self._actuator_faults_active:
            return actuator
        p = self._params
        throttle = (
            actuator.throttle * p["actuator_throttle_scale"]
            + p["actuator_throttle_bias"]
        ).clamp(0.0, 1.0)
        gimbal = (
            actuator.gimbal * p["actuator_gimbal_scale"]
            + p["actuator_gimbal_bias_rad"]
        )
        fin = actuator.fin * p["actuator_fin_scale"]
        return ActuatorCommand(throttle=throttle, gimbal=gimbal, fin=fin)

    def _positions(self, idx: Any) -> Tensor:
        """Normalise any batch-index form to a validated ``int64`` position tensor.

        Accepts a ``slice``, integer tensor / list / scalar, or a boolean mask
        of length ``N``.  Empty selections, out-of-range entries, negative
        indices and duplicates are rejected.
        """
        n = self._n
        if isinstance(idx, slice):
            pos = torch.arange(n, device=self.device)[idx]
        else:
            try:
                raw = torch.as_tensor(idx, device=self.device)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise TypeError(f"unsupported index type {type(idx).__name__}") from exc
            if raw.dtype == torch.bool:
                if raw.ndim != 1 or raw.shape[0] != n:
                    raise ValueError(
                        f"boolean index must have shape ({n},), got {tuple(raw.shape)}"
                    )
                pos = raw.nonzero(as_tuple=False).reshape(-1)
            elif raw.dtype.is_floating_point or raw.dtype.is_complex:
                raise TypeError("index must be integer or boolean")
            else:
                pos = raw.reshape(-1).to(torch.int64)
        if pos.numel() == 0:
            raise ValueError("index selects no environments")
        if bool((pos < 0).any()) or bool((pos >= n).any()):
            raise ValueError(f"index out of range for {n} environments")
        if pos.unique().numel() != pos.numel():
            raise ValueError("index must not contain duplicates")
        return pos

    def _reset_seeds(self, key: Any, pos: Tensor) -> Tensor:
        """Per-row seeds for a partial reset, following the sensor key conventions."""
        k = pos.numel()
        if key is None:
            if self._seeds is None:
                raise RuntimeError("no seeds available; call reset() first")
            return self._seeds[pos].to(device=self.device, dtype=torch.int64)
        if isinstance(key, torch.Generator):
            return torch.randint(
                0,
                2**31 - 1,
                (k,),
                generator=key,
                device=key.device,
                dtype=torch.int64,
            ).to(self.device)
        if isinstance(key, Tensor):
            flat = key.reshape(-1).to(device=self.device)
            if flat.numel() == 1:
                return int(flat.item()) + pos * ENV_SEED_STRIDE
            if flat.numel() == self._n:
                return flat[pos].to(torch.int64)
            if flat.numel() == k:
                return flat.to(torch.int64)
            raise ValueError(
                f"key must have 1, {k} or {self._n} entries, got {flat.numel()}"
            )
        return int(key) + pos * ENV_SEED_STRIDE

    def _update_sample_key(self, pos: Tensor, seeds: Tensor) -> None:
        """Point the reset rows at ``seeds`` for future sensor / wind sampling.

        The sample key is kept in the sensor convention (a scalar broadcasts,
        a tensor is per-row).  Converting it to a per-row tensor only when a
        partial reset happens leaves every untouched row's sampling unchanged.
        """
        key = self._sample_key
        n = self._n
        if isinstance(key, torch.Generator):
            # A stateful generator cannot be split per row; leave it alone.
            return
        if key is None:
            base = torch.full((n,), float(self.cfg.env.seed), device=self.device)
        elif isinstance(key, Tensor):
            flat = key.reshape(-1).to(device=self.device)
            if flat.numel() == 1:
                base = flat.expand(n).clone()
            elif flat.numel() == n:
                base = flat.clone()
            else:
                return
        else:
            base = torch.full((n,), float(key), device=self.device)
        base[pos] = seeds.to(device=self.device, dtype=base.dtype)
        self._sample_key = base

    @staticmethod
    def _scatter(full: Tensor, sub: Tensor, pos: Tensor) -> Tensor:
        """Write ``sub`` into the ``pos`` rows of ``full``, returning a new tensor."""
        return full.index_copy(0, pos, sub.to(device=full.device, dtype=full.dtype))

    @classmethod
    def _scatter_state(cls, full: TruthState, sub: TruthState, pos: Tensor) -> TruthState:
        """Write the ``pos`` rows of ``sub`` into ``full``, returning a new state."""
        return replace(
            full,
            **{
                f.name: cls._scatter(getattr(full, f.name), getattr(sub, f.name), pos)
                for f in fields(full)
            },
        )

    def _validate_action(self, action: Tensor) -> Tensor:
        """Coerce the action to the env device/dtype and check its contract."""
        if not torch.is_tensor(action):
            action = torch.as_tensor(action)
        action = action.to(device=self.device, dtype=self.dtype)
        if action.ndim != 2:
            raise ValueError(f"action must be 2-D (N, A), got shape {tuple(action.shape)}")
        n = self._truth.n
        if action.shape[0] != n:
            raise ValueError(f"action batch {action.shape[0]} does not match {n} environments")
        if action.shape[1] < ACTION_DIM:
            raise ValueError(
                f"action needs at least {ACTION_DIM} columns, got {action.shape[1]}"
            )
        if not torch.isfinite(action).all():
            raise ValueError("action must be finite")
        return action

    def _advance_sensors(self, truth: Any, actuator: ActuatorCommand) -> None:
        """Sample the sensors at their rates and fuse them into the ESKF."""
        dt = float(self.cfg.env.policy_dt)
        imu = self.imu.sample(truth, self._sample_key)
        self.eskf.predict(imu, actuator, dt)

        for name, period, model in (
            ("gps", _GPS_PERIOD, self.gps),
            ("baro", _BARO_PERIOD, self.baro),
            ("altimeter", _ALTIMETER_PERIOD, self.altimeter),
        ):
            acc = self._aid_acc[name] + dt
            due = acc + 1e-9 >= period
            self._aid_acc[name] = torch.where(due, acc - period, acc)
            if not bool(due.any()):
                continue
            # Only due rows consume sensor noise; the rest keep their counter so
            # a partial reset cannot disturb their future measurements.
            reading = model.sample(truth, self._sample_key, mask=due)
            self.eskf.update(reading, mask=None if bool(due.all()) else due)

    def _set_wind_estimate(self, truth: Any) -> None:
        """Sample the wind field at the current state and store it on the ESKF."""
        altitude = (-truth.p[:, 2]).clamp_min(0.0)
        wind = self.models.wind.sample(truth.t, altitude, self._sample_key)
        self.eskf.set_wind(wind)

    # -- accessors ---------------------------------------------------------

    @property
    def n(self) -> int:
        """Batch size bound by the last :meth:`reset` (0 before it)."""
        return self._n

    @property
    def truth(self) -> Any:
        """Current plant truth state (``None`` before :meth:`reset`)."""
        return self._truth


def make_env(cfg: Any = None, **kwargs: Any) -> BoosterEnv:
    """Build a :class:`BoosterEnv`; ``kwargs`` are forwarded to the constructor."""
    return BoosterEnv(cfg, **kwargs)
