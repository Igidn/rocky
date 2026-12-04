from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor

from ..config import load_config
from ..control.inner_loop import ActuatorCommand, InnerLoop
from ..control.shield import Shield, ShieldedAction
from ..nav.eskf import ESKF, ESKFConfig
from ..plant.dynamics import PlantModels
from ..plant.integrator import integrate_substeps
from ..sensors.altimeter import AltimeterConfig, AltimeterModel
from ..sensors.baro import BaroConfig, BaroModel
from ..sensors.gps import GPSConfig, GPSModel
from ..sensors.imu import IMUConfig, IMUModel
from .dispersions import DispersionSampler, EpisodeInit
from .obs import ObservationBuilder
from .phase import PhaseEvents, PhaseMachine
from .reward import RewardBreakdown, RewardModel
from .termination import TerminationChecker, TerminationFlags
from .types import Obs, StepResult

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
        self._truth: Any = None
        self._prev_state: Any = None
        self._prev_action: Tensor | None = None
        self._params: dict[str, Tensor] = {}
        self._aid_acc = {"gps": 0.0, "baro": 0.0, "altimeter": 0.0}

    # -- lifecycle ---------------------------------------------------------

    @torch.no_grad()
    def reset(self, key: Any = None) -> Obs:
        """Start a fresh batch of episodes and return the initial observation.

        ``key`` is a seed (``int`` / tensor / generator); ``None`` uses
        ``cfg.env.seed``.  Every stochastic component is keyed from it, so an
        identical key reproduces an identical episode batch.
        """
        cfg = self.cfg
        n = int(cfg.env.n_envs)
        self._n = n
        self._key = int(cfg.env.seed) if key is None else key

        init: EpisodeInit = self.sampler.reset(n, self._key, cfg)
        truth = init.truth
        self._truth = truth
        self._prev_state = truth
        self._params = init.params

        self.imu.reset(n, device=self.device, dtype=self.dtype)
        self.gps.reset(n, device=self.device, dtype=self.dtype)
        self.baro.reset(n, device=self.device, dtype=self.dtype)
        self.altimeter.reset(n, device=self.device, dtype=self.dtype)
        self.eskf.reset(state=truth, device=self.device, dtype=self.dtype)
        self.shield.reset()
        self.reward.reset()
        self.phase.reset(n, cfg.env)

        self._aid_acc = {"gps": 0.0, "baro": 0.0, "altimeter": 0.0}
        self._prev_action = torch.zeros(
            (n, ACTION_DIM), device=truth.p.device, dtype=truth.p.dtype
        )

        # Prime the IMU so the first step can finite-difference against reset.
        self.imu.sample(truth, self._key)
        self._set_wind_estimate(truth)
        return self.obs.build(
            truth, self.eskf.nav_state(), None, self._prev_action, cfg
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
        imu = self.imu.sample(truth, self._key)
        self.eskf.predict(imu, actuator, dt)

        for name, period, model in (
            ("gps", _GPS_PERIOD, self.gps),
            ("baro", _BARO_PERIOD, self.baro),
            ("altimeter", _ALTIMETER_PERIOD, self.altimeter),
        ):
            self._aid_acc[name] += dt
            if self._aid_acc[name] + 1e-9 >= period:
                self._aid_acc[name] -= period
                self.eskf.update(model.sample(truth, self._key))

    def _set_wind_estimate(self, truth: Any) -> None:
        """Sample the wind field at the current state and store it on the ESKF."""
        altitude = (-truth.p[:, 2]).clamp_min(0.0)
        wind = self.models.wind.sample(truth.t, altitude, self._key)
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
