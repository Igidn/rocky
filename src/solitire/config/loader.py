from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .schema import (
    KNOWN_PREDICATES,
    AeroConfig,
    AppConfig,
    EnvConfig,
    RewardConfig,
    TrainConfig,
    VehicleConfig,
    build,
)

__all__ = ["load_config", "validate_config", "default_config_dir"]

_CONFIG_DIR_ENV = "SOLITIRE_CONFIG_DIR"


def default_config_dir() -> Path:
    """Locate the ``configs/`` directory.

    Resolution order: ``$SOLITIRE_CONFIG_DIR``, then the repository checkout
    containing this package, then ``./configs`` relative to the CWD.
    """
    override = os.environ.get(_CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser()

    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "configs"
        if candidate.is_dir():
            return candidate

    return Path.cwd() / "configs"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain an object at the top level")
    return data


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    config_dir: str | Path | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load and assemble the full application configuration.

    Parameters
    ----------
    config_dir:
        Directory holding ``vehicle.json``, ``aero.json``, ``env.json``,
        ``reward.json`` and ``train.json``.  Defaults to
        :func:`default_config_dir`.
    overrides:
        Optional nested mapping merged over the raw file contents before the
        dataclasses are built.  Useful for tests and sweeps.
    """
    directory = Path(config_dir) if config_dir is not None else default_config_dir()
    overrides = overrides or {}

    raw_vehicle = _merge(_read_json(directory / "vehicle.json"), overrides.get("vehicle", {}))
    raw_aero = _merge(_read_json(directory / "aero.json"), overrides.get("aero", {}))
    raw_env = _merge(_read_json(directory / "env.json"), overrides.get("env", {}))
    raw_reward = _merge(_read_json(directory / "reward.json"), overrides.get("reward", {}))
    raw_train = _merge(_read_json(directory / "train.json"), overrides.get("train", {}))

    cfg = AppConfig(
        vehicle=build(VehicleConfig, raw_vehicle),
        aero=build(AeroConfig, raw_aero),
        env=build(EnvConfig, raw_env),
        reward=build(RewardConfig, raw_reward),
        train=build(TrainConfig, raw_train),
    )
    return validate_config(cfg)


def validate_config(cfg: AppConfig) -> AppConfig:
    errors: list[str] = []

    env = cfg.env
    if env.n_envs < 1:
        errors.append("env.n_envs must be >= 1")
    if env.dt <= 0.0:
        errors.append("env.dt must be > 0")
    if env.policy_dt <= 0.0:
        errors.append("env.policy_dt must be > 0")
    if env.policy_dt < env.dt:
        errors.append("env.policy_dt must be >= env.dt")
    if env.substeps < 1:
        errors.append("env.substeps must be >= 1")
    if env.max_episode_time_s <= 0.0:
        errors.append("env.max_episode_time_s must be > 0")
    if env.obs.dim < 1:
        errors.append("env.obs.dim must be >= 1")
    if env.obs.norm.mean and env.obs.norm.std:
        if len(env.obs.norm.mean) != len(env.obs.norm.std):
            errors.append("env.obs.norm mean/std length mismatch")
        if any(s <= 0.0 for s in env.obs.norm.std):
            errors.append("env.obs.norm.std entries must be > 0")
    for window in env.legal_windows:
        if window.max_time_s < window.min_time_s:
            errors.append(f"legal window for mode {window.mode} has max < min")
        if window.predicate is not None and window.predicate not in KNOWN_PREDICATES:
            errors.append(
                f"legal window for mode {window.mode} has unknown predicate "
                f"{window.predicate!r}; expected one of {sorted(KNOWN_PREDICATES)}"
            )

    term = env.termination
    if term.max_tilt_deg <= 0.0:
        errors.append("env.termination.max_tilt_deg must be > 0")
    if term.max_episode_time_s <= 0.0:
        errors.append("env.termination.max_episode_time_s must be > 0")

    reward = cfg.reward
    for name in (
        "position",
        "velocity",
        "attitude",
        "rate",
        "throttle",
        "action_rate",
    ):
        if getattr(reward.weights, name) < 0.0:
            errors.append(f"reward.weights.{name} must be >= 0")
    if reward.crash_penalty < 0.0:
        errors.append("reward.crash_penalty must be >= 0")
    if not 0.0 <= reward.discount <= 1.0:
        errors.append("reward.discount must be in [0, 1]")
    for mode, weights in reward.mode_weights.items():
        for name in (
            "position",
            "velocity",
            "attitude",
            "rate",
            "throttle",
            "action_rate",
        ):
            if getattr(weights, name) < 0.0:
                errors.append(f"reward.mode_weights[{mode}].{name} must be >= 0")

    vehicle = cfg.vehicle
    vehicle_populated = any(
        (
            vehicle.dry_mass_kg,
            vehicle.propellant_mass_kg,
            vehicle.thrust_sl_n,
            vehicle.thrust_vac_n,
        )
    )
    if vehicle_populated:
        if vehicle.dry_mass_kg < 0.0:
            errors.append("vehicle.dry_mass_kg must be >= 0")
        if vehicle.propellant_mass_kg < 0.0:
            errors.append("vehicle.propellant_mass_kg must be >= 0")
        if vehicle.thrust_sl_n < 0.0 or vehicle.thrust_vac_n < 0.0:
            errors.append("vehicle thrust values must be >= 0")
        if not 0.0 <= vehicle.min_throttle < vehicle.max_throttle <= 1.0:
            errors.append("vehicle throttle bounds must satisfy 0 <= min < max <= 1")
        if vehicle.mass_table:
            fractions = [p.propellant_fraction for p in vehicle.mass_table]
            if any(not 0.0 <= f <= 1.0 for f in fractions):
                errors.append("vehicle.mass_table propellant_fraction must be in [0, 1]")

    aero = cfg.aero
    if aero.atmosphere.sea_level_pressure_pa <= 0.0:
        errors.append("aero.atmosphere.sea_level_pressure_pa must be > 0")
    if aero.atmosphere.sea_level_temp_k <= 0.0:
        errors.append("aero.atmosphere.sea_level_temp_k must be > 0")
    if aero.body.reference_area_m2 < 0.0:
        errors.append("aero.body.reference_area_m2 must be >= 0")

    contact = env.contact
    if contact.num_legs < 0:
        errors.append("env.contact.num_legs must be >= 0")
    if contact.stiffness_n_m < 0.0:
        errors.append("env.contact.stiffness_n_m must be >= 0")
    if contact.bottomout_stiffness_n_m < 0.0:
        errors.append("env.contact.bottomout_stiffness_n_m must be >= 0")
    if contact.damping_n_s_m < 0.0:
        errors.append("env.contact.damping_n_s_m must be >= 0")
    if contact.friction_mu < 0.0:
        errors.append("env.contact.friction_mu must be >= 0")
    if contact.crush_stroke_m < 0.0:
        errors.append("env.contact.crush_stroke_m must be >= 0")
    if contact.deck_period_s <= 0.0:
        errors.append("env.contact.deck_period_s must be > 0")

    train = cfg.train
    policy = train.policy
    if policy.context_window < 1:
        errors.append("train.policy.context_window must be >= 1")
    if policy.hidden_size <= 0:
        errors.append("train.policy.hidden_size must be > 0")
    if policy.num_layers < 1:
        errors.append("train.policy.num_layers must be >= 1")
    if policy.trigger_hz < 1.0:
        errors.append("train.policy.trigger_hz must be >= 1")

    ppo = train.ppo
    if ppo.learning_rate <= 0.0:
        errors.append("train.ppo.learning_rate must be > 0")
    if ppo.learning_rate_end <= 0.0:
        errors.append("train.ppo.learning_rate_end must be > 0")
    if ppo.clip < 0.0:
        errors.append("train.ppo.clip must be >= 0")
    if not 0.0 <= ppo.gamma <= 1.0:
        errors.append("train.ppo.gamma must be in [0, 1]")
    if not 0.0 <= ppo.gae_lambda <= 1.0:
        errors.append("train.ppo.gae_lambda must be in [0, 1]")
    if ppo.epochs < 1:
        errors.append("train.ppo.epochs must be >= 1")
    if ppo.minibatch_size < 1:
        errors.append("train.ppo.minibatch_size must be >= 1")
    if ppo.rollout_steps < 1:
        errors.append("train.ppo.rollout_steps must be >= 1")

    bc = train.bc
    if bc.learning_rate <= 0.0:
        errors.append("train.bc.learning_rate must be > 0")
    if bc.epochs < 1:
        errors.append("train.bc.epochs must be >= 1")
    if bc.batch_size < 1:
        errors.append("train.bc.batch_size must be >= 1")

    distill = train.distill
    if distill.learning_rate <= 0.0:
        errors.append("train.distill.learning_rate must be > 0")
    if distill.epochs < 1:
        errors.append("train.distill.epochs must be >= 1")
    if distill.batch_size < 1:
        errors.append("train.distill.batch_size must be >= 1")

    curriculum = train.curriculum
    if not 0.0 <= curriculum.success_threshold <= 1.0:
        errors.append("train.curriculum.success_threshold must be in [0, 1]")
    if curriculum.eval_episodes < 1:
        errors.append("train.curriculum.eval_episodes must be >= 1")

    if train.eval.episodes < 1:
        errors.append("train.eval.episodes must be >= 1")

    render = train.render
    if render.fps <= 0:
        errors.append("train.render.fps must be > 0")
    if not render.resolution or any(r <= 0 for r in render.resolution):
        errors.append("train.render.resolution entries must be > 0")

    if errors:
        raise ValueError("invalid configuration:\n  - " + "\n  - ".join(errors))
    return cfg
