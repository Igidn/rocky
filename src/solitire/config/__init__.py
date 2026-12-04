"""Configuration package.

Re-exports the schema dataclasses and loader so that
``from solitire.config import EnvConfig, load_config`` keeps working after the
old ``solitire/config.py`` module became a package.
"""

from __future__ import annotations

from .loader import default_config_dir, load_config, validate_config
from .schema import (
    AeroConfig,
    AppConfig,
    AtmosphereConfig,
    BodyAeroConfig,
    CdPoint,
    ContactConfig,
    DispersionConfig,
    EnvConfig,
    GridFinConfig,
    GridFinPoint,
    MassPoint,
    NormalizationStats,
    ObsConfig,
    PhaseWindow,
    RewardConfig,
    RewardWeights,
    TerminationConfig,
    ThrustPoint,
    VehicleConfig,
    WindConfig,
)

__all__ = [
    "AppConfig",
    "AeroConfig",
    "AtmosphereConfig",
    "BodyAeroConfig",
    "CdPoint",
    "ContactConfig",
    "DispersionConfig",
    "EnvConfig",
    "GridFinConfig",
    "GridFinPoint",
    "MassPoint",
    "NormalizationStats",
    "ObsConfig",
    "PhaseWindow",
    "RewardConfig",
    "RewardWeights",
    "TerminationConfig",
    "ThrustPoint",
    "VehicleConfig",
    "WindConfig",
    "default_config_dir",
    "load_config",
    "validate_config",
]
