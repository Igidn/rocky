"""Rollout logging, research HUD overlays and Monte Carlo grids."""

from __future__ import annotations

from .hud import HudPanel, compose_hud_video, draw_hud, monte_carlo_grid
from .log import (
    FrameRecord,
    RolloutLogger,
    decimate,
    load_rollout,
    to_mcap,
    to_parquet,
    to_rrd,
)

__all__ = [
    "FrameRecord",
    "HudPanel",
    "RolloutLogger",
    "compose_hud_video",
    "decimate",
    "draw_hud",
    "load_rollout",
    "monte_carlo_grid",
    "to_mcap",
    "to_parquet",
    "to_rrd",
]
