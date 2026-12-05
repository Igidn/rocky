"""Research HUD overlays and Monte Carlo episode grids.

Every drawing routine renders through matplotlib's Agg canvas, so nothing here
needs a display.  :func:`draw_hud` and :func:`monte_carlo_grid` return RGB
arrays, while :func:`compose_hud_video` writes video, GIF or PNG frames.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from ..env.phase import Mode
from .log import FrameRecord

__all__ = ["HudPanel", "compose_hud_video", "draw_hud", "monte_carlo_grid"]


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

_BG = "#0b0f14"
_CELL = "#111820"
_GRID = "#1f2933"
_FG = "#e6edf3"
_MUTED = "#8b949e"
_ACCENT = "#4cc9f0"
_OK = "#06d6a0"
_WARN = "#f4a261"
_ALERT = "#ef476f"

_FONT = "monospace"


class HudPanel(StrEnum):
    """One block of the research HUD."""

    ALTITUDE = "altitude"
    VELOCITY = "velocity"
    THROTTLE = "throttle"
    ATTITUDE = "attitude"
    FUEL = "fuel"
    PHASE = "phase"
    ESTIMATE_ERROR = "estimate_error"
    SHIELD = "shield"


#: Panels drawn by :func:`draw_hud` when no explicit selection is given.
DEFAULT_PANELS: tuple[HudPanel, ...] = (
    HudPanel.ALTITUDE,
    HudPanel.VELOCITY,
    HudPanel.THROTTLE,
    HudPanel.ATTITUDE,
    HudPanel.FUEL,
    HudPanel.ESTIMATE_ERROR,
    HudPanel.SHIELD,
    HudPanel.PHASE,
)


@dataclass(frozen=True)
class _PanelValue:
    """Formatted content of a single HUD row."""

    label: str
    text: str
    color: str = _FG
    fraction: float | None = None


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _as_float(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else default
    return default


def _vec(mapping: Any, key: str) -> list[float] | None:
    if not isinstance(mapping, dict):
        return None
    value = mapping.get(key)
    if not isinstance(value, (list, tuple)) or not value:
        return None
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError):
        return None


def _norm(values: Sequence[float] | None) -> float | None:
    if not values:
        return None
    return math.sqrt(sum(float(v) * float(v) for v in values))


def _altitude(frame: FrameRecord) -> float | None:
    env = frame.env if isinstance(frame.env, dict) else {}
    alt = _as_float(env.get("alt"))
    if alt is not None:
        return alt
    position = _vec(frame.truth, "p") or _vec(frame.est, "p")
    if position is not None and len(position) >= 3:
        return -position[2]
    return None


def _speed(frame: FrameRecord) -> float | None:
    env = frame.env if isinstance(frame.env, dict) else {}
    speed = _as_float(env.get("speed"))
    if speed is not None:
        return speed
    speed = _norm(_vec(frame.truth, "v"))
    if speed is None:
        speed = _norm(_vec(frame.est, "v"))
    return speed


def _vertical_speed(frame: FrameRecord) -> float | None:
    env = frame.env if isinstance(frame.env, dict) else {}
    vertical = _as_float(env.get("vert_speed"))
    if vertical is not None:
        return vertical
    velocity = _vec(frame.truth, "v")
    if velocity is not None and len(velocity) >= 3:
        return -velocity[2]
    return None


def _quat_angle(first: Sequence[float] | None, second: Sequence[float] | None) -> float | None:
    """Angle in degrees between two scalar-first quaternions."""
    if not first or not second or len(first) != 4 or len(second) != 4:
        return None
    norm_a = math.sqrt(sum(float(v) ** 2 for v in first))
    norm_b = math.sqrt(sum(float(v) ** 2 for v in second))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return None
    dot = abs(
        sum(float(a) * float(b) for a, b in zip(first, second, strict=True)) / (norm_a * norm_b)
    )
    return math.degrees(2.0 * math.acos(_clamp(dot)))


def _mode_names() -> list[str]:
    return [mode.name.lower() for mode in Mode]


def _mode_index(frame: FrameRecord) -> int:
    names = _mode_names()
    try:
        return names.index(str(frame.mode).lower())
    except ValueError:
        return 0


def _throttle(frame: FrameRecord) -> float | None:
    for mapping in (frame.cmd, frame.truth, frame.env):
        if isinstance(mapping, dict):
            value = _as_float(mapping.get("throttle"))
            if value is not None:
                return value
    return None


def _shield_flags(frame: FrameRecord) -> list[str]:
    flags: list[str] = []
    if frame.shield_active:
        flags.append("shield")
    env = frame.env if isinstance(frame.env, dict) else {}
    debug = env.get("debug")
    if isinstance(debug, dict):
        for key, value in debug.items():
            if isinstance(value, bool) and value and key not in flags:
                flags.append(str(key))
    return flags


def _panel_values(frame: FrameRecord) -> dict[HudPanel, _PanelValue]:
    truth = frame.truth if isinstance(frame.truth, dict) else {}
    est = frame.est if isinstance(frame.est, dict) else {}

    altitude = _altitude(frame)
    speed = _speed(frame)
    vertical = _vertical_speed(frame)
    throttle = _throttle(frame)
    attitude = _quat_angle(_vec(truth, "q"), _vec(est, "q"))

    error_p = None
    truth_p, est_p = _vec(truth, "p"), _vec(est, "p")
    if truth_p is not None and est_p is not None and len(truth_p) == len(est_p):
        error_p = _norm([a - b for a, b in zip(truth_p, est_p, strict=True)])
    error_v = None
    truth_v, est_v = _vec(truth, "v"), _vec(est, "v")
    if truth_v is not None and est_v is not None and len(truth_v) == len(est_v):
        error_v = _norm([a - b for a, b in zip(truth_v, est_v, strict=True)])

    propellant = _as_float(truth.get("m_prop"))
    mass = _as_float(truth.get("m"))
    if mass is None:
        mass = _as_float(frame.env.get("mass")) if isinstance(frame.env, dict) else None
    if propellant is not None:
        fuel = _PanelValue("FUEL", f"{propellant:,.1f} kg prop")
    elif mass is not None:
        fuel = _PanelValue("MASS", f"{mass:,.1f} kg")
    else:
        fuel = _PanelValue("FUEL", "--")

    if attitude is None:
        attitude_value = _PanelValue("ATT ERR", "--", _MUTED)
    else:
        color = _OK if attitude < 5.0 else _WARN if attitude < 15.0 else _ALERT
        attitude_value = _PanelValue(
            "ATT ERR", f"{attitude:.1f} deg", color, _clamp(attitude / 30.0)
        )

    if error_p is None and error_v is None:
        estimate = _PanelValue("EST ERR", "--", _MUTED)
    else:
        parts = []
        if error_p is not None:
            parts.append(f"p {error_p:,.1f} m")
        if error_v is not None:
            parts.append(f"v {error_v:.1f} m/s")
        color = _WARN if (error_p or 0.0) > 50.0 else _FG
        estimate = _PanelValue("EST ERR", "  ".join(parts), color)

    flags = _shield_flags(frame)
    if frame.shield_active:
        shield = _PanelValue("SHIELD", "ACTIVE", _ALERT)
    elif flags:
        shield = _PanelValue("SHIELD", ", ".join(flags), _WARN)
    else:
        shield = _PanelValue("SHIELD", "clear", _OK)

    velocity_text = "--" if speed is None else f"{speed:,.1f} m/s"
    if vertical is not None:
        velocity_text += f"  ({vertical:+.1f})"

    return {
        HudPanel.ALTITUDE: _PanelValue(
            "ALT", "--" if altitude is None else f"{altitude:,.0f} m"
        ),
        HudPanel.VELOCITY: _PanelValue("VEL", velocity_text),
        HudPanel.THROTTLE: _PanelValue(
            "THR",
            "--" if throttle is None else f"{100.0 * _clamp(throttle):.0f} %",
            _ACCENT,
            None if throttle is None else _clamp(throttle),
        ),
        HudPanel.ATTITUDE: attitude_value,
        HudPanel.FUEL: fuel,
        HudPanel.ESTIMATE_ERROR: estimate,
        HudPanel.SHIELD: shield,
        HudPanel.PHASE: _PanelValue("PHASE", _mode_names()[_mode_index(frame)]),
    }


# ---------------------------------------------------------------------------
# Figure plumbing
# ---------------------------------------------------------------------------


def _new_figure(size: tuple[int, int], dpi: int, facecolor: str):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"figure size must be positive, got {size!r}")
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")
    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=facecolor)
    FigureCanvasAgg(figure)
    return figure


def _full_axes(figure):
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    axes.set_axis_off()
    return axes


def _ensure_canvas(figure) -> None:
    if not hasattr(figure.canvas, "buffer_rgba"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        FigureCanvasAgg(figure)


def _to_rgb(figure) -> np.ndarray:
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------


def _bar(axes, y: float, fraction: float, color: str) -> None:
    from matplotlib.patches import Rectangle

    fraction = _clamp(fraction)
    axes.add_patch(
        Rectangle((0.05, y), 0.90, 0.014, facecolor=_GRID, edgecolor="none")
    )
    if fraction > 0.0:
        axes.add_patch(
            Rectangle((0.05, y), 0.90 * fraction, 0.014, facecolor=color, edgecolor="none")
        )


def _draw_phase_timeline(axes, frame: FrameRecord, bottom: float = 0.06) -> None:
    from matplotlib.patches import Rectangle

    modes = list(Mode)
    current = _mode_index(frame)
    x0, x1 = 0.05, 0.95
    height = 0.07
    width = (x1 - x0) / len(modes)
    for index, _mode in enumerate(modes):
        color = _ACCENT if index == current else _GRID
        axes.add_patch(
            Rectangle(
                (x0 + index * width, bottom),
                width - 0.004,
                height,
                facecolor=color,
                edgecolor="none",
            )
        )
        axes.text(
            x0 + (index + 0.5) * width,
            bottom - 0.012,
            modes[index].name[:4].lower(),
            ha="center",
            va="top",
            fontsize=5,
            color=_MUTED,
            family=_FONT,
        )
    axes.text(
        0.05,
        bottom + height + 0.012,
        f"PHASE  {modes[current].name.lower()}",
        ha="left",
        va="bottom",
        fontsize=8,
        color=_FG,
        family=_FONT,
    )


def _draw_hud(axes, frame: FrameRecord, panels: Sequence[HudPanel]) -> None:
    values = _panel_values(frame)
    axes.set_facecolor(_BG)

    axes.text(
        0.05, 0.945, "SOLITIRE  RESEARCH HUD",
        ha="left", va="center", fontsize=10, color=_ACCENT, family=_FONT, weight="bold",
    )
    axes.text(
        0.95, 0.945, f"t = {frame.t:8.2f} s",
        ha="right", va="center", fontsize=9, color=_MUTED, family=_FONT,
    )
    axes.plot([0.05, 0.95], [0.905, 0.905], color=_GRID, lw=1.0)

    rows = [panel for panel in panels if panel is not HudPanel.PHASE]
    show_phase = HudPanel.PHASE in panels
    top = 0.84
    bottom = 0.20 if show_phase else 0.06
    step = (top - bottom) / max(1, len(rows))

    for index, panel in enumerate(rows):
        value = values[panel]
        y = top - index * step
        axes.text(
            0.05, y, value.label,
            ha="left", va="center", fontsize=8, color=_MUTED, family=_FONT,
        )
        axes.text(
            0.95, y, value.text,
            ha="right", va="center", fontsize=9, color=value.color, family=_FONT,
        )
        if value.fraction is not None:
            _bar(axes, y - 0.34 * step, value.fraction, value.color)

    if show_phase:
        _draw_phase_timeline(axes, frame)


def draw_hud(
    frame: FrameRecord,
    *,
    panels: Sequence[HudPanel] | None = None,
    size: tuple[int, int] = (640, 360),
    dpi: int = 100,
    ax=None,
) -> np.ndarray:
    """Draw the research HUD for one frame and return an RGB array.

    When ``ax`` is given the HUD is drawn onto that axes and the RGB array of
    its figure is returned; otherwise a fresh Agg figure of ``size`` (pixels)
    at ``dpi`` is created and closed after rendering.  ``panels`` selects and
    orders the displayed blocks, defaulting to :data:`DEFAULT_PANELS`.
    """
    selected = tuple(panels) if panels is not None else DEFAULT_PANELS
    if ax is None:
        figure = _new_figure(size, dpi, _BG)
        axes = _full_axes(figure)
        owns_figure = True
    else:
        axes = ax
        figure = axes.figure
        _ensure_canvas(figure)
        owns_figure = False

    _draw_hud(axes, frame, selected)
    rgb = _to_rgb(figure)
    if owns_figure:
        figure.clf()
    return rgb


# ---------------------------------------------------------------------------
# Monte Carlo grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Episode:
    records: tuple[FrameRecord, ...]
    label: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


def _normalise_episodes(episodes: Sequence[Any]) -> list[_Episode]:
    items = list(episodes)
    if items and isinstance(items[0], FrameRecord):
        items = [items]

    normalised: list[_Episode] = []
    for item in items:
        if isinstance(item, _Episode):
            normalised.append(item)
        elif isinstance(item, dict):
            records = item.get("records", item.get("frames"))
            if records is None:
                raise ValueError("an episode mapping needs a 'records' or 'frames' key")
            normalised.append(
                _Episode(
                    tuple(records),
                    label=item.get("label"),
                    metrics=dict(item.get("metrics") or {}),
                )
            )
        else:
            normalised.append(_Episode(tuple(item)))

    for episode in normalised:
        if not episode.records:
            raise ValueError("each episode needs at least one frame")
    return normalised


def _episode_stats(episode: _Episode) -> dict[str, Any]:
    records = episode.records
    first, last = records[0], records[-1]
    altitudes = [alt for alt in (_altitude(r) for r in records) if alt is not None]
    speeds = [speed for speed in (_speed(r) for r in records) if speed is not None]
    shield = sum(1 for record in records if record.shield_active) / len(records)

    dynamic_pressure = []
    for record in records:
        if isinstance(record.env, dict):
            value = _as_float(record.env.get("q_dyn"))
            if value is not None:
                dynamic_pressure.append(value)

    prop_first = _as_float(first.truth.get("m_prop")) if isinstance(first.truth, dict) else None
    prop_last = _as_float(last.truth.get("m_prop")) if isinstance(last.truth, dict) else None
    fuel_used = prop_first - prop_last if prop_first is not None and prop_last is not None else None

    stats: dict[str, Any] = {
        "mode": last.mode,
        "alt": altitudes[-1] if altitudes else None,
        "max_alt": max(altitudes) if altitudes else None,
        "speed": speeds[-1] if speeds else None,
        "max_speed": max(speeds) if speeds else None,
        "shield": shield,
        "q_max": max(dynamic_pressure) if dynamic_pressure else None,
        "fuel": fuel_used,
        "duration": last.t - first.t,
    }
    stats.update(episode.metrics)
    return stats


def _format_metric(label: str, value: Any, unit: str = "") -> str:
    if value is None:
        return f"{label}: --"
    if isinstance(value, bool):
        return f"{label}: {'yes' if value else 'no'}"
    if isinstance(value, (int, float)):
        return f"{label}: {float(value):,.1f}{unit}"
    return f"{label}: {value}"


def _draw_episode_cell(axes, episode: _Episode, index: int) -> None:
    from matplotlib.patches import Rectangle

    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 1.0)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.set_facecolor(_CELL)
    for spine in axes.spines.values():
        spine.set_color(_GRID)
        spine.set_linewidth(0.8)

    stats = _episode_stats(episode)
    name = episode.label or f"EP {index + 1:02d}"
    axes.text(
        0.06, 0.93, str(name).upper(),
        ha="left", va="center", fontsize=9, color=_ACCENT, family=_FONT, weight="bold",
    )
    axes.text(
        0.94, 0.93, str(stats["mode"]),
        ha="right", va="center", fontsize=7, color=_MUTED, family=_FONT,
    )

    lines = [
        _format_metric("alt", stats["alt"], " m"),
        _format_metric("td v", stats["speed"], " m/s"),
        _format_metric("v max", stats["max_speed"], " m/s"),
        _format_metric("q max", stats["q_max"], " Pa"),
        _format_metric(
            "shield",
            100.0 * stats["shield"] if stats["shield"] is not None else None,
            " %",
        ),
        _format_metric("fuel", stats["fuel"], " kg"),
        _format_metric("dt", stats["duration"], " s"),
    ]
    for row, line in enumerate(lines):
        axes.text(
            0.06, 0.81 - 0.072 * row, line,
            ha="left", va="center", fontsize=7, color=_FG, family=_FONT,
        )

    altitudes = [_altitude(record) for record in episode.records]
    times = [record.t for record in episode.records]
    pairs = [(t, a) for t, a in zip(times, altitudes, strict=True) if a is not None]
    if len(pairs) >= 2:
        inset = axes.inset_axes((0.08, 0.06, 0.86, 0.22))
        xs = [pair[0] for pair in pairs]
        ys = [pair[1] for pair in pairs]
        inset.plot(xs, ys, color=_ACCENT, lw=1.0)
        inset.fill_between(xs, ys, min(ys), color=_ACCENT, alpha=0.15)
        inset.set_facecolor("none")
        inset.tick_params(labelsize=4, colors=_MUTED, length=0)
        for spine in inset.spines.values():
            spine.set_color(_GRID)
            spine.set_linewidth(0.5)
    else:
        axes.add_patch(
            Rectangle((0.08, 0.06), 0.86, 0.22, fill=False, edgecolor=_GRID, lw=0.5)
        )
        axes.text(
            0.51, 0.17, "no altitude trace",
            ha="center", va="center", fontsize=6, color=_MUTED, family=_FONT,
        )


def monte_carlo_grid(
    episodes: Sequence[Any],
    *,
    title: str | None = None,
    size: tuple[int, int] = (1200, 1200),
    dpi: int = 100,
) -> np.ndarray:
    """Render up to nine episodes as a 3x3 grid of panels and return RGB.

    ``episodes`` accepts a sequence of :class:`FrameRecord` episodes, mappings
    with ``records`` (or ``frames``), an optional ``label`` and optional
    ``metrics`` overrides, or a single episode (a flat sequence of records).
    Extra episodes past the ninth are ignored so the grid stays 3x3.
    """
    normalised = _normalise_episodes(episodes)
    if not normalised:
        raise ValueError("monte_carlo_grid needs at least one episode")
    normalised = normalised[:9]

    figure = _new_figure(size, dpi, _BG)
    left, right = 0.045, 0.955
    bottom, top = 0.045, 0.915 if title else 0.955
    gap = 0.02
    cell_w = (right - left - 2 * gap) / 3
    cell_h = (top - bottom - 2 * gap) / 3

    if title:
        figure.text(
            0.5, 0.965, title,
            ha="center", va="center", fontsize=13, color=_FG, family=_FONT, weight="bold",
        )

    for index in range(9):
        row, column = divmod(index, 3)
        x = left + column * (cell_w + gap)
        y = top - (row + 1) * cell_h - row * gap
        axes = figure.add_axes((x, y, cell_w, cell_h))
        if index < len(normalised):
            _draw_episode_cell(axes, normalised[index], index)
        else:
            axes.set_xlim(0.0, 1.0)
            axes.set_ylim(0.0, 1.0)
            axes.set_xticks([])
            axes.set_yticks([])
            axes.set_facecolor(_BG)
            for spine in axes.spines.values():
                spine.set_color(_GRID)
            axes.text(
                0.5, 0.5, "no episode",
                ha="center", va="center", fontsize=8, color=_MUTED, family=_FONT,
            )

    rgb = _to_rgb(figure)
    figure.clf()
    return rgb


# ---------------------------------------------------------------------------
# Video composition
# ---------------------------------------------------------------------------


def _as_rgb(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"expected an (H, W, 3) image, got shape {array.shape}")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        array = np.clip(array, 0.0, 1.0) * 255.0
    return np.ascontiguousarray(array, dtype=np.uint8)


def _resize(array: np.ndarray, height: int, width: int) -> np.ndarray:
    if array.shape[0] == height and array.shape[1] == width:
        return array
    rows = np.linspace(0, array.shape[0] - 1, height).round().astype(int)
    columns = np.linspace(0, array.shape[1] - 1, width).round().astype(int)
    return array[np.ix_(rows, columns)]


def _compose_frame(frame: np.ndarray, hud: np.ndarray) -> np.ndarray:
    height = frame.shape[0]
    hud = _resize(hud, height, max(1, frame.shape[1] // 3))
    if hud.shape[1] > frame.shape[1]:
        hud = hud[:, : frame.shape[1]]
    if hud.shape[1] == frame.shape[1]:
        return hud
    return np.concatenate([frame[:, : frame.shape[1] - hud.shape[1]], hud], axis=1)


def _write_png(array: np.ndarray, path: Path) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required to write PNG frames. "
            "Install it with `pip install pillow`."
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def _write_frames(frames: Sequence[np.ndarray], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames):
        path = directory / f"frame_{index:05d}.png"
        _write_png(frame, path)
        paths.append(path)
    return paths


def _ffmpeg_error() -> str:
    return (
        "ffmpeg was not found on PATH, so the HUD video cannot be encoded. "
        "Install ffmpeg (e.g. `brew install ffmpeg` or `apt install ffmpeg`) "
        "or write frames/GIF instead by passing a `.gif` path or a directory."
    )


def _write_ffmpeg(frames: Sequence[np.ndarray], path: Path, fps: float) -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError(_ffmpeg_error())
    height, width = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", f"{fps:g}", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        process.stdin.close()
    except BrokenPipeError:
        pass
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed to encode {path}: {stderr.strip()}")


def _write_gif(frames: Sequence[np.ndarray], path: Path, fps: float) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required to write a GIF. Install it with `pip install pillow`."
        ) from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(frame) for frame in frames]
    duration = max(1, int(round(1000.0 / fps)))
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=duration, loop=0
    )


def compose_hud_video(
    records: Sequence[FrameRecord],
    path: str | Path,
    *,
    frames: Sequence[Any] | None = None,
    fps: float = 30.0,
    panels: Sequence[HudPanel] | None = None,
    size: tuple[int, int] = (640, 360),
    dpi: int = 100,
    fallback: bool = True,
) -> Path | list[Path]:
    """Compose HUD frames into a video, GIF or PNG sequence.

    ``records`` supplies one HUD frame each.  ``frames`` optionally supplies the
    matching scene images; when given, each HUD panel is placed to the right of
    its frame.  ``path`` selects the output: a video suffix (``.mp4`` and
    friends) is encoded with the external ``ffmpeg`` binary, ``.gif`` with
    Pillow, and anything else is treated as a directory of PNG frames.

    When ``ffmpeg`` (or Pillow for GIF) is unavailable and ``fallback`` is true,
    a warning is emitted and the frames are written as PNGs instead, returning
    their paths.  With ``fallback=False`` the missing dependency raises.
    """
    record_list = list(records)
    if not record_list:
        raise ValueError("compose_hud_video needs at least one record")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    frame_list: list[np.ndarray] | None = None
    if frames is not None:
        frame_list = [_as_rgb(frame) for frame in frames]
        if len(frame_list) != len(record_list):
            raise ValueError(
                f"got {len(frame_list)} frames for {len(record_list)} records"
            )

    composed: list[np.ndarray] = []
    for index, record in enumerate(record_list):
        hud = draw_hud(record, panels=panels, size=size, dpi=dpi)
        if frame_list is not None:
            hud = _compose_frame(frame_list[index], hud)
        composed.append(hud)

    target = Path(path)
    suffix = target.suffix.lower()
    video_suffixes = (".mp4", ".mov", ".mkv", ".avi", ".webm")

    if suffix == ".gif":
        try:
            _write_gif(composed, target, fps)
            return target
        except ImportError as exc:
            if not fallback:
                raise
            warnings.warn(f"{exc} Writing PNG frames instead.", stacklevel=2)
            return _write_frames(composed, target.with_suffix(""))

    if suffix in video_suffixes:
        if shutil.which("ffmpeg") is None:
            message = _ffmpeg_error()
            if not fallback:
                raise RuntimeError(message)
            warnings.warn(message, stacklevel=2)
            return _write_frames(composed, target.with_suffix(""))
        _write_ffmpeg(composed, target, fps)
        return target

    directory = target if not suffix else target.with_suffix("")
    return _write_frames(composed, directory)
