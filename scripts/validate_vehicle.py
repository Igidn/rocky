#!/usr/bin/env python
"""Validate the vehicle plant with a nominal powered ascent.

The script always flies a simple open-loop ascent using the shipped vehicle,
aero and environment configuration: full throttle, an upright launch, and a
linear pitch-over program.  It records apogee, downrange distance, peak
dynamic pressure, peak acceleration and burn time, prints a short summary, and
writes a JSON report to ``outputs/vehicle_validation.json``.

When the optional ``rocketpy`` package is installed, the atmosphere used by
the plant is cross-checked against RocketPy's standard atmosphere at a handful
of altitudes.  RocketPy is imported lazily and its absence is reported, not
treated as an error.

Exit status is ``0`` when every sanity assertion passes and ``1`` otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from solitire.config import AppConfig, default_config_dir, load_config  # noqa: E402
from solitire.plant import (  # noqa: E402
    PlantModels,
    TruthState,
    integrate_substeps,
    zeros_state,
)
from solitire.quat import from_euler  # noqa: E402

__all__ = ["main"]

_DEFAULT_DT_S = 0.1
_DEFAULT_MAX_TIME_S = 600.0
_DEFAULT_PITCH_RATE_DEG_S = 0.25
_DEFAULT_PITCH_START_S = 5.0
_DEFAULT_OUTPUT = Path("outputs") / "vehicle_validation.json"
_MIN_PITCH_DEG = 5.0
_PROPELLANT_EPS_KG = 1e-6
# Altitudes at which the optional RocketPy atmosphere cross-check is sampled.
_CROSS_CHECK_ALTITUDES_M = (0.0, 5_000.0, 11_000.0, 20_000.0, 40_000.0, 60_000.0)


def _upright_quaternion(
    n: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a ``[n, 4]`` quaternion pointing the body +X axis along NED up."""
    zeros = torch.zeros(n, device=device, dtype=dtype)
    pitch = torch.full((n,), math.pi / 2.0, device=device, dtype=dtype)
    return from_euler(zeros, pitch, zeros)


def _pitch_quaternion(
    pitch_rad: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a ``[1, 4]`` quaternion for a nose-up pitch angle about body +Y.

    ``pitch_rad`` is measured from the local horizontal, so ``pi / 2`` is
    vertical and smaller values tilt the nose toward NED +X (downrange).
    """
    zero = torch.zeros(1, device=device, dtype=dtype)
    pitch = torch.full((1,), pitch_rad, device=device, dtype=dtype)
    return from_euler(zero, pitch, zero)


def _initial_state(models: PlantModels) -> TruthState:
    """Build a fully fuelled booster resting on its tail at the launch pad."""
    vehicle = models.vehicle
    dtype = vehicle.params.mass_fraction.dtype
    device = vehicle.params.mass_fraction.device
    state = zeros_state(1, device=device, dtype=dtype)
    state.p = torch.tensor(
        [[0.0, 0.0, -0.5 * float(vehicle.params.length_m)]],
        device=device,
        dtype=dtype,
    )
    state.q = _upright_quaternion(1, device=device, dtype=dtype)
    state.m = torch.full((1,), vehicle.total_mass_kg, device=device, dtype=dtype)
    state.m_prop = torch.full(
        (1,), float(vehicle.propellant_mass_kg), device=device, dtype=dtype
    )
    state.throttle = torch.ones(1, device=device, dtype=dtype)
    return state


def _altitude(state: TruthState) -> float:
    """Geometric altitude above the pad, metres."""
    return float((-state.p[0, 2]).clamp_min(0.0).item())


def _dynamic_pressure(state: TruthState, models: PlantModels) -> float:
    """Air-relative dynamic pressure ``0.5 * rho * |v - wind|^2``, Pa."""
    alt = (-state.p[:, 2]).clamp_min(0.0)
    air = models.atmosphere(alt)
    wind = models.wind.sample(state.t, alt, None)
    v_rel = state.v - wind
    return float((0.5 * air.rho * v_rel.square().sum(dim=-1)).item())


def simulate_ascent(
    cfg: AppConfig,
    models: PlantModels,
    *,
    dt: float = _DEFAULT_DT_S,
    max_time_s: float = _DEFAULT_MAX_TIME_S,
    pitch_rate_deg_s: float = _DEFAULT_PITCH_RATE_DEG_S,
    pitch_start_s: float = _DEFAULT_PITCH_START_S,
) -> dict[str, float]:
    """Fly a full-throttle ascent and return the trajectory figures of merit.

    The attitude follows a prescribed pitch program (vertical until
    ``pitch_start_s``, then a constant pitch rate down to a small minimum
    angle) with the body rates held at zero, which isolates the translational
    plant response.  The engine is cut when the propellant is exhausted and
    the run ends at apogee (or at ``max_time_s``).

    Returns
    -------
    dict
        ``apogee_m``, ``apogee_time_s``, ``downrange_m``,
        ``max_dynamic_pressure_pa``, ``max_dynamic_pressure_altitude_m``,
        ``max_acceleration_m_s2``, ``burn_time_s`` and
        ``altitude_monotonic_fraction``.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if max_time_s <= 0.0:
        raise ValueError(f"max_time_s must be > 0, got {max_time_s}")
    if pitch_rate_deg_s < 0.0:
        raise ValueError(f"pitch_rate_deg_s must be >= 0, got {pitch_rate_deg_s}")

    state = _initial_state(models)
    dtype = state.p.dtype
    device = state.p.device
    p0 = state.p[0].clone()

    pitch_rate = math.radians(pitch_rate_deg_s)
    min_pitch = math.radians(_MIN_PITCH_DEG)

    max_q = 0.0
    max_q_alt = 0.0
    max_accel = 0.0
    burn_time: float | None = None

    n_steps = 0
    descending_steps = 0
    apogee_m = _altitude(state)
    apogee_time_s = 0.0
    prev_alt = apogee_m
    prev_t = float(state.t[0].item())
    prev_m_prop = float(state.m_prop[0].item())

    while float(state.t[0].item()) < max_time_s:
        t = float(state.t[0].item())
        exhausted = float(state.m_prop[0].item()) <= _PROPELLANT_EPS_KG
        if exhausted and burn_time is None:
            burn_time = t

        if exhausted:
            state.throttle = torch.zeros(1, device=device, dtype=dtype)
        else:
            state.throttle = torch.ones(1, device=device, dtype=dtype)

        pitch = math.pi / 2.0
        if t > pitch_start_s:
            pitch = max(min_pitch, pitch - pitch_rate * (t - pitch_start_s))
        state.q = _pitch_quaternion(pitch, device=device, dtype=dtype)
        state.w = torch.zeros_like(state.w)

        v_before = state.v.clone()
        new_state = integrate_substeps(state, None, models, cfg, dt, 1)

        # Regularise the last step past propellant exhaustion so mass never
        # dips below the dry mass and the burn-time crossing can be refined.
        m_prop = float(new_state.m_prop[0].item())
        if m_prop < 0.0:
            if burn_time is None:
                frac = prev_m_prop / max(prev_m_prop - m_prop, _PROPELLANT_EPS_KG)
                burn_time = prev_t + frac * dt
            new_state.m_prop = torch.zeros_like(new_state.m_prop)
            new_state.m = torch.full_like(new_state.m, models.vehicle.dry_mass_kg)

        accel = float(((new_state.v - v_before) / dt).norm(dim=-1).item())
        max_accel = max(max_accel, accel)

        q_dyn = _dynamic_pressure(new_state, models)
        alt = _altitude(new_state)
        if q_dyn > max_q:
            max_q = q_dyn
            max_q_alt = alt

        n_steps += 1
        if alt > apogee_m:
            apogee_m = alt
            apogee_time_s = float(new_state.t[0].item())
        elif alt < prev_alt - 1e-6:
            descending_steps += 1
        prev_alt = alt

        prev_t = float(new_state.t[0].item())
        prev_m_prop = max(m_prop, 0.0)
        state = new_state

        # Once the engine is off, the first non-climbing sample is apogee.
        if exhausted and float(state.v[0, 2].item()) >= 0.0:
            break

    downrange = float((state.p[0, :2] - p0[:2]).norm().item())
    monotonic_fraction = 1.0 if n_steps == 0 else 1.0 - descending_steps / n_steps
    return {
        "apogee_m": apogee_m,
        "apogee_time_s": apogee_time_s,
        "downrange_m": downrange,
        "max_dynamic_pressure_pa": max_q,
        "max_dynamic_pressure_altitude_m": max_q_alt,
        "max_acceleration_m_s2": max_accel,
        "burn_time_s": burn_time if burn_time is not None else -1.0,
        "altitude_monotonic_fraction": monotonic_fraction,
    }


def _rocketpy_cross_check(
    models: PlantModels,
) -> dict[str, Any]:
    """Compare the plant atmosphere with RocketPy's standard atmosphere.

    RocketPy is an optional dependency, imported lazily.  When it is absent the
    result records that fact and names the package to install; when it is
    present but the API call fails, the error is captured instead of aborting
    the validation run.
    """
    try:
        from rocketpy import Environment  # type: ignore[import-not-found]
    except ImportError:
        return {
            "available": False,
            "note": (
                "rocketpy is not installed; skipping the optional cross-check "
                "(install it with `pip install rocketpy`)"
            ),
        }

    try:
        env = Environment(elevation=0.0)
        env.set_atmospheric_model(type="standard_atmosphere")
        samples: list[dict[str, float]] = []
        max_rel_error = 0.0
        for altitude in _CROSS_CHECK_ALTITUDES_M:
            alt = torch.tensor([altitude], dtype=torch.float64)
            plant = models.atmosphere(alt)
            rp_density = float(env.density(altitude))
            plant_density = float(plant.rho.item())
            rel_error = abs(rp_density - plant_density) / max(abs(rp_density), 1e-12)
            max_rel_error = max(max_rel_error, rel_error)
            samples.append(
                {
                    "altitude_m": altitude,
                    "rocketpy_density_kg_m3": rp_density,
                    "plant_density_kg_m3": plant_density,
                    "relative_error": rel_error,
                }
            )
    except Exception as exc:  # noqa: BLE001 - optional check must never abort
        return {
            "available": True,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    return {
        "available": True,
        "ok": True,
        "max_relative_density_error": max_rel_error,
        "samples": samples,
    }


def _sanity_assertions(metrics: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Evaluate pass/fail checks over the ascent metrics."""
    checks: dict[str, tuple[str, bool]] = {
        "apogee_positive": ("apogee_m", metrics["apogee_m"] > 0.0),
        "max_dynamic_pressure_positive": (
            "max_dynamic_pressure_pa",
            metrics["max_dynamic_pressure_pa"] > 0.0,
        ),
        "max_acceleration_positive": (
            "max_acceleration_m_s2",
            metrics["max_acceleration_m_s2"] > 0.0,
        ),
        "burn_time_positive": ("burn_time_s", metrics["burn_time_s"] > 0.0),
        "downrange_non_negative": ("downrange_m", metrics["downrange_m"] >= 0.0),
        "altitude_monotonic": (
            "altitude_monotonic_fraction",
            metrics["altitude_monotonic_fraction"] >= 0.95,
        ),
        "metrics_finite": ("all_metrics", all(math.isfinite(v) for v in metrics.values())),
    }
    return {
        name: {"passed": bool(ok), "value": metrics.get(metric, ok)}
        for name, (metric, ok) in checks.items()
    }


def _sanitize_json(value: Any) -> Any:
    """Recursively replace non-finite floats so the report is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item) for item in value]
    return value


def _print_summary(
    *,
    cfg: AppConfig,
    config_dir: Path,
    metrics: dict[str, float],
    rocketpy: dict[str, Any],
    assertions: dict[str, dict[str, Any]],
    passed: bool,
    output: Path,
) -> None:
    """Print a compact human-readable validation summary."""
    print(f"Vehicle validation: {cfg.vehicle.name}")
    print(f"Config: {config_dir}")
    print(
        f"Plant ascent: apogee {metrics['apogee_m']:.1f} m at "
        f"{metrics['apogee_time_s']:.1f} s, downrange {metrics['downrange_m']:.1f} m"
    )
    print(
        f"  max-Q {metrics['max_dynamic_pressure_pa']:.1f} Pa at "
        f"{metrics['max_dynamic_pressure_altitude_m']:.1f} m, "
        f"max accel {metrics['max_acceleration_m_s2']:.2f} m/s^2, "
        f"burn {metrics['burn_time_s']:.1f} s"
    )
    if rocketpy.get("available"):
        if rocketpy.get("ok"):
            print(
                "RocketPy cross-check: ok, max relative density error "
                f"{rocketpy['max_relative_density_error']:.3%}"
            )
        else:
            print(f"RocketPy cross-check: failed ({rocketpy.get('error')})")
    else:
        print(f"RocketPy cross-check: skipped - {rocketpy.get('note')}")
    n_passed = sum(1 for check in assertions.values() if check["passed"])
    n_failed = len(assertions) - n_passed
    print(f"Sanity assertions: {n_passed} passed, {n_failed} failed")
    for name, check in assertions.items():
        if not check["passed"]:
            print(f"  FAILED: {name} (value={check['value']!r})")
    print(f"Report: {output}")
    print("RESULT:", "PASS" if passed else "FAIL")


def main(argv: list[str] | None = None) -> int:
    """Run the vehicle validation CLI and return its exit status."""
    parser = argparse.ArgumentParser(
        description="Validate the vehicle plant with a nominal ascent and write a JSON report."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Directory holding the JSON configuration (default: the repository configs/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=f"Report path (default: {_DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=_DEFAULT_DT_S,
        help=f"Integration step in seconds (default: {_DEFAULT_DT_S}).",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=_DEFAULT_MAX_TIME_S,
        help=f"Maximum simulated ascent time in seconds (default: {_DEFAULT_MAX_TIME_S}).",
    )
    parser.add_argument(
        "--pitch-rate-deg-s",
        type=float,
        default=_DEFAULT_PITCH_RATE_DEG_S,
        help=(
            "Pitch-over rate in degrees per second after the vertical hold "
            f"(default: {_DEFAULT_PITCH_RATE_DEG_S})."
        ),
    )
    parser.add_argument(
        "--pitch-start-s",
        type=float,
        default=_DEFAULT_PITCH_START_S,
        help=f"Time to hold vertical before pitching over (default: {_DEFAULT_PITCH_START_S}).",
    )
    parser.add_argument(
        "--skip-rocketpy",
        action="store_true",
        help="Skip the optional RocketPy atmosphere cross-check.",
    )
    args = parser.parse_args(argv)

    config_dir = Path(args.config_dir) if args.config_dir is not None else default_config_dir()
    config_dir = config_dir.expanduser().resolve()
    cfg = load_config(config_dir)
    models = PlantModels.from_config(cfg, dtype=torch.float64)

    metrics = simulate_ascent(
        cfg,
        models,
        dt=float(args.dt),
        max_time_s=float(args.max_time),
        pitch_rate_deg_s=float(args.pitch_rate_deg_s),
        pitch_start_s=float(args.pitch_start_s),
    )
    rocketpy = (
        {"available": False, "note": "cross-check disabled with --skip-rocketpy"}
        if args.skip_rocketpy
        else _rocketpy_cross_check(models)
    )
    assertions = _sanity_assertions(metrics)
    passed = all(check["passed"] for check in assertions.values())

    report = {
        "config_source": {
            "config_dir": str(config_dir),
            "vehicle": cfg.vehicle.name,
        },
        "plant_ascent": {
            "dt_s": float(args.dt),
            "max_time_s": float(args.max_time),
            "pitch_rate_deg_s": float(args.pitch_rate_deg_s),
            "pitch_start_s": float(args.pitch_start_s),
            **metrics,
        },
        "rocketpy": rocketpy,
        "assertions": assertions,
        "passed": passed,
    }

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_sanitize_json(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    _print_summary(
        cfg=cfg,
        config_dir=config_dir,
        metrics=metrics,
        rocketpy=rocketpy,
        assertions=assertions,
        passed=passed,
        output=output,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
