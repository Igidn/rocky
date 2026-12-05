"""Successive-convexification powered-descent guidance.

The descent is split into one or more phases.  Each iteration solves a convex
subproblem around the current trajectory guess: the thrust vector and its
magnitude are separate variables, so the magnitude bounds, the tilt cone and
the glide-slope cone are all convex constraints, and the dynamics are
linearised about the reference (which only matters when drag is enabled).
Trust regions bound the step and are shrunk when a solve fails or the merit
function gets worse.

CasADi is an optional dependency.  It is imported inside :func:`solve_pdg`
only, so importing this module always works on the default dependency set.
acados is detected when present and reported in the result metadata; the
subproblem itself is solved through CasADi (``ipopt`` by default).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..config import VehicleConfig
from ..env.phase import Mode
from .types import ExpertTrajectory

__all__ = ["PDGConfig", "PDGPhase", "PDGResult", "solve_pdg"]

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------


def _require_casadi() -> Any:
    """Import CasADi lazily, or raise an actionable install error."""
    try:
        import casadi
    except ImportError as exc:
        raise ImportError(
            "solve_pdg() requires the optional 'expert' dependencies (CasADi). "
            "Install them with `pip install 'solitire[expert]'`."
        ) from exc
    return casadi


def _acados_available() -> bool:
    """Return whether the optional acados toolchain can be imported."""
    try:
        import acados_template  # noqa: F401
    except Exception:  # a half-built acados install must not break the solver
        return False
    return True


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _triple(name: str, value: Sequence[float] | Tensor) -> np.ndarray:
    """Normalise a 3-vector input to a finite ``float64`` numpy array."""
    if isinstance(value, Tensor):
        arr = value.detach().cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have three components, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite, got {arr!r}")
    return arr.astype(np.float64)


def _finite(name: str, value: float) -> float:
    """Return ``value`` as a float after checking it is finite."""
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PDGPhase:
    """One segment of a powered-descent profile.

    Attributes
    ----------
    duration_s:
        Phase duration, seconds.  Must be positive.
    steps:
        Number of integration steps in the phase.  The step is
        ``duration_s / steps``.
    mode:
        Flight-phase index reported for the nodes of this phase.
    min_throttle, max_throttle, max_tilt_deg, glide_slope_deg:
        Optional per-phase overrides.  ``None`` inherits the value from
        :class:`PDGConfig`.
    """

    duration_s: float
    steps: int = 25
    mode: int = int(Mode.LANDING_BURN)
    min_throttle: float | None = None
    max_throttle: float | None = None
    max_tilt_deg: float | None = None
    glide_slope_deg: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {self.duration_s!r}")
        if isinstance(self.steps, bool) or int(self.steps) != self.steps:
            raise ValueError(f"steps must be an integer, got {self.steps!r}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps!r}")
        self.steps = int(self.steps)
        if self.mode < 0:
            raise ValueError(f"mode must be >= 0, got {self.mode!r}")
        for name in ("min_throttle", "max_throttle"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
        if (
            self.min_throttle is not None
            and self.max_throttle is not None
            and self.min_throttle > self.max_throttle
        ):
            raise ValueError(
                f"min_throttle {self.min_throttle} exceeds max_throttle {self.max_throttle}"
            )
        if self.max_tilt_deg is not None and not 0.0 <= float(self.max_tilt_deg) < 90.0:
            raise ValueError(f"max_tilt_deg must lie in [0, 90), got {self.max_tilt_deg!r}")
        if self.glide_slope_deg is not None and not 0.0 <= float(self.glide_slope_deg) < 90.0:
            raise ValueError(
                f"glide_slope_deg must lie in [0, 90), got {self.glide_slope_deg!r}"
            )


@dataclass
class PDGConfig:
    """Vehicle, boundary-condition, objective and solver settings.

    The defaults describe a small two-kilometre landing burn and are meant to
    be overridden from a real vehicle section via :meth:`from_vehicle`.

    Attributes
    ----------
    mass_kg, max_thrust_n:
        Vehicle mass and maximum thrust.  Thrust is converted to an
        acceleration through ``max_thrust_n / mass_kg``.
    min_throttle, max_throttle:
        Engine throttle bounds in ``[0, 1]``.
    gravity_m_s2:
        Gravity magnitude along NED ``+z`` (down).
    drag_coeff_per_m:
        Quadratic drag coefficient ``k`` in ``a_drag = -k |v| v``.  Zero
        disables drag; a positive value makes the successive linearisation
        meaningful.
    p0, v0:
        Initial NED position and velocity.  ``solve_pdg`` may override them.
    p_target, v_target:
        Terminal NED position and velocity.
    max_tilt_deg:
        Maximum angle between the thrust vector and local vertical.
    glide_slope_deg:
        Minimum altitude-to-horizontal-distance ratio approaching the target.
        Zero disables the cone.
    thrust_weight, control_weight:
        Fuel and control-smoothness weights.
    terminal_position_weight, terminal_velocity_weight:
        Quadratic terminal penalties.
    hard_terminal:
        If true, terminal position and velocity are equality constraints
        instead of penalties.
    phases:
        Phase list.  Durations and step counts define the time grid.
    max_iterations, tolerance:
        Successive-convexification iteration limit and convergence tolerance
        on the reference update (infinity norm, mixed units).
    trust_region_position, trust_region_velocity, trust_region_control:
        Initial trust-region half-widths.
    solver, max_solver_iterations, solver_tolerance, print_level:
        CasADi NLP solver and its options.
    """

    # vehicle and environment
    mass_kg: float = 10_800.0
    max_thrust_n: float = 280_000.0
    min_throttle: float = 0.2
    max_throttle: float = 1.0
    gravity_m_s2: float = 9.80665
    drag_coeff_per_m: float = 0.0

    # boundary conditions
    p0: tuple[float, float, float] = (0.0, 0.0, -2000.0)
    v0: tuple[float, float, float] = (0.0, 0.0, 60.0)
    p_target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    v_target: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # path constraints
    max_tilt_deg: float = 25.0
    glide_slope_deg: float = 0.0

    # objective
    thrust_weight: float = 1.0
    control_weight: float = 0.1
    terminal_position_weight: float = 1.0
    terminal_velocity_weight: float = 10.0
    hard_terminal: bool = False

    # discretisation
    phases: list[PDGPhase] = field(
        default_factory=lambda: [PDGPhase(duration_s=25.0, steps=50)]
    )

    # successive convexification
    max_iterations: int = 12
    tolerance: float = 1e-3
    trust_region_position: float = 10_000.0
    trust_region_velocity: float = 1_000.0
    trust_region_control: float = 1_000.0

    # NLP solver
    solver: str = "ipopt"
    max_solver_iterations: int = 500
    solver_tolerance: float = 1e-6
    print_level: int = 0

    def __post_init__(self) -> None:
        for name in ("p0", "v0", "p_target", "v_target"):
            arr = _triple(name, getattr(self, name))
            setattr(self, name, (float(arr[0]), float(arr[1]), float(arr[2])))

        for name in ("mass_kg", "max_thrust_n"):
            if _finite(name, getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if _finite("gravity_m_s2", self.gravity_m_s2) < 0.0:
            raise ValueError(f"gravity_m_s2 must be >= 0, got {self.gravity_m_s2!r}")
        if _finite("drag_coeff_per_m", self.drag_coeff_per_m) < 0.0:
            raise ValueError(f"drag_coeff_per_m must be >= 0, got {self.drag_coeff_per_m!r}")
        if not 0.0 <= self.min_throttle <= self.max_throttle <= 1.0:
            raise ValueError(
                "need 0 <= min_throttle <= max_throttle <= 1, got "
                f"[{self.min_throttle}, {self.max_throttle}]"
            )
        if not 0.0 <= self.max_tilt_deg < 90.0:
            raise ValueError(f"max_tilt_deg must lie in [0, 90), got {self.max_tilt_deg!r}")
        if not 0.0 <= self.glide_slope_deg < 90.0:
            raise ValueError(
                f"glide_slope_deg must lie in [0, 90), got {self.glide_slope_deg!r}"
            )
        for name in (
            "thrust_weight",
            "control_weight",
            "terminal_position_weight",
            "terminal_velocity_weight",
        ):
            if _finite(name, getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if not isinstance(self.phases, Sequence) or isinstance(self.phases, (str, bytes)):
            raise ValueError("phases must be a non-empty list of PDGPhase")
        self.phases = list(self.phases)
        if not self.phases:
            raise ValueError("phases must be a non-empty list of PDGPhase")
        for phase in self.phases:
            if not isinstance(phase, PDGPhase):
                raise TypeError(f"phases entries must be PDGPhase, got {type(phase).__name__}")
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations!r}")
        if _finite("tolerance", self.tolerance) <= 0.0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance!r}")
        for name in (
            "trust_region_position",
            "trust_region_velocity",
            "trust_region_control",
        ):
            if _finite(name, getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if not isinstance(self.solver, str) or not self.solver:
            raise ValueError("solver must be a non-empty CasADi solver name")
        if self.max_solver_iterations < 1:
            raise ValueError(
                f"max_solver_iterations must be >= 1, got {self.max_solver_iterations!r}"
            )
        if _finite("solver_tolerance", self.solver_tolerance) <= 0.0:
            raise ValueError(f"solver_tolerance must be > 0, got {self.solver_tolerance!r}")
        if self.print_level < 0:
            raise ValueError(f"print_level must be >= 0, got {self.print_level!r}")

    @classmethod
    def from_vehicle(cls, vehicle: VehicleConfig, **overrides: Any) -> PDGConfig:
        """Build a config from a vehicle section, with optional overrides.

        Sea-level thrust is used because the descent starts near the ground.
        The vehicle section must carry a positive mass and thrust.
        """
        mass = float(vehicle.dry_mass_kg) + float(vehicle.propellant_mass_kg)
        thrust = float(vehicle.thrust_sl_n)
        if mass <= 0.0 or thrust <= 0.0:
            raise ValueError(
                "vehicle config must define a positive mass and sea-level thrust "
                f"(got mass={mass}, thrust={thrust})"
            )
        data: dict[str, Any] = {
            "mass_kg": mass,
            "max_thrust_n": thrust,
            "min_throttle": float(vehicle.min_throttle),
            "max_throttle": float(vehicle.max_throttle),
        }
        data.update(overrides)
        return cls(**data)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class PDGResult:
    """Sampled optimal trajectory returned by :func:`solve_pdg`.

    Attributes
    ----------
    t:
        ``(T,)`` time since T-0, seconds.
    p, v, a:
        ``(T, 3)`` NED position [m], velocity [m/s] and inertial acceleration
        [m/s^2].
    u:
        ``(T, 1)`` throttle history in ``[0, 1]``.  The thrust direction is
        ``a - gravity``.
    mode:
        ``(T,)`` int64 flight-phase index.
    cost:
        Merit value of the returned trajectory.
    converged:
        Whether the successive-convexification loop met its tolerance.
    meta:
        Solver metadata (iterations, terminal errors, constraint violations).
    """

    t: Tensor
    p: Tensor
    v: Tensor
    a: Tensor
    u: Tensor
    mode: Tensor
    cost: float = 0.0
    converged: bool = True
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = torch.as_tensor(self.t, dtype=torch.float32)
        if t.ndim != 1 or t.numel() == 0:
            raise ValueError(f"t must be a non-empty 1-D tensor, got shape {tuple(t.shape)}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError("t contains non-finite values")
        if t.numel() > 1 and not bool((t[1:] > t[:-1]).all()):
            raise ValueError("t must be strictly increasing")
        length = t.numel()

        def _matrix(name: str, value: Any, width: int) -> Tensor:
            tensor = torch.as_tensor(value, dtype=t.dtype, device=t.device)
            if tensor.shape != (length, width):
                raise ValueError(
                    f"{name} must have shape ({length}, {width}), got {tuple(tensor.shape)}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} contains non-finite values")
            return tensor

        self.t = t
        self.p = _matrix("p", self.p, 3)
        self.v = _matrix("v", self.v, 3)
        self.a = _matrix("a", self.a, 3)
        u = torch.as_tensor(self.u, dtype=t.dtype, device=t.device)
        if u.ndim != 2 or u.shape[0] != length or u.shape[1] < 1:
            raise ValueError(f"u must have shape ({length}, A) with A >= 1, got {tuple(u.shape)}")
        if not bool(torch.isfinite(u).all()):
            raise ValueError("u contains non-finite values")
        self.u = u
        mode = torch.as_tensor(self.mode, dtype=torch.int64, device=t.device)
        if mode.shape != (length,):
            raise ValueError(f"mode must have shape ({length},), got {tuple(mode.shape)}")
        self.mode = mode

        if not math.isfinite(float(self.cost)):
            raise ValueError(f"cost must be finite, got {self.cost!r}")
        if not isinstance(self.converged, bool):
            raise TypeError(f"converged must be a bool, got {type(self.converged).__name__}")
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")

    def to_trajectory(self) -> ExpertTrajectory:
        """Convert to the shared :class:`ExpertTrajectory` container."""
        return ExpertTrajectory(
            t=self.t,
            p=self.p,
            v=self.v,
            a=self.a,
            u=self.u,
            mode=self.mode,
            cost=float(self.cost),
            converged=bool(self.converged),
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Grid:
    """Resolved time grid and per-node constraint data."""

    t: np.ndarray  # (N + 1,)
    dt: np.ndarray  # (N,)
    node_phase: np.ndarray  # (N + 1,)
    mode: np.ndarray  # (N + 1,) int64
    g_min: np.ndarray  # (N,) minimum thrust acceleration
    g_max: np.ndarray  # (N,) maximum thrust acceleration
    cos_tilt: np.ndarray  # (N,)
    tan_glide: np.ndarray  # (N + 1,)
    glide_active: np.ndarray  # (N + 1,) bool
    n_steps: int
    a_engine: float  # max_thrust_n / mass_kg


@dataclass
class _SubproblemSolution:
    """Output of one convex subproblem solve."""

    X: np.ndarray
    U: np.ndarray
    G: np.ndarray
    success: bool
    status: str


def _phase_value(phase: PDGPhase, name: str, default: float) -> float:
    """Resolve a per-phase override against the global default."""
    value = getattr(phase, name)
    return float(default if value is None else value)


def _build_grid(cfg: PDGConfig, phases: Sequence[PDGPhase]) -> _Grid:
    """Expand the phase list into a node grid with resolved limits."""
    steps = np.array([p.steps for p in phases], dtype=np.int64)
    dt = np.array([p.duration_s / p.steps for p in phases], dtype=np.float64)
    n_steps = int(steps.sum())

    t = np.zeros(n_steps + 1, dtype=np.float64)
    node_phase = np.zeros(n_steps + 1, dtype=np.int64)
    cursor = 0
    for index, count in enumerate(steps):
        for j in range(int(count)):
            t[cursor + j + 1] = t[cursor + j] + dt[index]
            node_phase[cursor + j] = index
        cursor += int(count)
    node_phase[-1] = len(phases) - 1

    min_throttle = np.array(
        [_phase_value(p, "min_throttle", cfg.min_throttle) for p in phases], dtype=np.float64
    )
    max_throttle = np.array(
        [_phase_value(p, "max_throttle", cfg.max_throttle) for p in phases], dtype=np.float64
    )
    tilt = np.array(
        [_phase_value(p, "max_tilt_deg", cfg.max_tilt_deg) for p in phases], dtype=np.float64
    )
    glide = np.array(
        [_phase_value(p, "glide_slope_deg", cfg.glide_slope_deg) for p in phases],
        dtype=np.float64,
    )

    a_engine = cfg.max_thrust_n / cfg.mass_kg
    if bool(np.any(min_throttle > max_throttle)):
        raise ValueError(
            "resolved per-phase throttle bounds are inconsistent: "
            f"min {min_throttle.tolist()} > max {max_throttle.tolist()}"
        )
    step_phase = node_phase[:-1]
    node_tilt = tilt[node_phase]
    node_glide = glide[node_phase]

    return _Grid(
        t=t,
        dt=dt[step_phase],
        node_phase=node_phase,
        mode=np.array([phases[i].mode for i in node_phase], dtype=np.int64),
        g_min=min_throttle[step_phase] * a_engine,
        g_max=max_throttle[step_phase] * a_engine,
        cos_tilt=np.cos(np.deg2rad(node_tilt[:-1])),
        tan_glide=np.tan(np.deg2rad(node_glide)),
        glide_active=node_glide > 0.0,
        n_steps=n_steps,
        a_engine=a_engine,
    )


def _initial_guess(
    cfg: PDGConfig, grid: _Grid, p0: np.ndarray, v0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-simulate a ZEM/ZEV-like law projected onto the feasible set.

    The rollout keeps the thrust magnitude and tilt inside their bounds at
    every step, so the first convex subproblem starts from a dynamically
    consistent, constraint-feasible trajectory rather than a polynomial that
    may ask for downward thrust.
    """
    gravity = np.array([0.0, 0.0, cfg.gravity_m_s2])
    up = np.array([0.0, 0.0, -1.0])
    horizon = float(grid.t[-1])
    p_target = np.asarray(cfg.p_target, dtype=np.float64)
    v_target = np.asarray(cfg.v_target, dtype=np.float64)

    X = np.zeros((6, grid.n_steps + 1), dtype=np.float64)
    U = np.zeros((3, grid.n_steps), dtype=np.float64)
    G = np.zeros(grid.n_steps, dtype=np.float64)
    p = p0.copy()
    v = v0.copy()
    X[:3, 0] = p
    X[3:, 0] = v

    for k in range(grid.n_steps):
        tau = max(horizon - grid.t[k], 1e-3)
        accel = 6.0 * (p_target - p - v * tau) / tau**2 - 2.0 * (v_target - v) / tau
        thrust = accel - gravity
        magnitude = float(np.linalg.norm(thrust))
        direction = thrust / magnitude if magnitude > _EPS else up.copy()

        cos_tilt = float(grid.cos_tilt[k])
        dot = float(direction @ up)
        if dot < cos_tilt:
            perpendicular = direction - dot * up
            norm_perp = float(np.linalg.norm(perpendicular))
            if norm_perp > _EPS:
                perpendicular /= norm_perp
            else:
                seed = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                perpendicular = seed - (seed @ up) * up
                perpendicular /= np.linalg.norm(perpendicular)
            sin_tilt = math.sqrt(max(1.0 - cos_tilt * cos_tilt, 0.0))
            direction = cos_tilt * up + sin_tilt * perpendicular

        magnitude = float(np.clip(magnitude, grid.g_min[k], grid.g_max[k]))
        thrust = magnitude * direction
        U[:, k] = thrust
        G[k] = magnitude

        step_accel = thrust + gravity
        if cfg.drag_coeff_per_m > 0.0:
            step_accel = step_accel - cfg.drag_coeff_per_m * float(np.linalg.norm(v)) * v
        dt = grid.dt[k]
        p = p + dt * v + 0.5 * dt * dt * step_accel
        v = v + dt * step_accel
        X[:3, k + 1] = p
        X[3:, k + 1] = v

    return X, U, G


def _rollout(cfg: PDGConfig, grid: _Grid, x0: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Propagate ``U`` through the true (nonlinear) dynamics from ``x0``.

    The convex subproblem is solved against a linearisation, so its state
    trajectory can drift from the one the controls actually produce when drag
    is enabled.  Re-propagating keeps every accepted iterate dynamically
    consistent and lets the merit function judge the real terminal error.
    """
    X = np.zeros((6, grid.n_steps + 1), dtype=np.float64)
    X[:, 0] = x0
    gravity = np.array([0.0, 0.0, cfg.gravity_m_s2])
    drag = cfg.drag_coeff_per_m
    for k in range(grid.n_steps):
        v = X[3:, k]
        accel = U[:, k] + gravity
        if drag > 0.0:
            accel = accel - drag * float(np.linalg.norm(v)) * v
        dt = grid.dt[k]
        X[:3, k + 1] = X[:3, k] + dt * v + 0.5 * dt * dt * accel
        X[3:, k + 1] = v + dt * accel
    return X


def _linearize(
    cfg: PDGConfig, grid: _Grid, X_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearise the per-step dynamics about ``X_ref``.

    The double integrator is already linear; drag adds a velocity-dependent
    term whose Jacobian is evaluated at the reference velocity.
    """
    n = grid.n_steps
    A = np.zeros((n, 6, 6), dtype=np.float64)
    B = np.zeros((n, 6, 3), dtype=np.float64)
    c = np.zeros((n, 6), dtype=np.float64)
    eye = np.eye(3)
    gravity = np.array([0.0, 0.0, cfg.gravity_m_s2])
    drag = cfg.drag_coeff_per_m

    for k in range(n):
        dt = grid.dt[k]
        A[k, :3, :3] = eye
        A[k, 3:, 3:] = eye
        A[k, :3, 3:] = dt * eye
        B[k, :3, :] = 0.5 * dt * dt * eye
        B[k, 3:, :] = dt * eye
        c[k, :3] = 0.5 * dt * dt * gravity
        c[k, 3:] = dt * gravity

        if drag > 0.0:
            v = X_ref[3:, k]
            speed = float(np.linalg.norm(v))
            jac = -drag * (speed * eye + np.outer(v, v) / max(speed, _EPS))
            force = -drag * speed * v
            offset = force - jac @ v
            A[k, :3, 3:] += 0.5 * dt * dt * jac
            A[k, 3:, 3:] += dt * jac
            c[k, :3] += 0.5 * dt * dt * offset
            c[k, 3:] += dt * offset

    return A, B, c


def _merit(
    cfg: PDGConfig, grid: _Grid, X: np.ndarray, U: np.ndarray, G: np.ndarray
) -> float:
    """Evaluate the trajectory cost (fuel + smoothness + terminal error)."""
    fuel = cfg.thrust_weight * float(np.sum(G * grid.dt))
    smooth = cfg.control_weight * float(np.sum((U[:, 1:] - U[:, :-1]) ** 2))
    dp = X[:3, -1] - np.asarray(cfg.p_target)
    dv = X[3:, -1] - np.asarray(cfg.v_target)
    return (
        fuel
        + smooth
        + cfg.terminal_position_weight * float(dp @ dp)
        + cfg.terminal_velocity_weight * float(dv @ dv)
    )


def _solver_options(cfg: PDGConfig) -> dict[str, Any]:
    """Return solver options for the configured CasADi plugin."""
    options: dict[str, Any] = {"tol": cfg.solver_tolerance}
    if cfg.solver == "ipopt":
        options.update(
            {
                "max_iter": cfg.max_solver_iterations,
                "print_level": cfg.print_level,
                "sb": "yes",
            }
        )
    return options


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a CasADi DM/MX value to a float64 numpy array."""
    if hasattr(value, "full"):
        value = value.full()
    return np.asarray(value, dtype=np.float64)


def _solve_subproblem(
    ca: Any,
    cfg: PDGConfig,
    grid: _Grid,
    A: np.ndarray,
    B: np.ndarray,
    c: np.ndarray,
    X_ref: np.ndarray,
    U_ref: np.ndarray,
    G_ref: np.ndarray,
    eta_scale: float,
) -> _SubproblemSolution:
    """Solve one convex subproblem around the reference trajectory."""
    n = grid.n_steps
    opti = ca.Opti()
    X = opti.variable(6, n + 1)
    U = opti.variable(3, n)
    G = opti.variable(n)

    p_target = ca.DM(np.asarray(cfg.p_target, dtype=np.float64))
    v_target = ca.DM(np.asarray(cfg.v_target, dtype=np.float64))

    # The minimum-thrust bound is non-convex.  Linearising |U| >= g_min around
    # the reference direction d gives d . U >= g_min, which is convex and still
    # implies |U| >= g_min because d is a unit vector.  The constraint is
    # refreshed with the reference direction on every SCvx iteration.
    u_ref_norm = np.linalg.norm(U_ref, axis=0)
    d_ref = U_ref / np.maximum(u_ref_norm, _EPS)
    d_ref[:, u_ref_norm <= _EPS] = np.array([0.0, 0.0, -1.0])[:, None]

    opti.subject_to(X[:, 0] == ca.DM(X_ref[:, 0]))

    for k in range(n):
        opti.subject_to(
            X[:, k + 1] == ca.DM(A[k]) @ X[:, k] + ca.DM(B[k]) @ U[:, k] + ca.DM(c[k])
        )
        opti.subject_to(ca.sumsqr(U[:, k]) <= G[k] ** 2)
        opti.subject_to(opti.bounded(grid.g_min[k], G[k], grid.g_max[k]))
        opti.subject_to(-U[2, k] >= grid.cos_tilt[k] * G[k])
        if grid.g_min[k] > 0.0:
            opti.subject_to(ca.dot(ca.DM(d_ref[:, k]), U[:, k]) >= grid.g_min[k])

    # The cone is enforced on the approach, not at the touchdown node itself,
    # where the apex would make the constraint singular.
    for k in range(1, n):
        if bool(grid.glide_active[k]):
            offset = X[:2, k] - p_target[:2]
            # The norm is regularised so its derivative stays finite near the
            # cone apex.
            distance = ca.sqrt(ca.sumsqr(offset) + 1e-9)
            opti.subject_to(p_target[2] - X[2, k] >= grid.tan_glide[k] * distance)

    dp = X[:3, n] - p_target
    dv = X[3:, n] - v_target
    if cfg.hard_terminal:
        opti.subject_to(dp == 0)
        opti.subject_to(dv == 0)

    eta_x = np.tile(
        np.array(
            [eta_scale * cfg.trust_region_position] * 3
            + [eta_scale * cfg.trust_region_velocity] * 3
        )[:, None],
        (1, n + 1),
    )
    eta_u = np.full((3, n), eta_scale * cfg.trust_region_control, dtype=np.float64)
    opti.subject_to(opti.bounded(ca.DM(X_ref - eta_x), X, ca.DM(X_ref + eta_x)))
    opti.subject_to(opti.bounded(ca.DM(U_ref - eta_u), U, ca.DM(U_ref + eta_u)))

    objective = cfg.thrust_weight * ca.dot(G, ca.DM(grid.dt))
    objective += cfg.control_weight * ca.sumsqr(U[:, 1:] - U[:, :-1])
    objective += cfg.terminal_position_weight * ca.sumsqr(dp)
    objective += cfg.terminal_velocity_weight * ca.sumsqr(dv)
    opti.minimize(objective)

    opti.set_initial(X, X_ref)
    opti.set_initial(U, U_ref)
    opti.set_initial(G, G_ref.reshape(-1, 1))

    try:
        opti.solver(cfg.solver, {"expand": True, "print_time": False}, _solver_options(cfg))
    except Exception as exc:  # CasADi raises RuntimeError for a missing plugin
        raise ImportError(
            f"CasADi solver {cfg.solver!r} could not be created. Check "
            "PDGConfig.solver, or install the optional 'expert' dependencies with "
            "`pip install 'solitire[expert]'`."
        ) from exc

    try:
        solution = opti.solve()
    except RuntimeError as exc:
        message = str(exc)
        if "Plugin" in message and "not found" in message:
            raise ImportError(
                f"CasADi solver {cfg.solver!r} is unavailable. Check PDGConfig.solver, "
                "or install the optional 'expert' dependencies with "
                "`pip install 'solitire[expert]'`."
            ) from exc
        success = False
        try:
            status = str(opti.stats().get("return_status", "failed"))
        except RuntimeError:
            status = "solver_failure"
        try:
            X_new = _to_numpy(opti.debug.value(X))
            U_new = _to_numpy(opti.debug.value(U))
            G_new = _to_numpy(opti.debug.value(G)).reshape(-1)
        except Exception:
            return _SubproblemSolution(X_ref, U_ref, G_ref, False, status)
    else:
        success = True
        status = str(opti.stats().get("return_status", "solved"))
        X_new = _to_numpy(solution.value(X))
        U_new = _to_numpy(solution.value(U))
        G_new = _to_numpy(solution.value(G)).reshape(-1)

    if not (
        np.isfinite(X_new).all() and np.isfinite(U_new).all() and np.isfinite(G_new).all()
    ):
        return _SubproblemSolution(X_ref, U_ref, G_ref, False, status)
    return _SubproblemSolution(X_new, U_new, G_new, success, status)


# ---------------------------------------------------------------------------
# Solver entry point
# ---------------------------------------------------------------------------


def solve_pdg(
    cfg: PDGConfig | None = None,
    p0: Sequence[float] | Tensor | None = None,
    v0: Sequence[float] | Tensor | None = None,
    *,
    phases: Sequence[PDGPhase] | None = None,
) -> PDGResult:
    """Solve the powered-descent trajectory optimisation.

    Parameters
    ----------
    cfg:
        Solver and vehicle settings.  A default :class:`PDGConfig` is used
        when omitted.
    p0, v0:
        Optional initial NED position and velocity overriding ``cfg.p0`` and
        ``cfg.v0`` (useful for dispersed initial conditions).
    phases:
        Optional phase list overriding ``cfg.phases``.

    Returns
    -------
    PDGResult
        Sampled trajectory, throttle history, cost and solver metadata.

    Raises
    ------
    ImportError
        If CasADi (the optional ``expert`` extra) is not installed.
    """
    cfg = cfg if cfg is not None else PDGConfig()
    if not isinstance(cfg, PDGConfig):
        raise TypeError(f"cfg must be a PDGConfig, got {type(cfg).__name__}")

    phase_list = list(phases) if phases is not None else list(cfg.phases)
    if not phase_list:
        raise ValueError("at least one phase is required")
    for phase in phase_list:
        if not isinstance(phase, PDGPhase):
            raise TypeError(f"phases entries must be PDGPhase, got {type(phase).__name__}")

    p0_vec = _triple("p0", cfg.p0 if p0 is None else p0)
    v0_vec = _triple("v0", cfg.v0 if v0 is None else v0)

    grid = _build_grid(cfg, phase_list)

    X_ref, U_ref, G_ref = _initial_guess(cfg, grid, p0_vec, v0_vec)
    merit = _merit(cfg, grid, X_ref, U_ref, G_ref)
    eta_scale = 1.0
    converged = False
    status = "max_iterations"
    history: list[dict[str, Any]] = []

    ca = _require_casadi()
    for iteration in range(cfg.max_iterations):
        A, B, c = _linearize(cfg, grid, X_ref)
        candidate = _solve_subproblem(
            ca, cfg, grid, A, B, c, X_ref, U_ref, G_ref, eta_scale
        )
        candidate_X = _rollout(cfg, grid, X_ref[:, 0], candidate.U)
        delta = max(
            float(np.max(np.abs(candidate_X - X_ref))),
            float(np.max(np.abs(candidate.U - U_ref))),
        )
        candidate_merit = _merit(cfg, grid, candidate_X, candidate.U, candidate.G)
        accepted = candidate.success and candidate_merit <= merit + 1e-9 * max(1.0, abs(merit))
        history.append(
            {
                "iteration": iteration,
                "status": candidate.status,
                "delta": delta,
                "merit": candidate_merit,
                "accepted": accepted,
                "trust_scale": eta_scale,
                "dynamics_defect": float(
                    np.max(np.abs(candidate_X - candidate.X))
                ),
            }
        )
        status = candidate.status
        if accepted:
            X_ref, U_ref, G_ref = candidate_X, candidate.U, candidate.G
            merit = candidate_merit
            if delta <= cfg.tolerance:
                converged = True
                break
            eta_scale = min(eta_scale * 1.2, 8.0)
        else:
            eta_scale = max(eta_scale * 0.5, 0.01)

    gravity = np.array([0.0, 0.0, cfg.gravity_m_s2])
    thrust = U_ref.T
    speed = np.linalg.norm(U_ref, axis=0)
    # The throttle is the actual thrust magnitude, not the slack G: the two
    # coincide at the optimum only when the minimum-thrust bound is inactive.
    throttle = np.clip(speed / max(grid.a_engine, _EPS), 0.0, 1.0)
    # Controls live on the steps; repeat the last one so node-indexed fields
    # (acceleration, throttle) share the state time base.
    thrust_nodes = np.concatenate([thrust, thrust[-1:]], axis=0)
    throttle_nodes = np.concatenate([throttle, throttle[-1:]])
    p_target = np.asarray(cfg.p_target, dtype=np.float64)
    v_target = np.asarray(cfg.v_target, dtype=np.float64)

    tilt = np.degrees(
        np.arccos(np.clip(-U_ref[2] / np.maximum(speed, _EPS), -1.0, 1.0))
    )
    thrust_violation = float(np.max(np.maximum(speed - G_ref, 0.0)))
    min_thrust_violation = float(np.max(np.maximum(grid.g_min - speed, 0.0)))
    tilt_violation = float(
        np.max(np.maximum(grid.cos_tilt * G_ref + U_ref[2], 0.0))
    )
    glide_violation = 0.0
    for k in range(1, grid.n_steps + 1):
        if bool(grid.glide_active[k]):
            horizontal = float(
                np.linalg.norm(X_ref[:2, k] - p_target[:2])
            )
            altitude = float(p_target[2] - X_ref[2, k])
            glide_violation = max(
                glide_violation, grid.tan_glide[k] * horizontal - altitude
            )

    meta: dict[str, Any] = {
        "solver": cfg.solver,
        "status": status,
        "iterations": len(history),
        "terminal_position_error_m": float(
            np.linalg.norm(X_ref[:3, -1] - p_target)
        ),
        "terminal_velocity_error_m_s": float(
            np.linalg.norm(X_ref[3:, -1] - v_target)
        ),
        "max_thrust_violation_m_s2": thrust_violation,
        "max_min_thrust_violation_m_s2": min_thrust_violation,
        "max_tilt_violation": tilt_violation,
        "max_glide_violation_m": glide_violation,
        "max_tilt_deg": float(np.max(tilt)) if tilt.size else 0.0,
        "throttle_min": float(np.min(throttle)) if throttle.size else 0.0,
        "throttle_max": float(np.max(throttle)) if throttle.size else 0.0,
        "trust_region_scale": eta_scale,
        "acados_available": _acados_available(),
        "phases": [
            {
                "duration_s": float(phase.duration_s),
                "steps": int(phase.steps),
                "mode": int(phase.mode),
            }
            for phase in phase_list
        ],
        "history": history,
    }

    return PDGResult(
        t=torch.as_tensor(grid.t, dtype=torch.float32),
        p=torch.as_tensor(X_ref[:3].T, dtype=torch.float32),
        v=torch.as_tensor(X_ref[3:].T, dtype=torch.float32),
        a=torch.as_tensor(thrust_nodes + gravity, dtype=torch.float32),
        u=torch.as_tensor(throttle_nodes[:, None], dtype=torch.float32),
        mode=torch.as_tensor(grid.mode, dtype=torch.int64),
        cost=merit,
        converged=converged,
        meta=meta,
    )
