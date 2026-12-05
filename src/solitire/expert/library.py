"""On-disk expert trajectory library and reference provider.

Each trajectory is stored as one torch file keyed by ``(phase, dispersion
seed)``; a JSON index at the library root records the small scalar metadata so
callers can inspect or select entries without loading tensors.

:class:`ExpertReference` resolves the trajectory for each environment's flight
phase -- falling back to the nearest stored seed -- and interpolates it at the
environment time.  The optional solver dependencies stay lazy:
:func:`generate_library` imports the PDG solver only when the caller does not supply one.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ..plant.state import TruthState
from .types import ExpertTrajectory

if TYPE_CHECKING:  # keeps the optional solver module out of the import path
    from .pdg import PDGResult

__all__ = [
    "ExpertLibrary",
    "ExpertReference",
    "LibraryCondition",
    "generate_library",
]

_INDEX_NAME = "index.json"
_TRAJECTORY_DIR = "trajectories"
_INDEX_FORMAT = "solitire.expert.library"
_TRAJECTORY_FORMAT = "solitire.expert.trajectory"
_FORMAT_VERSION = 1
_TENSOR_FIELDS = ("t", "p", "v", "a", "u", "mode")


def _as_int(name: str, value: Any) -> int:
    """Return ``value`` as a plain int, rejecting bools and non-integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _as_phase(value: Any) -> int:
    """Validate a flight-phase index."""
    phase = _as_int("phase", value)
    if phase < 0:
        raise ValueError(f"phase must be >= 0, got {phase}")
    return phase


def _as_seed(value: Any) -> int:
    """Validate a dispersion seed (any integer is a valid seed)."""
    return _as_int("seed", value)


def _triple(name: str, value: Any) -> tuple[float, float, float]:
    """Validate and normalise a three-component vector to a float tuple."""
    if isinstance(value, Tensor):
        if value.numel() != 3:
            raise ValueError(f"{name} must have three components, got {value.numel()}")
        components = value.detach().cpu().reshape(-1).tolist()
    else:
        try:
            components = list(value)
        except TypeError as exc:
            raise TypeError(f"{name} must be a sequence of three numbers") from exc
        if len(components) != 3:
            raise ValueError(f"{name} must have three components, got {len(components)}")
    out = tuple(float(component) for component in components)
    if not all(torch.isfinite(torch.tensor(component)) for component in out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    return out  # type: ignore[return-value]


def _key(phase: int, seed: int) -> tuple[int, int]:
    """Canonical in-memory key for one library entry."""
    return phase, seed


def _key_text(key: tuple[int, int]) -> str:
    """Stable text form of a key, used in the JSON index."""
    return f"{key[0]}:{key[1]}"


def _atomic_json_dump(data: Any, path: Path) -> None:
    """Write ``data`` as JSON to ``path`` atomically."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_torch_save(payload: Any, path: Path) -> None:
    """Write a torch payload to ``path`` atomically."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _encode_trajectory(trajectory: ExpertTrajectory) -> dict[str, Any]:
    """Pack a trajectory into a torch-serialisable payload."""
    return {
        "format": _TRAJECTORY_FORMAT,
        "version": _FORMAT_VERSION,
        "tensors": {
            name: getattr(trajectory, name).detach().cpu().contiguous()
            for name in _TENSOR_FIELDS
        },
        "cost": float(trajectory.cost),
        "converged": bool(trajectory.converged),
        "meta": trajectory.meta,
    }


def _decode_trajectory(payload: Any, path: Path) -> ExpertTrajectory:
    """Rebuild an :class:`ExpertTrajectory` from a saved payload."""
    if not isinstance(payload, dict) or payload.get("format") != _TRAJECTORY_FORMAT:
        raise ValueError(f"{path} is not a solitire expert trajectory file")
    if payload.get("version") != _FORMAT_VERSION:
        raise ValueError(
            f"{path} has unsupported trajectory format version {payload.get('version')!r}"
        )
    tensors = payload.get("tensors")
    if not isinstance(tensors, dict):
        raise ValueError(f"{path} is missing its tensor payload")
    missing = [name for name in _TENSOR_FIELDS if name not in tensors]
    if missing:
        raise ValueError(f"{path} is missing tensor fields {missing}")

    cost = payload.get("cost", 0.0)
    converged = payload.get("converged", True)
    meta = payload.get("meta", {})
    if not isinstance(converged, bool):
        raise ValueError(f"{path} has a non-boolean 'converged' flag")
    if not isinstance(meta, dict):
        raise ValueError(f"{path} has a non-dict 'meta' payload")
    try:
        return ExpertTrajectory(
            t=tensors["t"],
            p=tensors["p"],
            v=tensors["v"],
            a=tensors["a"],
            u=tensors["u"],
            mode=tensors["mode"],
            cost=float(cost),
            converged=converged,
            meta=meta,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} contains an invalid expert trajectory: {exc}") from exc


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------


class ExpertLibrary:
    """Directory of expert trajectories addressed by ``(phase, seed)``.

    The library root holds ``index.json`` plus one torch file per entry under
    ``trajectories/``.  The index is loaded on first use and cached; call
    :meth:`reload` after another process modifies the directory.

    Parameters
    ----------
    root:
        Library directory.  It may not exist yet: :meth:`save` creates it,
        while reads raise a clear error for a missing or empty library.
    """

    def __init__(self, root: str | Path) -> None:
        if not isinstance(root, (str, os.PathLike)):
            raise TypeError(f"root must be a path, got {type(root).__name__}")
        self.root = Path(root)
        self._entries: dict[tuple[int, int], dict[str, Any]] | None = None

    @property
    def index_path(self) -> Path:
        """Path of the JSON index file."""
        return self.root / _INDEX_NAME

    def __len__(self) -> int:
        return len(self._load_index())

    def reload(self) -> ExpertLibrary:
        """Drop the cached index so the next operation re-reads the directory."""
        self._entries = None
        return self

    def keys(self) -> list[tuple[int, int]]:
        """All stored ``(phase, seed)`` keys, sorted."""
        return sorted(self._load_index())

    def phases(self) -> list[int]:
        """Sorted flight-phase indices present in the library."""
        return sorted({phase for phase, _ in self._load_index()})

    def seeds(self, phase: int) -> list[int]:
        """Sorted dispersion seeds stored for ``phase``."""
        phase = _as_phase(phase)
        return sorted(seed for p, seed in self._load_index() if p == phase)

    def has(self, phase: int, seed: int) -> bool:
        """Whether an exact ``(phase, seed)`` entry exists."""
        return _key(_as_phase(phase), _as_seed(seed)) in self._load_index()

    def nearest_key(self, phase: int, seed: int) -> tuple[int, int]:
        """Return the closest stored seed within ``phase``.

        Ties are broken by the smaller seed so selection is deterministic.
        """
        phase, seed = _as_phase(phase), _as_seed(seed)
        entries = self._load_index()
        candidates = sorted(s for p, s in entries if p == phase)
        if not candidates:
            if not entries:
                raise LookupError(f"expert library at {self.root} is empty")
            raise LookupError(
                f"no expert trajectory for phase {phase} in {self.root}; "
                f"available phases: {sorted({p for p, _ in entries})}"
            )
        nearest = min(candidates, key=lambda candidate: (abs(candidate - seed), candidate))
        return phase, nearest

    def load(self, phase: int, seed: int) -> ExpertTrajectory:
        """Load one exact ``(phase, seed)`` trajectory."""
        key = _key(_as_phase(phase), _as_seed(seed))
        entries = self._load_index()
        if key not in entries:
            self._raise_missing(key, entries)
        return self._load_entry(entries[key])

    def nearest(self, phase: int, seed: int) -> ExpertTrajectory:
        """Load the trajectory with the closest seed within ``phase``."""
        return self.load(*self.nearest_key(phase, seed))

    def save(
        self,
        phase: int,
        seed: int,
        trajectory: ExpertTrajectory,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Store ``trajectory`` under ``(phase, seed)`` and return its file path.

        Raises :class:`FileExistsError` when the key is already present unless
        ``overwrite`` is true.
        """
        phase, seed = _as_phase(phase), _as_seed(seed)
        if not isinstance(trajectory, ExpertTrajectory):
            raise TypeError(
                f"trajectory must be an ExpertTrajectory, got {type(trajectory).__name__}"
            )
        key = _key(phase, seed)
        entries = self._load_index()
        if key in entries and not overwrite:
            raise FileExistsError(
                f"expert trajectory for phase {phase}, seed {seed} already exists "
                f"in {self.root}; pass overwrite=True to replace it"
            )

        relative = Path(_TRAJECTORY_DIR) / f"phase{phase}_seed{seed}.pt"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)

        previous = dict(entries)
        # Keep the old trajectory aside until the index is safely rewritten: an
        # overwrite replaces the file first, so a failed index write must restore
        # it rather than leave the restored index pointing at a deleted file.
        backup = path.with_name(path.name + ".bak")
        if key in entries and path.exists():
            os.replace(path, backup)
        try:
            _atomic_torch_save(_encode_trajectory(trajectory), path)
            entries[key] = {
                "phase": phase,
                "seed": seed,
                "file": relative.as_posix(),
                "n_samples": int(trajectory.t.numel()),
                "cost": float(trajectory.cost),
                "converged": bool(trajectory.converged),
            }
            self._write_index(entries)
        except Exception:
            entries.clear()
            entries.update(previous)
            if path.exists():
                path.unlink()
            if backup.exists():
                os.replace(backup, path)
            raise
        else:
            if backup.exists():
                backup.unlink()
        return path

    def _load_index(self) -> dict[tuple[int, int], dict[str, Any]]:
        """Read and validate the JSON index, caching the result."""
        if self._entries is not None:
            return self._entries
        path = self.index_path
        if not path.exists():
            self._entries = {}
            return self._entries
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"expert library index {path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict) or data.get("format") != _INDEX_FORMAT:
            raise ValueError(f"{path} is not a solitire expert library index")
        if data.get("version") != _FORMAT_VERSION:
            raise ValueError(
                f"{path} has unsupported library format version {data.get('version')!r}"
            )
        raw = data.get("entries")
        if not isinstance(raw, dict):
            raise ValueError(f"{path} is missing its 'entries' mapping")

        entries: dict[tuple[int, int], dict[str, Any]] = {}
        for text_key, entry in raw.items():
            if not isinstance(entry, dict):
                raise ValueError(f"{path} entry {text_key!r} is not an object")
            phase = _as_phase(entry.get("phase"))
            seed = _as_seed(entry.get("seed"))
            file = entry.get("file")
            if not isinstance(file, str) or not file:
                raise ValueError(f"{path} entry {text_key!r} has no trajectory file")
            if _key_text(_key(phase, seed)) != text_key:
                raise ValueError(
                    f"{path} entry key {text_key!r} does not match its phase/seed"
                )
            entries[_key(phase, seed)] = {
                "phase": phase,
                "seed": seed,
                "file": file,
                "n_samples": int(entry.get("n_samples", 0)),
                "cost": float(entry.get("cost", 0.0)),
                "converged": bool(entry.get("converged", True)),
            }
        self._entries = entries
        return self._entries

    def _write_index(self, entries: dict[tuple[int, int], dict[str, Any]]) -> None:
        """Persist ``entries`` and update the cache."""
        self.root.mkdir(parents=True, exist_ok=True)
        data = {
            "format": _INDEX_FORMAT,
            "version": _FORMAT_VERSION,
            "entries": {_key_text(key): entries[key] for key in sorted(entries)},
        }
        _atomic_json_dump(data, self.index_path)
        self._entries = entries

    def _load_entry(self, entry: dict[str, Any]) -> ExpertTrajectory:
        """Load the trajectory file referenced by one index entry.

        Files are read with ``weights_only=False``, so only load libraries from
        trusted directories.
        """
        path = self.root / entry["file"]
        if not path.exists():
            raise FileNotFoundError(
                f"expert library index references missing trajectory file {path}"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return _decode_trajectory(payload, path)

    def _raise_missing(self, key: tuple[int, int], entries: dict[Any, Any]) -> None:
        """Raise a descriptive lookup error for a missing exact key."""
        if not entries:
            raise KeyError(f"expert library at {self.root} is empty")
        available = ", ".join(_key_text(item) for item in sorted(entries))
        raise KeyError(
            f"no expert trajectory for phase {key[0]}, seed {key[1]} in {self.root}; "
            f"available keys: {available}"
        )


# ---------------------------------------------------------------------------
# Reference provider
# ---------------------------------------------------------------------------


class ExpertReference:
    """Reference provider backed by an :class:`ExpertLibrary`.

    For each environment the provider looks up the trajectory for the current
    flight phase and the configured dispersion seed.  An exact seed match is
    preferred; otherwise the nearest seed stored for that phase is used.
    Resolved trajectories are cached per phase until :meth:`reset` is called.

    Parameters
    ----------
    library:
        Source trajectory library.
    seed:
        Dispersion seed requested for every phase.  It need not exist: the
        library's nearest-seed fallback handles that case.
    """

    def __init__(self, library: ExpertLibrary, *, seed: int = 0) -> None:
        if not isinstance(library, ExpertLibrary):
            raise TypeError(f"library must be an ExpertLibrary, got {type(library).__name__}")
        self.library = library
        self.seed = _as_seed(seed)
        self._cache: dict[int, ExpertTrajectory] = {}

    def reset(self) -> None:
        """Drop cached trajectories (call after the library changes)."""
        self._cache.clear()

    def trajectory(self, phase: int) -> ExpertTrajectory:
        """Resolve and cache the trajectory used for ``phase``."""
        phase = _as_phase(phase)
        cached = self._cache.get(phase)
        if cached is None:
            cached = self.library.nearest(phase, self.seed)
            self._cache[phase] = cached
        return cached

    def reference(self, state: TruthState) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(p_ref, v_ref, a_ref)``, each ``(N, 3)``, for ``state``.

        Every environment is interpolated on the trajectory selected for its
        current mode.  Times outside a trajectory's range clamp to its first or
        last sample, matching :meth:`ExpertTrajectory.at`.
        """
        t = getattr(state, "t", None)
        p = getattr(state, "p", None)
        mode = getattr(state, "mode", None)
        if not isinstance(t, Tensor) or not isinstance(p, Tensor) or not isinstance(mode, Tensor):
            raise TypeError("state must provide tensor t, p and mode fields")
        if t.ndim != 1:
            raise ValueError(f"state.t must be 1-D, got shape {tuple(t.shape)}")
        if mode.shape != t.shape:
            raise ValueError(
                f"state.mode must have shape {tuple(t.shape)}, got {tuple(mode.shape)}"
            )
        if p.shape != (t.shape[0], 3):
            raise ValueError(
                f"state.p must have shape ({t.shape[0]}, 3), got {tuple(p.shape)}"
            )
        if not bool(torch.isfinite(t).all()):
            raise ValueError("state.t contains non-finite values")

        n = t.shape[0]
        device, dtype = p.device, p.dtype
        p_ref = torch.zeros((n, 3), device=device, dtype=dtype)
        v_ref = torch.zeros((n, 3), device=device, dtype=dtype)
        a_ref = torch.zeros((n, 3), device=device, dtype=dtype)
        if n == 0:
            return p_ref, v_ref, a_ref

        for mode_value in torch.unique(mode):
            mask = mode == mode_value
            trajectory = self.trajectory(int(mode_value))
            query = t[mask].to(device=trajectory.t.device, dtype=trajectory.t.dtype)
            p_out, v_out, a_out = trajectory.at(query)
            p_ref[mask] = p_out.to(device=device, dtype=dtype)
            v_ref[mask] = v_out.to(device=device, dtype=dtype)
            a_ref[mask] = a_out.to(device=device, dtype=dtype)
        return p_ref, v_ref, a_ref


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LibraryCondition:
    """One dispersed initial condition to solve into the library.

    Attributes
    ----------
    phase:
        Flight-phase index used as the first half of the library key.
    seed:
        Dispersion seed used as the second half of the library key.
    p0, v0:
        Optional NED initial position [m] and velocity [m/s].  ``None`` keeps
        the solver configuration's own boundary condition.
    """

    phase: int
    seed: int
    p0: tuple[float, float, float] | None = None
    v0: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "phase", _as_phase(self.phase))
        object.__setattr__(self, "seed", _as_seed(self.seed))
        if self.p0 is not None:
            object.__setattr__(self, "p0", _triple("p0", self.p0))
        if self.v0 is not None:
            object.__setattr__(self, "v0", _triple("v0", self.v0))


def _as_trajectory(result: Any) -> ExpertTrajectory:
    """Coerce a solver result to :class:`ExpertTrajectory`."""
    if isinstance(result, ExpertTrajectory):
        return result
    from .pdg import PDGResult

    if isinstance(result, PDGResult):
        return result.to_trajectory()
    raise TypeError(
        "solver must return an ExpertTrajectory or PDGResult, "
        f"got {type(result).__name__}"
    )


def _default_solver(condition: LibraryCondition, cfg: Any) -> PDGResult:
    """Solve one condition with the lazy PDG path."""
    from .pdg import PDGConfig, solve_pdg

    base = cfg if cfg is not None else PDGConfig()
    if not isinstance(base, PDGConfig):
        raise TypeError(f"cfg must be a PDGConfig, got {type(base).__name__}")
    p0 = condition.p0 if condition.p0 is not None else base.p0
    v0 = condition.v0 if condition.v0 is not None else base.v0
    return solve_pdg(base, p0=p0, v0=v0)


def generate_library(
    library: ExpertLibrary | str | Path,
    conditions: Iterable[LibraryCondition],
    *,
    solver: Callable[[LibraryCondition], ExpertTrajectory | PDGResult] | None = None,
    cfg: Any = None,
    overwrite: bool = False,
) -> ExpertLibrary:
    """Generate expert trajectories for dispersed initial conditions.

    Parameters
    ----------
    library:
        Target library, or its root directory.
    conditions:
        One :class:`LibraryCondition` per ``(phase, seed)`` entry.  Duplicate
        keys are rejected.
    solver:
        Optional callable ``solver(condition) -> ExpertTrajectory | PDGResult``.
        When omitted, each condition is solved through the lazy
        :func:`~solitire.expert.pdg.solve_pdg` path using ``cfg``.
    cfg:
        Optional :class:`~solitire.expert.pdg.PDGConfig` used by the default
        solver.  It is ignored when ``solver`` is supplied.
    overwrite:
        Replace existing entries instead of raising ``FileExistsError``.

    Returns
    -------
    ExpertLibrary
        The populated library.
    """
    if isinstance(library, (str, os.PathLike)):
        library = ExpertLibrary(library)
    elif not isinstance(library, ExpertLibrary):
        raise TypeError(
            f"library must be an ExpertLibrary or path, got {type(library).__name__}"
        )
    if solver is not None and not callable(solver):
        raise TypeError("solver must be callable")

    condition_list = list(conditions)
    if not condition_list:
        raise ValueError("at least one LibraryCondition is required")
    seen: set[tuple[int, int]] = set()
    for condition in condition_list:
        if not isinstance(condition, LibraryCondition):
            raise TypeError(
                f"conditions entries must be LibraryCondition, got {type(condition).__name__}"
            )
        key = _key(condition.phase, condition.seed)
        if key in seen:
            raise ValueError(
                f"duplicate library condition for phase {condition.phase}, "
                f"seed {condition.seed}"
            )
        seen.add(key)

    for condition in condition_list:
        if solver is None:
            result: Any = _default_solver(condition, cfg)
        else:
            result = solver(condition)
        library.save(
            condition.phase,
            condition.seed,
            _as_trajectory(result),
            overwrite=overwrite,
        )
    return library
