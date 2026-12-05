from __future__ import annotations

import bisect
import math
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from ..quat import from_euler, normalize, rotate, slerp
from .log import FrameRecord

if TYPE_CHECKING:
    from ..config.schema import RenderConfig

__all__ = [
    "BakedScene",
    "CameraTrack",
    "bake",
    "decimate",
    "write_alembic",
    "write_npz",
    "write_usd",
]

_SEA_LEVEL_PRESSURE = 101_325.0
_SEA_LEVEL_DENSITY = 1.225
_SCALE_HEIGHT = 8_500.0
_MAX_Q_REFERENCE = 20_000.0
_EPS = 1e-12

_QUAT_KEYS = frozenset({"q", "quat", "quaternion", "attitude", "orientation"})
_THROTTLE_KEYS = ("throttle",)
_QDYN_KEYS = ("q_dyn", "dynamic_pressure", "qbar", "max_q", "max_q_pa")
_PRESSURE_KEYS = ("ambient_pressure", "static_pressure", "pressure", "p_amb")
_DENSITY_KEYS = ("rho", "density", "air_density")
_SPEED_KEYS = ("speed", "air_speed", "speed_m_s")


# ---------------------------------------------------------------------------
# Scene containers
# ---------------------------------------------------------------------------


@dataclass
class CameraTrack:
    """Baked transform samples for one camera.

    ``position`` is NED metres and ``quaternion`` is the scalar-first
    body-to-NED orientation of the camera.  Every array shares the scene's
    time base.
    """

    times: Tensor
    position: Tensor
    quaternion: Tensor
    fov: float = 60.0


@dataclass
class BakedScene:
    """Decimated, tensorised contents of a rollout ready for rendering."""

    times: Tensor
    rocket: Tensor
    cameras: dict[str, CameraTrack]
    plume: Tensor
    glow: Tensor

    def __len__(self) -> int:
        """Number of baked frames."""
        return int(self.times.shape[0])


def _empty_scene() -> BakedScene:
    empty = torch.zeros(0, dtype=torch.float32)
    return BakedScene(
        times=empty,
        rocket=torch.zeros(0, 7, dtype=torch.float32),
        cameras={},
        plume=empty.clone(),
        glow=empty.clone(),
    )


# ---------------------------------------------------------------------------
# Decimation
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _blend(a: Any, b: Any, alpha: float, key: str | None = None) -> Any:
    """Linearly blend two record values, slerping orientation quaternions."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        out: dict[str, Any] = {}
        for name in a:
            out[name] = _blend(a[name], b[name], alpha, name) if name in b else a[name]
        for name in b:
            if name not in a:
                out[name] = b[name]
        return out
    if isinstance(a, Sequence) and isinstance(b, Sequence) and not isinstance(a, str):
        if len(a) != len(b):
            return a
        if key in _QUAT_KEYS and len(a) == 4 and all(_is_number(v) for v in list(a) + list(b)):
            q0 = torch.as_tensor(a, dtype=torch.float64)
            q1 = torch.as_tensor(b, dtype=torch.float64)
            return slerp(q0, q1, alpha).tolist()
        return [_blend(x, y, alpha, key) for x, y in zip(a, b, strict=False)]
    if isinstance(a, bool) or isinstance(b, bool):
        return a
    if _is_number(a) and _is_number(b):
        return a + (b - a) * alpha
    return a


def _blend_records(a: FrameRecord, b: FrameRecord, alpha: float, t: float) -> FrameRecord:
    return replace(
        a,
        t=t,
        truth=_blend(a.truth, b.truth, alpha),
        est=_blend(a.est, b.est, alpha),
        cmd=_blend(a.cmd, b.cmd, alpha),
        legs=a.legs + (b.legs - a.legs) * alpha,
        env=_blend(a.env, b.env, alpha),
        reward=a.reward + (b.reward - a.reward) * alpha,
    )


def decimate(records: list[FrameRecord], fps: float) -> list[FrameRecord]:
    """Resample ``records`` onto a uniform ``fps`` grid.

    Orientation entries (``q`` and friends) are interpolated with spherical
    linear interpolation; every other numeric leaf is linearly interpolated
    and non-numeric fields keep the value of the preceding record.  The first
    and last records are preserved, and a source at or below ``fps`` is
    returned unchanged rather than upsampled.

    This intentionally differs from :func:`solitire.render.log.decimate`,
    which only drops samples.  Baking needs frames on an exact grid so that
    camera and transform tracks share one time base, which requires
    interpolation (and slerp for attitude); neither function should delegate
    to the other.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    records = list(records)
    if len(records) <= 2:
        return list(records)

    times = [float(record.t) for record in records]
    if any(b < a for a, b in zip(times, times[1:], strict=False)):
        order = sorted(range(len(records)), key=times.__getitem__)
        records = [records[i] for i in order]
        times = [times[i] for i in order]

    span = times[-1] - times[0]
    if span <= _EPS:
        return [records[0]]
    source_fps = (len(records) - 1) / span
    if source_fps <= fps + 1e-9:
        return records

    step = 1.0 / fps
    count = int(math.floor(span / step + 1e-9)) + 1
    targets = [times[0] + i * step for i in range(count)]
    if targets[-1] < times[-1] - 1e-9:
        targets.append(times[-1])

    out: list[FrameRecord] = []
    for target in targets:
        index = bisect.bisect_right(times, target) - 1
        index = min(max(index, 0), len(records) - 2)
        a, b = records[index], records[index + 1]
        if abs(target - a.t) <= 1e-9:
            out.append(a)
        elif abs(target - b.t) <= 1e-9:
            out.append(b)
        else:
            alpha = (target - a.t) / (b.t - a.t)
            out.append(_blend_records(a, b, alpha, target))
    return out


# ---------------------------------------------------------------------------
# Record field extraction
# ---------------------------------------------------------------------------


def _as_scalar(value: Any) -> float | None:
    if isinstance(value, Tensor):
        return float(value.reshape(-1)[0]) if value.numel() else None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Sequence) and not isinstance(value, str) and value:
        return _as_scalar(value[0])
    return None


def _search(mapping: Any, keys: tuple[str, ...]) -> float | None:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        if key in mapping:
            value = _as_scalar(mapping[key])
            if value is not None:
                return value
    for value in mapping.values():
        if isinstance(value, Mapping):
            found = _search(value, keys)
            if found is not None:
                return found
    return None


def _record_value(record: FrameRecord, keys: tuple[str, ...]) -> float | None:
    for container in (record.truth, record.est, record.cmd, record.env):
        found = _search(container, keys)
        if found is not None:
            return found
    return None


def _vector(value: Any, size: int, default: Sequence[float]) -> list[float]:
    if isinstance(value, Tensor):
        flat = value.reshape(-1).tolist()
    elif isinstance(value, Sequence) and not isinstance(value, str):
        flat = list(value)
    else:
        flat = []
    if len(flat) != size:
        return list(default)
    try:
        return [float(item) for item in flat]
    except (TypeError, ValueError):
        return list(default)


def _record_vector(record: FrameRecord, keys: tuple[str, ...], size: int, default):
    for container in (record.truth, record.est, record.cmd, record.env):
        for key in keys:
            if isinstance(container, Mapping) and key in container:
                return _vector(container[key], size, default)
    return list(default)


# ---------------------------------------------------------------------------
# Signal derivation
# ---------------------------------------------------------------------------


def _altitude(position: Tensor) -> Tensor:
    return (-position[:, 2]).clamp_min(0.0)


def _effects(records: list[FrameRecord], position: Tensor) -> tuple[Tensor, Tensor]:
    throttle: list[float] = []
    pressure: list[float] = []
    density: list[float] = []
    speed: list[float] = []
    q_dyn: list[float] = []

    for index, record in enumerate(records):
        alt = float(_altitude(position[index : index + 1])[0])
        ambient = math.exp(-alt / _SCALE_HEIGHT)

        throttle.append(_record_value(record, _THROTTLE_KEYS) or 0.0)

        recorded_pressure = _record_value(record, _PRESSURE_KEYS)
        p = recorded_pressure if recorded_pressure is not None else _SEA_LEVEL_PRESSURE * ambient
        pressure.append(max(p, 0.0))

        recorded_density = _record_value(record, _DENSITY_KEYS)
        rho = recorded_density if recorded_density is not None else _SEA_LEVEL_DENSITY * ambient
        density.append(max(rho, 0.0))

        recorded_speed = _record_value(record, _SPEED_KEYS)
        if recorded_speed is None:
            velocity = _record_vector(record, ("v", "velocity"), 3, (0.0, 0.0, 0.0))
            recorded_speed = math.sqrt(sum(component * component for component in velocity))
        speed.append(max(recorded_speed, 0.0))

        recorded_q = _record_value(record, _QDYN_KEYS)
        q_dyn.append(
            max(recorded_q, 0.0)
            if recorded_q is not None
            else 0.5 * density[-1] * speed[-1] * speed[-1]
        )

    throttle_t = torch.tensor(throttle, dtype=torch.float32)
    pressure_t = torch.tensor(pressure, dtype=torch.float32)
    q_dyn_t = torch.tensor(q_dyn, dtype=torch.float32)

    expansion = (1.0 - pressure_t / _SEA_LEVEL_PRESSURE).clamp(0.0, 1.0)
    plume = (throttle_t * (0.35 + 0.65 * expansion)).clamp(0.0, 1.0)
    glow = torch.tanh(q_dyn_t / _MAX_Q_REFERENCE)
    return plume, glow


# ---------------------------------------------------------------------------
# Camera tracks
# ---------------------------------------------------------------------------


def _normalise_rows(vectors: Tensor, fallback: Tensor) -> Tensor:
    norm = vectors.norm(dim=-1, keepdim=True)
    unit = vectors / norm.clamp_min(_EPS)
    return torch.where(norm > 1e-9, unit, fallback)


def _velocity(position: Tensor, times: Tensor) -> Tensor:
    count = position.shape[0]
    velocity = torch.zeros_like(position)
    if count < 2:
        return velocity
    dt = (times[1:] - times[:-1]).clamp_min(1e-6).unsqueeze(-1)
    segment = (position[1:] - position[:-1]) / dt
    velocity[0] = segment[0]
    velocity[-1] = segment[-1]
    if count > 2:
        velocity[1:-1] = 0.5 * (segment[:-1] + segment[1:])
    return velocity


def _look_at(eye: Tensor, target: Tensor) -> Tensor:
    delta = target - eye
    distance = delta.norm(dim=-1, keepdim=True)
    forward = torch.where(
        distance > 1e-9,
        delta / distance.clamp_min(_EPS),
        torch.tensor([1.0, 0.0, 0.0], dtype=delta.dtype),
    )
    yaw = torch.atan2(forward[:, 1], forward[:, 0])
    pitch = torch.asin((-forward[:, 2]).clamp(-1.0, 1.0))
    roll = torch.zeros_like(yaw)
    return from_euler(roll, pitch, yaw)


def _camera_tracks(times: Tensor, position: Tensor, orientation: Tensor) -> dict[str, CameraTrack]:
    if times.numel() == 0:
        return {}

    count = times.shape[0]
    up = torch.tensor([0.0, 0.0, -1.0], dtype=position.dtype)
    ground_eye = torch.tensor([35.0, -25.0, -2.0], dtype=position.dtype)
    ground_position = ground_eye.expand(count, 3).clone()

    forward_fallback = rotate(orientation, torch.tensor([1.0, 0.0, 0.0], dtype=position.dtype))
    forward_fallback = _normalise_rows(
        forward_fallback, torch.tensor([1.0, 0.0, 0.0], dtype=position.dtype)
    )
    forward = _normalise_rows(_velocity(position, times), forward_fallback)
    chase_position = position - forward * 18.0 + up * 6.0

    return {
        "ground": CameraTrack(
            times=times,
            position=ground_position,
            quaternion=_look_at(ground_position, position),
            fov=55.0,
        ),
        "chase": CameraTrack(
            times=times,
            position=chase_position,
            quaternion=_look_at(chase_position, position),
            fov=65.0,
        ),
        "onboard": CameraTrack(
            times=times,
            position=position.clone(),
            quaternion=orientation.clone(),
            fov=90.0,
        ),
    }


def _continuous(quaternions: Tensor) -> Tensor:
    """Remove the double-cover sign flips so tracks interpolate smoothly."""
    out = quaternions.clone()
    for index in range(1, out.shape[0]):
        if float((out[index - 1] * out[index]).sum()) < 0.0:
            out[index] = -out[index]
    return out


# ---------------------------------------------------------------------------
# Baking
# ---------------------------------------------------------------------------


def bake(records: list[FrameRecord], cfg: RenderConfig) -> BakedScene:
    """Decimate ``records`` and pack them into render-ready tensors."""
    fps = float(getattr(cfg, "fps", 60))
    frames = decimate(records, fps)
    if not frames:
        return _empty_scene()

    times = torch.tensor([record.t for record in frames], dtype=torch.float32)
    positions = torch.tensor(
        [_record_vector(record, ("p", "position"), 3, (0.0, 0.0, 0.0)) for record in frames],
        dtype=torch.float32,
    )
    quaternions = torch.tensor(
        [
            _record_vector(record, ("q", "quat", "quaternion"), 4, (1.0, 0.0, 0.0, 0.0))
            for record in frames
        ],
        dtype=torch.float32,
    )
    quaternions = _continuous(normalize(quaternions, fix_sign=False))
    rocket = torch.cat((positions, quaternions), dim=-1)

    plume, glow = _effects(frames, positions)
    return BakedScene(
        times=times,
        rocket=rocket,
        cameras=_camera_tracks(times, positions, quaternions),
        plume=plume,
        glow=glow,
    )


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _as_numpy(value: Tensor | float) -> Any:
    import numpy as np

    if isinstance(value, Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _npz_key(name: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in name)


def _write_npz_arrays(arrays: Mapping[str, Any], path: Path) -> None:
    import numpy as np

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{_npz_key(name)}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            with archive.open(info, "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asarray(arrays[name]), allow_pickle=False)


def write_npz(scene: BakedScene, path: str | Path) -> None:
    """Write a baked scene to an uncompressed NPZ archive.

    This is the always-available fallback: it only needs NumPy, and reading it
    back with :func:`numpy.load` returns every tensor under its field name plus
    ``camera_<name>_{times,position,quaternion}`` entries.
    """
    resolved = Path(path)
    if not resolved.suffix:
        resolved = resolved.with_suffix(".npz")
    resolved.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, Any] = {
        "times": _as_numpy(scene.times),
        "rocket": _as_numpy(scene.rocket),
        "plume": _as_numpy(scene.plume),
        "glow": _as_numpy(scene.glow),
    }
    for name, track in scene.cameras.items():
        prefix = f"camera_{name}"
        arrays[f"{prefix}_times"] = _as_numpy(track.times)
        arrays[f"{prefix}_position"] = _as_numpy(track.position)
        arrays[f"{prefix}_quaternion"] = _as_numpy(track.quaternion)
        arrays[f"{prefix}_fov"] = _as_numpy(track.fov)
    _write_npz_arrays(arrays, resolved)


def _missing(package: str) -> ImportError:
    return ImportError(
        f"{package} is required for this export. Install it with "
        f"`pip install {package}` or `pip install 'solitire[render]'`."
    )


def write_usd(scene: BakedScene, path: str | Path) -> None:
    """Write a baked scene as a time-sampled USD stage.

    Requires the optional ``usd-core`` package from the ``render`` extra.
    """
    try:
        from pxr import Gf, Usd, UsdGeom
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise _missing("usd-core") from exc

    resolved = Path(path)
    if not resolved.suffix:
        resolved = resolved.with_suffix(".usda")
    resolved.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(resolved))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    times = [float(t) for t in scene.times]
    # Time codes are frame indices: derive the frame rate from the baked grid
    # so a clip of ``span`` seconds still plays back over ``span`` seconds.
    fps = 1.0 / max(times[1] - times[0], _EPS) if len(times) > 1 else 30.0
    time_codes = [(t - times[0]) * fps for t in times]
    if time_codes:
        stage.SetStartTimeCode(time_codes[0])
        stage.SetEndTimeCode(time_codes[-1])
    stage.SetFramesPerSecond(fps)
    stage.SetTimeCodesPerSecond(fps)

    def sample_xform(prim_path: str, positions: Tensor, quaternions: Tensor) -> None:
        xform = UsdGeom.Xform.Define(stage, prim_path)
        translate = xform.AddTranslateOp()
        orient = xform.AddOrientOp()
        for index, time in enumerate(time_codes):
            w, x, y, z = (float(v) for v in quaternions[index])
            translate.Set(Gf.Vec3d(*(float(v) for v in positions[index])), time)
            orient.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)), time)

    sample_xform("/World/Rocket", scene.rocket[:, :3], scene.rocket[:, 3:])
    for name, track in scene.cameras.items():
        sample_xform(f"/World/Cameras/{_npz_key(name)}", track.position, track.quaternion)
    stage.GetRootLayer().Save()


def write_alembic(scene: BakedScene, path: str | Path) -> None:
    """Write a baked scene as an Alembic archive of transform samples.

    Requires the optional ``alembic`` package from the ``render`` extra.
    """
    try:
        from alembic.Abc import OArchive
        from alembic.AbcCoreAbstract import TimeSampling
        from alembic.AbcGeom import OXform, XformSample
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise _missing("alembic") from exc

    resolved = Path(path)
    if not resolved.suffix:
        resolved = resolved.with_suffix(".abc")
    resolved.parent.mkdir(parents=True, exist_ok=True)

    times = [float(t) for t in scene.times]
    dt = (times[1] - times[0]) if len(times) > 1 else 1.0 / 30.0
    time_sampling = TimeSampling(dt, times[0] if times else 0.0)
    archive = OArchive(str(resolved))
    top = archive.getTop()
    world = OXform(top, "World", time_sampling)

    def sample_xform(name: str, positions: Tensor, quaternions: Tensor) -> None:
        xform = OXform(world, name, time_sampling)
        schema = xform.getSchema()
        for index in range(len(times)):
            sample = XformSample()
            sample.setTranslation(tuple(float(v) for v in positions[index]))
            w, x, y, z = (float(v) for v in quaternions[index])
            # The Alembic API takes an axis plus an angle in degrees, not a
            # quaternion.  Canonicalise the sign first so the angle stays in
            # [0, 180] degrees and takes the shortest arc.
            if w < 0.0:
                w, x, y, z = -w, -x, -y, -z
            sin_half = math.sqrt(x * x + y * y + z * z)
            if sin_half < _EPS:
                axis = (1.0, 0.0, 0.0)
                degrees = 0.0
            else:
                axis = (x / sin_half, y / sin_half, z / sin_half)
                degrees = math.degrees(2.0 * math.atan2(sin_half, w))
            sample.setRotation(axis, degrees)
            schema.set(sample)

    sample_xform("Rocket", scene.rocket[:, :3], scene.rocket[:, 3:])
    for name, track in scene.cameras.items():
        sample_xform(f"Cameras_{_npz_key(name)}", track.position, track.quaternion)
