from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

from torch import Tensor

from ..env.phase import Mode
from ..env.types import StepResult

__all__ = [
    "FrameRecord",
    "RolloutLogger",
    "decimate",
    "load_rollout",
    "to_mcap",
    "to_parquet",
    "to_rrd",
]

_SUPPORTED_FORMATS = ("jsonl", "parquet", "mcap", "rrd")
_JSONL_SUFFIXES = (".jsonl", ".ndjson", ".json")
_PARQUET_SUFFIXES = (".parquet", ".pq")
_MCAP_SUFFIXES = (".mcap",)
_RRD_SUFFIXES = (".rrd",)


# ---------------------------------------------------------------------------
# JSON-safe conversion
# ---------------------------------------------------------------------------


def _to_jsonable(value: Any) -> Any:
    """Recursively convert a value into plain JSON-serialisable Python.

    Tensors become scalars or nested lists, dataclasses become mappings of
    their fields, and NumPy-like objects are converted through ``tolist``.
    Anything else is stringified so a record can always be written.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_jsonable(getattr(value, f.name)) for f in fields(value)}
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _to_jsonable(tolist())
    return str(value)


def _select(value: Any, index: int) -> Any:
    """Pick environment ``index`` out of a possibly batched value.

    Tensors and objects exposing ``index`` (plant/nav states) are subset along
    the batch dimension; mappings are subset recursively so payloads nested in
    ``debug`` follow their environment too.  Everything else passes through.
    """
    if value is None or isinstance(value, (str, bytes, list, tuple)):
        return value
    if isinstance(value, dict):
        return {key: _select(item, index) for key, item in value.items()}
    if isinstance(value, Tensor):
        return value if value.ndim == 0 else value[index]
    selector = getattr(value, "index", None)
    if callable(selector):
        try:
            return selector(index)
        except (IndexError, TypeError, ValueError):
            return value
    return value


def _to_float(value: Any, default: float = 0.0) -> float:
    """Best-effort scalar float conversion, returning ``default`` on failure."""
    if value is None:
        return default
    if isinstance(value, Tensor):
        if value.numel() == 0:
            return default
        return float(value.reshape(-1)[0])
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_bool(value: Any) -> bool:
    """Best-effort scalar bool conversion."""
    if value is None:
        return False
    if isinstance(value, Tensor):
        return bool(value.reshape(-1)[0]) if value.numel() else False
    return bool(value)


def _mode_name(value: Any) -> str:
    """Human-readable flight-phase name for a mode index."""
    try:
        return Mode(int(_to_float(value))).name.lower()
    except (ValueError, TypeError):
        return "unknown"


def _engine_label(throttle: float) -> str:
    """Coarse engine state derived from the realised throttle."""
    if throttle <= 1e-6:
        return "off"
    if throttle >= 0.995:
        return "full"
    return "partial"


# ---------------------------------------------------------------------------
# Record schema
# ---------------------------------------------------------------------------


@dataclass
class FrameRecord:
    """One logged simulation frame.

    The record is the on-disk schema shared by every rollout format.  Nested
    mappings (``truth``, ``est``, ``cmd``, ``env``) hold plain Python values --
    floats, ints, bools, strings and lists -- so a record survives a JSON
    round-trip unchanged.
    """

    t: float
    truth: dict
    est: dict
    cmd: dict
    mode: str
    engine: str
    legs: float
    env: dict
    reward: float
    shield_active: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain field mapping."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameRecord:
        """Rebuild a record from a mapping, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        missing = known - set(data)
        if missing:
            raise KeyError(f"frame record is missing fields: {sorted(missing)}")
        return cls(**{name: data[name] for name in known})


# ---------------------------------------------------------------------------
# StepResult -> FrameRecord
# ---------------------------------------------------------------------------


def _command_dict(action: Any, truth: dict) -> dict:
    """Split an action row into named command entries.

    The first five columns are the guidance action (``a``, ``roll``, ``aux``);
    any extra columns are trigger decisions.  Realised actuator values are
    copied from truth when present so a frame carries both request and
    response.
    """
    cmd: dict[str, Any] = {}
    if isinstance(action, list):
        if len(action) >= 3:
            cmd["a"] = action[:3]
        if len(action) >= 4:
            cmd["roll"] = action[3]
        if len(action) >= 5:
            cmd["aux"] = action[4]
        if len(action) > 5:
            cmd["triggers"] = action[5:]
    elif action is not None:
        cmd["a"] = action
    for key in ("throttle", "gimbal", "fin"):
        if key in truth:
            cmd[key] = truth[key]
    return cmd


def _frame(result: StepResult, action: Any, index: int) -> FrameRecord:
    """Build the record for environment ``index`` of a step result."""
    info = result.info or {}
    truth_raw = _select(info.get("truth"), index)
    est_raw = _select(info.get("ekf"), index)
    mode_raw = _select(info.get("mode"), index)
    debug_raw = _select(info.get("debug"), index)
    reward_raw = _select(result.reward, index)
    action_raw = _select(action, index)

    truth = _to_jsonable(truth_raw) if truth_raw is not None else {}
    if not isinstance(truth, dict):
        truth = {}
    est = _to_jsonable(est_raw) if est_raw is not None else {}
    if not isinstance(est, dict):
        est = {}
    cmd = _command_dict(_to_jsonable(action_raw), truth)
    debug = _to_jsonable(debug_raw) if debug_raw is not None else {}
    if not isinstance(debug, dict):
        debug = {"debug": debug}

    t = _to_float(truth.get("t"), default=0.0)
    throttle = _to_float(truth.get("throttle"), default=0.0)
    legs = _to_float(truth.get("legs"), default=0.0)
    shield_active = _to_bool(debug.get("intervened"))

    env: dict[str, Any] = {"index": int(index)}
    position = truth.get("p")
    velocity = truth.get("v")
    if isinstance(position, list) and len(position) == 3:
        env["alt"] = -_to_float(position[2])
    if isinstance(velocity, list) and len(velocity) == 3:
        env["speed"] = math.sqrt(sum(_to_float(v) ** 2 for v in velocity))
        env["vert_speed"] = -_to_float(velocity[2])
    if "m" in truth:
        env["mass"] = truth["m"]
    if "throttle" in truth:
        env["throttle"] = truth["throttle"]
    if debug:
        env["debug"] = debug

    return FrameRecord(
        t=t,
        truth=truth,
        est=est,
        cmd=cmd,
        mode=_mode_name(mode_raw),
        engine=_engine_label(throttle),
        legs=legs,
        env=env,
        reward=_to_float(reward_raw),
        shield_active=shield_active,
    )


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _coerce_path(path: str | Path, fmt: str) -> Path:
    """Resolve a user path to a concrete output file for ``fmt``."""
    resolved = Path(path)
    if resolved.is_dir():
        return resolved / f"rollout.{fmt}"
    if not resolved.suffix:
        return resolved.with_suffix(f".{fmt}")
    return resolved


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _missing_dependency(package: str, extra: str) -> ImportError:
    """Build an actionable error for an absent optional dependency."""
    return ImportError(
        f"{package} is required for this rollout format. "
        f"Install it with `pip install {package}` or `pip install 'solitire[{extra}]'`."
    )


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class RolloutLogger:
    """Write a rollout as a stream of :class:`FrameRecord` entries.

    JSONL is always available and is written incrementally, one record per
    line.  The other formats buffer records in memory and are written on
    :meth:`close` through their converter.  Instances are usable as context
    managers.
    """

    def __init__(self, path: str | Path, fmt: str = "jsonl"):
        if fmt not in _SUPPORTED_FORMATS:
            raise ValueError(
                f"unsupported rollout format {fmt!r}; choose one of {_SUPPORTED_FORMATS}"
            )
        self.fmt = fmt
        self.path = _coerce_path(path, fmt)
        _ensure_parent(self.path)
        self._records: list[FrameRecord] = []
        self._handle: Any = None
        self._closed = False
        if fmt == "jsonl":
            self._handle = self.path.open("w", encoding="utf-8")

    def __enter__(self) -> RolloutLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def records(self) -> list[FrameRecord]:
        """Records written so far (buffered for non-JSONL formats)."""
        return self._records

    def log(self, result: StepResult, action: Tensor) -> None:
        """Append one record per environment in a (possibly batched) result.

        ``action`` is ``(N, A)`` matching the batch, or ``(A,)`` to apply one
        row to every environment.
        """
        if self._closed:
            raise RuntimeError("cannot log to a closed RolloutLogger")
        n = result.n
        rows = action
        if isinstance(rows, Tensor):
            if rows.ndim == 1:
                rows = rows.unsqueeze(0).expand(n, -1)
            if rows.shape[0] != n:
                raise ValueError(
                    f"action batch {rows.shape[0]} does not match result batch {n}"
                )
        for index in range(n):
            record = _frame(result, rows, index)
            self._records.append(record)
            if self._handle is not None:
                self._handle.write(json.dumps(record.to_dict(), allow_nan=True))
                self._handle.write("\n")

    def close(self) -> None:
        """Flush and finalise the rollout file.  Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
            self._handle = None
            return
        if self.fmt == "parquet":
            to_parquet(self._records, self.path)
        elif self.fmt == "mcap":
            to_mcap(self._records, self.path)
        elif self.fmt == "rrd":
            to_rrd(self._records, self.path)


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def _records_from_jsonl(text: str) -> list[FrameRecord]:
    """Parse JSONL text, also accepting a single JSON array document."""
    stripped = text.lstrip()
    if stripped.startswith("["):
        payload = json.loads(stripped)
        return [FrameRecord.from_dict(item) for item in payload]
    records = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            records.append(FrameRecord.from_dict(json.loads(line)))
    return records


def _load_parquet(path: Path) -> list[FrameRecord]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise _missing_dependency("pyarrow", "render") from exc
    table = pq.read_table(path)
    if table.num_columns == 1 and table.column_names == ["record"]:
        return [FrameRecord.from_dict(json.loads(item)) for item in table.column(0).to_pylist()]
    return [FrameRecord.from_dict(row) for row in table.to_pylist()]


def _load_mcap(path: Path) -> list[FrameRecord]:
    try:
        from mcap.reader import make_reader
    except ImportError as exc:
        raise _missing_dependency("mcap", "render") from exc
    records: list[FrameRecord] = []
    with path.open("rb") as handle:
        reader = make_reader(handle)
        for _schema, channel, message in reader.iter_messages():
            if channel.message_encoding not in ("json", ""):
                continue
            payload = json.loads(message.data)
            records.append(FrameRecord.from_dict(payload))
    return records


def load_rollout(path: str | Path) -> list[FrameRecord]:
    """Read a rollout file back into a list of :class:`FrameRecord`.

    JSONL (and a plain JSON array) is always supported.  Parquet and MCAP are
    read when their optional dependencies are installed.  RRD is an
    interactive-review recording and cannot be read back.
    """
    resolved = Path(path)
    suffix = resolved.suffix.lower()
    if suffix in _PARQUET_SUFFIXES:
        return _load_parquet(resolved)
    if suffix in _MCAP_SUFFIXES:
        return _load_mcap(resolved)
    if suffix in _RRD_SUFFIXES:
        raise ValueError(
            "RRD recordings are write-only for interactive review and cannot be "
            "loaded back into FrameRecords; use the JSONL or Parquet file instead."
        )
    return _records_from_jsonl(resolved.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Decimation
# ---------------------------------------------------------------------------


def decimate(records: list[FrameRecord], fps: float) -> list[FrameRecord]:
    """Reduce ``records`` to at most ``fps`` frames per second.

    Records are assumed to be in chronological order.  The first record is
    always kept, later records are kept once their timestamp reaches the next
    target instant, and the last record is appended so the final state is not
    lost.  The result is never extrapolated or interpolated: when ``fps`` is at
    or above the source rate every record is returned unchanged.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if len(records) <= 2:
        return list(records)

    step = 1.0 / fps
    out = [records[0]]
    next_t = records[0].t + step
    for record in records[1:]:
        if record.t >= next_t - 1e-9:
            out.append(record)
            # Advance past the record's own time so a burst of equal
            # timestamps cannot collapse the remaining schedule.
            next_t = max(next_t + step, record.t + step)
    if out[-1] is not records[-1]:
        out.append(records[-1])
    return out


# ---------------------------------------------------------------------------
# Optional writers
# ---------------------------------------------------------------------------


def to_parquet(records: Iterable[FrameRecord], path: str | Path) -> None:
    """Write records to Parquet.  Requires the optional ``pyarrow`` package."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise _missing_dependency("pyarrow", "render") from exc

    rows = [record.to_dict() for record in records]
    resolved = Path(path)
    _ensure_parent(resolved)
    try:
        table = pa.Table.from_pylist(rows)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        # Heterogeneous nested payloads can defeat schema inference; a single
        # JSON column keeps the file lossless and readable by load_rollout.
        table = pa.table({"record": [json.dumps(row, allow_nan=True) for row in rows]})
    pq.write_table(table, resolved)


def to_mcap(records: Iterable[FrameRecord], path: str | Path) -> None:
    """Write records to an MCAP file.  Requires the optional ``mcap`` package."""
    try:
        from mcap.writer import Writer
    except ImportError as exc:
        raise _missing_dependency("mcap", "render") from exc

    resolved = Path(path)
    _ensure_parent(resolved)
    schema = json.dumps(
        {
            "type": "object",
            "title": "FrameRecord",
            "properties": {f.name: {} for f in fields(FrameRecord)},
        }
    )
    with resolved.open("wb") as handle:
        writer = Writer(handle)
        writer.start(profile="", library="solitire")
        schema_id = writer.register_schema(
            name="solitire.FrameRecord", encoding="jsonschema", data=schema.encode()
        )
        channel_id = writer.register_channel(
            topic="/solitire/frame", message_encoding="json", schema_id=schema_id
        )
        for record in records:
            stamp = int(round(max(0.0, record.t) * 1e9))
            writer.add_message(
                channel_id=channel_id,
                log_time=stamp,
                publish_time=stamp,
                data=json.dumps(record.to_dict(), allow_nan=True).encode(),
            )
        writer.finish()


def _rerun_set_time(rr: Any, t: float) -> None:
    """Set the rerun timeline across SDK versions."""
    setter = getattr(rr, "set_time_seconds", None)
    if callable(setter):
        try:
            setter("t", t)
            return
        except TypeError:
            pass
    setter = getattr(rr, "set_time", None)
    if callable(setter):
        for kwargs in ({"seconds": t}, {"timestamp": t}):
            try:
                setter("t", **kwargs)
                return
            except TypeError:
                continue


def to_rrd(records: Iterable[FrameRecord], path: str | Path) -> None:
    """Write records to a Rerun ``.rrd`` recording.

    Requires the optional ``rerun-sdk`` package.  The file is intended for
    interactive review; use JSONL or Parquet for machine-readable storage.
    """
    try:
        import rerun as rr
    except ImportError as exc:
        raise _missing_dependency("rerun-sdk", "render") from exc

    resolved = Path(path)
    _ensure_parent(resolved)
    rr.init("solitire", spawn=False)
    save = getattr(rr, "save", None)
    if not callable(save):
        raise RuntimeError("this rerun-sdk version does not support saving recordings")
    save(str(resolved))

    for record in records:
        _rerun_set_time(rr, record.t)
        rr.log("frame/record", rr.TextLog(json.dumps(record.to_dict(), allow_nan=True)))
        position = record.truth.get("p")
        if isinstance(position, list) and len(position) == 3:
            rr.log("world/rocket", rr.Points3D([position]))
