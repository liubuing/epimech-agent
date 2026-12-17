"""Thread-safe SQLite memory for agent tasks, audits, and model/data versions."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import uuid
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schemas import ModelRecord, utc_now


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=False)


def _json_loads(value: str | None, default: Any) -> Any:
    if value is None or value == "":
        return default
    return json.loads(value)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MemoryStore:
    """SQLite persistence with the tables used by the agent runtime.

    The connection is shared across tool worker threads and protected by an
    ``RLock``.  User-controlled text is always stored through bound SQL
    parameters; JSON columns contain data only and are never evaluated.
    """

    def __init__(self, db_path: str | Path = ":memory:"):
        if str(db_path) == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = str(Path(db_path).expanduser())
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._connection = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA busy_timeout = 30000")
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._initialize()

    def _initialize(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'general',
                    intent TEXT NOT NULL DEFAULT 'general',
                    status TEXT NOT NULL DEFAULT 'pending',
                    result_json TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                    step_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    depends_on_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(task_id, step_id)
                );

                CREATE TABLE IF NOT EXISTS tool_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    status TEXT NOT NULL DEFAULT 'success',
                    duration_ms REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    artifact_type TEXT,
                    content_hash TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedbacks (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    checkpoint TEXT NOT NULL,
                    schema_id TEXT NOT NULL,
                    target_unit TEXT NOT NULL,
                    data_version TEXT,
                    status TEXT NOT NULL DEFAULT 'candidate',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(model_id, version)
                );

                CREATE TABLE IF NOT EXISTS data_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    version TEXT NOT NULL,
                    task_id TEXT REFERENCES tasks(task_id) ON DELETE SET NULL,
                    content_hash TEXT,
                    data_as_of TEXT,
                    license TEXT,
                    quality_json TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    UNIQUE(source, version)
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
                CREATE INDEX IF NOT EXISTS idx_task_steps_task ON task_steps(task_id);
                CREATE INDEX IF NOT EXISTS idx_tool_calls_task ON tool_calls(task_id);
                CREATE INDEX IF NOT EXISTS idx_artifacts_task ON artifacts(task_id);
                CREATE INDEX IF NOT EXISTS idx_feedbacks_task ON feedbacks(task_id);
                CREATE INDEX IF NOT EXISTS idx_model_status ON model_registry(status);
                CREATE INDEX IF NOT EXISTS idx_data_versions_source ON data_versions(source);
                """
            )

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "task_id": row["task_id"],
            "text": row["text"],
            "domain": row["domain"],
            "intent": row["intent"],
            "status": row["status"],
            "result": _json_loads(row["result_json"], None),
            "metadata": _json_loads(row["metadata_json"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _step_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "task_id": row["task_id"],
            "step_id": row["step_id"],
            "tool_name": row["tool_name"],
            "status": row["status"],
            "result": _json_loads(row["result_json"], None),
            "depends_on": _json_loads(row["depends_on_json"], []),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_task(
        self,
        task_id: str | None = None,
        text: str = "",
        domain: str = "general",
        intent: str = "general",
        status: str = "pending",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        task_id = str(task_id or uuid.uuid4().hex)
        if not str(text).strip():
            raise ValueError("task text must not be empty")
        now = utc_now()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO tasks (task_id, text, domain, intent, status, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    text = excluded.text,
                    domain = excluded.domain,
                    intent = excluded.intent,
                    status = excluded.status,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (task_id, str(text), str(domain), str(intent), str(status), _json_dumps(dict(metadata or {})), now, now),
            )
        return self.get_task(task_id)  # type: ignore[return-value]

    def get_task(self, task_id: str, *, include_steps: bool = False) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM tasks WHERE task_id = ?", (str(task_id),)).fetchone()
        if row is None:
            return None
        task = self._task_from_row(row)
        if include_steps:
            task["steps"] = self.list_steps(task_id)
        return task

    def list_tasks(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = int(limit)
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        sql = "SELECT * FROM tasks"
        parameters: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            parameters.append(str(status))
        sql += " ORDER BY created_at DESC, task_id ASC LIMIT ?"
        parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(sql, parameters).fetchall()
        return [self._task_from_row(row) for row in rows]

    def update_task(self, task_id: str, **changes: Any) -> dict[str, Any] | None:
        allowed = {"text", "domain", "intent", "status", "result", "metadata"}
        unknown = set(changes).difference(allowed)
        if unknown:
            raise ValueError(f"Unsupported task fields: {', '.join(sorted(unknown))}")
        if not changes:
            return self.get_task(task_id)
        assignments: list[str] = []
        parameters: list[Any] = []
        for key, value in changes.items():
            if key == "result":
                assignments.append("result_json = ?")
                parameters.append(_json_dumps(value) if value is not None else None)
            elif key == "metadata":
                assignments.append("metadata_json = ?")
                parameters.append(_json_dumps(dict(value or {})))
            else:
                assignments.append(f"{key} = ?")
                parameters.append(str(value))
        assignments.append("updated_at = ?")
        parameters.append(utc_now())
        parameters.append(str(task_id))
        with self._lock, self._connection:
            cursor = self._connection.execute("UPDATE tasks SET " + ", ".join(assignments) + " WHERE task_id = ?", parameters)
        return self.get_task(task_id) if cursor.rowcount else None

    def complete_task(self, task_id: str, status: str = "completed", result: Any = None) -> dict[str, Any] | None:
        return self.update_task(task_id, status=status, result=result)

    def delete_task(self, task_id: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute("DELETE FROM tasks WHERE task_id = ?", (str(task_id),))
        return cursor.rowcount > 0

    def record_step(
        self,
        task_id: str,
        step_id: str,
        tool_name: str,
        status: str = "success",
        result: Any = None,
        depends_on: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        dependencies = list(depends_on or [])
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO task_steps (
                    task_id, step_id, tool_name, status, result_json, depends_on_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, step_id) DO UPDATE SET
                    tool_name = excluded.tool_name,
                    status = excluded.status,
                    result_json = excluded.result_json,
                    depends_on_json = excluded.depends_on_json,
                    updated_at = excluded.updated_at
                """,
                (
                    str(task_id),
                    str(step_id),
                    str(tool_name),
                    str(status),
                    _json_dumps(result) if result is not None else None,
                    _json_dumps(dependencies),
                    now,
                    now,
                ),
            )
            row = self._connection.execute("SELECT * FROM task_steps WHERE task_id = ? AND step_id = ?", (str(task_id), str(step_id))).fetchone()
        return self._step_from_row(row)

    def list_steps(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM task_steps WHERE task_id = ? ORDER BY id ASC", (str(task_id),)).fetchall()
        return [self._step_from_row(row) for row in rows]

    def record_tool_call(
        self,
        task_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        result: Any = None,
        status: str = "success",
        duration_ms: float = 0.0,
    ) -> dict[str, Any]:
        duration = float(duration_ms)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("duration_ms must be a finite non-negative number")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO tool_calls (task_id, tool_name, arguments_json, result_json, status, duration_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(task_id),
                    str(tool_name),
                    _json_dumps(dict(arguments or {})),
                    _json_dumps(result) if result is not None else None,
                    str(status),
                    duration,
                    utc_now(),
                ),
            )
            row = self._connection.execute("SELECT * FROM tool_calls WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return {
            "id": row["id"],
            "task_id": row["task_id"],
            "tool_name": row["tool_name"],
            "arguments": _json_loads(row["arguments_json"], {}),
            "result": _json_loads(row["result_json"], None),
            "status": row["status"],
            "duration_ms": float(row["duration_ms"]),
            "created_at": row["created_at"],
        }

    def list_tool_calls(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM tool_calls WHERE task_id = ? ORDER BY id ASC", (str(task_id),)).fetchall()
        return [
            {
                "id": row["id"],
                "task_id": row["task_id"],
                "tool_name": row["tool_name"],
                "arguments": _json_loads(row["arguments_json"], {}),
                "result": _json_loads(row["result_json"], None),
                "status": row["status"],
                "duration_ms": float(row["duration_ms"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def add_artifact(
        self,
        task_id: str,
        path: str | Path,
        artifact_type: str | None = None,
        content_hash: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        artifact_path = Path(path).expanduser()
        digest = content_hash
        if digest is None and artifact_path.is_file():
            digest = _sha256_file(artifact_path)
        artifact_id = str(artifact_id or uuid.uuid4().hex)
        now = utc_now()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO artifacts (artifact_id, task_id, path, artifact_type, content_hash, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_id) DO UPDATE SET
                    task_id = excluded.task_id,
                    path = excluded.path,
                    artifact_type = excluded.artifact_type,
                    content_hash = excluded.content_hash,
                    metadata_json = excluded.metadata_json
                """,
                (artifact_id, str(task_id), str(artifact_path), artifact_type, digest, _json_dumps(dict(metadata or {})), now),
            )
            row = self._connection.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)).fetchone()
        return {
            "artifact_id": row["artifact_id"],
            "task_id": row["task_id"],
            "path": row["path"],
            "artifact_type": row["artifact_type"],
            "content_hash": row["content_hash"],
            "metadata": _json_loads(row["metadata_json"], {}),
            "created_at": row["created_at"],
        }

    def list_artifacts(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM artifacts WHERE task_id = ? ORDER BY created_at ASC, artifact_id ASC", (str(task_id),)).fetchall()
        return [
            {
                "artifact_id": row["artifact_id"],
                "task_id": row["task_id"],
                "path": row["path"],
                "artifact_type": row["artifact_type"],
                "content_hash": row["content_hash"],
                "metadata": _json_loads(row["metadata_json"], {}),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def delete_artifact(self, artifact_id: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute("DELETE FROM artifacts WHERE artifact_id = ?", (str(artifact_id),))
        return cursor.rowcount > 0

    def add_feedback(self, task_id: str, rating: int, comment: str = "") -> dict[str, Any]:
        if isinstance(rating, bool):
            raise ValueError("rating must be an integer between 1 and 5")
        try:
            score = int(rating)
        except (TypeError, ValueError) as exc:
            raise ValueError("rating must be an integer between 1 and 5") from exc
        if score != rating and not isinstance(rating, str):
            raise ValueError("rating must be an integer between 1 and 5")
        if not 1 <= score <= 5:
            raise ValueError("rating must be between 1 and 5")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO feedbacks (task_id, rating, comment, created_at) VALUES (?, ?, ?, ?)",
                (str(task_id), score, str(comment), utc_now()),
            )
            row = self._connection.execute("SELECT * FROM feedbacks WHERE feedback_id = ?", (cursor.lastrowid,)).fetchone()
        return {
            "feedback_id": row["feedback_id"],
            "task_id": row["task_id"],
            "rating": int(row["rating"]),
            "comment": row["comment"],
            "created_at": row["created_at"],
        }

    def list_feedbacks(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM feedbacks WHERE task_id = ? ORDER BY feedback_id ASC", (str(task_id),)).fetchall()
        return [
            {
                "feedback_id": row["feedback_id"],
                "task_id": row["task_id"],
                "rating": int(row["rating"]),
                "comment": row["comment"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def register_model(
        self,
        model: ModelRecord | Mapping[str, Any] | None = None,
        *,
        model_id: str | None = None,
        version: str | None = None,
        checkpoint: str | None = None,
        schema_id: str | None = None,
        target_unit: str | None = None,
        data_version: str | None = None,
        status: str = "candidate",
        metrics: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        if model is not None:
            values = model.to_dict() if isinstance(model, ModelRecord) else dict(model)
        else:
            values = {
                "model_id": model_id,
                "version": version,
                "checkpoint": checkpoint,
                "schema_id": schema_id,
                "target_unit": target_unit,
                "data_version": data_version,
                "status": status,
                "metrics": metrics or {},
            }
        required = ("model_id", "version", "checkpoint", "schema_id", "target_unit")
        missing = [key for key in required if not values.get(key)]
        if missing:
            raise ValueError("Model registration missing: " + ", ".join(missing))
        raw_metrics = values.get("metrics") or {}
        if not isinstance(raw_metrics, Mapping):
            raise ValueError("metrics must be a mapping")
        normalized_metrics: dict[str, float] = {}
        for key, value in raw_metrics.items():
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("model metrics must be finite")
            normalized_metrics[str(key)] = number
        created_at = str(values.get("created_at") or utc_now())
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO model_registry (
                    model_id, version, checkpoint, schema_id, target_unit, data_version,
                    status, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id, version) DO UPDATE SET
                    checkpoint = excluded.checkpoint,
                    schema_id = excluded.schema_id,
                    target_unit = excluded.target_unit,
                    data_version = excluded.data_version,
                    status = excluded.status,
                    metrics_json = excluded.metrics_json
                """,
                (
                    str(values["model_id"]),
                    str(values["version"]),
                    str(values["checkpoint"]),
                    str(values["schema_id"]),
                    str(values["target_unit"]),
                    str(values["data_version"]) if values.get("data_version") is not None else None,
                    str(values.get("status") or "candidate"),
                    _json_dumps(normalized_metrics),
                    created_at,
                ),
            )
        return self.get_model(str(values["model_id"]), str(values["version"]))  # type: ignore[return-value]

    @staticmethod
    def _model_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "model_id": row["model_id"],
            "version": row["version"],
            "checkpoint": row["checkpoint"],
            "schema_id": row["schema_id"],
            "target_unit": row["target_unit"],
            "data_version": row["data_version"],
            "status": row["status"],
            "metrics": _json_loads(row["metrics_json"], {}),
            "created_at": row["created_at"],
        }

    def get_model(self, model_id: str, version: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM model_registry WHERE model_id = ? AND version = ?", (str(model_id), str(version))).fetchone()
        return self._model_from_row(row) if row is not None else None

    def list_models(self, *, model_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        clauses = []
        parameters: list[Any] = []
        if model_id is not None:
            clauses.append("model_id = ?")
            parameters.append(str(model_id))
        if status is not None:
            clauses.append("status = ?")
            parameters.append(str(status))
        sql = "SELECT * FROM model_registry"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, model_id ASC, version ASC"
        with self._lock:
            rows = self._connection.execute(sql, parameters).fetchall()
        return [self._model_from_row(row) for row in rows]

    def register_data_version(
        self,
        source: str,
        version: str,
        task_id: str | None = None,
        content_hash: str | None = None,
        data_as_of: str | None = None,
        license: str | None = None,
        quality: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not str(source).strip() or not str(version).strip():
            raise ValueError("source and version are required")
        if quality is not None:
            quality = quality.to_dict() if hasattr(quality, "to_dict") else dict(quality)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO data_versions (
                    source, version, task_id, content_hash, data_as_of, license,
                    quality_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, version) DO UPDATE SET
                    task_id = excluded.task_id,
                    content_hash = excluded.content_hash,
                    data_as_of = excluded.data_as_of,
                    license = excluded.license,
                    quality_json = excluded.quality_json,
                    metadata_json = excluded.metadata_json
                """,
                (
                    str(source),
                    str(version),
                    str(task_id) if task_id is not None else None,
                    str(content_hash) if content_hash is not None else None,
                    str(data_as_of) if data_as_of is not None else None,
                    str(license) if license is not None else None,
                    _json_dumps(quality) if quality is not None else None,
                    _json_dumps(dict(metadata or {})),
                    utc_now(),
                ),
            )
        return self.get_data_version(str(source), str(version))  # type: ignore[return-value]

    @staticmethod
    def _data_version_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "source": row["source"],
            "version": row["version"],
            "task_id": row["task_id"],
            "content_hash": row["content_hash"],
            "data_as_of": row["data_as_of"],
            "license": row["license"],
            "quality": _json_loads(row["quality_json"], None),
            "metadata": _json_loads(row["metadata_json"], {}),
            "created_at": row["created_at"],
        }

    def get_data_version(self, source: str, version: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM data_versions WHERE source = ? AND version = ?", (str(source), str(version))).fetchone()
        return self._data_version_from_row(row) if row is not None else None

    def list_data_versions(self, *, source: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = int(limit)
        if not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        sql = "SELECT * FROM data_versions"
        parameters: list[Any] = []
        if source is not None:
            sql += " WHERE source = ?"
            parameters.append(str(source))
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(sql, parameters).fetchall()
        return [self._data_version_from_row(row) for row in rows]

    def delete_data_version(self, source: str, version: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute("DELETE FROM data_versions WHERE source = ? AND version = ?", (str(source), str(version)))
        return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:  # noqa: ANN001
        self.close()


__all__ = ["MemoryStore"]
