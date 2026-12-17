"""SQLite-backed, content-hashed evidence storage."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
from dataclasses import fields
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schemas import EvidenceRecord, utc_now


def _json_default(value: Any) -> Any:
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


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
        allow_nan=False,
    )


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping) or not isinstance(value, Iterable):
        raise TypeError("Evidence supports/contradicts must be a string or iterable of strings")
    result = []
    for item in value:
        if not isinstance(item, (str, int, float)) or isinstance(item, bool):
            raise TypeError("Evidence supports/contradicts entries must be scalar values")
        result.append(str(item))
    return result


class EvidenceStore:
    """Store evidence with source hashes and deterministic record hashes.

    ``content_hash`` preserves a caller-supplied hash of the underlying source
    artifact.  A separate ``record_hash`` hashes the normalized evidence record
    itself and is used by :meth:`verify` to detect accidental or malicious
    modification after insertion.
    """

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None or str(db_path) == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = str(Path(db_path).expanduser())
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._connection = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA busy_timeout = 30000")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._initialize()

    def _initialize(self) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_locator TEXT NOT NULL,
                    version TEXT,
                    content_hash TEXT,
                    record_hash TEXT NOT NULL,
                    retrieved_at TEXT NOT NULL,
                    data_as_of TEXT,
                    license TEXT,
                    supports_json TEXT NOT NULL DEFAULT '[]',
                    contradicts_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.5,
                    quote TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._connection.execute("CREATE INDEX IF NOT EXISTS idx_evidence_source_type ON evidence(source_type)")
            self._connection.execute("CREATE INDEX IF NOT EXISTS idx_evidence_confidence ON evidence(confidence)")
            self._connection.execute("CREATE INDEX IF NOT EXISTS idx_evidence_retrieved_at ON evidence(retrieved_at)")
            # Allow an older/shared database to gain the integrity column.
            columns = {row[1] for row in self._connection.execute("PRAGMA table_info(evidence)")}
            if "record_hash" not in columns:
                self._connection.execute("ALTER TABLE evidence ADD COLUMN record_hash TEXT")
                self._connection.execute("UPDATE evidence SET record_hash = content_hash WHERE record_hash IS NULL")

    @staticmethod
    def _normalize(record: EvidenceRecord | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(record, EvidenceRecord):
            values = record.to_dict()
        elif isinstance(record, Mapping):
            allowed = {item.name for item in fields(EvidenceRecord)}
            values = {key: value for key, value in record.items() if key in allowed}
        else:
            raise TypeError("record must be an EvidenceRecord or mapping")
        evidence_id = str(values.get("evidence_id") or "").strip()
        source_type = str(values.get("source_type") or "").strip()
        source_locator = str(values.get("source_locator") or "").strip()
        if not evidence_id or not source_type or not source_locator:
            raise ValueError("evidence_id, source_type, and source_locator are required")
        try:
            confidence = float(values.get("confidence", 0.5))
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence must be a number between 0 and 1") from exc
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be a number between 0 and 1")
        metadata = values.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        return {
            "evidence_id": evidence_id,
            "source_type": source_type,
            "source_locator": source_locator,
            "version": str(values["version"]) if values.get("version") is not None else None,
            "content_hash": str(values["content_hash"]) if values.get("content_hash") else None,
            "retrieved_at": str(values.get("retrieved_at") or utc_now()),
            "data_as_of": str(values["data_as_of"]) if values.get("data_as_of") is not None else None,
            "license": str(values["license"]) if values.get("license") is not None else None,
            "supports": _string_list(values.get("supports")),
            "contradicts": _string_list(values.get("contradicts")),
            "confidence": confidence,
            "quote": str(values.get("quote") or ""),
            "metadata": dict(metadata),
        }

    @staticmethod
    def hash_record(record: EvidenceRecord | Mapping[str, Any]) -> str:
        """Return SHA-256 over normalized evidence content, excluding IDs/time."""

        values = EvidenceStore._normalize(record)
        payload = {
            "source_type": values["source_type"],
            "source_locator": values["source_locator"],
            "version": values["version"],
            "data_as_of": values["data_as_of"],
            "license": values["license"],
            "supports": values["supports"],
            "contradicts": values["contradicts"],
            "quote": values["quote"],
            "metadata": values["metadata"],
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    # Concise alias for callers that only need hashing.
    hash = hash_record

    def _to_record(self, row: sqlite3.Row) -> EvidenceRecord:
        return EvidenceRecord(
            evidence_id=row["evidence_id"],
            source_type=row["source_type"],
            source_locator=row["source_locator"],
            version=row["version"],
            content_hash=row["content_hash"],
            retrieved_at=row["retrieved_at"],
            data_as_of=row["data_as_of"],
            license=row["license"],
            supports=json.loads(row["supports_json"] or "[]"),
            contradicts=json.loads(row["contradicts_json"] or "[]"),
            confidence=float(row["confidence"]),
            quote=row["quote"] or "",
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def add(self, record: EvidenceRecord | Mapping[str, Any]) -> EvidenceRecord:
        values = self._normalize(record)
        record_hash = self.hash_record(values)
        content_hash = values["content_hash"] or record_hash
        stored = EvidenceRecord(**{**values, "content_hash": content_hash})
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO evidence (
                    evidence_id, source_type, source_locator, version, content_hash,
                    record_hash, retrieved_at, data_as_of, license, supports_json,
                    contradicts_json, confidence, quote, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(evidence_id) DO UPDATE SET
                    source_type = excluded.source_type,
                    source_locator = excluded.source_locator,
                    version = excluded.version,
                    content_hash = excluded.content_hash,
                    record_hash = excluded.record_hash,
                    retrieved_at = excluded.retrieved_at,
                    data_as_of = excluded.data_as_of,
                    license = excluded.license,
                    supports_json = excluded.supports_json,
                    contradicts_json = excluded.contradicts_json,
                    confidence = excluded.confidence,
                    quote = excluded.quote,
                    metadata_json = excluded.metadata_json
                """,
                (
                    stored.evidence_id,
                    stored.source_type,
                    stored.source_locator,
                    stored.version,
                    stored.content_hash,
                    record_hash,
                    stored.retrieved_at,
                    stored.data_as_of,
                    stored.license,
                    _canonical_json(stored.supports),
                    _canonical_json(stored.contradicts),
                    stored.confidence,
                    stored.quote,
                    _canonical_json(stored.metadata),
                ),
            )
        return stored

    def get(self, evidence_id: str) -> EvidenceRecord | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM evidence WHERE evidence_id = ?", (str(evidence_id),)).fetchone()
        return self._to_record(row) if row is not None else None

    def search(
        self,
        query: str = "",
        limit: int = 10,
        *,
        source_type: str | Iterable[str] | None = None,
        min_confidence: float | None = None,
        confidence: float | None = None,
        max_confidence: float | None = None,
    ) -> list[EvidenceRecord]:
        """Search text and optionally filter by source type/confidence.

        ``confidence`` is accepted as an alias for ``min_confidence``.  Text
        terms are ANDed and matched as case-insensitive substrings; all values
        are bound parameters, including user-supplied search text.
        """

        limit = int(limit)
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        threshold = min_confidence if min_confidence is not None else confidence
        clauses: list[str] = []
        parameters: list[Any] = []
        terms = str(query or "").strip().split()
        if terms:
            searchable = "(evidence_id || ' ' || source_type || ' ' || source_locator || ' ' || quote || ' ' || supports_json || ' ' || contradicts_json || ' ' || metadata_json)"
            for term in terms:
                escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                clauses.append(f"LOWER({searchable}) LIKE LOWER(?) ESCAPE '\\'")
                parameters.append(f"%{escaped}%")
        if source_type is not None:
            sources = [source_type] if isinstance(source_type, str) else list(source_type)
            if not sources:
                return []
            clauses.append("source_type IN (" + ",".join("?" for _ in sources) + ")")
            parameters.extend(str(item) for item in sources)
        if threshold is not None:
            threshold = float(threshold)
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError("confidence threshold must be between 0 and 1")
            clauses.append("confidence >= ?")
            parameters.append(threshold)
        if max_confidence is not None:
            maximum = float(max_confidence)
            if not math.isfinite(maximum) or not 0.0 <= maximum <= 1.0:
                raise ValueError("max_confidence must be between 0 and 1")
            clauses.append("confidence <= ?")
            parameters.append(maximum)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sql = "SELECT * FROM evidence" + where + " ORDER BY confidence DESC, retrieved_at DESC, evidence_id ASC LIMIT ?"
        parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(sql, parameters).fetchall()
        return [self._to_record(row) for row in rows]

    def verify(self, evidence_id: str) -> bool:
        with self._lock:
            row = self._connection.execute("SELECT record_hash FROM evidence WHERE evidence_id = ?", (str(evidence_id),)).fetchone()
        if row is None or not row["record_hash"]:
            return False
        record = self.get(evidence_id)
        return record is not None and self.hash_record(record) == row["record_hash"]

    def delete(self, evidence_id: str) -> bool:
        with self._lock, self._connection:
            cursor = self._connection.execute("DELETE FROM evidence WHERE evidence_id = ?", (str(evidence_id),))
        return cursor.rowcount > 0

    def count(self) -> int:
        with self._lock:
            return int(self._connection.execute("SELECT COUNT(*) FROM evidence").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:  # noqa: ANN001
        self.close()


__all__ = ["EvidenceStore"]
