"""SQLite-backed human approval workflow for governed agent outputs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class ApprovalStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS approval_requests (
                id TEXT PRIMARY KEY,
                task_id TEXT,
                title TEXT NOT NULL,
                domain TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                status TEXT NOT NULL,
                required_roles TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS approval_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                role TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                decision TEXT NOT NULL,
                comment TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(request_id, role)
            );
            """
        )
        self._connection.commit()

    def create_request(
        self,
        title: str,
        domain: str,
        risk_level: str,
        required_roles: list[str],
        payload: dict[str, Any],
        task_id: str | None = None,
    ) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        roles = list(dict.fromkeys(str(role) for role in required_roles if str(role).strip()))
        if not roles:
            raise ValueError("At least one approval role is required.")
        now = _now()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO approval_requests
                (id, task_id, title, domain, risk_level, status, required_roles, payload, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)
                """,
                (request_id, task_id, title, domain, risk_level, _json_dump(roles), _json_dump(payload), now, now),
            )
        return self.get_request(request_id)

    def create_requests_from_report(
        self,
        report: dict[str, Any],
        task_id: str,
        domain: str,
        risk_level: str = "high",
    ) -> list[dict[str, Any]]:
        if report.get("safety_status") not in {"advisory_only", "rejected"}:
            return []
        role_sets = {
            "human": ["domain_lead", "clinical_lead", "biosafety", "legal"],
            "animal": ["veterinary_lead", "biosafety", "legal"],
            "plant": ["plant_protection_lead", "biosafety", "legal", "field_trial_lead"],
            "general": ["domain_lead", "biosafety", "legal"],
        }
        required_roles = role_sets.get(domain, role_sets["general"])
        requests = []
        for option in report.get("options", []):
            if not option.get("approval_required", False):
                continue
            requests.append(
                self.create_request(
                    title=f"Review governance option: {option.get('title', option.get('option_id', 'unnamed'))}",
                    domain=domain,
                    risk_level=risk_level,
                    required_roles=required_roles,
                    payload={
                        "report_summary": report.get("summary", ""),
                        "option": option,
                        "evidence_ids": report.get("evidence_ids", []),
                        "report_warnings": report.get("warnings", []),
                    },
                    task_id=task_id,
                )
            )
        return requests

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM approval_requests WHERE id = ?", (request_id,)).fetchone()
        if row is None:
            return None
        return self._request_from_row(row)

    def list_requests(self, status: str | None = None, domain: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM approval_requests WHERE 1=1"
        params: list[Any] = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        query += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._request_from_row(row) for row in rows]

    def decide(self, request_id: str, role: str, reviewer: str, decision: str, comment: str = "") -> dict[str, Any]:
        decision = decision.lower().strip()
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be 'approve' or 'reject'.")
        request = self.get_request(request_id)
        if request is None:
            raise KeyError(f"Unknown approval request: {request_id}")
        if role not in request["required_roles"]:
            raise PermissionError(f"Role {role} is not required for this request.")
        if request["status"] == "rejected":
            raise ValueError("Rejected requests cannot be changed.")
        now = _now()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO approval_actions (request_id, role, reviewer, decision, comment, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(request_id, role) DO UPDATE SET
                    reviewer = excluded.reviewer,
                    decision = excluded.decision,
                    comment = excluded.comment,
                    created_at = excluded.created_at
                """,
                (request_id, role, reviewer, decision, comment, now),
            )
            actions = self._connection.execute(
                "SELECT role, decision FROM approval_actions WHERE request_id = ?", (request_id,)
            ).fetchall()
            action_map = {row["role"]: row["decision"] for row in actions}
            if any(value == "reject" for value in action_map.values()):
                status = "rejected"
            elif all(action_map.get(required) == "approve" for required in request["required_roles"]):
                status = "approved"
            else:
                status = "pending"
            self._connection.execute(
                "UPDATE approval_requests SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, request_id),
            )
        return self.get_request(request_id)

    def _request_from_row(self, row: sqlite3.Row) -> dict[str, Any]:
        with self._lock:
            actions = self._connection.execute(
                "SELECT role, reviewer, decision, comment, created_at FROM approval_actions WHERE request_id = ? ORDER BY created_at",
                (row["id"],),
            ).fetchall()
        return {
            "id": row["id"],
            "task_id": row["task_id"],
            "title": row["title"],
            "domain": row["domain"],
            "risk_level": row["risk_level"],
            "status": row["status"],
            "required_roles": json.loads(row["required_roles"]),
            "payload": json.loads(row["payload"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "actions": [dict(action) for action in actions],
        }

    def close(self) -> None:
        with self._lock:
            self._connection.close()
