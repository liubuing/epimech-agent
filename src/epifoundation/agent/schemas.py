"""Shared data contracts for the EpiMech public-health agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SideEffect(str, Enum):
    NONE = "none"
    READ = "read"
    WRITE = "write"
    NETWORK = "network"
    APPROVAL = "approval"


class ToolStatus(str, Enum):
    SUCCESS = "success"
    ERROR = "error"
    NEEDS_APPROVAL = "needs_approval"
    REJECTED = "rejected"


class Domain(str, Enum):
    HUMAN = "human"
    ANIMAL = "animal"
    PLANT = "plant"
    GENERAL = "general"


class Intent(str, Enum):
    FORECAST = "forecast"
    GOVERNANCE = "governance"
    BIO_CONTROL = "bio_control"
    DATA_SYNC = "data_sync"
    EVIDENCE = "evidence"
    GENERAL = "general"


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    handler: Callable[[dict[str, Any], "AgentContext"], "ToolResult"]
    risk_level: RiskLevel = RiskLevel.LOW
    side_effect: SideEffect = SideEffect.READ
    required_permission: str | None = None
    timeout_seconds: float = 30.0
    retries: int = 0
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class AgentContext:
    task_id: str
    domain: Domain = Domain.GENERAL
    permissions: set[str] = field(default_factory=set)
    memory: Any = None
    evidence_store: Any = None
    connector_registry: Any = None
    model_service: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def has_permission(self, permission: str | None) -> bool:
        return permission is None or permission in self.permissions


@dataclass
class ToolResult:
    status: ToolStatus
    data: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    artifact_refs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    model_version: str | None = None
    data_version: str | None = None
    duration_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "data": self.data,
            "evidence_ids": self.evidence_ids,
            "artifact_refs": self.artifact_refs,
            "warnings": self.warnings,
            "model_version": self.model_version,
            "data_version": self.data_version,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


@dataclass
class TaskRequest:
    text: str
    domain: Domain = Domain.GENERAL
    intent: Intent = Intent.GENERAL
    region: str | None = None
    horizon: int | None = None
    data_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanStep:
    step_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.LOW
    approval_required: bool = False


@dataclass
class TaskPlan:
    objective: str
    domain: Domain
    steps: list[PlanStep]
    stop_conditions: list[str] = field(default_factory=list)
    max_tool_calls: int = 12


@dataclass
class EvidenceRecord:
    evidence_id: str
    source_type: str
    source_locator: str
    version: str | None = None
    content_hash: str | None = None
    retrieved_at: str = field(default_factory=utc_now)
    data_as_of: str | None = None
    license: str | None = None
    supports: list[str] = field(default_factory=list)
    contradicts: list[str] = field(default_factory=list)
    confidence: float = 0.5
    quote: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class DataQualityReport:
    source: str
    version: str
    retrieved_at: str = field(default_factory=utc_now)
    data_as_of: str | None = None
    freshness: float = 0.0
    completeness: float = 0.0
    validity: float = 0.0
    revision_rate: float = 0.0
    source_lag_hours: float | None = None
    content_hash: str | None = None
    license: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class ModelRecord:
    model_id: str
    version: str
    checkpoint: str
    schema_id: str
    target_unit: str
    data_version: str | None = None
    status: str = "candidate"
    metrics: dict[str, float] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class GovernanceOption:
    option_id: str
    title: str
    category: str
    mechanism: str
    applicability: list[str]
    contraindications: list[str]
    evidence_level: str
    cost: str
    feasibility: str
    controllability: str
    monitoring: list[str]
    review_triggers: list[str]
    rollback: list[str]
    approval_required: bool = True
    bio_related: bool = False
    evidence_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class GovernanceReport:
    task_id: str
    summary: str
    known: list[str]
    unknown: list[str]
    conflicts: list[str]
    next_checks: list[str]
    options: list[GovernanceOption]
    evidence_ids: list[str]
    warnings: list[str]
    approval_requirements: list[str]
    safety_status: str = "advisory_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "summary": self.summary,
            "known": self.known,
            "unknown": self.unknown,
            "conflicts": self.conflicts,
            "next_checks": self.next_checks,
            "options": [option.to_dict() for option in self.options],
            "evidence_ids": self.evidence_ids,
            "warnings": self.warnings,
            "approval_requirements": self.approval_requirements,
            "safety_status": self.safety_status,
        }
