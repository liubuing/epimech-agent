"""Biological and ecological control option cards.

Only high-level selection, risk assessment, monitoring, and governance cards
are provided.  The engine does not release organisms, prescribe applications,
or perform procurement, quarantine, spraying, or field operations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .governance import (
    BIO_CATEGORIES,
    SafetyGate,
    _as_string_list,
    _context_evidence_ids,
    _deduplicate,
    _load_knowledge,
    _normalize_domain,
    _normalize_evidence_ids,
    _option_from_mapping,
)
from .schemas import GovernanceOption


@dataclass
class BioGovernanceOption(GovernanceOption):
    """A GovernanceOption with structured biological-risk attributes.

    The shared contract is intentionally unchanged.  This compatible subclass
    adds fields needed for host range, non-target effects, persistence,
    resistance, IPM compatibility, and regulated field evaluation.
    """

    host_range: list[str] = field(default_factory=list)
    non_target_risk: list[str] = field(default_factory=list)
    environmental_persistence: list[str] = field(default_factory=list)
    resistance_risk: list[str] = field(default_factory=list)
    ipm_compatible: str = "unknown"
    regulatory_requirements: list[str] = field(default_factory=list)
    quarantine_requirements: list[str] = field(default_factory=list)
    field_trial_requirements: list[str] = field(default_factory=list)
    risk_level: str = "high"


_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "virus": (
        "病毒",
        "病原体",
        "virus",
        "viral",
        "influenza",
        "flu",
        "rabies",
        "狂犬",
        "禽流感",
        "猪瘟",
        "非洲猪瘟",
    ),
    "vector": (
        "媒介",
        "病媒",
        "vector",
        "mosquito",
        "蚊",
        "tick",
        "蜱",
        "flea",
        "蚤",
        "sandfly",
        "白蛉",
    ),
    "insect": ("害虫", "昆虫", "insect", "pest", "aphid", "蚜虫", "beetle", "甲虫", "caterpillar", "thrips", "whitefly", "粉虱"),
    "mite": ("螨", "mite"),
    "nematode": ("线虫", "nematode"),
    "plant_pathogen": ("植物病原", "真菌", "霉菌", "fungal", "fungus", "blight", "rust", "霉病", "病害"),
    "livestock_parasite": ("寄生虫", "parasite", "ectoparasite", "外寄生虫"),
}


def _target_groups(pest_or_vector: str) -> set[str]:
    lowered = pest_or_vector.strip().lower()
    if not lowered or lowered in {"unspecified", "unknown", "未知", "未指定"}:
        return set()
    return {group for group, aliases in _TARGET_ALIASES.items() if any(alias in lowered for alias in aliases)}


def bio_option_from_mapping(raw: Mapping[str, Any]) -> BioGovernanceOption:
    """Validate a YAML/dict card and return the structured bio subtype."""

    base = _option_from_mapping(raw)
    option_id = base.option_id
    return BioGovernanceOption(
        **base.__dict__,
        host_range=_as_string_list(raw.get("host_range"), f"{option_id}.host_range"),
        non_target_risk=_as_string_list(raw.get("non_target_risk"), f"{option_id}.non_target_risk"),
        environmental_persistence=_as_string_list(
            raw.get("environmental_persistence"), f"{option_id}.environmental_persistence"
        ),
        resistance_risk=_as_string_list(raw.get("resistance_risk"), f"{option_id}.resistance_risk"),
        ipm_compatible=str(raw.get("ipm_compatible", "unknown")).strip() or "unknown",
        regulatory_requirements=_as_string_list(
            raw.get("regulatory_requirements"), f"{option_id}.regulatory_requirements"
        ),
        quarantine_requirements=_as_string_list(
            raw.get("quarantine_requirements"), f"{option_id}.quarantine_requirements"
        ),
        field_trial_requirements=_as_string_list(
            raw.get("field_trial_requirements"), f"{option_id}.field_trial_requirements"
        ),
        risk_level=str(raw.get("risk_level", "high")).strip().lower() or "high",
    )


class BioControlEngine:
    """Return evidence-aware biological/ecological governance candidates."""

    def __init__(self, knowledge_path: str | Path | None = None):
        self.knowledge_path, self._records = _load_knowledge(knowledge_path)
        self.safety_gate = SafetyGate()

    def options(
        self,
        domain: str,
        pest_or_vector: str,
        context: Mapping[str, Any] | None = None,
        *,
        evidence_ids: list[str] | tuple[str, ...] | str | None = None,
    ) -> list[GovernanceOption]:
        """Return candidate cards, never an application or release plan.

        ``context`` may contain ``evidence_ids``, ``text``, and other agent
        metadata.  Explicit ``evidence_ids`` are merged with context IDs.
        """

        normalized_domain = _normalize_domain(domain)
        ctx = dict(context or {})
        target = str(pest_or_vector or ctx.get("pest_or_vector") or "unspecified").strip()
        for text in (target, str(ctx.get("text", "")), str(ctx.get("task", ""))):
            if not text.strip():
                continue
            allowed, reason = self.safety_gate.check_input(text)
            if not allowed:
                raise ValueError(reason)

        injected = _deduplicate(
            [
                *_normalize_evidence_ids(evidence_ids),
                *_normalize_evidence_ids(ctx.get("evidence_ids")),
                *_context_evidence_ids(ctx),
            ]
        )
        groups = _target_groups(target)
        # Biological control is not a direct treatment for a viral disease.
        # Vector-borne requests remain eligible when a vector is also named.
        if "virus" in groups and "vector" not in groups:
            candidates: list[dict[str, Any]] = []
        else:
            candidates = []
            for raw in self._records:
                category = str(raw.get("category", ""))
                if category not in BIO_CATEGORIES:
                    continue
                record_domains = set(raw["domains"])
                if normalized_domain == "human":
                    if category != "vector_control":
                        continue
                    if not record_domains.intersection({"human", "general"}):
                        continue
                elif normalized_domain != "general":
                    if normalized_domain not in record_domains and "general" not in record_domains:
                        continue
                pest_groups = set(raw.get("pest_groups", []))
                if groups and pest_groups and not groups.intersection(pest_groups) and "general" not in pest_groups:
                    continue
                candidates.append(raw)

        result: list[GovernanceOption] = []
        for raw in candidates:
            option = bio_option_from_mapping(raw)
            option.approval_required = True
            option.evidence_ids = _deduplicate([*option.evidence_ids, *injected])
            if not option.host_range:
                option.host_range = ["宿主范围尚未确认；实施前必须完成靶标鉴定。"]
            if not option.non_target_risk:
                option.non_target_risk = ["非靶标风险尚未确认；实施前必须评估。"]
            if not option.environmental_persistence:
                option.environmental_persistence = ["环境持留尚未确认；实施前必须评估。"]
            if not option.resistance_risk:
                option.resistance_risk = ["抗性风险尚未确认；需持续监测。"]
            if not option.regulatory_requirements:
                option.regulatory_requirements = ["实施前完成适用法规与登记/授权审查。"]
            if not option.quarantine_requirements:
                option.quarantine_requirements = ["实施前完成检疫与生物安全审查。"]
            if not option.field_trial_requirements:
                option.field_trial_requirements = ["实施前完成受控田间试验与回退评估。"]
            result.append(option)

        output_report = {
            "task_id": "bio-options",
            "summary": "生物与生态治理候选选项，仅供人工评审。",
            "known": ["候选选项已通过结构化字段检查。"],
            "unknown": ["本地靶标、宿主范围、非靶标与环境风险仍需评估。"],
            "conflicts": [],
            "next_checks": ["完成法规、检疫、田间试验、监测与回退审查。"],
            "options": [option.to_dict() for option in result],
            "evidence_ids": injected,
            "warnings": ["本引擎不会自动释放、采购、施药或实施田间措施。"],
            "approval_requirements": ["所有生物防治选项均须人工审批。"] if result else [],
            "safety_status": "advisory_only",
        }
        allowed, reason = self.safety_gate.check_output(output_report)
        if not allowed:
            raise ValueError(reason)
        return result


__all__ = ["BioControlEngine", "BioGovernanceOption", "bio_option_from_mapping"]
