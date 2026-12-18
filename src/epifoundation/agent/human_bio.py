"""High-level human biological countermeasure evidence cards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .governance import SafetyGate, _option_from_mapping
from .schemas import GovernanceOption


DEFAULT_PATH = Path(__file__).with_name("knowledge") / "human_bio_countermeasures.yaml"


class HumanBioCountermeasureEngine:
    def __init__(self, knowledge_path: str | Path | None = None):
        self.knowledge_path = Path(knowledge_path) if knowledge_path else DEFAULT_PATH
        with self.knowledge_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
        self._records = payload.get("options", []) if isinstance(payload, dict) else payload
        self.safety_gate = SafetyGate()

    def options(self, pathogen_group: str = "respiratory_virus", category: str = "all") -> list[GovernanceOption]:
        allowed, reason = self.safety_gate.check_input(f"{pathogen_group} {category} biological countermeasure governance")
        if not allowed:
            raise ValueError(reason)
        result = []
        for raw in self._records:
            if category != "all" and raw.get("category") != category:
                continue
            groups = raw.get("pathogen_groups", [])
            if pathogen_group not in groups and "general" not in groups:
                continue
            option = _option_from_mapping(raw)
            option.approval_required = True
            option.bio_related = True
            result.append(option)
        report = {
            "task_id": "human-bio-options",
            "summary": "Human biological countermeasure options for expert review.",
            "known": ["Structured evidence cards are available."],
            "unknown": ["Local regulatory status, efficacy, safety, and supply require verification."],
            "conflicts": [],
            "next_checks": ["Verify current guidelines, trial evidence, regulatory authorization, and contraindications."],
            "options": [option.to_dict() for option in result],
            "evidence_ids": [],
            "warnings": ["No dosing, manufacturing, or administration protocol is provided."],
            "approval_requirements": ["Infectious-disease, pharmacy, regulatory, and ethics review required."],
            "safety_status": "advisory_only",
        }
        allowed, reason = self.safety_gate.check_output(report)
        if not allowed:
            raise ValueError(reason)
        return result
