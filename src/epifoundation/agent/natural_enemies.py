"""High-level natural-enemy and microbial biocontrol library."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .bio import BioGovernanceOption, bio_option_from_mapping
from .governance import SafetyGate


DEFAULT_PATH = Path(__file__).with_name("knowledge") / "natural_enemies.yaml"


class NaturalEnemyEngine:
    def __init__(self, knowledge_path: str | Path | None = None):
        self.knowledge_path = Path(knowledge_path) if knowledge_path else DEFAULT_PATH
        with self.knowledge_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
        self._records = payload.get("options", []) if isinstance(payload, dict) else payload
        self.safety_gate = SafetyGate()

    def options(self, target_group: str = "insect", crop: str = "general") -> list[BioGovernanceOption]:
        allowed, reason = self.safety_gate.check_input(f"{target_group} {crop} natural enemy biocontrol")
        if not allowed:
            raise ValueError(reason)
        result = []
        for raw in self._records:
            groups = raw.get("pest_groups", [])
            if target_group not in groups and "general" not in groups:
                continue
            crops = raw.get("crops", [])
            if crop != "general" and crops and crop not in crops and "general" not in crops:
                continue
            option = bio_option_from_mapping(raw)
            option.approval_required = True
            option.bio_related = True
            result.append(option)
        report = {
            "task_id": "natural-enemy-options",
            "summary": "Natural-enemy and microbial biocontrol candidates for expert review.",
            "known": ["Candidate cards include host range and non-target risk fields."],
            "unknown": ["Local efficacy, establishment, non-target effects, and regulatory status require verification."],
            "conflicts": [],
            "next_checks": ["Complete identification, host-range, environmental risk, regulatory, quarantine, and field-trial review."],
            "options": [option.to_dict() for option in result],
            "evidence_ids": [],
            "warnings": ["No release, propagation, formulation, or application protocol is provided."],
            "approval_requirements": ["Plant-protection, biosafety, regulatory, and field-trial approval required."],
            "safety_status": "advisory_only",
        }
        allowed, reason = self.safety_gate.check_output(report)
        if not allowed:
            raise ValueError(reason)
        return result
