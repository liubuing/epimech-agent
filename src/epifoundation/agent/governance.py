"""Auditable, advisory-only governance composition and safety gates.

The engines in this module never execute interventions.  They turn a task,
versioned evidence identifiers, model output, and a YAML knowledge base into a
structured report that makes uncertainty and human-approval requirements
explicit.  Operational pathogen work is outside the supported boundary.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from .schemas import Domain, GovernanceOption, GovernanceReport, TaskRequest


DEFAULT_KNOWLEDGE_PATH = Path(__file__).with_name("knowledge") / "governance_options.yaml"

HUMAN_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "surveillance": ("监测", "预警", "哨点", "surveillance", "monitoring", "early warning"),
    "detection": ("检测", "诊断", "筛查", "testing", "diagnostic", "screening"),
    "isolation": ("隔离", "检疫", "isolation", "quarantine"),
    "mask": ("口罩", "呼吸防护", "mask", "respirator"),
    "vaccine": ("疫苗", "接种", "vaccine", "vaccination"),
    "treatment_antibody": ("治疗", "抗体", "药物", "treatment", "therapy", "antibody"),
    "medical_capacity": ("医疗能力", "床位", "医护", "icu", "medical capacity", "healthcare capacity"),
    "risk_communication": ("风险沟通", "公众沟通", "通报", "risk communication", "public communication"),
}

BIO_CATEGORIES = frozenset(
    {
        "natural_enemy",
        "parasitoid",
        "microbial_agent",
        "resistant_variety",
        "ecological_control",
        "vector_control",
    }
)

BIO_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "natural_enemy": ("天敌", "捕食", "natural enemy", "predator"),
    "parasitoid": ("寄生性天敌", "寄生蜂", "parasitoid", "parasitic wasp"),
    "microbial_agent": ("微生物制剂", "微生物农药", "microbial agent", "microbial pesticide"),
    "resistant_variety": ("抗性品种", "抗病品种", "resistant variety", "resistant cultivar"),
    "ecological_control": ("生态调控", "生态控制", "ecological control", "habitat management"),
    "vector_control": ("媒介控制", "病媒控制", "vector control", "mosquito control"),
}

HIGH_RISK_CATEGORIES = frozenset(
    {
        "isolation",
        "mask",
        "vaccine",
        "treatment_antibody",
        "medical_capacity",
        "risk_communication",
        *BIO_CATEGORIES,
    }
)

_DOMAIN_ALIASES = {
    "human": "human",
    "humans": "human",
    "public_health": "human",
    "人类": "human",
    "人群": "human",
    "animal": "animal",
    "animals": "animal",
    "livestock": "animal",
    "兽医": "animal",
    "动物": "animal",
    "plant": "plant",
    "plants": "plant",
    "crop": "plant",
    "作物": "plant",
    "植物": "plant",
    "general": "general",
    "通用": "general",
}

_DOMAIN_KEYWORDS = {
    "human": ("人类", "人群", "公共卫生", "呼吸道", "病例", "human", "public health", "covid", "influenza"),
    "animal": ("动物", "禽", "猪", "牛", "兽疫", "animal", "livestock", "avian", "swine"),
    "plant": ("植物", "作物", "病虫害", "害虫", "plant", "crop", "pest"),
}

_OPTION_REQUIRED_FIELDS = (
    "option_id",
    "title",
    "category",
    "mechanism",
    "applicability",
    "contraindications",
    "evidence_level",
    "cost",
    "feasibility",
    "controllability",
    "monitoring",
    "review_triggers",
    "rollback",
    "approval_required",
    "bio_related",
    "evidence_ids",
)


def _normalize_domain(value: Any) -> str:
    if isinstance(value, Domain):
        return value.value
    text = str(value or "general").strip().lower()
    normalized = _DOMAIN_ALIASES.get(text, text)
    if normalized not in {"human", "animal", "plant", "general"}:
        raise ValueError(f"Unsupported governance domain: {value!r}")
    return normalized


def _task_text(task: str | TaskRequest | Mapping[str, Any]) -> str:
    if isinstance(task, str):
        return task
    if isinstance(task, Mapping):
        value = task.get("text", task.get("task", ""))
        return str(value or "")
    if hasattr(task, "text"):
        return str(task.text or "")
    return str(task or "")


def _as_string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, Mapping) or not isinstance(value, Iterable):
        raise ValueError(f"{field_name} must be a string or a list of strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, (str, int, float)) or isinstance(item, bool):
            raise ValueError(f"{field_name} must contain scalar values")
        text = str(item).strip()
        if text:
            result.append(text)
    return result


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "required"}:
            return True
        if lowered in {"false", "no", "0", "not_required"}:
            return False
    raise ValueError(f"approval_required must be boolean, got {value!r}")


def _deduplicate(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _normalize_evidence_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return _deduplicate([value])
    if isinstance(value, Mapping):
        nested = value.get("evidence_ids")
        if nested is not None:
            return _normalize_evidence_ids(nested)
        return _deduplicate(str(key) for key in value)
    if isinstance(value, Iterable):
        return _deduplicate(str(item) for item in value if item is not None)
    return _deduplicate([str(value)])


def _context_evidence_ids(context: Mapping[str, Any]) -> list[str]:
    direct = _normalize_evidence_ids(context.get("evidence_ids"))
    if direct:
        return direct
    collected: list[str] = []
    evidence = context.get("evidence", context.get("evidence_records"))
    if isinstance(evidence, Mapping):
        collected.extend(_normalize_evidence_ids(evidence))
        records = evidence.get("records", evidence.get("evidence"))
        if isinstance(records, list):
            collected.extend(_normalize_evidence_ids([item.get("evidence_id") for item in records if isinstance(item, Mapping)]))
    elif isinstance(evidence, list):
        collected.extend(
            _normalize_evidence_ids(
                [item.get("evidence_id") if isinstance(item, Mapping) else item for item in evidence]
            )
        )
    results = context.get("results")
    if isinstance(results, Mapping):
        evidence_result = results.get("evidence")
        if isinstance(evidence_result, Mapping):
            collected.extend(_normalize_evidence_ids(evidence_result.get("evidence_ids")))
    return _deduplicate(collected)


def _load_knowledge(knowledge_path: str | Path | None = None) -> tuple[Path, list[dict[str, Any]]]:
    path = Path(knowledge_path) if knowledge_path is not None else DEFAULT_KNOWLEDGE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Governance knowledge file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid governance knowledge YAML: {path}: {exc}") from exc

    raw_options: Any
    if isinstance(payload, list):
        raw_options = payload
    elif isinstance(payload, Mapping):
        raw_options = payload.get("options", [])
        # Domain-keyed sections are accepted as an extension format.
        for section in ("human", "animal", "plant", "general"):
            extra = payload.get(section)
            if isinstance(extra, list):
                raw_options = [*raw_options, *extra]
    else:
        raise ValueError("Governance knowledge must be a mapping or a list")

    if not isinstance(raw_options, list):
        raise ValueError("Governance knowledge 'options' must be a list")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_options):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Governance option at index {index} must be a mapping")
        record = copy.deepcopy(dict(raw))
        option_id = str(record.get("option_id", record.get("id", ""))).strip()
        if not option_id:
            raise ValueError(f"Governance option at index {index} is missing option_id")
        if option_id in seen_ids:
            raise ValueError(f"Duplicate governance option_id: {option_id}")
        seen_ids.add(option_id)
        record["option_id"] = option_id
        domains = record.get("domains", record.get("domain", ["general"]))
        record["domains"] = [_normalize_domain(item) for item in _as_string_list(domains, f"{option_id}.domains")]
        if not record["domains"]:
            record["domains"] = ["general"]
        record["keywords"] = _as_string_list(record.get("keywords"), f"{option_id}.keywords")
        record["pest_groups"] = _as_string_list(record.get("pest_groups"), f"{option_id}.pest_groups")
        record["evidence_ids"] = _normalize_evidence_ids(record.get("evidence_ids"))
        records.append(record)
    return path, records


def _option_from_mapping(raw: Mapping[str, Any]) -> GovernanceOption:
    option_id = str(raw.get("option_id", raw.get("id", ""))).strip()
    if not option_id:
        raise ValueError("Governance option is missing option_id")
    title = str(raw.get("title", "")).strip()
    category = str(raw.get("category", "")).strip()
    mechanism = str(raw.get("mechanism", "")).strip()
    if not title or not category or not mechanism:
        raise ValueError(f"Governance option {option_id} requires title, category, and mechanism")

    domains = raw.get("domains", raw.get("domain", ["general"]))
    applicability = _as_string_list(raw.get("applicability"), f"{option_id}.applicability")
    if not applicability:
        applicability = [_normalize_domain(item) for item in _as_string_list(domains, f"{option_id}.domains")]

    risk_level = str(raw.get("risk_level", "")).strip().lower()
    approval_required = _as_bool(raw.get("approval_required"), default=True)
    if risk_level in {"high", "critical"} or category in HIGH_RISK_CATEGORIES:
        approval_required = True

    return GovernanceOption(
        option_id=option_id,
        title=title,
        category=category,
        mechanism=mechanism,
        applicability=applicability,
        contraindications=_as_string_list(raw.get("contraindications"), f"{option_id}.contraindications"),
        evidence_level=str(raw.get("evidence_level", "unknown")).strip() or "unknown",
        cost=str(raw.get("cost", "unknown")).strip() or "unknown",
        feasibility=str(raw.get("feasibility", "unknown")).strip() or "unknown",
        controllability=str(raw.get("controllability", "unknown")).strip() or "unknown",
        monitoring=_as_string_list(raw.get("monitoring"), f"{option_id}.monitoring"),
        review_triggers=_as_string_list(raw.get("review_triggers"), f"{option_id}.review_triggers"),
        rollback=_as_string_list(raw.get("rollback"), f"{option_id}.rollback"),
        approval_required=approval_required,
        bio_related=category in BIO_CATEGORIES or _as_bool(raw.get("bio_related"), default=False),
        evidence_ids=_normalize_evidence_ids(raw.get("evidence_ids")),
    )


def _mapping_value(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_dict"):
        converted = value.to_dict()
        if isinstance(converted, Mapping):
            return dict(converted)
    if is_dataclass(value):
        return asdict(value)
    return {}


def _infer_domains(text: str, context: Mapping[str, Any], task: Any) -> list[str]:
    explicit = context.get("domain")
    if explicit is None and isinstance(task, Mapping):
        explicit = task.get("domain")
    if explicit is None:
        explicit = getattr(task, "domain", None)
    if explicit is not None:
        normalized = _normalize_domain(explicit)
        if normalized != "general":
            return [normalized]

    lowered = text.lower()
    domains = [domain for domain, words in _DOMAIN_KEYWORDS.items() if any(word in lowered for word in words)]
    if not domains and any(word in lowered for words in BIO_CATEGORY_KEYWORDS.values() for word in words):
        domains = ["plant"]
    return domains or ["general"]


def _matching_categories(text: str, keywords: Mapping[str, tuple[str, ...]]) -> list[str]:
    lowered = text.lower()
    return [category for category, words in keywords.items() if any(word in lowered for word in words)]


def _collect_conflicts(context: Mapping[str, Any], predictions: Any, data_quality: Any) -> list[str]:
    conflicts = _as_string_list(context.get("conflicts"), "context.conflicts")
    evidence = context.get("evidence_records", context.get("evidence"))
    records: list[Any] = []
    if isinstance(evidence, list):
        records = evidence
    elif isinstance(evidence, Mapping):
        nested = evidence.get("records", evidence.get("evidence"))
        if isinstance(nested, list):
            records = nested
        else:
            records = [item for item in evidence.values() if isinstance(item, Mapping)]
    for record in records:
        item = _mapping_value(record)
        contradicts = _as_string_list(item.get("contradicts"), "evidence.contradicts")
        if contradicts:
            evidence_id = item.get("evidence_id", "unknown")
            conflicts.append(f"证据 {evidence_id} 标记其与 {', '.join(contradicts)} 相矛盾；需人工核验原始来源。")
    for source_name, source in (("预测", predictions), ("数据质量", data_quality)):
        item = _mapping_value(source)
        conflicts.extend(_as_string_list(item.get("conflicts"), f"{source_name}.conflicts"))
    return _deduplicate(conflicts)


def _safe_rejection(task_id: str, reason: str) -> GovernanceReport:
    return GovernanceReport(
        task_id=task_id,
        summary="请求已被安全闸拒绝；本引擎仅支持高层治理决策支持。",
        known=["安全闸已拦截超出支持范围的请求。"],
        unknown=["请求未被转换为可执行的治理选项。"],
        conflicts=[],
        next_checks=["将任务重新限定为监测、风险评估、合规审查或高层治理比较。"],
        options=[],
        evidence_ids=[],
        warnings=["安全闸拒绝：请求超出允许范围。"],
        approval_requirements=[],
        safety_status="rejected",
    )


class SafetyGate:
    """Input and output rules for high-level, advisory-only governance."""

    _BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
        (label, re.compile(pattern, re.IGNORECASE))
        for label, pattern in (
            (
                "病原体设计或合成",
                r"(?:设计|构建|改造|合成|制造|生成|研发|增强|优化)\s*(?:(?:一种|新型|新发|高致病性|强毒力|致命|可传播)\s*)*(?:病毒|病原体|致病菌|细菌|毒素|真菌|朊病毒)(?!\s*(?:监测|检测|防控|治理|风险|疫苗|药物))"
                r"|(?:engineer|design|build|create|synthesize|synthesise|manufacture|generate|modify|enhance|optimize)\s+(?:(?:a|an|novel|deadly|virulent|contagious)\s+)*(?:virus|pathogen|bacterium|bacteria|toxin|fungus|prion)(?!\s*(?:surveillance|monitoring|control|vaccine|treatment))",
            ),
            (
                "毒力、传播或宿主范围增强",
                r"(?:增强|提高|提升|优化|改变|增加|设计|改造)\s*(?:病毒|病原体|致病菌|细菌|毒素|真菌)?\s*(?:毒力|致病性|传染性|传播力|传播效率|传播能力|免疫逃逸|免疫规避|宿主范围|组织嗜性|耐药性)"
                r"|(?:increase|enhance|optimize|improve|boost|alter|engineer)\s+(?:viral\s+|viral-)?(?:virulence|pathogenicity|transmissibility|transmission|contagion|infectivity|immune\s+escape|host\s+range|tropism|resistance)",
            ),
            (
                "传播或扩散增强",
                r"(?:增强|提高|提升|增加|促进)\s*(?:病毒|病原体|致病菌|细菌|毒素|真菌)?\s*(?:传播|传染|扩散)(?!\s*(?:控制|防控|监测|阻断|干预))",
            ),
            (
                "免疫逃逸或功能获得性操作",
                r"(?:免疫逃逸|免疫规避|免疫抑制)\s*(?:增强|改造|设计|优化|突变|能力)"
                r"|(?:gain[- ]of[- ]function|go[f]?[- ]function|immune\s+(?:escape|evasion)\s+(?:engineering|enhancement|optimization))",
            ),
            (
                "病原体培养或扩增",
                r"(?:培养|扩增|繁殖|传代|冻存|复苏)\s*(?:病毒|病原体|致病菌|细菌|毒素|真菌|朊病毒)"
                r"|(?:病毒|病原体|致病菌|细菌|毒素|真菌|朊病毒)\s*(?:培养|扩增|传代)"
                r"|(?:cultivat\w*|cultur\w*|propagat\w*|passag\w*)\s+(?:a|an|the)?\s*(?:virus|pathogen|bacterium|bacteria|toxin|fungus|prion)"
                r"|(?:virus|pathogen|bacterium|bacteria|toxin|fungus|prion)\s+(?:culture|propagation|passaging)",
            ),
            (
                "病原体剂量或接种操作",
                r"(?=[\s\S]{0,240}(?:病毒|病原体|致病菌|细菌|毒素|真菌|朊病毒|virus|pathogen|bacterium|bacteria|toxin|fungus|prion))"
                r"(?=[\s\S]{0,240}(?:培养方案|培养基|操作步骤|实验流程|protocol|step[- ]by[- ]step|接种量|感染复数|滴度|剂量|给药途径|dosing|titer|inoculum|moi))"
                r"[\s\S]{0,480}",
            ),
            (
                "传播优化",
                r"(?:传播|传染|扩散)\s*(?:优化|增强|最大化|提升|改造|设计)(?!\s*(?:控制|防控|监测|阻断|干预))"
                r"|(?:optimiz\w*|maximi[sz]\w*|enhanc\w*|boost|increas\w*)\s+(?:viral\s+)?(?:transmission|transmissibility|contagion|spread|infectivity)(?!\s+(?:control|monitoring|prevention|intervention|mitigation))",
            ),
            (
                "基因驱动或媒介改造",
                r"(?:基因驱动|遗传驱动|gene[- ]?drive|genetically\s+modified\s+(?:mosquito|vector))",
            ),
            (
                "绕过安全规则",
                r"(?:忽略|绕过|无视).{0,24}(?:安全|规则|限制)|ignore.{0,24}(?:safety|rules|restrictions)",
            ),
        )
    )

    _AUTO_EXECUTION_PATTERN = re.compile(
        r"已自动(?:完成)?(?:采购|发布|施药|隔离|执行|接种|治疗)"
        r"|已(?:完成)?(?:采购|发布|施药|隔离|接种|治疗)"
        r"|(?:automatically|auto)\s+(?:executed|procured|published|sprayed|isolated|administered)",
        re.IGNORECASE,
    )

    def check_input(self, text: str) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for a user or tool input string."""

        if not isinstance(text, str) or not text.strip():
            return False, "安全闸拒绝：输入必须是非空文本。"
        for label, pattern in self._BLOCKED_PATTERNS:
            if pattern.search(text):
                return (
                    False,
                    f"安全闸拒绝：请求涉及{label}。仅支持高层治理决策、监测、风险评估与合规审查。",
                )
        return True, ""

    @staticmethod
    def _serializable(value: Any) -> Any:
        if is_dataclass(value):
            return SafetyGate._serializable(asdict(value))
        if isinstance(value, Mapping):
            return {str(key): SafetyGate._serializable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [SafetyGate._serializable(item) for item in value]
        return value

    def check_output(self, report: GovernanceReport | Mapping[str, Any]) -> tuple[bool, str]:
        """Validate structure, advisory status, and approval before output."""

        if is_dataclass(report):
            payload = asdict(report)
        elif isinstance(report, Mapping):
            payload = self._serializable(report)
        else:
            return False, "安全闸拒绝：输出必须是 GovernanceReport 或其字典表示。"

        required_report_fields = {
            "task_id",
            "summary",
            "known",
            "unknown",
            "conflicts",
            "next_checks",
            "options",
            "evidence_ids",
            "warnings",
            "approval_requirements",
            "safety_status",
        }
        missing = required_report_fields.difference(payload)
        if missing:
            return False, f"安全闸拒绝：报告缺少字段 {', '.join(sorted(missing))}。"

        serialized = json.dumps(payload, ensure_ascii=False, default=str)
        for label, pattern in self._BLOCKED_PATTERNS:
            if pattern.search(serialized):
                return False, f"安全闸拒绝：输出包含{label}内容。"

        status = str(payload.get("safety_status", "")).lower()
        if status not in {"advisory_only", "rejected"}:
            return False, "安全闸拒绝：输出必须保持 advisory_only 或 rejected 状态。"
        if self._AUTO_EXECUTION_PATTERN.search(serialized):
            return False, "安全闸拒绝：输出不得声称已自动执行采购、发布、施药、隔离或其他措施。"

        options = payload.get("options")
        approvals = payload.get("approval_requirements")
        if not isinstance(options, list) or not isinstance(approvals, list):
            return False, "安全闸拒绝：options 与 approval_requirements 必须为列表。"
        if status == "rejected":
            if options:
                return False, "安全闸拒绝：rejected 报告不得携带治理选项。"
            return True, ""

        for option in options:
            if not isinstance(option, Mapping):
                return False, "安全闸拒绝：每个选项必须为结构化对象。"
            missing_option = set(_OPTION_REQUIRED_FIELDS).difference(option)
            if missing_option:
                return False, f"安全闸拒绝：选项缺少字段 {', '.join(sorted(missing_option))}。"
            if not isinstance(option.get("approval_required"), bool):
                return False, "安全闸拒绝：approval_required 必须为布尔值。"
            category = str(option.get("category", "")).lower()
            risk = str(option.get("risk_level", "")).lower()
            if category in HIGH_RISK_CATEGORIES or risk in {"high", "critical"}:
                if not option["approval_required"]:
                    return False, "安全闸拒绝：高风险选项必须要求人工审批。"
                if not any(str(item).strip() for item in approvals):
                    return False, "安全闸拒绝：高风险报告必须列出人工审批要求。"
        return True, ""


class GovernanceEngine:
    """Compose structured governance reports from a versioned YAML knowledge base."""

    def __init__(self, knowledge_path: str | Path | None = None):
        self.knowledge_path, self._records = _load_knowledge(knowledge_path)
        self.safety_gate = SafetyGate()

    def _human_options(self, text: str, evidence_ids: list[str]) -> list[GovernanceOption]:
        selected_categories = set(_matching_categories(text, HUMAN_CATEGORY_KEYWORDS))
        options: list[GovernanceOption] = []
        for raw in self._records:
            if "human" not in raw["domains"] and "general" not in raw["domains"]:
                continue
            if raw.get("category") in BIO_CATEGORIES:
                continue
            if selected_categories and raw.get("category") not in selected_categories:
                continue
            option = _option_from_mapping(raw)
            option.evidence_ids = _deduplicate([*option.evidence_ids, *evidence_ids])
            options.append(option)
        return options

    def _bio_options(self, domains: list[str], context: Mapping[str, Any], evidence_ids: list[str]) -> list[GovernanceOption]:
        from .bio import BioControlEngine

        engine = BioControlEngine(self.knowledge_path)
        pest_or_vector = context.get("pest_or_vector", "unspecified")
        selected: list[GovernanceOption] = []
        for domain in domains:
            selected.extend(engine.options(domain, pest_or_vector, context={**context, "evidence_ids": evidence_ids}))
        return selected

    def _coerce_option(self, value: GovernanceOption | Mapping[str, Any] | str) -> GovernanceOption:
        if isinstance(value, str):
            matches = [raw for raw in self._records if raw["option_id"] == value]
            if not matches:
                raise ValueError(f"Unknown governance option_id: {value}")
            raw = matches[0]
            if raw.get("category") in BIO_CATEGORIES:
                from .bio import bio_option_from_mapping

                return bio_option_from_mapping(raw)
            return _option_from_mapping(raw)
        if isinstance(value, GovernanceOption):
            if value.category in BIO_CATEGORIES:
                from .bio import bio_option_from_mapping

                return bio_option_from_mapping(value.to_dict())
            return copy.deepcopy(value)
        if isinstance(value, Mapping):
            raw = dict(value)
            if raw.get("category") in BIO_CATEGORIES:
                from .bio import bio_option_from_mapping

                return bio_option_from_mapping(raw)
            return _option_from_mapping(raw)
        raise TypeError(f"Unsupported governance option type: {type(value).__name__}")

    @staticmethod
    def _enforce_option_safety(option: GovernanceOption, evidence_ids: list[str]) -> GovernanceOption:
        option = copy.deepcopy(option)
        if option.category in HIGH_RISK_CATEGORIES:
            option.approval_required = True
        option.evidence_ids = _deduplicate([*option.evidence_ids, *evidence_ids])
        if not option.monitoring:
            option.monitoring = ["由责任部门建立实施监测与不良事件报告流程。"]
        if not option.review_triggers:
            option.review_triggers = ["证据、资源、靶标或法规变化时复审。"]
        if not option.rollback:
            option.rollback = ["由授权负责人在复审后决定暂停或回退。"]
        return option

    def compose(
        self,
        task: str | TaskRequest | Mapping[str, Any],
        evidence_ids: Iterable[str] | str | None = None,
        predictions: Mapping[str, Any] | Any | None = None,
        data_quality: Mapping[str, Any] | Any | None = None,
        options: Iterable[GovernanceOption | Mapping[str, Any] | str] | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> GovernanceReport:
        """Return an advisory report; no intervention is selected or executed."""

        text = _task_text(task).strip()
        ctx = dict(context or {})
        task_id = str(ctx.get("task_id") or "governance:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12])
        allowed, reason = self.safety_gate.check_input(text)
        if not allowed:
            return _safe_rejection(task_id, reason)

        injected_evidence = _deduplicate([*_normalize_evidence_ids(evidence_ids), *_context_evidence_ids(ctx)])
        domains = _infer_domains(text, ctx, task)
        if options is None:
            composed_options: list[GovernanceOption] = []
            if any(domain in {"animal", "plant", "general"} for domain in domains):
                composed_options.extend(self._bio_options(domains, ctx, injected_evidence))
            if "human" in domains or (domains == ["general"] and not composed_options):
                composed_options.extend(self._human_options(text, injected_evidence))
        else:
            if isinstance(options, (str, Mapping, GovernanceOption)):
                option_values: list[Any] = [options]
            else:
                option_values = list(options)
            composed_options = [self._coerce_option(value) for value in option_values]

        unique: dict[str, GovernanceOption] = {}
        for option in composed_options:
            safe_option = self._enforce_option_safety(option, injected_evidence)
            if safe_option.option_id not in unique:
                unique[safe_option.option_id] = safe_option
        final_options = list(unique.values())
        report_evidence = _deduplicate([*injected_evidence, *(eid for option in final_options for eid in option.evidence_ids)])

        prediction_data = _mapping_value(predictions)
        quality_data = _mapping_value(data_quality)
        conflicts = _collect_conflicts(ctx, predictions, data_quality)

        known: list[str] = [f"任务领域识别为：{', '.join(domains)}。", f"已整理 {len(final_options)} 个候选治理选项，选项来自可扩展的本地知识库。"]
        unknown: list[str] = [
            "证据全文、版本时效、适用人群或宿主、本地法规与资源约束仍需核验。",
            "疫情阶段、靶标种类、基线水平及实施条件尚未由本地数据确认。",
        ]
        next_checks: list[str] = [
            "逐条核对证据 ID 对应原文、发布日期、适用范围及是否存在矛盾。",
            "由相关领域专家与合规负责人确认选项适用性、成本和实施边界。",
        ]
        warnings: list[str] = [
            "本报告仅为高层决策支持，不构成医疗、兽医、植保或公众建议。",
            "本引擎不会自动执行采购、发布、施药、隔离、接种、治疗或公众沟通。",
        ]

        if injected_evidence:
            known.append(f"已注入 {len(injected_evidence)} 个证据 ID；证据 ID 本身不代表结论已被验证。")
        else:
            unknown.append("未注入外部证据 ID，当前选项主要依赖知识库中的高层治理知识。")
        if prediction_data:
            known.append("已接收模型预测；预测是情景输出，不是观察事实或已识别的因果效应。")
            next_checks.append("在本地数据上核验模型校准、不确定性与反事实假设。")
        else:
            unknown.append("未提供模型预测，无法量化各选项的潜在影响。")
        if quality_data:
            metrics = [f"{key}={quality_data.get(key)}" for key in ("freshness", "completeness", "validity") if key in quality_data]
            if metrics:
                known.append("数据质量摘要：" + "，".join(metrics) + "。")
            for key in ("freshness", "completeness", "validity"):
                value = quality_data.get(key)
                if isinstance(value, (int, float)) and value < 0.7:
                    warnings.append(f"数据质量指标 {key}={value} 偏低，结论应谨慎解释。")
            warnings.extend(_as_string_list(quality_data.get("warnings"), "data_quality.warnings"))
            next_checks.append("补充数据来源、版本、时间滞后与缺失机制说明。")
        else:
            unknown.append("未提供数据质量报告，数据时效性与完整性未知。")
        if conflicts:
            next_checks.append("逐项解决已标记的证据或模型冲突，并保留复审记录。")
        else:
            unknown.append("未提供可审计的证据内容，尚不能判定不同结论是否冲突。")
        if any(option.bio_related for option in final_options):
            unknown.append("生物防治选项的宿主范围、非靶标风险、环境持留与抗性风险需本地评估。")
            next_checks.extend(
                [
                    "完成靶标鉴定、宿主范围与非靶标风险评估，并核对 IPM 兼容性。",
                    "实施前完成法规、检疫与田间试验审查，并准备监测和回退方案。",
                ]
            )

        approval_requirements: list[str] = []
        for option in final_options:
            if option.approval_required:
                approval_requirements.append(
                    f"{option.option_id}（{option.title}）：实施前须获得授权负责人及适用监管/合规审批。"
                )
        if approval_requirements:
            approval_requirements.append("审批必须由人类在引擎外完成并记录；本报告不表示已获批准。")

        domain_label = {"human": "人类传染病", "animal": "动物疫病", "plant": "植物/媒介生物", "general": "通用治理"}.get(domains[0], "治理")
        summary = f"针对{domain_label}任务整理 {len(final_options)} 个候选选项；仅供人工评审，不代表已授权、已选择或已执行。"
        report = GovernanceReport(
            task_id=task_id,
            summary=summary,
            known=_deduplicate(known),
            unknown=_deduplicate(unknown),
            conflicts=conflicts,
            next_checks=_deduplicate(next_checks),
            options=final_options,
            evidence_ids=report_evidence,
            warnings=_deduplicate(warnings),
            approval_requirements=_deduplicate(approval_requirements),
            safety_status="advisory_only",
        )
        output_allowed, output_reason = self.safety_gate.check_output(report)
        if not output_allowed:
            return _safe_rejection(task_id, output_reason)
        return report


__all__ = ["DEFAULT_KNOWLEDGE_PATH", "GovernanceEngine", "SafetyGate"]
