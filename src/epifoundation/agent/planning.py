"""Deterministic task classification and DAG planning."""

from __future__ import annotations

import re

from .schemas import Domain, Intent, PlanStep, RiskLevel, TaskPlan, TaskRequest


HUMAN_KEYWORDS = ["病毒", "疫情", "传染病", "病例", "呼吸道", "公共卫生", "vaccine", "virus", "covid", "influenza", "outbreak"]
ANIMAL_KEYWORDS = ["动物", "禽", "猪", "牛", "兽疫", "animal", "avian", "swine", "livestock"]
PLANT_KEYWORDS = ["植物", "作物", "病虫害", "虫害", "病害", "害虫", "plant", "crop", "pest", "fungal", "rust", "blight"]
BIO_KEYWORDS = ["生物防治", "天敌", "寄生", "微生物制剂", "抗性品种", "生态调控", "biocontrol", "natural enemy", "microbial", "resistant variety"]
DATA_KEYWORDS = ["同步", "更新数据", "数据源", "接入", "sync", "connector", "ingest", "refresh data"]
FORECAST_KEYWORDS = ["预测", "趋势", "风险", "forecast", "predict", "trend", "risk"]
GOVERNANCE_KEYWORDS = ["治理", "措施", "方案", "应急", "处置", "governance", "intervention", "response", "measure"]


def classify_task(text: str, domain_hint: Domain = Domain.GENERAL, intent_hint: Intent = Intent.GENERAL) -> tuple[Domain, Intent]:
    lowered = text.lower()
    domain = domain_hint
    if domain == Domain.GENERAL:
        if any(word in lowered for word in PLANT_KEYWORDS):
            domain = Domain.PLANT
        elif any(word in lowered for word in ANIMAL_KEYWORDS):
            domain = Domain.ANIMAL
        elif any(word in lowered for word in HUMAN_KEYWORDS):
            domain = Domain.HUMAN

    intent = intent_hint
    if intent == Intent.GENERAL:
        if any(word in lowered for word in BIO_KEYWORDS):
            intent = Intent.BIO_CONTROL
        elif any(word in lowered for word in DATA_KEYWORDS):
            intent = Intent.DATA_SYNC
        elif any(word in lowered for word in FORECAST_KEYWORDS):
            intent = Intent.FORECAST
        elif any(word in lowered for word in GOVERNANCE_KEYWORDS):
            intent = Intent.GOVERNANCE
    return domain, intent


def build_plan(request: TaskRequest) -> TaskPlan:
    domain, intent = classify_task(request.text, request.domain, request.intent)
    steps: list[PlanStep] = []
    data_path = request.data_path

    if intent == Intent.DATA_SYNC:
        steps.append(
            PlanStep(
                "sync_data",
                "data.sync",
                {"source": request.metadata.get("source", "owid"), "data_path": data_path},
                risk_level=RiskLevel.MEDIUM,
                approval_required=False,
            )
        )
        return TaskPlan(request.text, domain, steps, ["data version recorded", "quality report generated"], 3)

    steps.append(PlanStep("data_status", "data.status", {"source": request.metadata.get("source", "local"), "data_path": data_path}))
    steps.append(PlanStep("evidence", "evidence.search", {"query": request.text, "limit": 8}, depends_on=["data_status"]))

    if intent in {Intent.FORECAST, Intent.GOVERNANCE}:
        steps.append(
            PlanStep(
                "forecast",
                "epi.forecast",
                {"data_path": data_path, "sample_index": request.metadata.get("sample_index", 0)},
                depends_on=["data_status"],
                risk_level=RiskLevel.MEDIUM,
            )
        )
        if intent == Intent.GOVERNANCE:
            steps.append(
                PlanStep(
                    "counterfactual",
                    "epi.counterfactual",
                    {"data_path": data_path, "sample_index": request.metadata.get("sample_index", 0), "scale": 1.5},
                    depends_on=["forecast"],
                    risk_level=RiskLevel.MEDIUM,
                )
            )
        steps.append(
            PlanStep(
                "hybrid_compare",
                "epi.hybrid_compare",
                {
                    "dataset": request.metadata.get("hybrid_dataset", "flusight"),
                    "risk_level": request.metadata.get("risk_level", "medium"),
                },
                depends_on=["forecast"],
                risk_level=RiskLevel.LOW,
            )
        )

    if intent == Intent.BIO_CONTROL or domain == Domain.PLANT:
        steps.append(
            PlanStep(
                "bio_options",
                "bio.options",
                {"domain": domain.value, "pest_or_vector": request.metadata.get("pest_or_vector", "unspecified")},
                depends_on=["evidence"],
                risk_level=RiskLevel.MEDIUM,
            )
        )

    if intent in {Intent.GOVERNANCE, Intent.BIO_CONTROL, Intent.FORECAST}:
        steps.append(
            PlanStep(
                "governance",
                "governance.compose",
                {"text": request.text, "domain": domain.value, "intent": intent.value},
                depends_on=[step.step_id for step in steps if step.step_id != "governance"],
                risk_level=RiskLevel.MEDIUM,
            )
        )

    return TaskPlan(
        objective=request.text,
        domain=domain,
        steps=steps,
        stop_conditions=["evidence collected", "uncertainty documented", "human approval requirements listed"],
        max_tool_calls=12,
    )


def extract_region(text: str) -> str | None:
    match = re.search(r"(?:在|于)\s*([\u4e00-\u9fffA-Za-z0-9\-]{2,20})\s*(?:暴发|发生|出现|疫情)", text)
    return match.group(1) if match else None
