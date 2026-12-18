"""Tool adapters connecting the agent to models, data, evidence, and governance."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..data.io import load_arrays
from ..intervention import optimize_interventions
from .schemas import (
    AgentContext,
    DataQualityReport,
    EvidenceRecord,
    RiskLevel,
    SideEffect,
    ToolResult,
    ToolSpec,
    ToolStatus,
)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_data_path(context: AgentContext) -> str:
    path = context.metadata.get("default_data_path")
    if not path:
        raise FileNotFoundError("No data_path was provided and no default dataset is configured.")
    return str(path)


def _sample_batch(context: AgentContext, data_path: str | None, sample_index: int):
    service = context.model_service
    if service is None:
        raise RuntimeError("Model service is not available; train a checkpoint first.")
    path = data_path or _default_data_path(context)
    arrays = load_arrays(path)
    index = int(sample_index)
    if index < 0 or index >= len(arrays["history"]):
        raise IndexError("sample_index is outside the dataset")
    history = service.normalizer.history(arrays["history"][index])
    batch = {
        "history": torch.from_numpy(history).unsqueeze(0).to(service.device),
        "future_interventions": torch.from_numpy(arrays["future_interventions"][index]).unsqueeze(0).to(service.device),
        "static": torch.from_numpy(arrays["static"]).unsqueeze(0).to(service.device),
        "adjacency": torch.from_numpy(arrays["adjacency"]).unsqueeze(0).to(service.device),
        "domains": torch.from_numpy(arrays["domains"]).unsqueeze(0).to(service.device),
    }
    return batch, arrays, path


def _model_version(context: AgentContext) -> str | None:
    service = context.model_service
    if service is None:
        return None
    metadata = getattr(service, "metadata", {})
    return metadata.get("model_version") or metadata.get("model_id") or "epimech-unknown"


def handle_data_status(arguments: dict, context: AgentContext) -> ToolResult:
    source = arguments.get("source", "local")
    data_path = arguments.get("data_path") or context.metadata.get("default_data_path")
    registry = context.connector_registry
    if registry is not None and hasattr(registry, "status") and not data_path:
        try:
            status = registry.status(source)
            if status is not None:
                return ToolResult(status=ToolStatus.SUCCESS, data=status if isinstance(status, dict) else status.to_dict())
        except Exception:
            pass
    if not data_path:
        return ToolResult(status=ToolStatus.SUCCESS, data={"source": source, "status": "not_configured", "warnings": ["No local data path configured."]})
    path = Path(data_path)
    if not path.exists():
        return ToolResult(status=ToolStatus.ERROR, error=f"Data file not found: {path}")
    stat = path.stat()
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    age_days = max(0.0, (datetime.now(timezone.utc) - modified).total_seconds() / 86400.0)
    content_hash = _sha256_file(path)
    report = DataQualityReport(
        source=source,
        version=content_hash[:12],
        data_as_of=modified.isoformat(),
        freshness=max(0.0, 1.0 - age_days / 30.0),
        completeness=1.0,
        validity=1.0,
        source_lag_hours=age_days * 24.0,
        content_hash=content_hash,
        license=arguments.get("license", "unknown"),
        warnings=["Local file freshness is based on modification time, not source publication time."],
    )
    return ToolResult(status=ToolStatus.SUCCESS, data=report.to_dict(), data_version=report.version)


def handle_data_sync(arguments: dict, context: AgentContext) -> ToolResult:
    registry = context.connector_registry
    if registry is None or not hasattr(registry, "sync"):
        return ToolResult(status=ToolStatus.ERROR, error="Connector registry is not available.")
    result = registry.sync(
        arguments.get("source", "owid"),
        data_path=arguments.get("data_path"),
        force=bool(arguments.get("force", False)),
        **arguments.get("parameters", {}),
    )
    data = result if isinstance(result, dict) else result.to_dict()
    evidence_id = None
    if context.evidence_store is not None:
        record = EvidenceRecord(
            evidence_id=f"data:{arguments.get('source', 'owid')}:{data.get('version', 'unknown')}",
            source_type="dataset",
            source_locator=arguments.get("source", "owid"),
            version=data.get("version"),
            content_hash=data.get("content_hash"),
            data_as_of=data.get("data_as_of"),
            license=data.get("license"),
            confidence=0.7,
            quote="Versioned data snapshot ingested by connector.",
            metadata=data,
        )
        context.evidence_store.add(record)
        evidence_id = record.evidence_id
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data=data,
        evidence_ids=[evidence_id] if evidence_id else [],
        data_version=data.get("version"),
        warnings=data.get("warnings", []),
    )


def handle_evidence_search(arguments: dict, context: AgentContext) -> ToolResult:
    if context.evidence_store is None:
        return ToolResult(status=ToolStatus.ERROR, error="Evidence store is not available.")
    records = context.evidence_store.search(arguments["query"], limit=int(arguments.get("limit", 8)))
    normalized = []
    evidence_ids = []
    for record in records:
        item = record.to_dict() if hasattr(record, "to_dict") else record
        normalized.append(item)
        evidence_ids.append(item.get("evidence_id"))
    return ToolResult(status=ToolStatus.SUCCESS, data={"evidence": normalized, "evidence_ids": evidence_ids}, evidence_ids=evidence_ids)


def handle_forecast(arguments: dict, context: AgentContext) -> ToolResult:
    batch, arrays, path = _sample_batch(context, arguments.get("data_path"), int(arguments.get("sample_index", 0)))
    prediction = context.model_service.predict(batch)
    actual = arrays["target"][int(arguments.get("sample_index", 0))]
    prediction["actual"] = actual.tolist()
    prediction["data_path"] = path
    prediction["data_sha256"] = _sha256_file(path)
    prediction["domains"] = arrays["domains"].tolist()
    prediction["region_names"] = arrays["region_names"].tolist()
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data=prediction,
        model_version=_model_version(context),
        data_version=_sha256_file(path)[:12],
        warnings=["Forecast is model output, not observed fact; validate calibration on local data."],
    )


def handle_counterfactual(arguments: dict, context: AgentContext) -> ToolResult:
    batch, arrays, path = _sample_batch(context, arguments.get("data_path"), int(arguments.get("sample_index", 0)))
    factual = context.model_service.predict(batch)
    scale = float(arguments.get("scale", 1.5))
    modified = dict(batch)
    modified["future_interventions"] = (batch["future_interventions"] * scale).clamp(0.0, 1.0)
    counterfactual = context.model_service.predict(modified)
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data={"factual": factual, "counterfactual": counterfactual, "intervention_scale": scale},
        model_version=_model_version(context),
        data_version=_sha256_file(path)[:12],
        warnings=["Counterfactual is a scenario simulation, not an identified causal effect."],
    )


def handle_explain(arguments: dict, context: AgentContext) -> ToolResult:
    batch, _, path = _sample_batch(context, arguments.get("data_path"), int(arguments.get("sample_index", 0)))
    explanation = context.model_service.explain(batch)
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data=explanation,
        model_version=_model_version(context),
        data_version=_sha256_file(path)[:12],
    )


def handle_optimize(arguments: dict, context: AgentContext) -> ToolResult:
    batch, _, path = _sample_batch(context, arguments.get("data_path"), int(arguments.get("sample_index", 0)))
    frontier = optimize_interventions(
        context.model_service.model,
        batch,
        context.model_service.device,
        arguments["costs"],
        float(arguments["budget"]),
        tuple(arguments.get("levels", [0.0, 1.0])),
        target_mean=context.model_service.normalizer.target_mean,
        target_std=context.model_service.normalizer.target_std,
    )
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data={"pareto_frontier": frontier},
        model_version=_model_version(context),
        data_version=_sha256_file(path)[:12],
        warnings=["Optimization compares scenarios only; it does not authorize interventions."],
    )


def handle_backtest(arguments: dict, context: AgentContext) -> ToolResult:
    from ..data.io import build_loaders, build_loaders_time
    from ..evaluate import evaluate_and_export

    path = arguments.get("data_path") or _default_data_path(context)
    arrays = load_arrays(path)
    builder = getattr(__import__("epifoundation.data.io", fromlist=["build_loaders_time"]), "build_loaders_time", build_loaders)
    _, _, test_loader, _ = builder(arrays, batch_size=32)
    output_dir = Path(context.metadata.get("output_dir", "artifacts/agent")) / context.task_id / "backtest"
    metrics = evaluate_and_export(
        context.model_service.model,
        test_loader,
        context.model_service.normalizer,
        context.model_service.device,
        output_dir,
        float(context.metadata.get("conformal_q", 0.0)),
    )
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data=metrics,
        model_version=_model_version(context),
        data_version=_sha256_file(path)[:12],
        artifact_refs=[str(output_dir / "metrics.json")] if (output_dir / "metrics.json").exists() else [],
    )


def handle_bio_options(arguments: dict, context: AgentContext) -> ToolResult:
    engine = context.metadata.get("bio_engine")
    if engine is None:
        return ToolResult(status=ToolStatus.ERROR, error="Bio-control engine is not available.")
    options = engine.options(arguments.get("domain", "human"), arguments.get("pest_or_vector", "unspecified"), context=context.metadata)
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data={"options": [option.to_dict() for option in options]},
        warnings=["Biological options require identification, non-target risk assessment, regulatory review, and human approval."],
    )


def handle_governance_compose(arguments: dict, context: AgentContext) -> ToolResult:
    engine = context.metadata.get("governance_engine")
    safety = context.metadata.get("safety_gate")
    if engine is None:
        return ToolResult(status=ToolStatus.ERROR, error="Governance engine is not available.")
    results = context.metadata.get("results", {})
    evidence_result = results.get("evidence")
    forecast_result = results.get("forecast")
    quality_result = results.get("data_status")
    evidence_ids = evidence_result.evidence_ids if evidence_result is not None else []
    predictions = forecast_result.data if forecast_result is not None else None
    data_quality = quality_result.data if quality_result is not None else None
    report = engine.compose(
        arguments["text"],
        evidence_ids=evidence_ids,
        predictions=predictions,
        data_quality=data_quality,
        context=context.metadata,
    )
    report_dict = report.to_dict() if hasattr(report, "to_dict") else report
    if safety is not None:
        allowed, reason = safety.check_output(report_dict)
        if not allowed:
            return ToolResult(status=ToolStatus.REJECTED, error=reason, data=report_dict)
    return ToolResult(status=ToolStatus.SUCCESS, data=report_dict, evidence_ids=evidence_ids)


def handle_risk_assess(arguments: dict, context: AgentContext) -> ToolResult:
    safety = context.metadata.get("safety_gate")
    if safety is None:
        return ToolResult(status=ToolStatus.ERROR, error="Safety gate is not available.")
    allowed, reason = safety.check_input(arguments["text"])
    return ToolResult(status=ToolStatus.SUCCESS if allowed else ToolStatus.REJECTED, data={"allowed": allowed, "reason": reason}, error=None if allowed else reason)


def handle_hybrid_compare(arguments: dict, context: AgentContext) -> ToolResult:
    dataset_key = arguments.get("dataset", "flusight")
    risk_level = arguments.get("risk_level", "medium")
    paths = context.metadata.get("hybrid_metrics_paths", {})
    if dataset_key not in paths:
        return ToolResult(status=ToolStatus.ERROR, error=f"Unknown hybrid dataset: {dataset_key}")
    path = Path(paths[dataset_key])
    if not path.exists():
        return ToolResult(status=ToolStatus.ERROR, error=f"Hybrid metrics not found: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    modes = metrics.get("modes", {})
    recommended = "coverage_prioritized" if risk_level in {"high", "critical"} else "wis_optimal"
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data={
            "dataset": dataset_key,
            "risk_level": risk_level,
            "recommended_mode": recommended,
            "recommendation_reason": "High-risk tasks prioritize interval coverage; other tasks prioritize WIS.",
            "modes": modes,
            "metrics_path": str(path),
        },
        warnings=["Both modes are model outputs; review coverage and WIS together before decisions."],
    )


def handle_hybrid_benchmark(arguments: dict, context: AgentContext) -> ToolResult:
    from ..benchmark.hybrid import run_hybrid_benchmark

    data_path = arguments.get("data_path") or _default_data_path(context)
    checkpoint_path = arguments.get("checkpoint") or context.metadata.get("default_checkpoint")
    if not checkpoint_path:
        return ToolResult(status=ToolStatus.ERROR, error="No checkpoint path was provided.")
    output_dir = Path(arguments.get("output_dir") or (Path(context.metadata.get("output_dir", "artifacts/agent")) / context.task_id / "hybrid"))
    result = run_hybrid_benchmark(
        data_path,
        checkpoint_path,
        output_dir,
        device_value=arguments.get("device", "auto"),
        baseline_dir=arguments.get("baseline_dir"),
        dual_mode=bool(arguments.get("dual_mode", True)),
        calibration_coverage_weight=float(arguments.get("calibration_coverage_weight", 300.0)),
    )
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data=result,
        data_version=_sha256_file(data_path)[:12],
        artifact_refs=[str(output_dir / "metrics.json"), str(output_dir / "benchmark_report.md")],
        warnings=["Hybrid benchmark outputs are research evidence, not operational authorization."],
    )


def handle_evidence_ingest(arguments: dict, context: AgentContext) -> ToolResult:
    if context.evidence_store is None:
        return ToolResult(status=ToolStatus.ERROR, error="Evidence store is not available.")
    record = EvidenceRecord(
        evidence_id=arguments["evidence_id"],
        source_type=arguments.get("source_type", "document"),
        source_locator=arguments["source_locator"],
        version=arguments.get("version"),
        content_hash=arguments.get("content_hash"),
        data_as_of=arguments.get("data_as_of"),
        license=arguments.get("license"),
        supports=arguments.get("supports", []),
        contradicts=arguments.get("contradicts", []),
        confidence=float(arguments.get("confidence", 0.5)),
        quote=arguments.get("quote", ""),
        metadata=arguments.get("metadata", {}),
    )
    stored = context.evidence_store.add(record)
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data=stored.to_dict() if hasattr(stored, "to_dict") else stored,
        evidence_ids=[record.evidence_id],
    )


def handle_incremental_sync(arguments: dict, context: AgentContext) -> ToolResult:
    parameters = dict(arguments.get("parameters", {}))
    if arguments.get("since"):
        parameters["since"] = arguments["since"]
    if arguments.get("overlap_days") is not None:
        parameters["overlap_days"] = int(arguments["overlap_days"])
    return handle_data_sync(
        {
            "source": arguments.get("source", "owid"),
            "data_path": arguments.get("data_path"),
            "force": bool(arguments.get("force", False)),
            "parameters": parameters,
        },
        context,
    )


def handle_approval_create(arguments: dict, context: AgentContext) -> ToolResult:
    store = context.metadata.get("approval_store")
    if store is None:
        return ToolResult(status=ToolStatus.ERROR, error="Approval store is not available.")
    request = store.create_request(
        title=arguments["title"],
        domain=arguments.get("domain", context.domain.value),
        risk_level=arguments.get("risk_level", "high"),
        required_roles=arguments.get("required_roles", ["domain_lead", "biosafety", "legal"]),
        payload=arguments.get("payload", {}),
        task_id=context.task_id,
    )
    return ToolResult(status=ToolStatus.SUCCESS, data=request, warnings=["Approval request created; no operational action was executed."])


def handle_approval_list(arguments: dict, context: AgentContext) -> ToolResult:
    store = context.metadata.get("approval_store")
    if store is None:
        return ToolResult(status=ToolStatus.ERROR, error="Approval store is not available.")
    return ToolResult(status=ToolStatus.SUCCESS, data={"requests": store.list_requests(arguments.get("status"), arguments.get("domain"))})


def handle_approval_decide(arguments: dict, context: AgentContext) -> ToolResult:
    store = context.metadata.get("approval_store")
    if store is None:
        return ToolResult(status=ToolStatus.ERROR, error="Approval store is not available.")
    request = store.decide(
        request_id=arguments["request_id"],
        role=arguments["role"],
        reviewer=arguments["reviewer"],
        decision=arguments["decision"],
        comment=arguments.get("comment", ""),
    )
    return ToolResult(status=ToolStatus.SUCCESS, data=request, warnings=["Approval state updated; this does not execute the proposed action."])


def handle_human_countermeasures(arguments: dict, context: AgentContext) -> ToolResult:
    engine = context.metadata.get("human_bio_engine")
    if engine is None:
        return ToolResult(status=ToolStatus.ERROR, error="Human bio-countermeasure engine is not available.")
    options = engine.options(arguments.get("pathogen_group", "respiratory_virus"), arguments.get("category", "all"))
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data={"options": [option.to_dict() for option in options]},
        warnings=["High-level evidence cards only; no dosing, manufacturing, or administration protocol is provided."],
    )


def handle_natural_enemies(arguments: dict, context: AgentContext) -> ToolResult:
    engine = context.metadata.get("natural_enemy_engine")
    if engine is None:
        return ToolResult(status=ToolStatus.ERROR, error="Natural-enemy engine is not available.")
    options = engine.options(arguments.get("target_group", "insect"), arguments.get("crop", "general"))
    return ToolResult(
        status=ToolStatus.SUCCESS,
        data={"options": [option.to_dict() for option in options]},
        warnings=["High-level biocontrol cards only; no release, propagation, formulation, or application protocol is provided."],
    )


def build_default_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            "data.status",
            "Report local or connector data freshness, version, and quality.",
            {"type": "object", "properties": {"source": {"type": "string"}, "data_path": {"type": ["string", "null"]}}, "additionalProperties": True},
            {"type": "object"},
            handle_data_status,
            risk_level=RiskLevel.LOW,
            side_effect=SideEffect.READ,
            tags=("data",),
        ),
        ToolSpec(
            "data.sync",
            "Synchronize a whitelisted data connector and record provenance.",
            {"type": "object", "properties": {"source": {"type": "string"}, "data_path": {"type": ["string", "null"]}, "force": {"type": "boolean"}, "parameters": {"type": "object"}}, "additionalProperties": True},
            {"type": "object"},
            handle_data_sync,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.NETWORK,
            required_permission="data:sync",
            timeout_seconds=120,
            retries=1,
            tags=("data",),
        ),
        ToolSpec(
            "data.incremental_sync",
            "Synchronize new data using a cursor or overlap window and record provenance.",
            {"type": "object", "properties": {"source": {"type": "string"}, "data_path": {"type": ["string", "null"]}, "since": {"type": ["string", "null"]}, "overlap_days": {"type": "integer", "minimum": 0}, "force": {"type": "boolean"}, "parameters": {"type": "object"}}, "additionalProperties": True},
            {"type": "object"},
            handle_incremental_sync,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.NETWORK,
            required_permission="data:sync",
            timeout_seconds=120,
            retries=1,
            tags=("data", "incremental"),
        ),
        ToolSpec(
            "evidence.ingest",
            "Add a structured, versioned evidence record with source and hash.",
            {"type": "object", "properties": {"evidence_id": {"type": "string"}, "source_type": {"type": "string"}, "source_locator": {"type": "string"}, "version": {"type": ["string", "null"]}, "content_hash": {"type": ["string", "null"]}, "data_as_of": {"type": ["string", "null"]}, "license": {"type": ["string", "null"]}, "supports": {"type": "array", "items": {"type": "string"}}, "contradicts": {"type": "array", "items": {"type": "string"}}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "quote": {"type": "string"}, "metadata": {"type": "object"}}, "required": ["evidence_id", "source_locator"]},
            {"type": "object"},
            handle_evidence_ingest,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.WRITE,
            required_permission="evidence:write",
            tags=("evidence", "write"),
        ),
        ToolSpec(
            "evidence.search",
            "Search versioned evidence records.",
            {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 50}}, "required": ["query"]},
            {"type": "object"},
            handle_evidence_search,
            risk_level=RiskLevel.LOW,
            side_effect=SideEffect.READ,
            required_permission="evidence:read",
            tags=("evidence",),
        ),
        ToolSpec(
            "epi.forecast",
            "Run spatiotemporal probabilistic forecasting with the selected model.",
            {"type": "object", "properties": {"data_path": {"type": ["string", "null"]}, "sample_index": {"type": "integer", "minimum": 0}}, "additionalProperties": True},
            {"type": "object"},
            handle_forecast,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            required_permission="model:infer",
            timeout_seconds=60,
            tags=("model", "forecast"),
        ),
        ToolSpec(
            "epi.counterfactual",
            "Compare factual and intervention scenarios.",
            {"type": "object", "properties": {"data_path": {"type": ["string", "null"]}, "sample_index": {"type": "integer", "minimum": 0}, "scale": {"type": "number", "minimum": 0, "maximum": 3}}, "additionalProperties": True},
            {"type": "object"},
            handle_counterfactual,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            required_permission="model:infer",
            timeout_seconds=60,
            tags=("model", "scenario"),
        ),
        ToolSpec(
            "epi.explain",
            "Return temporal/spatial attribution, Rt, and intervention sensitivity.",
            {"type": "object", "properties": {"data_path": {"type": ["string", "null"]}, "sample_index": {"type": "integer", "minimum": 0}}, "additionalProperties": True},
            {"type": "object"},
            handle_explain,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            required_permission="model:infer",
            timeout_seconds=60,
            tags=("model", "explain"),
        ),
        ToolSpec(
            "epi.optimize",
            "Enumerate budget-feasible intervention scenarios and return a Pareto frontier.",
            {"type": "object", "properties": {"data_path": {"type": ["string", "null"]}, "sample_index": {"type": "integer", "minimum": 0}, "costs": {"type": "array", "items": {"type": "number", "minimum": 0}}, "budget": {"type": "number", "minimum": 0}, "levels": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}}}, "required": ["costs", "budget"]},
            {"type": "object"},
            handle_optimize,
            risk_level=RiskLevel.HIGH,
            side_effect=SideEffect.APPROVAL,
            required_permission="approve:intervention",
            timeout_seconds=120,
            tags=("model", "scenario", "high_risk"),
        ),
        ToolSpec(
            "epi.hybrid_compare",
            "Return WIS-optimal and coverage-prioritized hybrid modes with a risk-based recommendation.",
            {"type": "object", "properties": {"dataset": {"type": "string", "enum": ["flusight", "delphi_2023", "delphi_2024"]}, "risk_level": {"type": "string", "enum": ["low", "medium", "high", "critical"]}}, "additionalProperties": False},
            {"type": "object"},
            handle_hybrid_compare,
            risk_level=RiskLevel.LOW,
            side_effect=SideEffect.READ,
            tags=("model", "hybrid", "decision_support"),
        ),
        ToolSpec(
            "epi.hybrid_benchmark",
            "Run the dual-mode distributional persistence hybrid benchmark and export auditable artifacts.",
            {"type": "object", "properties": {"data_path": {"type": ["string", "null"]}, "checkpoint": {"type": ["string", "null"]}, "output_dir": {"type": ["string", "null"]}, "baseline_dir": {"type": ["string", "null"]}, "device": {"type": "string"}, "dual_mode": {"type": "boolean"}, "calibration_coverage_weight": {"type": "number", "minimum": 0}}, "additionalProperties": True},
            {"type": "object"},
            handle_hybrid_benchmark,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.WRITE,
            required_permission="model:evaluate",
            timeout_seconds=600,
            tags=("model", "hybrid", "evaluation"),
        ),
        ToolSpec(
            "evaluation.backtest",
            "Run a time-aware holdout backtest for the selected model.",
            {"type": "object", "properties": {"data_path": {"type": ["string", "null"]}}, "additionalProperties": True},
            {"type": "object"},
            handle_backtest,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.WRITE,
            required_permission="model:evaluate",
            timeout_seconds=300,
            tags=("evaluation",),
        ),
        ToolSpec(
            "bio.options",
            "Return evidence-aware biological and ecological control option cards.",
            {"type": "object", "properties": {"domain": {"type": "string", "enum": ["human", "animal", "plant", "general"]}, "pest_or_vector": {"type": "string"}}, "required": ["domain"]},
            {"type": "object"},
            handle_bio_options,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            tags=("governance", "bio"),
        ),
        ToolSpec(
            "bio.human_countermeasures",
            "Return high-level vaccine, antibody, antiviral, and supportive-care evidence cards.",
            {"type": "object", "properties": {"pathogen_group": {"type": "string"}, "category": {"type": "string", "enum": ["all", "vaccine", "antibody", "antiviral", "supportive_care"]}}, "additionalProperties": False},
            {"type": "object"},
            handle_human_countermeasures,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            tags=("governance", "bio", "human"),
        ),
        ToolSpec(
            "bio.natural_enemies",
            "Return high-level predator, parasitoid, microbial, and ecological biocontrol cards.",
            {"type": "object", "properties": {"target_group": {"type": "string"}, "crop": {"type": "string"}}, "additionalProperties": False},
            {"type": "object"},
            handle_natural_enemies,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            tags=("governance", "bio", "plant"),
        ),
        ToolSpec(
            "governance.compose",
            "Compose an auditable governance report from evidence and model outputs.",
            {"type": "object", "properties": {"text": {"type": "string"}, "domain": {"type": "string"}, "intent": {"type": "string"}}, "required": ["text"]},
            {"type": "object"},
            handle_governance_compose,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.READ,
            tags=("governance",),
        ),
        ToolSpec(
            "governance.approval_create",
            "Create a human approval request without executing the proposed action.",
            {"type": "object", "properties": {"title": {"type": "string"}, "domain": {"type": "string"}, "risk_level": {"type": "string", "enum": ["low", "medium", "high", "critical"]}, "required_roles": {"type": "array", "items": {"type": "string"}}, "payload": {"type": "object"}}, "required": ["title"]},
            {"type": "object"},
            handle_approval_create,
            risk_level=RiskLevel.MEDIUM,
            side_effect=SideEffect.WRITE,
            tags=("governance", "approval"),
        ),
        ToolSpec(
            "governance.approval_list",
            "List governance approval requests and their current status.",
            {"type": "object", "properties": {"status": {"type": ["string", "null"]}, "domain": {"type": ["string", "null"]}}, "additionalProperties": False},
            {"type": "object"},
            handle_approval_list,
            risk_level=RiskLevel.LOW,
            side_effect=SideEffect.READ,
            tags=("governance", "approval"),
        ),
        ToolSpec(
            "governance.approval_decide",
            "Record a human approval or rejection for a required role.",
            {"type": "object", "properties": {"request_id": {"type": "string"}, "role": {"type": "string"}, "reviewer": {"type": "string"}, "decision": {"type": "string", "enum": ["approve", "reject"]}, "comment": {"type": "string"}}, "required": ["request_id", "role", "reviewer", "decision"]},
            {"type": "object"},
            handle_approval_decide,
            risk_level=RiskLevel.HIGH,
            side_effect=SideEffect.APPROVAL,
            required_permission="approve:governance",
            tags=("governance", "approval", "high_risk"),
        ),
        ToolSpec(
            "risk.assess",
            "Check whether a request is within the decision-support safety boundary.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            {"type": "object"},
            handle_risk_assess,
            risk_level=RiskLevel.LOW,
            side_effect=SideEffect.READ,
            tags=("safety",),
        ),
    ]
