"""Local-first public-health agent runtime."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import yaml

from .planning import build_plan, classify_task, extract_region
from .registry import ToolRegistry
from .schemas import AgentContext, Domain, Intent, TaskRequest, ToolResult, ToolStatus
from .tools import build_default_tools


class EpiMechAgent:
    def __init__(
        self,
        config_path: str | Path = "configs/agent.yaml",
        permissions: list[str] | None = None,
        device: str | None = None,
        output_dir: str | Path = "artifacts/agent",
    ):
        self.config_path = Path(config_path)
        with open(self.config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        agent_config = self.config.get("agent", {})
        self.permissions = set(permissions or agent_config.get("permissions", []))
        self.permissions.update({"evidence:read", "model:infer"})
        self.device = device or self.config.get("model", {}).get("device", "cpu")
        self.hybrid_metrics_paths = self.config.get("hybrid", {}).get("metrics_paths", {})
        self.default_checkpoint = self.config.get("hybrid", {}).get(
            "default_checkpoint",
            self.config.get("model", {}).get("checkpoint", "artifacts/checkpoints/best.pt"),
        )

        from .memory import MemoryStore

        self.memory = MemoryStore(agent_config.get("db_path", str(self.output_dir / "memory.sqlite")))

        from .approvals import ApprovalStore

        self.approval_store = ApprovalStore(agent_config.get("db_path", str(self.output_dir / "memory.sqlite")))

        from .evidence import EvidenceStore

        try:
            self.evidence_store = EvidenceStore(agent_config.get("db_path", str(self.output_dir / "memory.sqlite")))
        except TypeError:
            self.evidence_store = EvidenceStore()

        from .connectors import ConnectorRegistry

        self.connector_registry = ConnectorRegistry(agent_config.get("cache_dir", str(self.output_dir / "cache")))
        if hasattr(self.connector_registry, "register_defaults"):
            self.connector_registry.register_defaults()

        self.model_service = None
        checkpoint = self.config.get("model", {}).get("checkpoint", "artifacts/checkpoints/best.pt")
        if Path(checkpoint).exists():
            from ..api import ModelService

            try:
                self.model_service = ModelService(checkpoint, self.device, trusted=bool(self.config.get("model", {}).get("trusted", False)))
            except TypeError:
                self.model_service = ModelService(checkpoint, self.device)
            self._register_loaded_model(checkpoint)

        from .governance import GovernanceEngine, SafetyGate

        knowledge_path = self.config.get("governance", {}).get("knowledge_path", "src/epifoundation/agent/knowledge/governance_options.yaml")
        self.governance_engine = GovernanceEngine(knowledge_path)
        self.safety_gate = SafetyGate()

        from .bio import BioControlEngine

        self.bio_engine = BioControlEngine(knowledge_path)

        from .human_bio import HumanBioCountermeasureEngine
        from .natural_enemies import NaturalEnemyEngine

        self.human_bio_engine = HumanBioCountermeasureEngine()
        self.natural_enemy_engine = NaturalEnemyEngine()
        self.registry = ToolRegistry()
        for spec in build_default_tools():
            self.registry.register(spec)

        from .llm import LLMAdapter, LLMConfig

        llm_values = self.config.get("llm", {})
        self.llm = LLMAdapter(
            LLMConfig(
                enabled=bool(llm_values.get("enabled", False)),
                base_url=llm_values.get("base_url", "http://127.0.0.1:11434/v1"),
                model=llm_values.get("model", "qwen2.5:7b-instruct"),
                api_key_env=llm_values.get("api_key_env"),
                timeout_seconds=float(llm_values.get("timeout_seconds", 30)),
                temperature=float(llm_values.get("temperature", 0.2)),
            )
        )
        self._seed_evidence()

    def _register_loaded_model(self, checkpoint: str) -> None:
        metadata = getattr(self.model_service, "metadata", {})
        metrics = {}
        metrics_path = Path("artifacts/metrics/metrics.json")
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8")).get("model", {})
            except Exception:
                metrics = {}
        self.memory.register_model(
            model_id=str(metadata.get("model_id", "epimech-fm")),
            version=str(metadata.get("model_version", "0.1.0")),
            checkpoint=str(checkpoint),
            schema_id=str(metadata.get("schema_id", "epimech-tensor-v1")),
            target_unit=str(metadata.get("target_unit", "observed_burden_per_10000")),
            data_version=metadata.get("data_hash"),
            status="candidate",
            metrics=metrics,
        )

    def _seed_evidence(self) -> None:
        try:
            existing = self.evidence_store.search("EpiMech", limit=1)
            if existing:
                return
        except Exception:
            pass
        from .schemas import EvidenceRecord

        candidates = [
            ("MODEL_CARD.md", "model_card", 0.85, "Model scope, metrics, limitations, and approval boundaries."),
            ("RESEARCH.md", "research", 0.80, "Verified Hugging Face, GitHub, and Nature/Science research landscape."),
            ("artifacts/metrics/metrics.json", "metric", 0.75, "Synthetic benchmark metrics and baseline comparison."),
            ("artifacts/report.md", "report", 0.75, "Training and verification report."),
        ]
        for locator, source_type, confidence, quote in candidates:
            path = Path(locator)
            if not path.exists():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            record = EvidenceRecord(
                evidence_id=f"doc:{path.stem}:{digest[:12]}",
                source_type=source_type,
                source_locator=str(path),
                version=digest[:12],
                content_hash=digest,
                license="project",
                confidence=confidence,
                quote=quote,
            )
            self.evidence_store.add(record)

    def run(self, task: str | TaskRequest, **overrides) -> dict:
        request = task if isinstance(task, TaskRequest) else TaskRequest(text=task)
        if overrides:
            values = asdict(request)
            values.update(overrides)
            request = TaskRequest(**values)
        domain, intent = classify_task(request.text, request.domain, request.intent)
        if request.region is None:
            request.region = extract_region(request.text)
        request.domain = domain
        request.intent = intent
        task_id = uuid.uuid4().hex
        context = AgentContext(
            task_id=task_id,
            domain=domain,
            permissions=set(self.permissions),
            memory=self.memory,
            evidence_store=self.evidence_store,
            connector_registry=self.connector_registry,
            model_service=self.model_service,
            metadata={
                "task_text": request.text,
                "default_data_path": request.data_path or self.config.get("data", {}).get("default_path"),
                "output_dir": str(self.output_dir),
                "governance_engine": self.governance_engine,
                "bio_engine": self.bio_engine,
                "human_bio_engine": self.human_bio_engine,
                "natural_enemy_engine": self.natural_enemy_engine,
                "safety_gate": self.safety_gate,
                "approval_store": self.approval_store,
                "results": {},
                "hybrid_metrics_paths": self.hybrid_metrics_paths,
                "default_checkpoint": self.default_checkpoint,
                "conformal_q": float(getattr(self.model_service, "conformal_q", 0.0)) if self.model_service else 0.0,
            },
        )
        try:
            self.memory.create_task(task_id=task_id, text=request.text, domain=domain.value, intent=intent.value)
        except Exception:
            pass

        allowed, reason = self.safety_gate.check_input(request.text)
        if not allowed:
            result = {
                "task_id": task_id,
                "status": "rejected",
                "domain": domain.value,
                "intent": intent.value,
                "reason": reason,
                "safety_status": "rejected_by_policy",
            }
            self._complete(task_id, "rejected", result)
            return result

        plan = build_plan(request)
        approvals: list[dict] = []
        warnings: list[str] = []
        for step in plan.steps:
            missing = [dependency for dependency in step.depends_on if dependency not in context.metadata["results"]]
            if missing:
                warnings.append(f"Skipped {step.step_id}; missing dependencies: {missing}")
                continue
            result = self.registry.execute(step.tool_name, step.arguments, context)
            context.metadata["results"][step.step_id] = result
            try:
                self.memory.record_step(task_id=task_id, step_id=step.step_id, tool_name=step.tool_name, status=result.status.value, result=result.to_dict())
            except Exception:
                pass
            if result.status == ToolStatus.NEEDS_APPROVAL:
                approvals.append({"step_id": step.step_id, "tool": step.tool_name, "reason": result.error})
            elif result.status in {ToolStatus.ERROR, ToolStatus.REJECTED}:
                warnings.append(f"{step.step_id}: {result.error}")
            warnings.extend(result.warnings)
            if result.data_version and hasattr(self.memory, "register_data_version"):
                try:
                    self.memory.register_data_version(source=step.tool_name, version=result.data_version, task_id=task_id)
                except Exception:
                    pass

        governance = context.metadata["results"].get("governance")
        if governance is not None and governance.status == ToolStatus.SUCCESS:
            report = governance.data
        else:
            report = self.governance_engine.compose(
                request.text,
                evidence_ids=context.metadata["results"].get("evidence", ToolResult(ToolStatus.SUCCESS)).evidence_ids,
                predictions=context.metadata["results"].get("forecast", ToolResult(ToolStatus.SUCCESS)).data or None,
                data_quality=context.metadata["results"].get("data_status", ToolResult(ToolStatus.SUCCESS)).data or None,
                context=context.metadata,
            ).to_dict()
            report["warnings"].extend(warnings)

        governance_approvals = self.approval_store.create_requests_from_report(
            report,
            task_id=task_id,
            domain=domain.value,
            risk_level=request.metadata.get("risk_level", "high"),
        )
        if governance_approvals:
            report.setdefault("approval_requirements", []).append(
                "High-risk governance options were submitted to the human approval workflow; no action is authorized by this report."
            )

        narrative = None
        if self.llm.available:
            try:
                narrative = self.llm.narrate(report)
            except Exception as exc:
                warnings.append(f"LLM narration unavailable: {exc}")

        needs_approval = bool(approvals or governance_approvals)
        result = {
            "task_id": task_id,
            "status": "completed_with_approvals" if needs_approval else "completed",
            "domain": domain.value,
            "intent": intent.value,
            "plan": {
                "objective": plan.objective,
                "steps": [asdict(step) for step in plan.steps],
                "stop_conditions": plan.stop_conditions,
            },
            "report": report,
            "narrative": narrative,
            "approvals": approvals,
            "governance_approvals": governance_approvals,
            "approval_summary": {
                "total": len(governance_approvals),
                "pending": sum(1 for item in governance_approvals if item["status"] == "pending"),
                "approved": sum(1 for item in governance_approvals if item["status"] == "approved"),
                "rejected": sum(1 for item in governance_approvals if item["status"] == "rejected"),
            },
            "warnings": warnings,
            "tool_results": {name: value.to_dict() for name, value in context.metadata["results"].items()},
        }
        self._complete(task_id, result["status"], result)
        return result

    def list_tools(self) -> list[dict]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.input_schema,
                "output_schema": spec.output_schema,
                "risk_level": spec.risk_level.value,
                "side_effect": spec.side_effect.value,
                "required_permission": spec.required_permission,
                "tags": list(spec.tags),
            }
            for spec in self.registry.list()
        ]

    def call_tool(self, name: str, arguments: dict, task_text: str | None = None, data_path: str | None = None) -> dict:
        task_id = uuid.uuid4().hex
        context = AgentContext(
            task_id=task_id,
            permissions=set(self.permissions),
            memory=self.memory,
            evidence_store=self.evidence_store,
            connector_registry=self.connector_registry,
            model_service=self.model_service,
            metadata={
                "task_text": task_text or f"Direct tool call: {name}",
                "default_data_path": data_path or self.config.get("data", {}).get("default_path"),
                "output_dir": str(self.output_dir),
                "governance_engine": self.governance_engine,
                "bio_engine": self.bio_engine,
                "human_bio_engine": self.human_bio_engine,
                "natural_enemy_engine": self.natural_enemy_engine,
                "safety_gate": self.safety_gate,
                "approval_store": self.approval_store,
                "results": {},
                "hybrid_metrics_paths": self.hybrid_metrics_paths,
                "default_checkpoint": self.default_checkpoint,
                "conformal_q": float(getattr(self.model_service, "conformal_q", 0.0)) if self.model_service else 0.0,
            },
        )
        try:
            self.memory.create_task(task_id=task_id, text=context.metadata["task_text"], domain="general", intent="tool_call")
        except Exception:
            pass
        result = self.registry.execute(name, arguments, context)
        try:
            self.memory.record_step(task_id=task_id, step_id="direct_call", tool_name=name, status=result.status.value, result=result.to_dict())
            self.memory.complete_task(task_id=task_id, status=result.status.value, result=result.to_dict())
        except Exception:
            pass
        return result.to_dict()

    def _complete(self, task_id: str, status: str, result: dict) -> None:
        try:
            self.memory.complete_task(task_id=task_id, status=status, result=result)
        except Exception:
            pass
        path = self.output_dir / f"{task_id}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    def sync_data(self, source: str = "owid", **kwargs) -> dict:
        task_id = uuid.uuid4().hex
        try:
            self.memory.create_task(task_id=task_id, text=f"Data sync: {source}", domain="general", intent="data_sync")
        except Exception:
            pass
        context = AgentContext(
            task_id=task_id,
            permissions=set(self.permissions),
            memory=self.memory,
            evidence_store=self.evidence_store,
            connector_registry=self.connector_registry,
            metadata={"output_dir": str(self.output_dir), "approval_store": self.approval_store},
        )
        result = self.registry.execute("data.sync", {"source": source, **kwargs}, context)
        if result.status == ToolStatus.SUCCESS and result.data_version and hasattr(self.memory, "list_models"):
            for model in self.memory.list_models():
                self.memory.register_model(
                    model_id=model["model_id"],
                    version=model["version"],
                    checkpoint=model["checkpoint"],
                    schema_id=model["schema_id"],
                    target_unit=model["target_unit"],
                    data_version=result.data_version,
                    status="needs_evaluation",
                    metrics=model.get("metrics", {}),
                )
        try:
            self.memory.complete_task(task_id=task_id, status=result.status.value, result=result.to_dict())
        except Exception:
            pass
        return result.to_dict()

    def reliability_status(self) -> dict:
        reliability = self.config.get("reliability", {})
        models = self.memory.list_models() if hasattr(self.memory, "list_models") else []
        assessments = []
        for model in models:
            metrics = model.get("metrics", {}) if isinstance(model, dict) else getattr(model, "metrics", {})
            wape = metrics.get("wape")
            coverage = metrics.get("interval_coverage")
            passed = (wape is None or wape <= float(reliability.get("min_backtest_wape", 0.35))) and (
                coverage is None or coverage >= float(reliability.get("min_interval_coverage", 0.85))
            )
            assessments.append({"model": model, "passed_gates": passed, "auto_promote": bool(reliability.get("auto_promote", False))})
        return {"models": assessments, "auto_promote": bool(reliability.get("auto_promote", False)), "note": "Promotion always requires human approval in v0.2."}

    def record_feedback(self, task_id: str, rating: int, comment: str = "") -> None:
        self.memory.add_feedback(task_id=task_id, rating=int(rating), comment=comment)

    def close(self) -> None:
        if hasattr(self.memory, "close"):
            self.memory.close()
        if hasattr(self.approval_store, "close"):
            self.approval_store.close()
