"""MCP server exposing EpiMech-Agent tools and task execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .core import EpiMechAgent
from .schemas import Domain, Intent, TaskRequest


def create_mcp_server(
    config_path: str | Path = "configs/agent.yaml",
    device: str | None = None,
    permissions: list[str] | None = None,
) -> FastMCP:
    agent = EpiMechAgent(config_path, permissions=permissions, device=device)
    server = FastMCP(
        name="EpiMech-Agent",
        instructions=(
            "EpiMech-Agent provides auditable public-health decision support. "
            "Use epimech_list_tools to discover capabilities, epimech_call_tool for direct tool calls, "
            "and epimech_run_task for governed multi-step tasks. High-risk interventions require explicit permission."
        ),
    )

    @server.tool(name="epimech_status", description="Return agent status and available tool count.")
    def epimech_status() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "EpiMech-Agent",
            "version": "0.3.0",
            "tool_count": len(agent.list_tools()),
            "permissions": sorted(agent.permissions),
            "device": str(agent.device),
        }

    @server.tool(name="epimech_list_tools", description="List the agent's own tools, schemas, permissions, and risk levels.")
    def epimech_list_tools() -> list[dict[str, Any]]:
        return agent.list_tools()

    @server.tool(name="epimech_call_tool", description="Call a whitelisted EpiMech-Agent tool with JSON arguments.")
    def epimech_call_tool(name: str, arguments: dict[str, Any], task_text: str | None = None, data_path: str | None = None) -> dict[str, Any]:
        return agent.call_tool(name, arguments, task_text=task_text, data_path=data_path)

    @server.tool(name="epimech_run_task", description="Run a governed multi-domain public-health agent task.")
    def epimech_run_task(
        task: str,
        domain: str = "general",
        intent: str = "general",
        data_path: str | None = None,
        region: str | None = None,
        risk_level: str = "medium",
        hybrid_dataset: str = "flusight",
    ) -> dict[str, Any]:
        request = TaskRequest(
            text=task,
            domain=Domain(domain),
            intent=Intent(intent),
            data_path=data_path,
            region=region,
            metadata={"risk_level": risk_level, "hybrid_dataset": hybrid_dataset},
        )
        return agent.run(request)

    @server.tool(name="epimech_hybrid_compare", description="Return WIS-optimal and coverage-prioritized hybrid modes.")
    def epimech_hybrid_compare(dataset: str = "flusight", risk_level: str = "medium") -> dict[str, Any]:
        return agent.call_tool("epi.hybrid_compare", {"dataset": dataset, "risk_level": risk_level})

    @server.tool(name="epimech_data_status", description="Inspect local or connector data freshness and provenance.")
    def epimech_data_status(source: str = "local", data_path: str | None = None) -> dict[str, Any]:
        return agent.call_tool("data.status", {"source": source, "data_path": data_path})

    @server.tool(name="epimech_evidence_search", description="Search versioned evidence records.")
    def epimech_evidence_search(query: str, limit: int = 8) -> dict[str, Any]:
        return agent.call_tool("evidence.search", {"query": query, "limit": limit})

    @server.tool(name="epimech_forecast", description="Run the selected spatiotemporal epidemic forecast model.")
    def epimech_forecast(data_path: str | None = None, sample_index: int = 0) -> dict[str, Any]:
        return agent.call_tool("epi.forecast", {"data_path": data_path, "sample_index": sample_index})

    @server.tool(name="epimech_data_sync", description="Synchronize a whitelisted data source with provenance.")
    def epimech_data_sync(source: str = "local", data_path: str | None = None, since: str | None = None, overlap_days: int = 7) -> dict[str, Any]:
        return agent.call_tool("data.incremental_sync", {"source": source, "data_path": data_path, "since": since, "overlap_days": overlap_days})

    @server.tool(name="epimech_evidence_ingest", description="Add a structured evidence record with source, version, and hash.")
    def epimech_evidence_ingest(evidence_id: str, source_locator: str, source_type: str = "document", quote: str = "", confidence: float = 0.5) -> dict[str, Any]:
        return agent.call_tool("evidence.ingest", {"evidence_id": evidence_id, "source_locator": source_locator, "source_type": source_type, "quote": quote, "confidence": confidence})

    @server.tool(name="epimech_human_countermeasures", description="Return high-level human vaccine, antibody, and antiviral evidence cards.")
    def epimech_human_countermeasures(pathogen_group: str = "respiratory_virus", category: str = "all") -> dict[str, Any]:
        return agent.call_tool("bio.human_countermeasures", {"pathogen_group": pathogen_group, "category": category})

    @server.tool(name="epimech_natural_enemies", description="Return high-level natural-enemy and microbial biocontrol cards.")
    def epimech_natural_enemies(target_group: str = "insect", crop: str = "general") -> dict[str, Any]:
        return agent.call_tool("bio.natural_enemies", {"target_group": target_group, "crop": crop})

    @server.tool(name="epimech_approval_create", description="Create a human approval request without executing an action.")
    def epimech_approval_create(title: str, domain: str = "human", risk_level: str = "high", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return agent.call_tool("governance.approval_create", {"title": title, "domain": domain, "risk_level": risk_level, "payload": payload or {}})

    @server.tool(name="epimech_approval_list", description="List governance approval requests.")
    def epimech_approval_list(status: str | None = None, domain: str | None = None) -> dict[str, Any]:
        return agent.call_tool("governance.approval_list", {"status": status, "domain": domain})

    @server.tool(name="epimech_approval_decide", description="Record a human approval or rejection for a required role.")
    def epimech_approval_decide(request_id: str, role: str, reviewer: str, decision: str, comment: str = "") -> dict[str, Any]:
        return agent.call_tool("governance.approval_decide", {"request_id": request_id, "role": role, "reviewer": reviewer, "decision": decision, "comment": comment})

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EpiMech-Agent MCP server")
    parser.add_argument("--config", default="configs/agent.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="stdio")
    parser.add_argument("--permission", action="append", default=[])
    args = parser.parse_args()
    server = create_mcp_server(args.config, device=args.device, permissions=args.permission)
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
