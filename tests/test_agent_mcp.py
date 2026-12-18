import asyncio

from epifoundation.agent import EpiMechAgent
from epifoundation.agent.mcp_server import create_mcp_server


def test_agent_catalog_and_hybrid_risk_routing():
    agent = EpiMechAgent("configs/agent.yaml", device="cpu")
    tools = {item["name"]: item for item in agent.list_tools()}
    assert "epi.hybrid_compare" in tools
    assert "epi.hybrid_benchmark" in tools
    result = agent.call_tool("epi.hybrid_compare", {"dataset": "delphi_2024", "risk_level": "high"})
    assert result["status"] == "success"
    assert result["data"]["recommended_mode"] == "coverage_prioritized"
    assert "wis_optimal" in result["data"]["modes"]
    agent.close()


def test_mcp_server_exposes_agent_tools():
    server = create_mcp_server("configs/agent.yaml", device="cpu")
    tools = asyncio.run(server.list_tools())
    names = {tool.name for tool in tools}
    assert "epimech_run_task" in names
    assert "epimech_call_tool" in names
    assert "epimech_hybrid_compare" in names
    status = asyncio.run(server.call_tool("epimech_status", {}))
    assert status is not None
