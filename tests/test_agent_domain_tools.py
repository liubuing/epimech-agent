import tempfile
from pathlib import Path

from epifoundation.agent import EpiMechAgent
from epifoundation.agent.approvals import ApprovalStore


def test_approval_workflow_requires_all_roles():
    with tempfile.TemporaryDirectory() as directory:
        store = ApprovalStore(Path(directory) / "approvals.sqlite")
        request = store.create_request(
            title="Review proposed intervention",
            domain="human",
            risk_level="high",
            required_roles=["domain_lead", "biosafety"],
            payload={"option": "test"},
        )
        assert request["status"] == "pending"
        request = store.decide(request["id"], "domain_lead", "reviewer-a", "approve")
        assert request["status"] == "pending"
        request = store.decide(request["id"], "biosafety", "reviewer-b", "approve")
        assert request["status"] == "approved"
        store.close()


def test_agent_domain_tools_and_evidence_ingest():
    agent = EpiMechAgent("configs/agent.yaml", device="cpu", permissions=["evidence:write", "approve:governance"])
    tools = {item["name"] for item in agent.list_tools()}
    assert "bio.human_countermeasures" in tools
    assert "bio.natural_enemies" in tools
    assert "governance.approval_create" in tools

    human = agent.call_tool("bio.human_countermeasures", {"pathogen_group": "respiratory_virus", "category": "all"})
    assert human["status"] == "success"
    assert human["data"]["options"]

    plant = agent.call_tool("bio.natural_enemies", {"target_group": "insect", "crop": "general"})
    assert plant["status"] == "success"
    assert plant["data"]["options"]

    evidence = agent.call_tool(
        "evidence.ingest",
        {
            "evidence_id": "test:domain-tool",
            "source_locator": "unit-test",
            "source_type": "test",
            "quote": "Synthetic test evidence",
            "confidence": 0.5,
        },
    )
    assert evidence["status"] == "success"

    approval = agent.call_tool(
        "governance.approval_create",
        {"title": "Test approval", "domain": "human", "risk_level": "high", "required_roles": ["domain_lead"]},
    )
    assert approval["status"] == "success"
    request_id = approval["data"]["id"]
    decided = agent.call_tool(
        "governance.approval_decide",
        {"request_id": request_id, "role": "domain_lead", "reviewer": "tester", "decision": "approve"},
    )
    assert decided["data"]["status"] == "approved"
    agent.close()
