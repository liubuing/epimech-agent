from pathlib import Path

import yaml

from epifoundation.agent import Domain, EpiMechAgent, Intent, TaskRequest
from epifoundation.agent.approvals import ApprovalStore


def test_report_creates_role_specific_approval_requests(tmp_path):
    store = ApprovalStore(tmp_path / "approvals.sqlite")
    report = {
        "safety_status": "advisory_only",
        "summary": "test report",
        "evidence_ids": ["e1"],
        "warnings": ["advisory"],
        "options": [
            {"option_id": "test.high", "title": "High risk option", "approval_required": True},
            {"option_id": "test.low", "title": "Low risk option", "approval_required": False},
        ],
    }
    requests = store.create_requests_from_report(report, task_id="t1", domain="human", risk_level="high")
    assert len(requests) == 1
    assert requests[0]["status"] == "pending"
    assert "domain_lead" in requests[0]["required_roles"]
    store.close()


def test_agent_run_attaches_governance_approval_workflow(tmp_path):
    config = yaml.safe_load(Path("configs/agent.yaml").read_text(encoding="utf-8"))
    config["agent"]["db_path"] = str(tmp_path / "memory.sqlite")
    config["agent"]["cache_dir"] = str(tmp_path / "cache")
    config_path = tmp_path / "agent.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")

    agent = EpiMechAgent(config_path, device="cpu", output_dir=tmp_path / "output")
    result = agent.run(
        TaskRequest(
            text="新型呼吸道病毒暴发，请给出治理方案",
            domain=Domain.HUMAN,
            intent=Intent.GOVERNANCE,
            data_path="artifacts/demo_data.npz",
            metadata={"risk_level": "high", "hybrid_dataset": "flusight"},
        )
    )
    assert result["status"] == "completed_with_approvals"
    assert result["governance_approvals"]
    assert result["approval_summary"]["pending"] == len(result["governance_approvals"])

    request = result["governance_approvals"][0]
    for role in request["required_roles"]:
        request = agent.approval_store.decide(request["id"], role, f"reviewer-{role}", "approve", "reviewed")
    assert request["status"] == "approved"
    agent.close()
