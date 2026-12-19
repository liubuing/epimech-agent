from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from epifoundation.api import create_app


@pytest.mark.skipif(not Path("artifacts/checkpoints/best.pt").exists(), reason="train the demo checkpoint first")
def test_agent_api_route_returns_auditable_report():
    with TestClient(create_app("artifacts/checkpoints/best.pt", device="cpu")) as client:
        response = client.post(
            "/agent/run",
            json={
                "task": "新型呼吸道病毒暴发，请给出治理方案",
                "domain": "human",
                "intent": "governance",
                "data_path": "artifacts/demo_data.npz",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "completed_with_approvals"
        assert payload["governance_approvals"]
        assert payload["report"]["safety_status"] == "advisory_only"
        assert payload["report"]["options"]
        assert payload["report"]["evidence_ids"]
        assert payload["report"]["approval_requirements"]
