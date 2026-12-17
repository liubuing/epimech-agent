from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from epifoundation.api import create_app


@pytest.mark.skipif(not Path("artifacts/checkpoints/best.pt").exists(), reason="train the demo checkpoint first")
def test_api_smoke():
    with np.load("artifacts/demo_data.npz", allow_pickle=True) as arrays:
        payload = {
            "history": arrays["history"][0].tolist(),
            "future_interventions": arrays["future_interventions"][0].tolist(),
            "static": arrays["static"].tolist(),
            "adjacency": arrays["adjacency"].tolist(),
            "domains": arrays["domains"].tolist(),
        }
        counterfactual = arrays["counterfactual_interventions"][0].tolist()

    with TestClient(create_app("artifacts/checkpoints/best.pt", device="cpu")) as client:
        assert client.get("/health").json()["status"] == "ok"
        demo = client.get("/demo").json()
        assert len(demo["median"]) == 8
        assert len(demo["intervention_effects"]) == 6

        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert len(response.json()["median"]) == 8

        response = client.post("/counterfactual", json={**payload, "counterfactual_interventions": counterfactual})
        assert response.status_code == 200
        assert "factual" in response.json() and "counterfactual" in response.json()

        response = client.post("/explain", json=payload)
        assert response.status_code == 200
        assert "leave_one_out_effects" in response.json()

        response = client.post("/optimize", json={**payload, "costs": [1, 2, 1, 3, 2, 1], "budget": 4})
        assert response.status_code == 200
        assert isinstance(response.json()["pareto_frontier"], list)
