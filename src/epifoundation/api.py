"""FastAPI service for EpiMech-FM."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StrictInt

from .data.io import Normalizer, load_arrays, load_checkpoint
from .intervention import leave_one_out_effects, optimize_interventions, summarize_attention
from .models import EpiMechConfig, EpiMechFoundation


class PredictRequest(BaseModel):
    history: list[list[list[float]]] = Field(..., description="[time, regions, features]")
    future_interventions: list[list[list[float]]] = Field(..., description="[horizon, regions, controls]")
    static: list[list[float]] = Field(..., description="[regions, static_features]")
    adjacency: list[list[float]] = Field(..., description="[regions, regions]")
    domains: list[StrictInt] = Field(..., description="0=human, 1=animal, 2=plant")


class CounterfactualRequest(PredictRequest):
    counterfactual_interventions: list[list[list[float]]]


class OptimizeRequest(PredictRequest):
    costs: list[float]
    budget: float
    levels: list[float] = Field(default_factory=lambda: [0.0, 1.0])


class AgentRunRequest(BaseModel):
    task: str
    domain: str = "general"
    intent: str = "general"
    data_path: str | None = None
    region: str | None = None


class ModelService:
    def __init__(self, checkpoint_path: str | Path, device: str = "auto", trusted: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.trusted = bool(trusted)
        self._lock = threading.RLock()
        checkpoint = load_checkpoint(checkpoint_path, map_location=self.device, trusted=self.trusted)
        if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint must contain config and model_state_dict.")
        self.config = EpiMechConfig(**checkpoint["config"])
        self.model = EpiMechFoundation(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.normalizer = Normalizer.from_dict(checkpoint["normalizer"])
        self._validate_normalizer()
        self.model.set_target_scaling(self.normalizer.target_mean, self.normalizer.target_std)
        self.model.eval()
        self.metadata = checkpoint.get("metadata", {})
        if not isinstance(self.metadata, dict):
            raise ValueError("Checkpoint metadata must be a mapping.")
        self.conformal_q = float(self.metadata.get("conformal_q", 0.0))
        if not np.isfinite(self.conformal_q) or self.conformal_q < 0:
            raise ValueError("Checkpoint conformal_q must be finite and non-negative.")
        self.checkpoint_path = Path(checkpoint_path)

    @property
    def lock(self) -> threading.RLock:
        """Expose the inference lock for compound operations such as counterfactuals."""

        return self._lock

    def _validate_normalizer(self) -> None:
        feature_mean = np.asarray(self.normalizer.feature_mean)
        feature_std = np.asarray(self.normalizer.feature_std)
        if feature_mean.shape != (self.config.input_dim,) or feature_std.shape != (self.config.input_dim,):
            raise ValueError("Normalizer feature dimensions do not match the model configuration.")
        if not np.isfinite(feature_mean).all() or not np.isfinite(feature_std).all() or np.any(feature_std <= 0):
            raise ValueError("Normalizer feature statistics must be finite with positive standard deviations.")
        if not np.isfinite(self.normalizer.target_mean) or not np.isfinite(self.normalizer.target_std) or self.normalizer.target_std <= 0:
            raise ValueError("Normalizer target statistics must be finite with a positive standard deviation.")

    def _finite_array(self, name: str, values: Any, ndim: int) -> np.ndarray:
        try:
            array = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=422, detail=f"{name} must contain numeric values") from exc
        if array.ndim != ndim:
            raise HTTPException(status_code=422, detail=f"{name} must have {ndim} dimensions")
        if not np.isfinite(array).all():
            raise HTTPException(status_code=422, detail=f"{name} must contain only finite values")
        return array

    def _validate_history(self, values: Any) -> np.ndarray:
        history = self._finite_array("history", values, 3)
        if history.shape[0] < 1 or history.shape[1] < 1:
            raise HTTPException(status_code=422, detail="history time and region dimensions must be positive")
        if history.shape[2] != self.config.input_dim:
            raise HTTPException(status_code=422, detail=f"history feature dimension must be {self.config.input_dim}")
        max_time = 512 * self.config.patch_len
        if history.shape[0] > max_time:
            raise HTTPException(status_code=422, detail=f"history time dimension must not exceed {max_time}")
        if np.any(history[..., 0] < 0):
            raise HTTPException(status_code=422, detail="history observed_burden values must be non-negative")
        return history

    def _validate_static(self, values: Any, regions: int) -> np.ndarray:
        static = self._finite_array("static", values, 2)
        if static.shape != (regions, self.config.static_dim):
            raise HTTPException(status_code=422, detail=f"static must have shape [{regions}, {self.config.static_dim}]")
        if np.any((static < 0) | (static > 1)):
            raise HTTPException(status_code=422, detail="static values must be in [0, 1]")
        return static

    def _validate_adjacency(self, values: Any, regions: int) -> np.ndarray:
        adjacency = self._finite_array("adjacency", values, 2)
        if adjacency.shape != (regions, regions):
            raise HTTPException(status_code=422, detail=f"adjacency must have shape [{regions}, {regions}]")
        if np.any((adjacency < 0) | (adjacency > 1)):
            raise HTTPException(status_code=422, detail="adjacency values must be in [0, 1]")
        if not np.allclose(np.diag(adjacency), 0.0, atol=1e-6):
            raise HTTPException(status_code=422, detail="adjacency diagonal must be zero")
        return adjacency

    def _validate_domains(self, values: Any, regions: int) -> np.ndarray:
        try:
            domains = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="domains must contain integers") from exc
        if domains.ndim != 1 or domains.shape[0] != regions:
            raise HTTPException(status_code=422, detail=f"domains must have shape [{regions}]")
        if not np.issubdtype(domains.dtype, np.integer) or np.issubdtype(domains.dtype, np.bool_):
            raise HTTPException(status_code=422, detail="domains must contain integers")
        if np.any((domains < 0) | (domains > 2)):
            raise HTTPException(status_code=422, detail="domains values must be 0, 1, or 2")
        return domains.astype(np.int64, copy=False)

    def _validate_interventions(self, name: str, values: Any, regions: int) -> np.ndarray:
        interventions = self._finite_array(name, values, 3)
        expected = (self.config.horizon, regions, self.config.n_controls)
        if interventions.shape != expected:
            raise HTTPException(status_code=422, detail=f"{name} must have shape [{expected[0]}, {regions}, {expected[2]}]")
        if np.any((interventions < 0) | (interventions > 1)):
            raise HTTPException(status_code=422, detail=f"{name} values must be in [0, 1]")
        return interventions

    def interventions_tensor(self, name: str, values: Any, regions: int) -> torch.Tensor:
        interventions = self._validate_interventions(name, values, regions)
        return torch.from_numpy(interventions).unsqueeze(0).to(self.device)

    def batch_from_request(self, request: PredictRequest) -> dict[str, torch.Tensor]:
        history = self._validate_history(request.history)
        regions = history.shape[1]
        future_interventions = self._validate_interventions("future_interventions", request.future_interventions, regions)
        static = self._validate_static(request.static, regions)
        adjacency = self._validate_adjacency(request.adjacency, regions)
        domains = self._validate_domains(request.domains, regions)
        normalized_history = self.normalizer.history(history)
        if not np.isfinite(normalized_history).all():
            raise HTTPException(status_code=422, detail="history cannot be normalized to finite values")
        return {
            "history": torch.from_numpy(normalized_history).unsqueeze(0).to(self.device),
            "future_interventions": torch.from_numpy(future_interventions).unsqueeze(0).to(self.device),
            "static": torch.from_numpy(static).unsqueeze(0).to(self.device),
            "adjacency": torch.from_numpy(adjacency).unsqueeze(0).to(self.device),
            "domains": torch.from_numpy(domains).unsqueeze(0).to(self.device),
        }

    def predict(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        # TemporalBlock and GraphAttentionEncoder store last_attention on the
        # module.  Serializing the full forward/extraction sequence prevents one
        # request from overwriting another request's explanation state.
        with self._lock:
            with torch.no_grad():
                output = self.model(batch)
            median = self.normalizer.inverse_target(output["median"])[0].cpu().numpy()
            lower = self.normalizer.inverse_target(output["lower"])[0].cpu().numpy()
            upper = self.normalizer.inverse_target(output["upper"])[0].cpu().numpy()
            lower = np.minimum(lower, median - self.conformal_q)
            upper = np.maximum(upper, median + self.conformal_q)
            return {
                "median": median.tolist(),
                "lower": lower.tolist(),
                "upper": upper.tolist(),
                "rt": output["mechanism"]["rt"][0].cpu().numpy().tolist(),
                "region_names": self.metadata.get("region_names", []),
            }

    def explain(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        with self._lock:
            with torch.no_grad():
                output = self.model(batch)
            summary = summarize_attention(output, batch)
            result = {}
            for key, value in summary.items():
                if value is not None:
                    result[key] = value.cpu().numpy().tolist()
            result["leave_one_out_effects"] = (
                leave_one_out_effects(self.model, batch, self.device)[0] * self.normalizer.target_std
            ).cpu().numpy().tolist()
            result["intervention_names"] = self.metadata.get("intervention_names", [])
            result["region_names"] = self.metadata.get("region_names", [])
            return result

    def optimize(self, batch: dict[str, torch.Tensor], costs: list[float], budget: float, levels: list[float]) -> list[dict]:
        try:
            cost_array = np.asarray(costs, dtype=np.float32)
            level_array = np.asarray(levels, dtype=np.float32)
            budget_value = float(budget)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=422, detail="costs, budget, and levels must be numeric") from exc
        if cost_array.shape != (self.config.n_controls,) or not np.isfinite(cost_array).all() or np.any(cost_array < 0):
            raise HTTPException(status_code=422, detail=f"costs must contain {self.config.n_controls} finite non-negative values")
        if not np.isfinite(budget_value) or budget_value < 0:
            raise HTTPException(status_code=422, detail="budget must be finite and non-negative")
        if level_array.ndim != 1 or level_array.size == 0 or not np.isfinite(level_array).all() or np.any((level_array < 0) | (level_array > 1)):
            raise HTTPException(status_code=422, detail="levels must be a non-empty finite sequence in [0, 1]")
        with self._lock:
            return optimize_interventions(
                self.model,
                batch,
                self.device,
                costs,
                budget_value,
                levels,
                target_mean=self.normalizer.target_mean,
                target_std=self.normalizer.target_std,
            )

    def _resolve_data_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        candidates = [
            Path.cwd() / path,
            Path(__file__).resolve().parents[2] / path,
            self.checkpoint_path.parent / path,
            self.checkpoint_path.parent.parent / path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]

    def demo(self) -> dict[str, Any]:
        with self._lock:
            data_path = self._resolve_data_path(self.metadata.get("data_path", "artifacts/demo_data.npz"))
            arrays = load_arrays(data_path, trusted=self.trusted)
            index = 0
            request = PredictRequest(
                history=arrays["history"][index].tolist(),
                future_interventions=arrays["future_interventions"][index].tolist(),
                static=arrays["static"].tolist(),
                adjacency=arrays["adjacency"].tolist(),
                domains=arrays["domains"].tolist(),
            )
            batch = self.batch_from_request(request)
            prediction = self.predict(batch)
            actual = arrays["target"][index].mean(axis=1)
            prediction["actual"] = actual.tolist()
            prediction["median"] = np.asarray(prediction["median"]).mean(axis=1).tolist()
            prediction["lower"] = np.asarray(prediction["lower"]).mean(axis=1).tolist()
            prediction["upper"] = np.asarray(prediction["upper"]).mean(axis=1).tolist()
            prediction["domains"] = arrays["domains"].tolist()
            prediction["horizon"] = list(range(1, arrays["target"].shape[1] + 1))
            with torch.no_grad():
                output = self.model(batch)
            effects = output["mechanism"]["intervention_effects"][0].mean(dim=0).cpu().numpy()
            prediction["intervention_effects"] = effects.tolist()
            prediction["intervention_names"] = self.metadata.get("intervention_names", [])
            return prediction


def create_app(checkpoint_path: str | Path = "artifacts/checkpoints/best.pt", device: str = "auto", trusted: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not Path(checkpoint_path).exists():
            raise RuntimeError(f"Checkpoint not found: {checkpoint_path}. Train the demo model first.")
        app.state.service = ModelService(checkpoint_path, device, trusted=trusted)
        app.state.agent = None
        yield

    app = FastAPI(title="EpiMech-FM API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": "EpiMech-FM", "version": "0.1.0"}

    @app.post("/predict")
    def predict(request: PredictRequest) -> dict:
        service = app.state.service
        return service.predict(service.batch_from_request(request))

    @app.post("/counterfactual")
    def counterfactual(request: CounterfactualRequest) -> dict:
        service = app.state.service
        batch = service.batch_from_request(request)
        counterfactual = service.interventions_tensor(
            "counterfactual_interventions", request.counterfactual_interventions, batch["history"].shape[2]
        )
        with service.lock:
            factual = service.predict(batch)
            batch["future_interventions"] = counterfactual
            alternative = service.predict(batch)
        return {"factual": factual, "counterfactual": alternative}

    @app.post("/explain")
    def explain(request: PredictRequest) -> dict:
        service = app.state.service
        return service.explain(service.batch_from_request(request))

    @app.post("/optimize")
    def optimize(request: OptimizeRequest) -> dict:
        service = app.state.service
        batch = service.batch_from_request(request)
        frontier = service.optimize(batch, request.costs, request.budget, request.levels)
        return {"pareto_frontier": frontier}

    @app.get("/demo")
    def demo() -> dict:
        return app.state.service.demo()

    @app.post("/agent/run")
    def run_agent(request: AgentRunRequest) -> dict:
        from .agent import Domain, EpiMechAgent, Intent, TaskRequest

        if app.state.agent is None:
            app.state.agent = EpiMechAgent("configs/agent.yaml", device=str(app.state.service.device))
        try:
            task = TaskRequest(
                text=request.task,
                domain=Domain(request.domain),
                intent=Intent(request.intent),
                data_path=request.data_path,
                region=request.region,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return app.state.agent.run(task)

    @app.get("/")
    def dashboard():
        html = Path(__file__).parent / "static" / "dashboard.html"
        return FileResponse(html)

    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Serve EpiMech-FM API")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/best.pt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--trusted", action="store_true", help="Allow pickle fallback for a trusted legacy checkpoint/NPZ")
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(create_app(args.checkpoint, args.device, trusted=args.trusted), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
