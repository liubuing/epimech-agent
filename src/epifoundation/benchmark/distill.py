"""Distill the distributional persistence hybrid into a neural student."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..data.io import Normalizer, load_arrays, load_checkpoint
from ..evaluation.scoring import score_forecasts
from ..losses import pinball_loss
from ..models import EpiMechConfig, EpiMechFoundation
from .flusight import QUANTILES, FluSightDataset, _long_predictions, _predict_quantiles
from .hybrid import persistence_quantiles, residual_quantiles, scale_intervals


class DistillationDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray, normalizer: Normalizer, soft_targets_counts: np.ndarray):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalizer = normalizer
        self.soft_targets_counts = np.asarray(soft_targets_counts, dtype=np.float32)
        self.zero_interventions = torch.zeros((arrays["target"].shape[1], arrays["target"].shape[2], arrays["future_interventions"].shape[-1]))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        local = int(item)
        index = int(self.indices[local])
        population_scale = self.arrays["population"][None, :, None] / 100000.0
        soft_rate = self.soft_targets_counts[local] / population_scale
        soft_normalized = (soft_rate - self.normalizer.target_mean) / self.normalizer.target_std
        return {
            "history": torch.from_numpy(self.normalizer.history(self.arrays["history"][index])),
            "future_interventions": self.zero_interventions.clone(),
            "target": torch.from_numpy(self.normalizer.target(self.arrays["target"][index])),
            "soft_target": torch.from_numpy(soft_normalized.astype(np.float32)),
            "static": torch.from_numpy(self.arrays["static"]),
            "adjacency": torch.from_numpy(self.arrays["adjacency"]),
            "domains": torch.from_numpy(self.arrays["domains"]),
        }


def soft_pinball_loss(prediction: torch.Tensor, target_quantiles: torch.Tensor, quantiles: tuple[float, ...]) -> torch.Tensor:
    error = target_quantiles - prediction
    q = torch.tensor(quantiles, device=prediction.device, dtype=prediction.dtype)
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def interval_width_loss(prediction: torch.Tensor, target_quantiles: torch.Tensor, quantiles: tuple[float, ...]) -> torch.Tensor:
    median_index = quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
    losses = []
    for lower_index in range(median_index):
        upper_index = len(quantiles) - 1 - lower_index
        predicted_width = prediction[..., upper_index] - prediction[..., lower_index]
        target_width = target_quantiles[..., upper_index] - target_quantiles[..., lower_index]
        losses.append(((predicted_width - target_width) / (target_width.abs() + 0.1)).square().mean())
    return torch.stack(losses).mean()


def _score(quantiles: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    frame = score_forecasts(
        np.asarray(quantiles, dtype=np.float64).reshape(-1, len(QUANTILES)),
        actual=np.asarray(actual, dtype=np.float64).reshape(-1),
        quantile_levels=QUANTILES,
        group_by=[],
    )
    row = frame.iloc[0]
    return {
        "wis": float(row["wis"]),
        "mae": float(row["mae"]),
        "rmse": float(row["rmse"]),
        "coverage_50": float(row["coverage_0.5"]),
        "coverage_90": float(row["coverage_0.9"]),
        "coverage_95": float(row["coverage_0.95"]),
    }


def _loader(arrays: dict[str, np.ndarray], indices: np.ndarray, normalizer: Normalizer) -> DataLoader:
    return DataLoader(FluSightDataset(arrays, indices, normalizer), batch_size=32, shuffle=False)


def build_soft_targets(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    calibration_indices: np.ndarray,
    teacher: EpiMechFoundation,
    normalizer: Normalizer,
    device: torch.device,
    configuration: dict[str, Any],
) -> np.ndarray:
    teacher_rate, _ = _predict_quantiles(teacher, _loader(arrays, indices, normalizer), normalizer, device)
    population_scale = arrays["population"][None, None, :] / 100000.0
    teacher_counts = teacher_rate * population_scale[..., None]
    residual_q = residual_quantiles(arrays, calibration_indices, configuration["mode"])
    persistence = persistence_quantiles(arrays, indices, residual_q, configuration["mode"])
    weight = float(configuration["model_weight"])
    blended = (1.0 - weight) * persistence + weight * teacher_counts
    return scale_intervals(blended, float(configuration["interval_scale"]))


def resolve_coverage_weight(teacher_metrics: dict[str, float], requested: float | str) -> float:
    if not isinstance(requested, str):
        return float(requested)
    if requested != "auto":
        raise ValueError("coverage_weight must be a number or 'auto'.")
    teacher_under = max(0.0, 0.9 - teacher_metrics["coverage_90"]) + max(0.0, 0.95 - teacher_metrics["coverage_95"])
    base_weight = teacher_metrics["wis"] / max(teacher_under, 0.1)
    scale = 1.0 if teacher_metrics["coverage_90"] < 0.1 else 0.25
    return float(np.clip(base_weight * scale, 10.0, 500.0))


def train_student(
    arrays: dict[str, np.ndarray],
    checkpoint_path: str | Path,
    hybrid_configuration: dict[str, Any],
    device: torch.device,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    patience: int = 6,
    coverage_weight: float | str = "auto",
    width_loss_weight: float = 0.5,
    student_residual_scale: float = 5.0,
) -> tuple[EpiMechFoundation, Normalizer, dict[str, Any]]:
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = EpiMechConfig(**checkpoint["config"])
    normalizer = Normalizer.from_dict(checkpoint["normalizer"])
    teacher = EpiMechFoundation(config).to(device)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.eval()

    train_indices = np.flatnonzero(arrays["split"] == "train")
    validation_indices = np.flatnonzero(arrays["split"] == "validation")
    calibration_indices = np.flatnonzero(arrays["split"] == "calibration")
    soft_targets = build_soft_targets(
        arrays,
        train_indices,
        calibration_indices,
        teacher,
        normalizer,
        device,
        hybrid_configuration,
    )
    dataset = DistillationDataset(arrays, train_indices, normalizer, soft_targets)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    validation_loader = _loader(arrays, validation_indices, normalizer)

    student_config = replace(config, residual_scale=max(float(config.residual_scale), float(student_residual_scale)))
    student = EpiMechFoundation(student_config).to(device)
    student.load_state_dict(checkpoint["model_state_dict"])
    student.set_target_scaling(normalizer.target_mean, normalizer.target_std)
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=1e-4)
    quantiles = tuple(float(value) for value in config.quantiles)
    best_objective = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    population_scale = arrays["population"][None, None, :] / 100000.0
    validation_actual = arrays["target_counts"][validation_indices]
    teacher_validation_rate, _ = _predict_quantiles(teacher, validation_loader, normalizer, device)
    teacher_validation_metrics = _score(teacher_validation_rate * population_scale[..., None], validation_actual)
    resolved_coverage_weight = resolve_coverage_weight(teacher_validation_metrics, coverage_weight)
    print(
        f"[distill] coverage_weight={resolved_coverage_weight:.3f} "
        f"(teacher_val_wis={teacher_validation_metrics['wis']:.3f}, "
        f"teacher_cov90={teacher_validation_metrics['coverage_90']:.3f})"
    )

    for epoch in range(int(epochs)):
        student.train()
        train_loss = 0.0
        count = 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = student(batch, return_aux=False)
            distill = soft_pinball_loss(output["quantiles"], batch["soft_target"], quantiles)
            width = interval_width_loss(output["quantiles"], batch["soft_target"], quantiles)
            ground_truth = pinball_loss(output["quantiles"], batch["target"], quantiles)
            loss = 0.6 * distill + float(width_loss_weight) * width + 0.2 * ground_truth
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.detach()) * len(batch["history"])
            count += len(batch["history"])

        student.eval()
        validation_rate, _ = _predict_quantiles(student, validation_loader, normalizer, device)
        validation_counts = validation_rate * population_scale[..., None]
        validation_metrics = _score(validation_counts, validation_actual)
        under_90 = max(0.0, 0.9 - validation_metrics["coverage_90"])
        under_95 = max(0.0, 0.95 - validation_metrics["coverage_95"])
        objective = validation_metrics["wis"] + resolved_coverage_weight * (under_90 + under_95)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss / max(count, 1),
                "validation_wis": validation_metrics["wis"],
                "validation_coverage_90": validation_metrics["coverage_90"],
                "validation_coverage_95": validation_metrics["coverage_95"],
                "validation_objective": objective,
            }
        )
        print(
            f"[distill] epoch {epoch + 1:02d}/{epochs} train={history[-1]['train_loss']:.5f} "
            f"val_wis={validation_metrics['wis']:.4f} cov90={validation_metrics['coverage_90']:.3f} "
            f"cov95={validation_metrics['coverage_95']:.3f} objective={objective:.4f}"
        )
        if objective < best_objective:
            best_objective = objective
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            print("[distill] early stopping")
            break
    if best_state is None:
        raise RuntimeError("Distillation did not produce a validation-selected checkpoint.")
    student.load_state_dict(best_state)
    student.eval()
    return student, normalizer, {
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_objective": best_objective,
        "coverage_weight": resolved_coverage_weight,
        "width_loss_weight": float(width_loss_weight),
        "student_residual_scale": float(student_residual_scale),
    }


def run_distillation(
    data_path: str | Path,
    checkpoint_path: str | Path,
    hybrid_metrics_path: str | Path,
    output_dir: str | Path,
    device_value: str = "auto",
    epochs: int = 30,
    coverage_weight: float | str = "auto",
    width_loss_weight: float = 0.5,
    student_residual_scale: float = 5.0,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_value == "auto" else torch.device(device_value)
    arrays = load_arrays(data_path)
    hybrid_metrics = json.loads(Path(hybrid_metrics_path).read_text(encoding="utf-8"))
    configuration = hybrid_metrics["selected_configuration"]
    student, normalizer, training = train_student(
        arrays,
        checkpoint_path,
        configuration,
        device,
        epochs=epochs,
        coverage_weight=coverage_weight,
        width_loss_weight=width_loss_weight,
        student_residual_scale=student_residual_scale,
    )

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    teacher = EpiMechFoundation(EpiMechConfig(**checkpoint["config"])).to(device)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.set_target_scaling(normalizer.target_mean, normalizer.target_std)
    teacher.eval()

    test_indices = np.flatnonzero(arrays["split"] == "test")
    calibration_indices = np.flatnonzero(arrays["split"] == "calibration")
    test_loader = _loader(arrays, test_indices, normalizer)
    student_rate, target_rate = _predict_quantiles(student, test_loader, normalizer, device)
    teacher_rate, _ = _predict_quantiles(teacher, test_loader, normalizer, device)
    population_scale = arrays["population"][None, None, :] / 100000.0
    student_counts = student_rate * population_scale[..., None]
    teacher_counts = teacher_rate * population_scale[..., None]
    actual = arrays["target_counts"][test_indices]
    residual_q = residual_quantiles(arrays, calibration_indices, configuration["mode"])
    persistence = persistence_quantiles(arrays, test_indices, residual_q, configuration["mode"])
    weight = float(configuration["model_weight"])
    hybrid = scale_intervals((1.0 - weight) * persistence + weight * teacher_counts, float(configuration["interval_scale"]))
    persistence_points = np.repeat(arrays["anchor_counts"][test_indices][:, None, :], actual.shape[1], axis=1)

    metrics = {
        "student": _score(student_counts, actual),
        "teacher": _score(teacher_counts, actual),
        "hybrid": _score(hybrid, actual),
        "persistence": _score(np.repeat(persistence_points[..., None], len(QUANTILES), axis=-1), actual),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config = student.config
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "config": asdict(model_config),
            "normalizer": normalizer.to_dict(),
            "metadata": {
                "stage": "hybrid_distillation",
                "hybrid_configuration": configuration,
                "training": training,
                "data_path": str(Path(data_path).resolve()),
                "teacher_checkpoint": str(Path(checkpoint_path).resolve()),
            },
        },
        output_dir / "student.pt",
    )

    metadata_rows = []
    for sample_index in test_indices:
        for horizon in range(actual.shape[1]):
            for region in range(actual.shape[2]):
                metadata_rows.append(
                    {
                        "forecast_date": str(arrays["forecast_dates"][sample_index]),
                        "target_end_date": str(arrays["target_end_dates"][sample_index, horizon]),
                        "location": str(arrays["location"][region]),
                        "horizon": horizon + 1,
                    }
                )
    import pandas as pd

    metadata = pd.DataFrame(metadata_rows)
    _long_predictions(metadata, student_counts).to_csv(output_dir / "predictions_student.csv", index=False)

    result = {
        "benchmark": "hybrid_distillation",
        "hybrid_configuration": configuration,
        "training": training,
        "test_metrics": metrics,
        "n_test_windows": int(len(test_indices)),
        "n_test_predictions": int(actual.size),
        "data_path": str(Path(data_path).resolve()),
        "teacher_checkpoint": str(Path(checkpoint_path).resolve()),
        "student_checkpoint": str((output_dir / "student.pt").resolve()),
        "device": str(device),
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Hybrid distillation benchmark",
        "",
        f"- Hybrid mode: `{configuration['mode']}`",
        f"- Hybrid neural weight: {configuration['model_weight']}",
        f"- Hybrid interval scale: {configuration['interval_scale']}",
        f"- Best distillation epoch: {training['best_epoch']}",
        "",
        "| Model | WIS | MAE | Coverage 50% | Coverage 90% | Coverage 95% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in metrics.items():
        lines.append(f"| {name} | {values['wis']:.4f} | {values['mae']:.4f} | {values['coverage_50']:.4f} | {values['coverage_90']:.4f} | {values['coverage_95']:.4f} |")
    lines.extend(["", "Student selection used a validation objective combining WIS and 90%/95% coverage penalties; the test split was scored once."])
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill the distributional persistence hybrid")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--hybrid-metrics", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--coverage-weight", default="auto")
    parser.add_argument("--width-loss-weight", type=float, default=0.5)
    parser.add_argument("--student-residual-scale", type=float, default=5.0)
    args = parser.parse_args()
    result = run_distillation(
        args.data,
        args.checkpoint,
        args.hybrid_metrics,
        args.output_dir,
        args.device,
        args.epochs,
        coverage_weight=args.coverage_weight,
        width_loss_weight=args.width_loss_weight,
        student_residual_scale=args.student_residual_scale,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "training"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
