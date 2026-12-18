"""Distributional persistence / neural hybrid benchmark.

Point forecasts blend persistence with a neural median.  Uncertainty comes
from empirical calibration residual quantiles.  Residual mode, neural weight,
and interval inflation are selected on validation WIS only; the test split is
scored once after the configuration is frozen.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.io import Normalizer, load_arrays, load_checkpoint
from ..evaluation.scoring import score_forecasts
from ..models import EpiMechConfig, EpiMechFoundation
from .flusight import (
    BASELINE_KEYS,
    QUANTILES,
    QUANTILE_COLUMNS,
    FluSightDataset,
    _frame_quantiles,
    _long_predictions,
    _prediction_frame,
    _predict_quantiles,
    load_official_baseline,
    point_baselines,
)


def _median_index() -> int:
    return int(np.flatnonzero(np.isclose(QUANTILES, 0.5))[0])


def residual_quantiles(arrays: dict[str, np.ndarray], indices: np.ndarray, mode: str) -> np.ndarray:
    if mode == "count":
        residual = arrays["target_counts"][indices] - arrays["anchor_counts"][indices][:, None, :]
    elif mode == "rate":
        residual = arrays["target"][indices] - arrays["anchor_rate"][indices][:, None, :]
    elif mode == "ratio":
        residual = arrays["target"][indices] / np.maximum(arrays["anchor_rate"][indices][:, None, :], 1e-3)
    else:
        raise ValueError(f"Unknown residual mode: {mode}")
    return np.stack([np.quantile(residual[:, horizon, :], QUANTILES) for horizon in range(residual.shape[1])])


def persistence_quantiles(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    residual_q: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "count":
        quantiles = arrays["anchor_counts"][indices][:, None, :, None] + residual_q[None, :, None, :]
    elif mode == "rate":
        rate = arrays["anchor_rate"][indices][:, None, :, None] + residual_q[None, :, None, :]
        quantiles = rate * arrays["population"][None, None, :, None] / 100_000.0
    elif mode == "ratio":
        rate = arrays["anchor_rate"][indices][:, None, :, None] * residual_q[None, :, None, :]
        quantiles = rate * arrays["population"][None, None, :, None] / 100_000.0
    else:
        raise ValueError(f"Unknown residual mode: {mode}")
    return np.maximum(quantiles, 0.0)


def scale_intervals(quantiles: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0:
        raise ValueError("Interval scale must be positive.")
    median = quantiles[..., _median_index() : _median_index() + 1]
    scaled = np.maximum(median + float(factor) * (quantiles - median), 0.0)
    return np.sort(scaled, axis=-1)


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


def select_hybrid_configuration(
    arrays: dict[str, np.ndarray],
    validation_indices: np.ndarray,
    calibration_indices: np.ndarray,
    neural_validation_rate: np.ndarray,
    modes: list[str],
    model_weights: list[float],
    interval_scales: list[float],
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    population_scale = arrays["population"][None, None, :] / 100_000.0
    neural_validation = neural_validation_rate * population_scale[..., None]
    actual = arrays["target_counts"][validation_indices]
    records: list[dict[str, float]] = []
    best: dict[str, Any] | None = None
    best_wis = float("inf")
    for mode in modes:
        residual_q = residual_quantiles(arrays, calibration_indices, mode)
        persistence = persistence_quantiles(arrays, validation_indices, residual_q, mode)
        for model_weight in model_weights:
            blended = (1.0 - model_weight) * persistence + model_weight * neural_validation
            for interval_scale in interval_scales:
                quantiles = scale_intervals(blended, interval_scale)
                metrics = _score(quantiles, actual)
                record = {
                    "mode": mode,
                    "model_weight": float(model_weight),
                    "interval_scale": float(interval_scale),
                    **metrics,
                }
                records.append(record)
                if metrics["wis"] < best_wis:
                    best_wis = metrics["wis"]
                    best = {
                        "mode": mode,
                        "model_weight": float(model_weight),
                        "interval_scale": float(interval_scale),
                        "validation_metrics": metrics,
                    }
    if best is None:
        raise ValueError("No hybrid configuration was evaluated.")
    return best, records


def select_calibration_interval_scale(
    arrays: dict[str, np.ndarray],
    calibration_indices: np.ndarray,
    neural_calibration_counts: np.ndarray,
    configuration: dict[str, Any],
    interval_scales: list[float],
    coverage_weight: float = 300.0,
) -> tuple[float, list[dict[str, float]]]:
    records: list[dict[str, float]] = []
    best_scale = float(interval_scales[0])
    best_objective = float("inf")
    for interval_scale in interval_scales:
        predictions = []
        actuals = []
        for held_out in calibration_indices:
            train_indices = calibration_indices[calibration_indices != held_out]
            residual_q = residual_quantiles(arrays, train_indices, configuration["mode"])
            persistence = persistence_quantiles(arrays, np.asarray([held_out]), residual_q, configuration["mode"])
            local_index = int(np.flatnonzero(calibration_indices == held_out)[0])
            neural = neural_calibration_counts[local_index : local_index + 1]
            blended = (1.0 - configuration["model_weight"]) * persistence + configuration["model_weight"] * neural
            predictions.append(scale_intervals(blended, float(interval_scale)))
            actuals.append(arrays["target_counts"][held_out : held_out + 1])
        metrics = _score(np.concatenate(predictions), np.concatenate(actuals))
        under_90 = max(0.0, 0.9 - metrics["coverage_90"])
        under_95 = max(0.0, 0.95 - metrics["coverage_95"])
        objective = metrics["wis"] + float(coverage_weight) * (under_90 + under_95)
        records.append({"interval_scale": float(interval_scale), "objective": objective, **metrics})
        if objective < best_objective:
            best_objective = objective
            best_scale = float(interval_scale)
    return best_scale, records


def run_hybrid_benchmark(
    data_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    device_value: str = "auto",
    modes: list[str] | None = None,
    model_weights: list[float] | None = None,
    interval_scales: list[float] | None = None,
    baseline_dir: str | Path | None = None,
    scale_selection: str = "validation",
    calibration_coverage_weight: float = 300.0,
    dual_mode: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_value == "auto" else torch.device(device_value)
    arrays = load_arrays(data_path)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    model = EpiMechFoundation(EpiMechConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    normalizer = Normalizer.from_dict(checkpoint["normalizer"])
    model.set_target_scaling(normalizer.target_mean, normalizer.target_std)
    model.eval()

    indices = {name: np.flatnonzero(arrays["split"] == name) for name in ("validation", "calibration", "test")}
    loaders = {
        name: DataLoader(FluSightDataset(arrays, idx, normalizer), batch_size=32, shuffle=False)
        for name, idx in indices.items()
    }
    neural_validation, _ = _predict_quantiles(model, loaders["validation"], normalizer, device)
    neural_test, test_target_rate = _predict_quantiles(model, loaders["test"], normalizer, device)

    modes = modes or ["count", "rate", "ratio"]
    model_weights = model_weights or [0.0, 0.25, 0.5, 0.75, 1.0]
    interval_scales = interval_scales or [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]
    selected, search_records = select_hybrid_configuration(
        arrays,
        indices["validation"],
        indices["calibration"],
        neural_validation,
        modes,
        model_weights,
        interval_scales,
    )
    wis_configuration = dict(selected)
    coverage_configuration: dict[str, Any] | None = None
    calibration_scale_records: list[dict[str, float]] = []
    if dual_mode or scale_selection == "calibration":
        neural_calibration_rate, _ = _predict_quantiles(model, loaders["calibration"], normalizer, device)
        neural_calibration_counts = neural_calibration_rate * (arrays["population"][None, None, :] / 100000.0)[..., None]
        selected_scale, calibration_scale_records = select_calibration_interval_scale(
            arrays,
            indices["calibration"],
            neural_calibration_counts,
            wis_configuration,
            interval_scales,
            coverage_weight=calibration_coverage_weight,
        )
        coverage_configuration = dict(wis_configuration)
        coverage_configuration["validation_interval_scale"] = coverage_configuration["interval_scale"]
        coverage_configuration["interval_scale"] = selected_scale
        coverage_configuration["interval_scale_selection"] = "calibration_leave_one_window_out"
        if scale_selection == "calibration" and not dual_mode:
            selected = coverage_configuration
    elif scale_selection != "validation":
        raise ValueError("scale_selection must be 'validation' or 'calibration'.")

    population_scale = arrays["population"][None, None, :] / 100_000.0
    neural_test_counts = neural_test * population_scale[..., None]
    residual_q = residual_quantiles(arrays, indices["calibration"], wis_configuration["mode"])
    persistence_test = persistence_quantiles(arrays, indices["test"], residual_q, wis_configuration["mode"])
    blended = (1.0 - wis_configuration["model_weight"]) * persistence_test + wis_configuration["model_weight"] * neural_test_counts
    hybrid_test = scale_intervals(blended, wis_configuration["interval_scale"])
    coverage_test = (
        scale_intervals(blended, coverage_configuration["interval_scale"])
        if dual_mode and coverage_configuration is not None
        else None
    )
    actual_test = arrays["target_counts"][indices["test"]]
    hybrid_metrics = _score(hybrid_test, actual_test)
    coverage_metrics = _score(coverage_test, actual_test) if coverage_test is not None else None

    persistence_points = np.repeat(arrays["anchor_counts"][indices["test"]][:, None, :], actual_test.shape[1], axis=1)
    persistence_metrics = _score(np.repeat(persistence_points[..., None], len(QUANTILES), axis=-1), actual_test)
    seasonal_points, _ = point_baselines(arrays, indices["test"], normalizer)
    seasonal_metrics = _score(seasonal_points["seasonal_naive"], actual_test)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows = []
    for sample_index in indices["test"]:
        for horizon in range(arrays["target"].shape[1]):
            for region in range(arrays["target"].shape[2]):
                metadata_rows.append(
                    {
                        "sample_index": int(sample_index),
                        "forecast_date": str(arrays["forecast_dates"][sample_index]),
                        "target_end_date": str(arrays["target_end_dates"][sample_index, horizon]),
                        "location": str(arrays["location"][region]),
                        "horizon": horizon + 1,
                        "actual": float(arrays["target_counts"][sample_index, horizon, region]),
                    }
                )
    metadata = pd.DataFrame(metadata_rows)
    def compare_official(prediction_frame: pd.DataFrame) -> dict[str, Any]:
        comparison: dict[str, Any] = {"relative_wis": None, "n_common_cells": 0}
        if baseline_dir is None or not Path(baseline_dir).exists():
            return comparison
        official = load_official_baseline(baseline_dir, arrays["forecast_dates"][indices["test"]])
        if official.empty:
            return comparison
        common = prediction_frame.merge(official, on=BASELINE_KEYS, how="inner", suffixes=("_model", "_baseline"))
        if common.empty:
            return comparison
        actual = common["actual"].to_numpy(dtype=np.float64)
        model_q = _frame_quantiles(common, "_model")
        baseline_q = _frame_quantiles(common, "_baseline")
        model_wis = _score(model_q, actual)["wis"]
        baseline_wis = _score(baseline_q, actual)["wis"]
        return {
            "relative_wis": model_wis / baseline_wis if baseline_wis > 0 else None,
            "model_wis": model_wis,
            "baseline_wis": baseline_wis,
            "n_common_cells": int(len(common)),
        }

    prediction_frame = _prediction_frame(metadata, hybrid_test)
    coverage_frame = _prediction_frame(metadata, coverage_test) if coverage_test is not None else None
    _long_predictions(metadata, hybrid_test).to_csv(output_dir / "predictions_hybrid.csv", index=False)
    if coverage_frame is not None:
        _long_predictions(metadata, coverage_test).to_csv(output_dir / "predictions_coverage.csv", index=False)
    official_comparison = compare_official(prediction_frame)
    coverage_comparison = compare_official(coverage_frame) if coverage_frame is not None else None

    import matplotlib.pyplot as plt

    first_origin = str(metadata["forecast_date"].min())

    def plot_mode(frame: pd.DataFrame, path: Path, label: str) -> None:
        subset = frame[frame["forecast_date"] == first_origin]
        aggregate = subset.groupby("horizon", as_index=False).agg(
            actual=("actual", "mean"),
            median=(QUANTILE_COLUMNS[11], "mean"),
            lower=(QUANTILE_COLUMNS[2], "mean"),
            upper=(QUANTILE_COLUMNS[20], "mean"),
        )
        plt.figure(figsize=(8.5, 4.8))
        x = aggregate["horizon"].to_numpy()
        plt.fill_between(x, aggregate["lower"], aggregate["upper"], alpha=0.2, label="90% interval")
        plt.plot(x, aggregate["actual"], marker="o", label="Observed")
        plt.plot(x, aggregate["median"], marker="o", label=f"{label} median")
        plt.xlabel("Forecast horizon (weeks)")
        plt.ylabel("Weekly influenza hospitalizations")
        plt.title(f"Distributional persistence hybrid — {label} — origin {first_origin}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()

    plot_mode(prediction_frame, output_dir / "forecast_hybrid.png", "WIS-optimal")
    if coverage_frame is not None:
        plot_mode(coverage_frame, output_dir / "forecast_coverage.png", "coverage-prioritized")

    modes_result: dict[str, Any] = {
        "wis_optimal": {
            "configuration": wis_configuration,
            "test_metrics": hybrid_metrics,
            "official_baseline_comparison": official_comparison,
        }
    }
    if dual_mode and coverage_configuration is not None and coverage_metrics is not None:
        modes_result["coverage_prioritized"] = {
            "configuration": coverage_configuration,
            "test_metrics": coverage_metrics,
            "official_baseline_comparison": coverage_comparison,
        }

    result = {
        "benchmark": "distributional_persistence_hybrid",
        "selected_configuration": selected,
        "modes": modes_result,
        "test_metrics": hybrid_metrics,
        "persistence_baseline": persistence_metrics,
        "seasonal_naive_baseline": seasonal_metrics,
        "official_baseline_comparison": official_comparison,
        "n_validation_windows": int(len(indices["validation"])),
        "n_calibration_windows": int(len(indices["calibration"])),
        "n_test_windows": int(len(indices["test"])),
        "n_test_predictions": int(actual_test.size),
        "search_records": search_records,
        "calibration_scale_records": calibration_scale_records,
        "scale_selection": scale_selection,
        "calibration_coverage_weight": float(calibration_coverage_weight),
        "dual_mode": bool(dual_mode),
        "model_config": asdict(EpiMechConfig(**checkpoint["config"])),
        "data_path": str(Path(data_path).resolve()),
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "device": str(device),
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Distributional persistence hybrid benchmark",
        "",
        "## Shared configuration",
        "",
        f"- Residual mode: `{wis_configuration['mode']}`",
        f"- Neural model weight: {wis_configuration['model_weight']}",
        "",
        "## WIS-optimal mode",
        "",
        f"- Interval scale: {wis_configuration['interval_scale']}",
        f"- WIS: {hybrid_metrics['wis']:.4f}",
        f"- MAE: {hybrid_metrics['mae']:.4f}",
        f"- Coverage 50/90/95%: {hybrid_metrics['coverage_50']:.4f} / {hybrid_metrics['coverage_90']:.4f} / {hybrid_metrics['coverage_95']:.4f}",
        f"- Relative WIS vs official baseline: {official_comparison.get('relative_wis')}",
    ]
    if dual_mode and coverage_configuration is not None and coverage_metrics is not None:
        lines.extend(
            [
                "",
                "## Coverage-prioritized mode",
                "",
                f"- Interval scale: {coverage_configuration['interval_scale']}",
                f"- WIS: {coverage_metrics['wis']:.4f}",
                f"- MAE: {coverage_metrics['mae']:.4f}",
                f"- Coverage 50/90/95%: {coverage_metrics['coverage_50']:.4f} / {coverage_metrics['coverage_90']:.4f} / {coverage_metrics['coverage_95']:.4f}",
                f"- Relative WIS vs official baseline: {(coverage_comparison or {}).get('relative_wis')}",
            ]
        )
    lines.extend(
        [
            "",
            f"- Persistence WIS: {persistence_metrics['wis']:.4f}",
            f"- Seasonal naive WIS: {seasonal_metrics['wis']:.4f}",
            "",
            "Test data were scored once after freezing the selected configuration(s).",
        ]
    )
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the distributional persistence hybrid benchmark")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--baseline-dir", default=None)
    parser.add_argument("--scale-selection", choices=["validation", "calibration"], default="validation")
    parser.add_argument("--calibration-coverage-weight", type=float, default=300.0)
    parser.add_argument("--dual-mode", action="store_true")
    args = parser.parse_args()
    result = run_hybrid_benchmark(
        args.data,
        args.checkpoint,
        args.output_dir,
        args.device,
        baseline_dir=args.baseline_dir,
        scale_selection=args.scale_selection,
        calibration_coverage_weight=args.calibration_coverage_weight,
        dual_mode=args.dual_mode,
    )
    print(json.dumps({key: value for key, value in result.items() if key not in {"search_records", "calibration_scale_records"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
