"""Regime-conditioned nonparametric residual quantiles.

This experimental uncertainty model uses recent level, trend, season, and
population to find similar states in validation/calibration.  Neighborhood size
and residual mode are selected by leave-one-forecast-window-out validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from ..data.io import load_arrays
from ..evaluation.scoring import score_forecasts
from .flusight import QUANTILES


def regime_features(arrays: dict[str, np.ndarray], indices: np.ndarray) -> np.ndarray:
    anchor = arrays["anchor_rate"][indices].astype(np.float64)
    history = arrays["history_counts"][indices].astype(np.float64)
    log_history = np.log1p(np.maximum(history, 0.0))
    x = np.arange(4, dtype=np.float64)
    centered = x - x.mean()
    trend = ((log_history[:, -4:] - log_history[:, -4:].mean(axis=1, keepdims=True)) * centered[None, :, None]).sum(axis=1)
    trend /= float((centered**2).sum())
    dates = pd.to_datetime(arrays["forecast_dates"][indices])
    phase = 2.0 * np.pi * dates.dayofyear.to_numpy(dtype=np.float64) / 365.25
    season_sin = np.broadcast_to(np.sin(phase)[:, None], anchor.shape)
    season_cos = np.broadcast_to(np.cos(phase)[:, None], anchor.shape)
    log_population = np.broadcast_to(np.log(arrays["population"])[None, :], anchor.shape)
    return np.stack([np.log1p(np.maximum(anchor, 0.0)), trend, season_sin, season_cos, log_population], axis=-1).reshape(-1, 5)


def _residuals(arrays: dict[str, np.ndarray], indices: np.ndarray, mode: str) -> np.ndarray:
    if mode == "rate":
        return arrays["target"][indices] - arrays["anchor_rate"][indices][:, None, :]
    if mode == "ratio":
        return arrays["target"][indices] / np.maximum(arrays["anchor_rate"][indices][:, None, :], 1e-3)
    raise ValueError(f"Unknown KNN residual mode: {mode}")


def knn_predict(
    arrays: dict[str, np.ndarray],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    mode: str,
    n_neighbors: int,
) -> np.ndarray:
    train_x = regime_features(arrays, train_indices)
    test_x = regime_features(arrays, test_indices)
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0) + 1e-6
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    neighbors = NearestNeighbors(n_neighbors=min(int(n_neighbors), len(train_x))).fit(train_x)
    _, neighbor_index = neighbors.kneighbors(test_x)
    residual = _residuals(arrays, train_indices, mode).reshape(len(train_x), arrays["target"].shape[1])
    quantiles = np.empty((len(test_x), arrays["target"].shape[1], len(QUANTILES)), dtype=np.float64)
    for row in range(len(test_x)):
        local = residual[neighbor_index[row]]
        for horizon in range(arrays["target"].shape[1]):
            quantiles[row, horizon] = np.quantile(local[:, horizon], QUANTILES)
    anchor = arrays["anchor_rate"][test_indices].reshape(-1)
    population = np.tile(arrays["population"], len(test_indices))
    if mode == "rate":
        rate = anchor[:, None, None] + quantiles
    else:
        rate = anchor[:, None, None] * quantiles
    counts = np.maximum(rate, 0.0) * population[:, None, None] / 100_000.0
    return counts.reshape(len(test_indices), arrays["target"].shape[1], arrays["target"].shape[2], len(QUANTILES))


def _score(prediction: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    frame = score_forecasts(
        prediction.reshape(-1, len(QUANTILES)),
        actual=actual.reshape(-1),
        quantile_levels=QUANTILES,
        group_by=[],
    )
    row = frame.iloc[0]
    return {
        "wis": float(row["wis"]),
        "mae": float(row["mae"]),
        "coverage_50": float(row["coverage_0.5"]),
        "coverage_90": float(row["coverage_0.9"]),
        "coverage_95": float(row["coverage_0.95"]),
    }


def select_configuration(
    arrays: dict[str, np.ndarray],
    pool_indices: np.ndarray,
    modes: list[str],
    neighbor_grid: list[int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_wis = float("inf")
    for mode in modes:
        for n_neighbors in neighbor_grid:
            predictions = []
            actuals = []
            for held_out in pool_indices:
                train = pool_indices[pool_indices != held_out]
                predictions.append(knn_predict(arrays, train, np.asarray([held_out]), mode, n_neighbors))
                actuals.append(arrays["target_counts"][held_out : held_out + 1])
            metrics = _score(np.concatenate(predictions), np.concatenate(actuals))
            record = {"mode": mode, "n_neighbors": int(n_neighbors), **metrics}
            records.append(record)
            if metrics["wis"] < best_wis:
                best_wis = metrics["wis"]
                best = {"mode": mode, "n_neighbors": int(n_neighbors), "validation_metrics": metrics}
    if best is None:
        raise ValueError("No KNN configuration was evaluated.")
    return best, records


def run_regime_knn_benchmark(
    data_path: str | Path,
    output_dir: str | Path,
    modes: list[str] | None = None,
    neighbor_grid: list[int] | None = None,
) -> dict[str, Any]:
    arrays = load_arrays(data_path)
    pool_indices = np.flatnonzero(np.isin(arrays["split"], ["validation", "calibration"]))
    test_indices = np.flatnonzero(arrays["split"] == "test")
    selected, records = select_configuration(
        arrays,
        pool_indices,
        modes or ["rate", "ratio"],
        neighbor_grid or [50, 100, 200, 400],
    )
    prediction = knn_predict(arrays, pool_indices, test_indices, selected["mode"], selected["n_neighbors"])
    actual = arrays["target_counts"][test_indices]
    metrics = _score(prediction, actual)
    persistence = np.repeat(arrays["anchor_counts"][test_indices][:, None, :], actual.shape[1], axis=1)
    persistence_metrics = _score(np.repeat(persistence[..., None], len(QUANTILES), axis=-1), actual)
    result = {
        "benchmark": "regime_conditioned_knn",
        "selected_configuration": selected,
        "test_metrics": metrics,
        "persistence_baseline": persistence_metrics,
        "n_pool_windows": int(len(pool_indices)),
        "n_test_windows": int(len(test_indices)),
        "n_test_predictions": int(actual.size),
        "search_records": records,
        "data_path": str(Path(data_path).resolve()),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Regime-conditioned KNN benchmark",
        "",
        f"- Selected mode: `{selected['mode']}`",
        f"- Neighbors: {selected['n_neighbors']}",
        f"- Test WIS: {metrics['wis']:.4f}",
        f"- Test MAE: {metrics['mae']:.4f}",
        f"- Coverage 50/90/95%: {metrics['coverage_50']:.4f} / {metrics['coverage_90']:.4f} / {metrics['coverage_95']:.4f}",
        f"- Persistence WIS: {persistence_metrics['wis']:.4f}",
        "",
        "Selected by leave-one-forecast-window-out validation on validation+calibration windows.",
    ]
    (output_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run regime-conditioned KNN residual benchmark")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = run_regime_knn_benchmark(args.data, args.output_dir)
    print(json.dumps({key: value for key, value in result.items() if key != "search_records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
