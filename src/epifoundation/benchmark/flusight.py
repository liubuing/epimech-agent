"""Reproducible FluSight training, calibration, baselines, and export.

The input NPZ is authoritative for the four chronological splits.  This module
never re-splits observations: normalizers are fit on ``train`` only, model
selection uses ``validation`` only, conformal adjustments use ``calibration``
only, and ``test`` is scored after both candidate models have been frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from ..data.io import Normalizer, load_arrays
from ..losses import total_loss
from ..models import EpiMechConfig, EpiMechFoundation
from .synthetic_pretrain import (
    FLUSIGHT_HISTORY_LEN,
    FLUSIGHT_HORIZON,
    FLUSIGHT_INPUT_DIM,
    FLUSIGHT_N_CONTROLS,
    FLUSIGHT_N_REGIONS,
    FLUSIGHT_STATIC_DIM,
    SyntheticPretrainConfig,
    generate_synthetic_pretrain_data,
    masked_pretrain,
    synthetic_pretrain_loader,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
QUANTILES = np.asarray(
    [0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
     0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99],
    dtype=np.float64,
)
SPLIT_NAMES = ("train", "validation", "calibration", "test")
BASELINE_KEYS = ["forecast_date", "target_end_date", "location", "horizon"]
QUANTILE_COLUMNS = [f"q_{quantile:.3f}" for quantile in QUANTILES]
INTERVAL_LEVELS = {"50%": (0.25, 0.75), "90%": (0.05, 0.95), "95%": (0.025, 0.975)}


@dataclass(frozen=True)
class BenchmarkData:
    """Validated arrays and indices for one benchmark run."""

    arrays: dict[str, np.ndarray]
    indices: dict[str, np.ndarray]
    normalizer: Normalizer
    data_path: Path
    data_sha256: str


class FluSightDataset(Dataset):
    """Torch dataset for the FluSight NPZ contract.

    FluSight has no observed intervention labels in this benchmark, so the
    single control channel is explicitly zero rather than inferred from target
    outcomes.  Static features are used as supplied by the adapter; the only
    fitted normalizer is the train-only history/target normalizer.
    """

    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray, normalizer: Normalizer):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalizer = normalizer
        self.zero_interventions = torch.zeros((FLUSIGHT_HORIZON, FLUSIGHT_N_REGIONS, FLUSIGHT_N_CONTROLS), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        anchor_rate = self.arrays.get("anchor_rate")
        if anchor_rate is not None:
            anchor = self.normalizer.target(anchor_rate[index])
        else:
            anchor = np.zeros(FLUSIGHT_N_REGIONS, dtype=np.float32)
        return {
            "history": torch.from_numpy(self.normalizer.history(self.arrays["history"][index])),
            "future_interventions": self.zero_interventions.clone(),
            "target": torch.from_numpy(self.normalizer.target(self.arrays["target"][index])),
            "anchor": torch.from_numpy(anchor),
            "static": torch.from_numpy(self.arrays["static"]),
            "adjacency": torch.from_numpy(self.arrays["adjacency"]),
            "domains": torch.from_numpy(self.arrays["domains"]),
        }


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)!r} to JSON.")


def _metadata_text(arrays: dict[str, np.ndarray], key: str, default: str = "") -> str:
    value = arrays.get(key)
    if value is None:
        return default
    array = np.asarray(value)
    if array.size != 1:
        return default
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def _date_strings(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    flattened = array.reshape(-1)
    normalized = []
    for value in flattened:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        normalized.append(pd.Timestamp(str(value)).strftime("%Y-%m-%d"))
    return np.asarray(normalized, dtype=str).reshape(array.shape)


def _location_strings(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    normalized = []
    for value in array.reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        elif isinstance(value, (int, np.integer)):
            value = f"{int(value):02d}"
        else:
            value = str(value)
            if value.isdigit():
                value = value.zfill(2)
        normalized.append(value)
    return np.asarray(normalized, dtype=str).reshape(array.shape)


def _validate_arrays(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    required = {
        "history", "target", "target_counts", "history_counts", "population", "static",
        "adjacency", "domains", "forecast_dates", "target_end_dates", "split",
        "feature_names", "region_names", "location",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"FluSight NPZ is missing required keys: {missing}")
    if "quantiles" in arrays:
        raise ValueError("FluSight quantiles must be defined by the benchmark, not stored in the NPZ.")

    history = np.asarray(arrays["history"])
    target = np.asarray(arrays["target"])
    n_samples = history.shape[0] if history.ndim == 4 else -1
    expected_history = (n_samples, FLUSIGHT_HISTORY_LEN, FLUSIGHT_N_REGIONS, FLUSIGHT_INPUT_DIM)
    if history.shape != expected_history:
        raise ValueError(f"history must have shape {expected_history}; got {history.shape}.")
    expected_target = (n_samples, FLUSIGHT_HORIZON, FLUSIGHT_N_REGIONS)
    if target.shape != expected_target:
        raise ValueError(f"target must have shape {expected_target}; got {target.shape}.")
    if np.asarray(arrays["target_counts"]).shape != expected_target:
        raise ValueError("target_counts must have the same shape as target.")
    if np.asarray(arrays["history_counts"]).shape != (n_samples, FLUSIGHT_HISTORY_LEN, FLUSIGHT_N_REGIONS):
        raise ValueError("history_counts must have shape [N,52,53].")
    if np.asarray(arrays["population"]).shape != (FLUSIGHT_N_REGIONS,):
        raise ValueError("population must have shape [53].")
    if np.asarray(arrays["static"]).shape != (FLUSIGHT_N_REGIONS, FLUSIGHT_STATIC_DIM):
        raise ValueError("static must have shape [53,14].")
    if np.asarray(arrays["adjacency"]).shape != (FLUSIGHT_N_REGIONS, FLUSIGHT_N_REGIONS):
        raise ValueError("adjacency must have shape [53,53].")
    if np.asarray(arrays["domains"]).shape != (FLUSIGHT_N_REGIONS,):
        raise ValueError("domains must have shape [53].")
    if np.asarray(arrays["forecast_dates"]).shape != (n_samples,):
        raise ValueError("forecast_dates must have shape [N].")
    if np.asarray(arrays["target_end_dates"]).shape != (n_samples, FLUSIGHT_HORIZON):
        raise ValueError("target_end_dates must have shape [N,4].")
    if np.asarray(arrays["split"]).shape != (n_samples,):
        raise ValueError("split must have shape [N].")
    if np.asarray(arrays["feature_names"]).shape != (FLUSIGHT_INPUT_DIM,):
        raise ValueError("feature_names must contain five entries.")
    if np.asarray(arrays["region_names"]).shape != (FLUSIGHT_N_REGIONS,):
        raise ValueError("region_names must contain 53 entries.")

    numeric_keys = ["history", "target", "target_counts", "history_counts", "population", "static", "adjacency"]
    for key in numeric_keys:
        values = np.asarray(arrays[key])
        if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
            raise ValueError(f"{key} must contain finite numeric values.")
    if (target < 0).any() or (np.asarray(arrays["target_counts"]) < 0).any():
        raise ValueError("target and target_counts must be non-negative.")
    if (np.asarray(arrays["population"]) <= 0).any():
        raise ValueError("population values must be positive.")
    domains = np.asarray(arrays["domains"], dtype=np.int64)
    if ((domains < 0) | (domains > 2)).any():
        raise ValueError("domains must use the existing model's domain indices 0, 1, or 2.")

    split = np.char.lower(np.asarray(arrays["split"]).astype(str))
    unknown = sorted(set(split.tolist()).difference(SPLIT_NAMES))
    if unknown:
        raise ValueError(f"Unknown split labels: {unknown}. Expected {list(SPLIT_NAMES)}.")
    empty = [name for name in SPLIT_NAMES if not np.any(split == name)]
    if empty:
        raise ValueError(f"Every benchmark split must be non-empty; empty splits: {empty}.")

    arrays["forecast_dates"] = _date_strings(arrays["forecast_dates"])
    arrays["target_end_dates"] = _date_strings(arrays["target_end_dates"])
    arrays["split"] = split.astype(str)
    arrays["region_names"] = _location_strings(arrays["region_names"])
    arrays["feature_names"] = np.asarray(arrays["feature_names"]).astype(str)
    return arrays


def load_benchmark_data(path: str | Path, max_samples_per_split: int | None = None) -> BenchmarkData:
    """Load, validate, and fit the only FluSight normalizer used in the run."""

    data_path = _resolve_path(path)
    arrays = _validate_arrays(load_arrays(data_path))
    indices: dict[str, np.ndarray] = {}
    for name in SPLIT_NAMES:
        split_indices = np.flatnonzero(arrays["split"] == name)
        if max_samples_per_split is not None:
            if max_samples_per_split < 1:
                raise ValueError("max_samples_per_split must be positive when supplied.")
            split_indices = split_indices[:max_samples_per_split]
        if len(split_indices) == 0:
            raise ValueError(f"Split {name!r} is empty after applying the sample cap.")
        indices[name] = split_indices

    # This is deliberately the sole fit on real FluSight data.  Validation,
    # calibration, and test all reuse these statistics unchanged.
    normalizer = Normalizer.fit(arrays["history"][indices["train"]], arrays["target"][indices["train"]])
    return BenchmarkData(arrays, indices, normalizer, data_path, _sha256_file(data_path))


def _make_loader(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    normalizer: Normalizer,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
) -> DataLoader:
    dataset = FluSightDataset(arrays, indices, normalizer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    return device


def _clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _model_config(values: dict[str, Any]) -> EpiMechConfig:
    d_model = int(values.get("d_model", 64))
    n_heads = int(values.get("n_heads", 4))
    if d_model % n_heads:
        raise ValueError("model.d_model must be divisible by model.n_heads.")
    return EpiMechConfig(
        input_dim=FLUSIGHT_INPUT_DIM,
        static_dim=FLUSIGHT_STATIC_DIM,
        n_controls=FLUSIGHT_N_CONTROLS,
        horizon=FLUSIGHT_HORIZON,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=int(values.get("n_layers", 2)),
        patch_len=int(values.get("patch_len", 4)),
        dropout=float(values.get("dropout", 0.1)),
        quantiles=tuple(float(value) for value in QUANTILES),
        residual_scale=float(values.get("residual_scale", 0.35)),
        anchor_to_persistence=bool(values.get("anchor_to_persistence", False)),
        anchor_weight=float(values.get("anchor_weight", 1.0)),
    )


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def fine_tune(
    model: EpiMechFoundation,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    normalizer: Normalizer,
    device: torch.device,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    patience: int,
    variant: str,
) -> dict[str, Any]:
    """Fine-tune with validation-only early stopping and best-checkpoint restore."""

    if epochs < 1:
        raise ValueError("Fine-tuning epochs must be at least 1.")
    if patience < 1:
        raise ValueError("early_stopping_patience must be at least 1.")
    model.set_target_scaling(normalizer.target_mean, normalizer.target_std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(epochs):
        model.train()
        train_sum = 0.0
        train_count = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            output = model(batch, return_aux=False)
            losses = total_loss(output, batch, model.config.quantiles)
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            batch_size = len(batch["history"])
            train_sum += float(losses["total"].detach()) * batch_size
            train_count += batch_size
        scheduler.step()

        model.eval()
        validation_sum = 0.0
        validation_count = 0
        with torch.no_grad():
            for batch in validation_loader:
                batch = _move_batch(batch, device)
                output = model(batch, return_aux=False)
                losses = total_loss(output, batch, model.config.quantiles)
                batch_size = len(batch["history"])
                validation_sum += float(losses["total"].detach()) * batch_size
                validation_count += batch_size
        train_loss = train_sum / max(train_count, 1)
        validation_loss = validation_sum / max(validation_count, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": validation_loss})
        print(f"[{variant}] epoch {epoch + 1:02d}/{epochs} train={train_loss:.6f} validation={validation_loss:.6f}")

        if validation_loss < best_val:
            best_val = validation_loss
            best_epoch = epoch + 1
            best_state = _clone_state_dict(model)
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            print(f"[{variant}] early stopping at epoch {epoch + 1}")
            break

    if best_state is None:
        raise RuntimeError("Fine-tuning did not produce a validation-selected checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    return {"history": history, "best_epoch": best_epoch, "best_validation_loss": best_val}


def _predict_quantiles(
    model: EpiMechFoundation,
    loader: DataLoader,
    normalizer: Normalizer,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return non-negative rate-scale predictions and targets in loader order."""

    model.eval()
    prediction_batches = []
    target_batches = []
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch, return_aux=False)
            prediction = normalizer.inverse_target(output["quantiles"]).cpu().numpy()
            target = normalizer.inverse_target(batch["target"]).cpu().numpy()
            prediction_batches.append(np.maximum(prediction, 0.0))
            target_batches.append(target)
    if not prediction_batches:
        raise ValueError("Cannot predict from an empty loader.")
    return np.concatenate(prediction_batches, axis=0), np.concatenate(target_batches, axis=0)


def _blend_persistence(quantiles: np.ndarray, anchor: np.ndarray, model_weight: float) -> np.ndarray:
    """Shift a quantile distribution so its median blends model and persistence."""
    if not 0.0 <= model_weight <= 1.0:
        raise ValueError("model_weight must be in [0, 1].")
    quantiles = np.asarray(quantiles, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    if anchor.ndim != 2 or anchor.shape[0] != quantiles.shape[0]:
        raise ValueError("anchor must have shape [N, R] matching quantiles.")
    median_index = int(np.flatnonzero(np.isclose(QUANTILES, 0.5))[0])
    median = quantiles[..., median_index]
    blended_median = model_weight * median + (1.0 - model_weight) * anchor[:, None, :]
    shift = blended_median - median
    return np.maximum(quantiles + shift[..., None], 0.0)


def select_persistence_weight(
    quantiles: np.ndarray,
    target: np.ndarray,
    anchor: np.ndarray,
    population: np.ndarray,
    weights: list[float] | tuple[float, ...],
) -> tuple[float, list[dict[str, float]]]:
    """Select the model/persistence median blend on validation WIS only."""
    if not weights:
        raise ValueError("At least one ensemble weight is required.")
    quantiles = np.asarray(quantiles, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    population = np.asarray(population, dtype=np.float64)
    scale = population[None, None, :] / 100_000.0
    target_counts = target * scale
    scoring = ScoringAdapter()
    records: list[dict[str, float]] = []
    best_weight = float(weights[0])
    best_wis = float("inf")
    for weight in weights:
        blended = _blend_persistence(quantiles, anchor, float(weight))
        blended_counts = blended * scale[..., None]
        wis = float(scoring.wis(target_counts.reshape(-1), blended_counts.reshape(-1, len(QUANTILES))))
        records.append({"model_weight": float(weight), "validation_wis": wis})
        if wis < best_wis:
            best_wis = wis
            best_weight = float(weight)
    return best_weight, records


def _conformal_order_statistic(scores: np.ndarray, alpha: float) -> tuple[float, int, int]:
    """Finite-sample split-conformal quantile for nonconformity scores."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("Conformal alpha must be in (0, 1).")
    ordered = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    if ordered.size == 0:
        raise ValueError("Cannot calibrate from an empty score array.")
    rank = int(math.ceil((ordered.size + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), ordered.size)
    return float(ordered[rank - 1]), rank, ordered.size


def calibrate_split_conformal(
    quantiles: np.ndarray,
    target: np.ndarray,
    *,
    median_coverage: float = 0.9,
    scale_mode: str = "absolute",
    scale_floor: float = 0.05,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit CQR corrections independently by horizon and symmetric quantile pair.

    Each pair ``(q, 1-q)`` uses the nonconformity score
    ``max(lower - y, y - upper)``.  In ``relative`` mode the score is divided
    by a prediction-level scale so that high-incidence calibration periods do
    not dominate interval corrections at low incidence.  The median is left
    unchanged and corrections can only widen the interval.
    """

    quantiles = np.asarray(quantiles, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if quantiles.shape[:-1] != target.shape or quantiles.shape[-1] != len(QUANTILES):
        raise ValueError("Calibration tensors must have shapes [N,4,53,23] and [N,4,53].")
    if target.shape[1] != FLUSIGHT_HORIZON:
        raise ValueError("Calibration requires four forecast horizons.")
    if not 0.0 < median_coverage < 1.0:
        raise ValueError("calibration.median_coverage must be in (0, 1).")
    if scale_mode not in {"absolute", "relative", "log"}:
        raise ValueError("scale_mode must be 'absolute', 'relative', or 'log'.")
    if scale_floor <= 0:
        raise ValueError("scale_floor must be positive.")

    adjusted = quantiles.copy()
    pair_records: list[dict[str, Any]] = []
    median_index = int(np.flatnonzero(np.isclose(QUANTILES, 0.5))[0])
    for horizon in range(FLUSIGHT_HORIZON):
        shifted = quantiles[:, horizon, :, :]
        for lower_index in range(median_index):
            upper_index = len(QUANTILES) - 1 - lower_index
            lower_quantile = float(QUANTILES[lower_index])
            upper_quantile = float(QUANTILES[upper_index])
            nominal_coverage = upper_quantile - lower_quantile
            alpha = 1.0 - nominal_coverage
            lower = shifted[:, :, lower_index]
            upper = shifted[:, :, upper_index]
            truth = target[:, horizon, :]
            if scale_mode == "relative":
                scale = np.maximum(np.abs(0.5 * (lower + upper)), float(scale_floor))
                scores = np.maximum(lower - truth, truth - upper) / scale
                correction_factor, rank, count = _conformal_order_statistic(scores, alpha)
                adjusted[:, horizon, :, lower_index] = np.maximum(lower - correction_factor * scale, 0.0)
                adjusted[:, horizon, :, upper_index] = np.maximum(upper + correction_factor * scale, 0.0)
                correction_value = correction_factor
            elif scale_mode == "log":
                log_lower = np.log1p(np.maximum(lower, 0.0))
                log_upper = np.log1p(np.maximum(upper, 0.0))
                log_truth = np.log1p(np.maximum(truth, 0.0))
                scores = np.maximum(log_lower - log_truth, log_truth - log_upper)
                correction_value, rank, count = _conformal_order_statistic(scores, alpha)
                adjusted[:, horizon, :, lower_index] = np.maximum(np.expm1(np.maximum(log_lower - correction_value, 0.0)), 0.0)
                adjusted[:, horizon, :, upper_index] = np.maximum(np.expm1(log_upper + correction_value), 0.0)
            else:
                scores = np.maximum(lower - truth, truth - upper)
                correction_value, rank, count = _conformal_order_statistic(scores, alpha)
                adjusted[:, horizon, :, lower_index] = np.maximum(lower - correction_value, 0.0)
                adjusted[:, horizon, :, upper_index] = np.maximum(upper + correction_value, 0.0)
            pair_records.append(
                {
                    "horizon": horizon + 1,
                    "lower_index": lower_index,
                    "upper_index": upper_index,
                    "lower_quantile": lower_quantile,
                    "upper_quantile": upper_quantile,
                    "nominal_coverage": nominal_coverage,
                    "alpha": alpha,
                    "finite_sample_rank": rank,
                    "n_scores": count,
                    "scale_mode": scale_mode,
                    "scale_floor": float(scale_floor),
                    "correction": float(correction_value),
                }
            )

        # A horizon-specific absolute-error quantile is recorded for diagnostics
        # and for the optional median-centered interval.  It does not alter the
        # median point forecast or any quantile-pair correction above.
        median = quantiles[:, horizon, :, median_index]
        median_scores = np.abs(target[:, horizon, :] - median)
        median_correction, median_rank, median_count = _conformal_order_statistic(
            median_scores, 1.0 - median_coverage
        )
        pair_records.append(
            {
                "horizon": horizon + 1,
                "type": "median_absolute_error_diagnostic",
                "nominal_coverage": median_coverage,
                "finite_sample_rank": median_rank,
                "n_scores": median_count,
                "correction": median_correction,
            }
        )

    adjustments = {
        "method": "split_conformal_cqr",
        "group_by": ["horizon", "quantile_pair"],
        "n_calibration_windows": int(target.shape[0]),
        "n_calibration_cells": int(target.size),
        "quantiles": QUANTILES.tolist(),
        "median_index": median_index,
        "median_coverage": median_coverage,
        "scale_mode": scale_mode,
        "scale_floor": float(scale_floor),
        "pairs": pair_records,
        "postprocessing": "clip_at_zero_then_sort_quantiles",
    }
    return adjustments, adjusted


def apply_conformal_adjustments(quantiles: np.ndarray, adjustments: dict[str, Any]) -> np.ndarray:
    """Apply frozen calibration corrections to new predictions."""

    quantiles = np.asarray(quantiles, dtype=np.float64)
    if quantiles.shape[-1] != len(QUANTILES) or quantiles.shape[1] != FLUSIGHT_HORIZON:
        raise ValueError("Test quantiles must have shape [N,4,53,23].")
    adjusted = quantiles.copy()
    for pair in adjustments["pairs"]:
        if "lower_index" not in pair:
            continue
        horizon = int(pair["horizon"]) - 1
        lower_index = int(pair["lower_index"])
        upper_index = int(pair["upper_index"])
        correction = float(pair["correction"])
        scale_mode = str(pair.get("scale_mode", "absolute"))
        if scale_mode == "relative":
            current_lower = adjusted[:, horizon, :, lower_index]
            current_upper = adjusted[:, horizon, :, upper_index]
            scale = np.maximum(np.abs(0.5 * (current_lower + current_upper)), float(pair.get("scale_floor", 0.05)))
            adjusted[:, horizon, :, lower_index] = np.maximum(current_lower - correction * scale, 0.0)
            adjusted[:, horizon, :, upper_index] = np.maximum(current_upper + correction * scale, 0.0)
        elif scale_mode == "log":
            current_lower = adjusted[:, horizon, :, lower_index]
            current_upper = adjusted[:, horizon, :, upper_index]
            adjusted[:, horizon, :, lower_index] = np.maximum(
                np.expm1(np.maximum(np.log1p(np.maximum(current_lower, 0.0)) - correction, 0.0)), 0.0
            )
            adjusted[:, horizon, :, upper_index] = np.maximum(
                np.expm1(np.log1p(np.maximum(current_upper, 0.0)) + correction), 0.0
            )
        else:
            adjusted[:, horizon, :, lower_index] = np.maximum(
                adjusted[:, horizon, :, lower_index] - correction, 0.0
            )
            adjusted[:, horizon, :, upper_index] = np.maximum(
                adjusted[:, horizon, :, upper_index] + correction, 0.0
            )
    adjusted = np.maximum(adjusted, 0.0)
    return np.sort(adjusted, axis=-1)


def _observed_feature(feature_names: Iterable[str]) -> tuple[int, bool, str]:
    names = [str(name) for name in feature_names]
    preferred = ("observed_burden", "observed", "burden", "hospitalization", "incidence")
    for index, name in enumerate(names):
        lowered = name.lower()
        if any(token in lowered for token in preferred):
            return index, ("log" in lowered), name
    return 0, ("log" in names[0].lower()), names[0]


def _history_observed_rates(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    normalizer: Normalizer,
) -> tuple[np.ndarray, dict[str, Any]]:
    feature_index, log_transform, feature_name = _observed_feature(arrays["feature_names"])
    if "history_counts" in arrays:
        raw = arrays["history_counts"][indices].astype(np.float64)
        metadata = {"feature_index": feature_index, "feature_name": "history_counts", "log_transform": False, "unit": "weekly_hospitalizations"}
        return np.maximum(raw, 0.0), metadata
    raw = arrays["history"][indices, :, :, feature_index].astype(np.float64)
    raw = raw * float(normalizer.feature_std[feature_index]) + float(normalizer.feature_mean[feature_index])
    if log_transform:
        raw = np.expm1(raw)
    raw = np.maximum(raw, 0.0)
    metadata = {"feature_index": feature_index, "feature_name": feature_name, "log_transform": log_transform, "unit": "reconstructed_feature"}
    return raw, metadata


def point_baselines(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    normalizer: Normalizer,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Construct persistence and 52-week seasonal-naive point forecasts."""

    history, observed_metadata = _history_observed_rates(arrays, indices, normalizer)
    persistence = np.repeat(history[:, -1:, :], FLUSIGHT_HORIZON, axis=1)
    # The 52-week history begins with the seasonal counterpart of horizon 1.
    seasonal_naive = history[:, :FLUSIGHT_HORIZON, :]
    quantile_predictions = {
        "persistence": np.repeat(persistence[..., None], len(QUANTILES), axis=-1),
        "seasonal_naive": np.repeat(seasonal_naive[..., None], len(QUANTILES), axis=-1),
    }
    metadata = {
        "observed_feature": observed_metadata,
        "persistence": "repeat the last observed weekly rate for horizons 1-4",
        "seasonal_naive": "use history positions 0,1,2,3 for horizons 1,2,3,4 (52-week lag)",
        "intervals": "degenerate point distributions; all 23 quantiles equal the point forecast",
    }
    return quantile_predictions, metadata


def _baseline_manifest(directory: str | Path) -> dict[str, Any]:
    path = _resolve_path(directory)
    if not path.exists():
        return {"path": str(path), "exists": False, "n_files": 0, "sha256": None, "files": []}
    files = sorted(path.glob("*.csv"))
    records = [{"file": file.name, "sha256": _sha256_file(file)} for file in files]
    aggregate_input = "\n".join(f"{record['file']}:{record['sha256']}" for record in records)
    aggregate = hashlib.sha256(aggregate_input.encode("utf-8")).hexdigest() if records else None
    return {
        "path": str(path),
        "exists": True,
        "n_files": len(files),
        "sha256": aggregate,
        "files": records,
    }


def load_official_baseline(
    directory: str | Path,
    forecast_dates: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load official Flusight-baseline quantiles in wide form.

    When ``forecast_dates`` is provided, only files for those test origins are
    read.  Point rows are ignored because the benchmark evaluates the official
    23-quantile distribution.
    """

    path = _resolve_path(directory)
    if not path.exists():
        return pd.DataFrame(columns=BASELINE_KEYS + QUANTILE_COLUMNS)
    requested = None if forecast_dates is None else set(str(value) for value in forecast_dates)
    frames = []
    for file in sorted(path.glob("*.csv")):
        file_date = file.name[:10]
        if requested is not None and file_date not in requested:
            continue
        frame = pd.read_csv(
            file,
            dtype={"forecast_date": str, "target_end_date": str, "location": str, "type": str, "quantile": str},
        )
        required = {"forecast_date", "target", "target_end_date", "location", "type", "quantile", "value"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Official baseline file {file} is missing required columns.")
        frame = frame.loc[frame["type"].str.lower() == "quantile"].copy()
        if frame.empty:
            continue
        horizon = frame["target"].str.extract(r"^(\d+)\s+wk ahead inc flu hosp$", expand=False)
        frame = frame.loc[horizon.notna()].copy()
        frame["horizon"] = horizon.loc[horizon.notna()].astype(int)
        frame["quantile"] = pd.to_numeric(frame["quantile"], errors="coerce")
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        frame["forecast_date"] = _date_strings(frame["forecast_date"].to_numpy())
        frame["target_end_date"] = _date_strings(frame["target_end_date"].to_numpy())
        frame["location"] = _location_strings(frame["location"].to_numpy())
        frame = frame.loc[frame["quantile"].isin(QUANTILES)]
        if frame.empty:
            continue
        wide = frame.pivot_table(
            index=BASELINE_KEYS,
            columns="quantile",
            values="value",
            aggfunc="first",
        ).reset_index()
        rename = {
            float(quantile): f"q_{float(quantile):.3f}"
            for quantile in wide.columns
            if quantile not in BASELINE_KEYS
        }
        wide = wide.rename(columns=rename)
        frames.append(wide)
    if not frames:
        return pd.DataFrame(columns=BASELINE_KEYS + QUANTILE_COLUMNS)
    combined = pd.concat(frames, ignore_index=True)
    complete = combined.dropna(subset=QUANTILE_COLUMNS)
    return complete[BASELINE_KEYS + QUANTILE_COLUMNS].drop_duplicates(BASELINE_KEYS)


def _test_metadata(data: BenchmarkData) -> pd.DataFrame:
    arrays = data.arrays
    indices = data.indices["test"]
    rows = []
    for sample_index in indices:
        for horizon in range(FLUSIGHT_HORIZON):
            for region in range(FLUSIGHT_N_REGIONS):
                rows.append(
                    {
                        "sample_index": int(sample_index),
                        "forecast_date": str(arrays["forecast_dates"][sample_index]),
                        "target_end_date": str(arrays["target_end_dates"][sample_index, horizon]),
                        "location": str(arrays["location"][region]),
                        "horizon": horizon + 1,
                        "actual": float(arrays["target_counts"][sample_index, horizon, region]),
                    }
                )
    return pd.DataFrame(rows)


def _prediction_frame(metadata: pd.DataFrame, quantiles: np.ndarray) -> pd.DataFrame:
    frame = metadata.copy()
    flat = np.asarray(quantiles, dtype=np.float64).reshape(len(metadata), len(QUANTILES))
    for index, column in enumerate(QUANTILE_COLUMNS):
        frame[column] = flat[:, index]
    return frame


def _frame_quantiles(frame: pd.DataFrame, suffix: str = "") -> np.ndarray:
    columns = [f"{column}{suffix}" if suffix else column for column in QUANTILE_COLUMNS]
    return np.sort(frame[columns].to_numpy(dtype=np.float64), axis=1)


class ScoringAdapter:
    """Lazy bridge to :mod:`epifoundation.evaluation.scoring`.

    The scoring module is owned by a parallel workstream and may not exist yet.
    We call its conventional public names when available and otherwise use the
    same standard WIS/relative-WIS/coverage definitions locally so the benchmark
    remains runnable.  Every successful external call is counted in metadata.
    """

    def __init__(self) -> None:
        try:
            from ..evaluation import scoring as scoring_module
        except (ImportError, ModuleNotFoundError):
            scoring_module = None
        self.module = scoring_module
        self.backend = "epifoundation.evaluation.scoring" if scoring_module is not None else "internal_fallback"
        self.calls = 0
        self.fallbacks: list[str] = []

    def _function(self, names: tuple[str, ...]) -> Callable[..., Any] | None:
        if self.module is None:
            return None
        for name in names:
            candidate = getattr(self.module, name, None)
            if callable(candidate):
                return candidate
        return None

    @staticmethod
    def _number(value: Any, key: str = "wis") -> float | None:
        if isinstance(value, dict):
            for candidate in (key, "value", "score"):
                if candidate in value:
                    try:
                        return float(value[candidate])
                    except (TypeError, ValueError):
                        pass
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def wis(self, actual: np.ndarray, predictions: np.ndarray) -> float:
        actual = np.asarray(actual, dtype=np.float64).reshape(-1)
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, len(QUANTILES))
        function = self._function(("weighted_interval_score", "wis", "compute_wis", "weighted_interval_score_quantiles"))
        if function is not None:
            attempts = (
                lambda: function(actual, predictions, QUANTILES),
                lambda: function(actual, predictions, quantiles=QUANTILES),
                lambda: function(actual, predictions),
            )
            for attempt in attempts:
                try:
                    value = self._number(attempt())
                except Exception:
                    continue
                if value is not None and np.isfinite(value):
                    self.calls += 1
                    return value
            self.fallbacks.append("weighted_interval_score")
        return self._wis_fallback(actual, predictions)

    def relative_wis(
        self,
        actual: np.ndarray,
        model_predictions: np.ndarray,
        baseline_predictions: np.ndarray,
    ) -> float | None:
        actual = np.asarray(actual, dtype=np.float64).reshape(-1)
        model_predictions = np.asarray(model_predictions, dtype=np.float64).reshape(-1, len(QUANTILES))
        baseline_predictions = np.asarray(baseline_predictions, dtype=np.float64).reshape(-1, len(QUANTILES))
        function = self._function(("relative_weighted_interval_score", "relative_wis", "compute_relative_wis"))
        if function is not None:
            attempts = (
                lambda: function(actual, model_predictions, baseline_predictions, QUANTILES),
                lambda: function(actual, model_predictions, baseline_predictions, quantiles=QUANTILES),
                lambda: function(actual, model_predictions, baseline_predictions),
            )
            for attempt in attempts:
                try:
                    value = self._number(attempt(), key="relative_wis")
                except Exception:
                    continue
                if value is not None and np.isfinite(value):
                    self.calls += 1
                    return value
            self.fallbacks.append("relative_weighted_interval_score")
        baseline_wis = self.wis(actual, baseline_predictions)
        if baseline_wis <= 0.0:
            return None
        return self.wis(actual, model_predictions) / baseline_wis

    def coverage(self, actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        actual = np.asarray(actual, dtype=np.float64).reshape(-1)
        lower = np.asarray(lower, dtype=np.float64).reshape(-1)
        upper = np.asarray(upper, dtype=np.float64).reshape(-1)
        function = self._function(("interval_coverage", "coverage", "compute_coverage", "quantile_coverage"))
        if function is not None:
            for attempt in (
                lambda: function(actual, lower, upper),
                lambda: function(actual, lower, upper, quantiles=(float(QUANTILES[0]), float(QUANTILES[-1]))),
            ):
                try:
                    value = self._number(attempt(), key="coverage")
                except Exception:
                    continue
                if value is not None and np.isfinite(value):
                    self.calls += 1
                    return value
            self.fallbacks.append("interval_coverage")
        return float(np.mean((actual >= lower) & (actual <= upper)))

    @staticmethod
    def _wis_fallback(actual: np.ndarray, predictions: np.ndarray) -> float:
        median_index = int(np.flatnonzero(np.isclose(QUANTILES, 0.5))[0])
        median = predictions[:, median_index]
        weighted_sum = 0.5 * np.abs(actual - median)
        for lower_index in range(median_index):
            upper_index = len(QUANTILES) - 1 - lower_index
            alpha = float(QUANTILES[upper_index] - QUANTILES[lower_index])
            lower = predictions[:, lower_index]
            upper = predictions[:, upper_index]
            interval_score = (upper - lower) + (2.0 / alpha) * np.maximum(lower - actual, 0.0) + (2.0 / alpha) * np.maximum(actual - upper, 0.0)
            weighted_sum += (alpha / 2.0) * interval_score
        return float(np.mean(weighted_sum) / (median_index + 0.5))


def _metrics(
    actual: np.ndarray,
    quantiles: np.ndarray,
    scoring: ScoringAdapter,
    horizons: np.ndarray | None = None,
) -> dict[str, Any]:
    actual_array = np.asarray(actual, dtype=np.float64)
    prediction_array = np.sort(np.asarray(quantiles, dtype=np.float64), axis=-1)
    if actual_array.shape != prediction_array.shape[:-1]:
        raise ValueError("Actual and quantile prediction shapes do not align.")
    actual_flat = actual_array.reshape(-1)
    prediction_flat = prediction_array.reshape(-1, len(QUANTILES))
    median = prediction_flat[:, int(np.flatnonzero(np.isclose(QUANTILES, 0.5))[0])]
    error = median - actual_flat
    result: dict[str, Any] = {
        "n_predictions": int(actual_flat.size),
        "wis": scoring.wis(actual_flat, prediction_flat),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.sum(np.abs(error)) / max(np.sum(np.abs(actual_flat)), 1e-12)),
        "coverage": {},
        "interval_width": {},
    }
    for label, (lower_quantile, upper_quantile) in INTERVAL_LEVELS.items():
        lower_index = int(np.flatnonzero(np.isclose(QUANTILES, lower_quantile))[0])
        upper_index = int(np.flatnonzero(np.isclose(QUANTILES, upper_quantile))[0])
        lower = prediction_flat[:, lower_index]
        upper = prediction_flat[:, upper_index]
        result["coverage"][label] = scoring.coverage(actual_flat, lower, upper)
        result["interval_width"][label] = float(np.mean(upper - lower))

    if horizons is not None and actual_array.ndim >= 2:
        horizon_flat = np.broadcast_to(horizons, actual_array.shape).reshape(-1)
        by_horizon = {}
        for horizon in sorted(np.unique(horizon_flat).tolist()):
            selected = horizon_flat == horizon
            by_horizon[str(int(horizon))] = _metrics(
                actual_flat[selected], prediction_flat[selected], scoring, horizons=None
            )
        result["by_horizon"] = by_horizon
    return result


def _split_summary(data: BenchmarkData) -> dict[str, Any]:
    arrays = data.arrays
    summary = {}
    for name in SPLIT_NAMES:
        indices = data.indices[name]
        dates = arrays["forecast_dates"][indices]
        target_dates = arrays["target_end_dates"][indices]
        summary[name] = {
            "n_windows": int(len(indices)),
            "n_cells": int(len(indices) * FLUSIGHT_HORIZON * FLUSIGHT_N_REGIONS),
            "forecast_date_min": min(dates.tolist()),
            "forecast_date_max": max(dates.tolist()),
            "target_end_date_min": min(target_dates.reshape(-1).tolist()),
            "target_end_date_max": max(target_dates.reshape(-1).tolist()),
        }
    return summary


def _save_checkpoint(
    path: Path,
    model: EpiMechFoundation,
    model_config: EpiMechConfig,
    normalizer: Normalizer,
    metadata: dict[str, Any],
    calibration: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": _clone_state_dict(model),
        "config": asdict(model_config),
        "normalizer": normalizer.to_dict(),
        "metadata": metadata,
    }
    if calibration is not None:
        payload["calibration"] = calibration
    torch.save(payload, path)


def _long_predictions(metadata: pd.DataFrame, quantiles: np.ndarray) -> pd.DataFrame:
    flat = np.asarray(quantiles, dtype=np.float64).reshape(len(metadata), len(QUANTILES))
    frames = []
    for index, quantile in enumerate(QUANTILES):
        frame = metadata[["forecast_date", "target_end_date", "location", "horizon"]].copy()
        frame["target"] = frame["horizon"].map(lambda value: f"{int(value)} wk ahead inc flu hosp")
        frame["type"] = "quantile"
        frame["quantile"] = f"{quantile:.3f}"
        frame["value"] = flat[:, index]
        frames.append(frame[["forecast_date", "target", "target_end_date", "location", "type", "quantile", "value"]])
    return pd.concat(frames, ignore_index=True)


def _plot_forecast(
    output_path: Path,
    metadata: pd.DataFrame,
    quantiles: np.ndarray,
    official_common: pd.DataFrame | None,
) -> None:
    import matplotlib.pyplot as plt

    frame = _prediction_frame(metadata, quantiles)
    origin = str(frame["forecast_date"].min())
    subset = frame.loc[frame["forecast_date"] == origin]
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
    plt.plot(x, aggregate["median"], marker="o", label="EpiMech-FM median")
    if official_common is not None and not official_common.empty:
        baseline_subset = official_common.loc[official_common["forecast_date"] == origin]
        if not baseline_subset.empty:
            baseline = baseline_subset.groupby("horizon", as_index=False).agg(median=(f"{QUANTILE_COLUMNS[11]}_baseline", "mean"))
            plt.plot(baseline["horizon"], baseline["median"], marker="s", linestyle="--", label="FluSight baseline median")
    plt.xlabel("Forecast horizon (weeks)")
    plt.ylabel("Weekly laboratory-confirmed influenza hospitalizations")
    plt.title(f"FluSight test forecast — origin {origin}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _format_number(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def _write_report(
    path: Path,
    metrics: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    data = metadata["data"]
    split = metadata["split"]
    model_config = metadata.get("model_config", metadata.get("model", {}))
    comparison = metrics.get("comparisons", {}).get("epimech_fm_vs_flusight_baseline", {})
    lines = [
        "# FluSight benchmark report",
        "",
        f"- Run mode: **{metadata['run_mode']}**",
        f"- Created (UTC): {metadata['created_at']}",
        f"- Primary model: `{metrics['primary_model']}`",
        f"- Quantiles: {len(QUANTILES)} (0.010 through 0.990)",
        "",
        "## Data provenance",
        "",
        f"- NPZ: `{data['path']}`",
        f"- NPZ SHA-256: `{data['sha256']}`",
        f"- DOI: {data.get('doi') or 'not supplied'}",
        f"- License: {data.get('license') or 'not supplied'}",
        f"- Target unit: {data.get('target_unit') or 'weekly hospitalizations per 100,000'}",
        f"- Official baseline directory: `{data['official_baseline']['path']}`",
        f"- Official baseline manifest SHA-256: `{data['official_baseline']['sha256'] or 'n/a'}`",
        "",
        "## Leakage-controlled protocol",
        "",
        "1. Fit history/target normalization on `train` only; reuse it unchanged for every other split.",
        "2. Run masked reconstruction pretraining on deterministic FluSight-shaped synthetic data.",
        "3. Fine-tune on `train`; select the checkpoint and stopping epoch on `validation` only.",
        "4. Fit split-conformal CQR corrections on `calibration`, grouped by horizon and symmetric quantile pair.",
        "5. Freeze both pretrained and no-pretrain models, then score `test` once. No test-driven tuning is performed.",
        "",
        "| Split | Windows | Cells | Forecast-date range | Target-end range |",
        "|---|---:|---:|---|---|",
    ]
    for name in SPLIT_NAMES:
        values = split[name]
        lines.append(
            f"| {name} | {values['n_windows']} | {values['n_cells']} | "
            f"{values['forecast_date_min']} to {values['forecast_date_max']} | "
            f"{values['target_end_date_min']} to {values['target_end_date_max']} |"
        )
    lines.extend(
        [
            "",
            "## Model and reproducibility",
            "",
            f"- Seed: `{metadata['seed']}`",
            f"- Synthetic seed: `{metadata['synthetic_seed']}`",
            f"- Device: `{metadata['device']}`",
            f"- Ensemble enabled: `{metadata.get('ensemble', {}).get('enabled', False)}`",
            f"- Validation-selected model weights: `{metadata.get('ensemble', {}).get('selected_model_weights', {})}`",
            f"- Scoring backend: `{metadata['scoring']['backend']}` ({metadata['scoring']['external_calls']} external calls)",
            "- Model configuration:",
            "",
            "```json",
            json.dumps(model_config, ensure_ascii=False, indent=2, default=_json_default),
            "```",
            "",
            "## Test metrics",
            "",
            "| Model | WIS | Relative WIS vs official | Coverage 50% | Coverage 90% | Coverage 95% | MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, values in metrics["models"].items():
        if values is None:
            continue
        relative = "n/a"
        if name == "epimech_fm":
            relative = _format_number(comparison.get("relative_wis"))
        elif name == "epimech_fm_no_pretrain":
            ablation_comparison = metrics.get("comparisons", {}).get("no_pretrain_vs_pretrained", {})
            relative = _format_number(ablation_comparison.get("relative_wis"))
        lines.append(
            f"| {name} | {_format_number(values.get('wis'))} | {relative} | "
            f"{_format_number(values.get('coverage', {}).get('50%'))} | "
            f"{_format_number(values.get('coverage', {}).get('90%'))} | "
            f"{_format_number(values.get('coverage', {}).get('95%'))} | "
            f"{_format_number(values.get('mae'))} |"
        )
    lines.extend(
        [
            "",
            f"Official baseline alignment uses **{comparison.get('n_common_cells', 0)}** common test origin/location/horizon cells. "
            "Relative WIS is the model WIS divided by official-baseline WIS on exactly those cells; values below 1 are better.",
            "",
            "## Baselines and ablation",
            "",
            "- Persistence repeats the latest observed weekly hospitalization count.",
            "- Seasonal naive uses the corresponding week from the 52-week history.",
            "- The official `Flusight-baseline` distribution is read from CSV and aligned on common test keys.",
            "- `epimech_fm_no_pretrain` uses the same initial weights, normalizer, fine-tuning budget, validation early stopping, and calibration protocol without synthetic pretraining.",
            "",
            "## Calibration",
            "",
            f"- Method: `{metadata['calibration']['epimech_fm']['method']}`",
            f"- Grouping: {', '.join(metadata['calibration']['epimech_fm']['group_by'])}",
            f"- Calibration windows: {metadata['calibration']['epimech_fm']['n_calibration_windows']}",
            f"- Quantile-pair corrections: {sum('lower_index' in pair for pair in metadata['calibration']['epimech_fm']['pairs'])}",
            "",
            "## Artifacts",
            "",
            "- `predictions.csv`: primary model in official FluSight long format (23 quantile rows per cell).",
            "- `predictions_no_pretrain.csv`: no-pretrain ablation in the same format.",
            "- `metrics.json`: overall, horizon-grouped, aligned-baseline, and provenance metrics.",
            "- `forecast.png`: location-mean test forecast for the earliest test origin.",
            "- `checkpoints/`: pretraining, primary, and ablation checkpoints with scaler and calibration state.",
            "",
            "## Limitations",
            "",
            "This benchmark is a research forecasting evaluation, not clinical guidance. Final revised truth is not a complete as-of archive; the data adapter's reporting-delay and embargo choices remain relevant. A smoke run uses a capped synthetic fixture and must not be interpreted as real-world FluSight performance.",
            "",
        ]
    )
    if metadata["scoring"]["backend"] == "internal_fallback":
        lines.extend(
            [
                "> Scoring note: `epifoundation.evaluation.scoring` was not importable in this run, so the benchmark used its standard internal WIS/relative-WIS/coverage fallback. The lazy import will use the shared scorer when available.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _apply_smoke_overrides(config: dict[str, Any]) -> None:
    config["batch_size"] = min(int(config.get("batch_size", 32)), 8)
    config["epochs"] = 1
    config["pretrain_epochs"] = 1
    config.setdefault("synthetic", {})["n_samples"] = 8
    config.setdefault("model", {}).update({"d_model": 16, "n_heads": 2, "n_layers": 1, "dropout": 0.0})


def run_flusight_benchmark(
    config_path: str | Path,
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    device_value: str | None = None,
    *,
    epochs: int | None = None,
    pretrain_epochs: int | None = None,
    synthetic_samples: int | None = None,
    max_samples_per_split: int | None = None,
    baseline_dir: str | Path | None = None,
    seed: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run the complete FluSight benchmark and return ``metrics.json`` content."""

    config_path = _resolve_path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if smoke:
        _apply_smoke_overrides(config)

    run_seed = int(seed if seed is not None else config.get("seed", 42))
    set_seed(run_seed)
    device = resolve_device(str(device_value or config.get("device", "auto")))
    data_path = _resolve_path(data_path or config.get("data", {}).get("path", "artifacts/flusight_benchmark/flusight_data.npz"))
    output_dir = _resolve_path(output_dir or config.get("output", {}).get("dir", "artifacts/flusight_benchmark"))
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = _resolve_path(
        baseline_dir
        or config.get("baseline", {}).get("dir", "data/raw/flusight/extracted/cdcepi-Flusight-forecast-data-c42804d/data-forecasts/Flusight-baseline")
    )

    data = load_benchmark_data(data_path, max_samples_per_split=max_samples_per_split)
    batch_size = int(config.get("batch_size", 32))
    num_workers = int(config.get("num_workers", 0))
    learning_rate = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))
    grad_clip = float(config.get("grad_clip", 1.0))
    total_epochs = int(epochs if epochs is not None else config.get("epochs", 30))
    total_pretrain_epochs = int(pretrain_epochs if pretrain_epochs is not None else config.get("pretrain_epochs", 8))
    patience = int(config.get("early_stopping_patience", 6))

    loaders = {
        name: _make_loader(
            data.arrays,
            data.indices[name],
            data.normalizer,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=(name == "train"),
        )
        for name in SPLIT_NAMES
    }

    synthetic_values = config.get("synthetic", {})
    synthetic_seed = int(synthetic_values.get("seed", run_seed))
    synthetic_config = SyntheticPretrainConfig(
        n_samples=int(synthetic_samples if synthetic_samples is not None else synthetic_values.get("n_samples", 256)),
        seed=synthetic_seed,
    )
    synthetic_path = output_dir / "synthetic_pretrain.npz"
    synthetic_arrays = generate_synthetic_pretrain_data(synthetic_config, synthetic_path)
    synthetic_sha256 = _sha256_file(synthetic_path)

    model_config = _model_config(config.get("model", {}))
    set_seed(run_seed)
    pretrained_model = EpiMechFoundation(model_config).to(device)
    initial_state = _clone_state_dict(pretrained_model)

    pretrain_loader, synthetic_normalizer = synthetic_pretrain_loader(
        synthetic_arrays, batch_size=batch_size, num_workers=num_workers
    )
    set_seed(synthetic_seed)
    pretrain_history = masked_pretrain(
        pretrained_model,
        pretrain_loader,
        device,
        epochs=total_pretrain_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        mask_ratio=float(config.get("mask_ratio", 0.2)),
        grad_clip=grad_clip,
    )

    metadata_base: dict[str, Any] = {
        "benchmark": "FluSight hospitalization forecasting",
        "run_mode": "smoke" if smoke else "full",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(data.data_path),
        "data_sha256": data.data_sha256,
        "synthetic_sha256": synthetic_sha256,
        "seed": run_seed,
        "synthetic_seed": synthetic_seed,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "model_config": asdict(model_config),
        "quantiles": QUANTILES.tolist(),
        "normalizer_fit_split": "train",
        "normalizer": data.normalizer.to_dict(),
        "test_policy": "frozen after validation selection and calibration; no test-driven tuning",
    }
    _save_checkpoint(
        output_dir / "checkpoints" / "synthetic_pretrain.pt",
        pretrained_model,
        model_config,
        synthetic_normalizer,
        {**metadata_base, "stage": "synthetic_masked_pretraining"},
    )

    # Reset the RNG so both variants see the same fine-tuning shuffle order.
    set_seed(run_seed + 1001)
    pretrained_training = fine_tune(
        pretrained_model,
        loaders["train"],
        loaders["validation"],
        data.normalizer,
        device,
        epochs=total_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        patience=patience,
        variant="pretrained",
    )

    set_seed(run_seed)
    no_pretrain_model = EpiMechFoundation(model_config).to(device)
    no_pretrain_model.load_state_dict(initial_state)
    set_seed(run_seed + 1001)
    no_pretrain_training = fine_tune(
        no_pretrain_model,
        loaders["train"],
        loaders["validation"],
        data.normalizer,
        device,
        epochs=total_epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        patience=patience,
        variant="no-pretrain",
    )

    ensemble_config = config.get("ensemble", {})
    ensemble_enabled = bool(ensemble_config.get("enabled", False)) and "anchor_rate" in data.arrays
    ensemble_grid = [float(value) for value in ensemble_config.get("model_weight_grid", [0.0, 0.25, 0.5, 0.75, 1.0])]
    ensemble_weights: dict[str, float] = {}
    ensemble_validation: dict[str, list[dict[str, float]]] = {}
    if ensemble_enabled:
        validation_anchor = data.arrays["anchor_rate"][data.indices["validation"]]
        for name, model in (("epimech_fm", pretrained_model), ("epimech_fm_no_pretrain", no_pretrain_model)):
            validation_quantiles, validation_targets = _predict_quantiles(model, loaders["validation"], data.normalizer, device)
            weight, records = select_persistence_weight(
                validation_quantiles,
                validation_targets,
                validation_anchor,
                data.arrays["population"],
                ensemble_grid,
            )
            ensemble_weights[name] = weight
            ensemble_validation[name] = records
            print(f"[ensemble:{name}] validation-selected model_weight={weight:.3f}")

    calibration_predictions: dict[str, np.ndarray] = {}
    calibration_targets: dict[str, np.ndarray] = {}
    calibration_adjustments: dict[str, dict[str, Any]] = {}
    calibration_enabled = bool(config.get("calibration", {}).get("enabled", True))
    configured_splits = config.get("calibration", {}).get("split", "calibration")
    calibration_splits = [configured_splits] if isinstance(configured_splits, str) else list(configured_splits)
    calibration_splits = [str(value) for value in calibration_splits]
    if not calibration_splits or any(value not in loaders for value in calibration_splits):
        raise ValueError(f"Unknown calibration split(s): {calibration_splits}")
    calibration_anchor = np.concatenate(
        [data.arrays["anchor_rate"][data.indices[split]] for split in calibration_splits], axis=0
    ) if ensemble_enabled else None
    for name, model in (("epimech_fm", pretrained_model), ("epimech_fm_no_pretrain", no_pretrain_model)):
        prediction_parts = []
        target_parts = []
        for split in calibration_splits:
            split_predictions, split_targets = _predict_quantiles(model, loaders[split], data.normalizer, device)
            prediction_parts.append(split_predictions)
            target_parts.append(split_targets)
        predictions = np.concatenate(prediction_parts, axis=0)
        targets = np.concatenate(target_parts, axis=0)
        if ensemble_enabled:
            predictions = _blend_persistence(predictions, calibration_anchor, ensemble_weights[name])
        if calibration_enabled:
            adjustments, _ = calibrate_split_conformal(
                predictions,
                targets,
                median_coverage=float(config.get("calibration", {}).get("median_coverage", 0.9)),
                scale_mode=str(config.get("calibration", {}).get("scale_mode", "absolute")),
                scale_floor=float(config.get("calibration", {}).get("scale_floor", 0.05)),
            )
        else:
            adjustments = {
                "method": "disabled",
                "group_by": [],
                "n_calibration_windows": int(targets.shape[0]),
                "n_calibration_cells": int(targets.size),
                "quantiles": QUANTILES.tolist(),
                "median_index": 11,
                "median_coverage": float(config.get("calibration", {}).get("median_coverage", 0.9)),
                "pairs": [],
                "postprocessing": "clip_at_zero_then_sort_quantiles",
            }
        calibration_predictions[name] = predictions
        calibration_targets[name] = targets
        adjustments["splits"] = calibration_splits
        calibration_adjustments[name] = adjustments
        print(
            f"[calibration:{name}] "
            + ("disabled" if not calibration_enabled else f"fitted {sum('lower_index' in pair for pair in adjustments['pairs'])} horizon/pair corrections")
        )

    # Freeze before the first and only test forward pass for each model.
    pretrained_model.eval().requires_grad_(False)
    no_pretrain_model.eval().requires_grad_(False)
    test_metadata = _test_metadata(data)
    test_horizons = np.broadcast_to(
        np.arange(1, FLUSIGHT_HORIZON + 1, dtype=np.int64)[None, :, None],
        data.arrays["target"][data.indices["test"]].shape,
    )
    test_quantiles: dict[str, np.ndarray] = {}
    test_targets: dict[str, np.ndarray] = {}
    population_scale = (data.arrays["population"][None, None, :] / 100_000.0).astype(np.float64)
    test_anchor = data.arrays["anchor_rate"][data.indices["test"]] if ensemble_enabled else None
    for name, model in (("epimech_fm", pretrained_model), ("epimech_fm_no_pretrain", no_pretrain_model)):
        raw_predictions, targets = _predict_quantiles(model, loaders["test"], data.normalizer, device)
        if ensemble_enabled:
            raw_predictions = _blend_persistence(raw_predictions, test_anchor, ensemble_weights[name])
        # Conformal adjustments are fitted in rate space, then converted to
        # weekly counts so WIS and the official baseline share one unit.
        rate_quantiles = apply_conformal_adjustments(raw_predictions, calibration_adjustments[name])
        test_quantiles[name] = rate_quantiles * population_scale[..., None]
        test_targets[name] = targets * population_scale

    point_quantiles, baseline_metadata = point_baselines(data.arrays, data.indices["test"], data.normalizer)
    test_quantiles.update(point_quantiles)
    test_targets["persistence"] = test_targets["epimech_fm"]
    test_targets["seasonal_naive"] = test_targets["epimech_fm"]

    official_manifest = _baseline_manifest(baseline_dir)
    official_baseline = load_official_baseline(baseline_dir, data.arrays["forecast_dates"][data.indices["test"]])
    scoring = ScoringAdapter()
    model_frames = {
        name: _prediction_frame(test_metadata, quantiles)
        for name, quantiles in test_quantiles.items()
        if name in {"epimech_fm", "epimech_fm_no_pretrain"}
    }

    models: dict[str, Any] = {}
    for name in ("epimech_fm", "epimech_fm_no_pretrain", "persistence", "seasonal_naive"):
        models[name] = _metrics(
            test_targets[name],
            test_quantiles[name],
            scoring,
            horizons=test_horizons,
        )

    comparisons: dict[str, Any] = {}
    official_common: pd.DataFrame | None = None
    if not official_baseline.empty:
        official_common = model_frames["epimech_fm"].merge(
            official_baseline,
            on=BASELINE_KEYS,
            how="inner",
            suffixes=("_model", "_baseline"),
        )
    if official_common is not None and not official_common.empty:
        common_actual = official_common["actual"].to_numpy(dtype=np.float64)
        common_model = _frame_quantiles(official_common, "_model")
        common_baseline = _frame_quantiles(official_common, "_baseline")
        models["flusight_baseline"] = _metrics(common_actual, common_baseline, scoring)
        models["epimech_fm"]["aligned_official_baseline"] = _metrics(common_actual, common_model, scoring)
        relative = scoring.relative_wis(common_actual, common_model, common_baseline)
        comparisons["epimech_fm_vs_flusight_baseline"] = {
            "relative_wis": relative,
            "model_wis": models["epimech_fm"]["aligned_official_baseline"]["wis"],
            "baseline_wis": models["flusight_baseline"]["wis"],
            "n_common_cells": int(len(official_common)),
            "n_common_origins": int(official_common["forecast_date"].nunique()),
            "n_common_locations": int(official_common["location"].nunique()),
            "alignment_keys": BASELINE_KEYS,
        }
        no_pretrain_common = model_frames["epimech_fm_no_pretrain"].merge(
            official_baseline,
            on=BASELINE_KEYS,
            how="inner",
            suffixes=("_model", "_baseline"),
        )
        if not no_pretrain_common.empty:
            comparisons["no_pretrain_vs_flusight_baseline"] = {
                "relative_wis": scoring.relative_wis(
                    no_pretrain_common["actual"].to_numpy(dtype=np.float64),
                    _frame_quantiles(no_pretrain_common, "_model"),
                    _frame_quantiles(no_pretrain_common, "_baseline"),
                ),
                "n_common_cells": int(len(no_pretrain_common)),
            }
    else:
        models["flusight_baseline"] = None
        comparisons["epimech_fm_vs_flusight_baseline"] = {
            "relative_wis": None,
            "n_common_cells": 0,
            "warning": "No common test origin/location/horizon cells were found in the official baseline.",
        }

    comparisons["no_pretrain_vs_pretrained"] = {
        "relative_wis": (
            models["epimech_fm_no_pretrain"]["wis"] / models["epimech_fm"]["wis"]
            if models["epimech_fm"]["wis"] > 0
            else None
        ),
        "no_pretrain_wis": models["epimech_fm_no_pretrain"]["wis"],
        "pretrained_wis": models["epimech_fm"]["wis"],
        "interpretation": "no-pretrain WIS / pretrained WIS; below 1 favors pretraining",
    }

    metadata: dict[str, Any] = {
        **metadata_base,
        "split": _split_summary(data),
        "data": {
            "path": str(data.data_path),
            "sha256": data.data_sha256,
            "doi": _metadata_text(data.arrays, "source_doi", _metadata_text(data.arrays, "doi", str(config.get("data", {}).get("doi", "10.5281/zenodo.12686773")))),
            "license": _metadata_text(data.arrays, "license", _metadata_text(data.arrays, "data_license", str(config.get("data", {}).get("license", "cc-by-4.0")))),
            "target_unit": _metadata_text(data.arrays, "target_unit", "weekly_hospitalizations_per_100000"),
            "feature_names": data.arrays["feature_names"].tolist(),
            "region_names": data.arrays["region_names"].tolist(),
            "location": _metadata_text(data.arrays, "location"),
            "official_baseline": official_manifest,
            "synthetic_pretrain": {
                "path": str(synthetic_path),
                "sha256": synthetic_sha256,
                "shape": {key: list(value.shape) for key, value in synthetic_arrays.items() if isinstance(value, np.ndarray)},
            },
        },
        "training": {
            "epimech_fm": {
                "pretrain_history": pretrain_history,
                "pretrain_epochs": total_pretrain_epochs,
                **pretrained_training,
            },
            "epimech_fm_no_pretrain": {
                "pretrain_history": [],
                "pretrain_epochs": 0,
                **no_pretrain_training,
            },
        },
        "ensemble": {
            "enabled": ensemble_enabled,
            "selection_split": "validation",
            "model_weight_grid": ensemble_grid,
            "selected_model_weights": ensemble_weights,
            "validation_wis": ensemble_validation,
        },
        "calibration": calibration_adjustments,
        "baseline_point_forecasts": baseline_metadata,
        "scoring": {
            "backend": scoring.backend,
            "external_calls": scoring.calls,
            "fallbacks": sorted(set(scoring.fallbacks)),
        },
        "sample_cap_per_split": max_samples_per_split,
        "warnings": [],
    }
    if official_common is None or official_common.empty:
        metadata["warnings"].append("Official baseline had no aligned test cells; relative WIS is null.")
    if scoring.backend == "internal_fallback":
        metadata["warnings"].append("epifoundation.evaluation.scoring was unavailable; internal scoring fallback was used.")
    if max_samples_per_split is not None:
        metadata["warnings"].append(f"Each split was capped to {max_samples_per_split} windows; this is not a full benchmark result.")

    for name, model in (("epimech_fm", pretrained_model), ("epimech_fm_no_pretrain", no_pretrain_model)):
        _save_checkpoint(
            output_dir / "checkpoints" / f"{name}.pt",
            model,
            model_config,
            data.normalizer,
            metadata,
            calibration_adjustments[name],
        )

    _long_predictions(test_metadata, test_quantiles["epimech_fm"]).to_csv(output_dir / "predictions.csv", index=False)
    _long_predictions(test_metadata, test_quantiles["epimech_fm_no_pretrain"]).to_csv(
        output_dir / "predictions_no_pretrain.csv", index=False
    )
    _plot_forecast(output_dir / "forecast.png", test_metadata, test_quantiles["epimech_fm"], official_common)

    metrics: dict[str, Any] = {
        "benchmark": "FluSight",
        "primary_model": "epimech_fm",
        "run_mode": metadata["run_mode"],
        "quantiles": QUANTILES.tolist(),
        "n_test_windows": int(len(data.indices["test"])),
        "n_test_predictions": int(test_targets["epimech_fm"].size),
        "wis": models["epimech_fm"]["wis"],
        "relative_wis": comparisons["epimech_fm_vs_flusight_baseline"].get("relative_wis"),
        "relative_wis_vs_flusight_baseline": comparisons["epimech_fm_vs_flusight_baseline"].get("relative_wis"),
        "coverage": models["epimech_fm"]["coverage"],
        "models": models,
        "comparisons": comparisons,
        "metadata": metadata,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2, default=_json_default)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=_json_default)
    _write_report(output_dir / "benchmark_report.md", metrics, metadata)

    print(json.dumps({
        "output_dir": str(output_dir),
        "primary_wis": metrics["wis"],
        "relative_wis_vs_flusight_baseline": metrics["relative_wis_vs_flusight_baseline"],
        "coverage": metrics["coverage"],
        "scoring_backend": scoring.backend,
    }, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the leakage-controlled FluSight benchmark")
    parser.add_argument("--config", default="configs/flusight_benchmark.yaml")
    parser.add_argument("--data", default=None, help="Override the FluSight NPZ path")
    parser.add_argument("--output-dir", default=None, help="Override the artifact directory")
    parser.add_argument("--baseline-dir", default=None, help="Override data-forecasts/Flusight-baseline")
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, or a specific CUDA device")
    parser.add_argument("--epochs", type=int, default=None, help="Override fine-tuning epochs")
    parser.add_argument("--pretrain-epochs", type=int, default=None, help="Override synthetic pretraining epochs")
    parser.add_argument("--synthetic-samples", type=int, default=None, help="Override synthetic pretraining windows")
    parser.add_argument("--max-samples-per-split", type=int, default=None, help="Debug/smoke cap applied independently to each split")
    parser.add_argument("--seed", type=int, default=None, help="Override the random seed")
    parser.add_argument("--smoke", action="store_true", help="Use one epoch, a tiny model, eight synthetic windows, and two windows per split")
    args = parser.parse_args()
    run_flusight_benchmark(
        args.config,
        data_path=args.data,
        output_dir=args.output_dir,
        device_value=args.device,
        epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        synthetic_samples=args.synthetic_samples,
        max_samples_per_split=2 if args.smoke else args.max_samples_per_split,
        baseline_dir=args.baseline_dir,
        seed=args.seed,
        smoke=args.smoke,
    )


__all__ = [
    "QUANTILES",
    "BenchmarkData",
    "FluSightDataset",
    "ScoringAdapter",
    "load_benchmark_data",
    "fine_tune",
    "calibrate_split_conformal",
    "apply_conformal_adjustments",
    "point_baselines",
    "load_official_baseline",
    "run_flusight_benchmark",
    "main",
]


if __name__ == "__main__":
    main()
