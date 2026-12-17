"""Evaluation, baselines, prediction export, and plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from .losses import pinball_loss


def _apply_conformal(lower: np.ndarray, median: np.ndarray, upper: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    return np.minimum(lower, median - q), np.maximum(upper, median + q)


def _metrics(actual: np.ndarray, median: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, float]:
    error = median - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    wape = float(np.sum(np.abs(error)) / max(np.sum(np.abs(actual)), 1e-8))
    coverage = float(np.mean((actual >= lower) & (actual <= upper)))
    width = float(np.mean(upper - lower))
    return {"mae": mae, "rmse": rmse, "wape": wape, "interval_coverage": coverage, "interval_width": width}


def _metadata_text(arrays: dict[str, np.ndarray], key: str) -> str:
    value = arrays.get(key)
    if value is None:
        return ""
    array = np.asarray(value)
    return str(array.item()) if array.shape == () else ""


def _use_time_split(arrays: dict[str, np.ndarray], data_path: str | Path, requested: str) -> bool:
    if requested != "auto":
        return requested == "time"
    split_method = _metadata_text(arrays, "split_method").lower()
    dataset_id = _metadata_text(arrays, "dataset_id").lower()
    return split_method in {"time", "chronological", "temporal"} or "owid" in dataset_id or "owid" in Path(data_path).stem.lower()


def _load_evaluation_inputs(
    checkpoint_path: str | Path,
    data_path: str | Path,
    device: torch.device,
    trusted: bool = False,
    split: str = "auto",
):
    from .data.io import Normalizer, build_loaders, build_loaders_time, load_arrays, load_checkpoint
    from .models import EpiMechConfig, EpiMechFoundation

    checkpoint = load_checkpoint(checkpoint_path, map_location=device, trusted=trusted)
    model = EpiMechFoundation(EpiMechConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    normalizer = Normalizer.from_dict(checkpoint["normalizer"])
    model.set_target_scaling(normalizer.target_mean, normalizer.target_std)
    arrays = load_arrays(data_path, trusted=trusted)
    use_time_split = _use_time_split(arrays, data_path, split)
    builder = build_loaders_time if use_time_split else build_loaders
    # Use the checkpoint scaler for the dataset as well as for inverse
    # transforms.  Fitting a new scaler on a different split double-normalizes
    # targets and makes CLI metrics inconsistent with training and serving.
    _, _, test_loader, _ = builder(arrays, batch_size=32, normalizer=normalizer)
    return model, arrays, test_loader, normalizer, checkpoint, use_time_split


def evaluate_and_export(model, loader, normalizer, device: torch.device, output_dir: str | Path, conformal_q: float = 0.0) -> dict:
    model.eval()
    records = []
    baseline_records = []
    mechanism_records = []
    neural_records = []
    sample_offset = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(batch, return_aux=False)
            actual = normalizer.inverse_target(batch["target"]).cpu().numpy()
            median = normalizer.inverse_target(output["median"]).cpu().numpy()
            lower = normalizer.inverse_target(output["lower"]).cpu().numpy()
            upper = normalizer.inverse_target(output["upper"]).cpu().numpy()
            lower, upper = _apply_conformal(lower, median, upper, conformal_q)

            mechanism = normalizer.inverse_target(output["mechanism"]["trajectory"]).cpu().numpy()
            residual = model.quantile_head(output["latent"], batch["future_interventions"])
            neural = normalizer.inverse_target(torch.sort(residual, dim=-1).values[..., 1]).cpu().numpy()

            last_feature = batch["history"][:, -1, :, 0]
            last_raw = last_feature * normalizer.feature_std[0] + normalizer.feature_mean[0]
            persistence = ((last_raw - normalizer.target_mean) / normalizer.target_std).cpu().numpy()
            persistence = np.repeat(persistence[:, None, :], actual.shape[1], axis=1)

            batch_size = actual.shape[0]
            for i in range(batch_size):
                for h in range(actual.shape[1]):
                    for r in range(actual.shape[2]):
                        records.append(
                            {
                                "sample": sample_offset + i,
                                "horizon": h + 1,
                                "region": r,
                                "actual": float(actual[i, h, r]),
                                "median": float(median[i, h, r]),
                                "lower": float(lower[i, h, r]),
                                "upper": float(upper[i, h, r]),
                            }
                        )
                        baseline_records.append(float(persistence[i, h, r]))
                        mechanism_records.append(float(mechanism[i, h, r]))
                        neural_records.append(float(neural[i, h, r]))
            sample_offset += batch_size

    frame = pd.DataFrame(records)
    actual = frame["actual"].to_numpy()
    median = frame["median"].to_numpy()
    lower = frame["lower"].to_numpy()
    upper = frame["upper"].to_numpy()
    model_metrics = _metrics(actual, median, lower, upper)
    persistence_metrics = _metrics(actual, np.asarray(baseline_records), np.asarray(baseline_records), np.asarray(baseline_records))
    mechanism_metrics = _metrics(actual, np.asarray(mechanism_records), np.asarray(mechanism_records), np.asarray(mechanism_records))
    neural_metrics = _metrics(actual, np.asarray(neural_records), np.asarray(neural_records), np.asarray(neural_records))
    model_metrics["pinball"] = float(
        pinball_loss(
            torch.tensor(np.stack([lower, median, upper], axis=-1), dtype=torch.float32),
            torch.tensor(actual, dtype=torch.float32),
            (0.1, 0.5, 0.9),
        )
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "predictions.csv", index=False)

    first_sample = frame[frame["sample"] == frame["sample"].min()].copy()
    aggregate = first_sample.groupby("horizon", as_index=False).agg(
        actual=("actual", "mean"), median=("median", "mean"), lower=("lower", "mean"), upper=("upper", "mean")
    )
    plt.figure(figsize=(8, 4.5))
    x = aggregate["horizon"].to_numpy()
    plt.fill_between(x, aggregate["lower"], aggregate["upper"], alpha=0.2, label="90% interval")
    plt.plot(x, aggregate["actual"], marker="o", label="actual")
    plt.plot(x, aggregate["median"], marker="o", label="EpiMech median")
    plt.xlabel("Forecast horizon (weeks)")
    plt.ylabel("Observed burden per 10,000")
    plt.title("Synthetic multi-domain forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "forecast.png", dpi=160)
    plt.close()

    return {
        "model": model_metrics,
        "persistence_baseline": persistence_metrics,
        "mechanism_only_baseline": mechanism_metrics,
        "neural_residual_baseline": neural_metrics,
        "n_test_predictions": int(len(frame)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an EpiMech-FM checkpoint")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/best.pt")
    parser.add_argument("--data", default="artifacts/demo_data.npz")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--split", choices=("auto", "random", "time"), default="auto", help="auto uses chronological splitting for public rolling-window data")
    parser.add_argument("--trusted", action="store_true", help="Allow pickle fallback for trusted legacy checkpoint/NPZ files")
    args = parser.parse_args()
    model, arrays, test_loader, normalizer, checkpoint, use_time_split = _load_evaluation_inputs(
        args.checkpoint,
        args.data,
        torch.device("cpu"),
        trusted=args.trusted,
        split=args.split,
    )
    metrics = evaluate_and_export(
        model,
        test_loader,
        normalizer,
        torch.device("cpu"),
        args.output_dir,
        checkpoint["metadata"].get("conformal_q", 0.0),
    )
    metrics["split_method"] = "time" if use_time_split else "random"
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
