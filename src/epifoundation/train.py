"""Pretraining, fine-tuning, conformal calibration, and artifact export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from .data.io import build_loaders, build_loaders_time, load_arrays
from .data.synthetic import DOMAIN_NAMES, INTERVENTION_NAMES
from .losses import masked_reconstruction_loss, total_loss
from .models import EpiMechConfig, EpiMechFoundation


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(resolved, Path.cwd())).as_posix()
        except ValueError:
            return resolved.as_posix()


def _metadata_text(arrays: dict[str, np.ndarray], key: str, default: str = "") -> str:
    value = arrays.get(key)
    if value is None:
        return default
    array = np.asarray(value)
    return str(array.item()) if array.shape == () else default


def _decode_metadata_value(value: object) -> object:
    if isinstance(value, str) and value.startswith('"'):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        return decoded if isinstance(decoded, str) else value
    return value


def _intervention_names(arrays: dict[str, np.ndarray]) -> list[list[str]]:
    value = arrays.get("intervention_names")
    if value is not None:
        names = np.asarray(value).tolist()
        if names and isinstance(names[0], list):
            return [[str(_decode_metadata_value(item)) for item in row] for row in names]
    domains = np.asarray(arrays["domains"], dtype=np.int64)
    return [list(INTERVENTION_NAMES[DOMAIN_NAMES[int(domain)]]) for domain in domains]


def _data_as_of(arrays: dict[str, np.ndarray], data_path: str | Path) -> tuple[str, str]:
    explicit = _metadata_text(arrays, "data_as_of")
    if explicit:
        return explicit, "dataset_metadata"
    sample_as_of = arrays.get("sample_as_of")
    if sample_as_of is not None:
        values = np.asarray(sample_as_of).astype(str)
        if values.size:
            return str(values.max()), "sample_as_of"
    modified = datetime.fromtimestamp(Path(data_path).stat().st_mtime, tz=timezone.utc)
    return modified.isoformat(), "file_mtime"


def _data_warnings(arrays: dict[str, np.ndarray]) -> list[str]:
    raw = _metadata_text(arrays, "warnings")
    if not raw:
        return []
    try:
        values = json.loads(raw)
    except json.JSONDecodeError:
        return [raw]
    return [str(item) for item in values] if isinstance(values, list) else [str(values)]


def _prefer_time_split(arrays: dict[str, np.ndarray], data_path: str | Path, configured: str) -> bool:
    if configured != "auto":
        return configured == "time"
    split_method = _metadata_text(arrays, "split_method").lower()
    dataset_id = _metadata_text(arrays, "dataset_id").lower()
    return split_method in {"time", "chronological", "temporal"} or "owid" in dataset_id or "owid" in Path(data_path).stem.lower()


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def pretrain(model: EpiMechFoundation, loader, device: torch.device, epochs: int, learning_rate: float) -> list[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        count = 0
        for batch in loader:
            batch = move_batch(batch, device)
            reconstruction, mask = model.pretrain_forward(batch, mask_ratio=0.2)
            loss = masked_reconstruction_loss(reconstruction, batch["history"], mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(batch["history"])
            count += len(batch["history"])
        history.append(epoch_loss / max(count, 1))
        print(f"[pretrain] epoch {epoch + 1:02d}/{epochs} loss={history[-1]:.5f}")
    return history


def calibrate(model: EpiMechFoundation, loader, normalizer, device: torch.device, coverage: float = 0.9) -> float:
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            output = model(batch, return_aux=False)
            prediction = normalizer.inverse_target(output["median"]).cpu().numpy()
            target = normalizer.inverse_target(batch["target"]).cpu().numpy()
            errors.append(np.abs(prediction - target).reshape(-1))
    errors = np.concatenate(errors)
    return float(np.quantile(errors, coverage))


def run(config_path: str, data_path: str, output_dir: str, device_value: str = "auto", epochs: int | None = None, trusted: bool = False) -> dict:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(device_value)
    arrays = load_arrays(data_path, trusted=trusted)
    data_hash = _sha256_file(data_path)
    use_counterfactual = bool(arrays.get("has_counterfactual", True))
    data_config = config.get("data", {})
    use_time_split = _prefer_time_split(arrays, data_path, str(data_config.get("split", "auto")))
    loader_builder = build_loaders_time if use_time_split else build_loaders
    train_loader, val_loader, test_loader, normalizer = loader_builder(
        arrays,
        batch_size=int(config.get("batch_size", 32)),
        train_ratio=float(data_config.get("train_ratio", 0.7)),
        val_ratio=float(data_config.get("val_ratio", 0.15)),
        seed=int(config.get("seed", 42)),
        num_workers=int(config.get("num_workers", 0)),
    )

    model_values = config["model"]
    model_config = EpiMechConfig(
        input_dim=int(arrays["history"].shape[-1]),
        static_dim=int(arrays["static"].shape[-1]),
        n_controls=int(arrays["future_interventions"].shape[-1]),
        horizon=int(arrays["target"].shape[1]),
        d_model=int(model_values.get("d_model", 64)),
        n_heads=int(model_values.get("n_heads", 4)),
        n_layers=int(model_values.get("n_layers", 2)),
        patch_len=int(model_values.get("patch_len", 4)),
        dropout=float(model_values.get("dropout", 0.1)),
        quantiles=tuple(float(q) for q in model_values.get("quantiles", [0.1, 0.5, 0.9])),
    )
    model = EpiMechFoundation(model_config).to(device)
    model.set_target_scaling(normalizer.target_mean, normalizer.target_std)
    learning_rate = float(config.get("learning_rate", 1e-3))
    pretrain_history = pretrain(model, train_loader, device, int(config.get("pretrain_epochs", 5)), learning_rate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=float(config.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs or config.get("epochs", 30))))
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    fine_tune_history = []
    total_epochs = int(epochs or config.get("epochs", 30))

    for epoch in range(total_epochs):
        model.train()
        train_sum = 0.0
        train_count = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            output = model(batch, return_aux=False)
            counterfactual = model(batch, future_interventions=batch["counterfactual_interventions"], return_aux=False) if use_counterfactual else None
            losses = total_loss(output, batch, model_config.quantiles, counterfactual)
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("grad_clip", 1.0)))
            optimizer.step()
            train_sum += float(losses["total"].detach()) * len(batch["history"])
            train_count += len(batch["history"])
        scheduler.step()

        model.eval()
        val_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch(batch, device)
                output = model(batch, return_aux=False)
                counterfactual = model(batch, future_interventions=batch["counterfactual_interventions"], return_aux=False) if use_counterfactual else None
                losses = total_loss(output, batch, model_config.quantiles, counterfactual)
                val_sum += float(losses["total"].detach()) * len(batch["history"])
                val_count += len(batch["history"])
        val_loss = val_sum / max(val_count, 1)
        train_loss = train_sum / max(train_count, 1)
        fine_tune_history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[finetune] epoch {epoch + 1:02d}/{total_epochs} train={train_loss:.5f} val={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= 8:
            print("[finetune] early stopping")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    conformal_q = calibrate(model, val_loader, normalizer, device, coverage=0.9)

    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best.pt"
    data_as_of, data_as_of_source = _data_as_of(arrays, data_path)
    metadata_warnings = _data_warnings(arrays)
    if data_as_of_source == "file_mtime":
        metadata_warnings.append("data_as_of is based on file modification time, not source publication time.")
    metadata = {
        "model_id": str(config.get("model_id", "epimech-fm")),
        "model_version": str(config.get("model_version", "0.1.0")),
        "schema_id": _metadata_text(arrays, "schema_id", str(config.get("schema_id", "epimech.tensor.v1"))),
        "target_unit": _metadata_text(arrays, "target_unit", str(config.get("target_unit", "observed_burden_per_10000"))),
        "feature_names": arrays["feature_names"].tolist(),
        "region_names": arrays["region_names"].tolist(),
        "domains": arrays["domains"].tolist(),
        "intervention_names": _intervention_names(arrays),
        "data_path": _relative_path(data_path),
        "data_hash": data_hash,
        "data_as_of": data_as_of,
        "data_as_of_source": data_as_of_source,
        "split_method": "time" if use_time_split else "random",
        "warnings": metadata_warnings,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "pretrain_history": pretrain_history,
        "fine_tune_history": fine_tune_history,
        "conformal_q": conformal_q,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(model_config),
            "normalizer": normalizer.to_dict(),
            "metadata": metadata,
        },
        checkpoint_path,
    )

    from .evaluate import evaluate_and_export

    metrics = evaluate_and_export(model, test_loader, normalizer, device, output_dir, conformal_q)
    metrics.update(
        {
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "conformal_q": conformal_q,
            "checkpoint": _relative_path(checkpoint_path),
            "device": str(device),
        }
    )
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    with open(metrics_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EpiMech-FM")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default="artifacts/demo_data.npz")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--trusted", action="store_true", help="Allow pickle fallback for trusted legacy checkpoint/NPZ files")
    args = parser.parse_args()
    run(args.config, args.data, args.output_dir, args.device, args.epochs, trusted=args.trusted)


if __name__ == "__main__":
    main()
