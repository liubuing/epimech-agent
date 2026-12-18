"""Synthetic pretraining data with the FluSight tensor contract.

The epidemic simulator remains the single source of synthetic dynamics.  This
module only projects its eight features, six controls, and five static
features onto the five-feature/one-control/fourteen-static interface used by
the FluSight benchmark.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..data.io import Normalizer
from ..data.synthetic import SyntheticConfig, generate_synthetic_dataset
from ..losses import masked_reconstruction_loss


FLUSIGHT_HISTORY_LEN = 52
FLUSIGHT_HORIZON = 4
FLUSIGHT_N_REGIONS = 53
FLUSIGHT_INPUT_DIM = 5
FLUSIGHT_STATIC_DIM = 14
FLUSIGHT_N_CONTROLS = 1


@dataclass(frozen=True)
class SyntheticPretrainConfig:
    """Configuration for generating FluSight-shaped synthetic pretraining data."""

    n_samples: int = 256
    n_regions: int = FLUSIGHT_N_REGIONS
    history_len: int = FLUSIGHT_HISTORY_LEN
    horizon: int = FLUSIGHT_HORIZON
    seed: int = 42
    feature_indices: tuple[int, ...] = (0, 1, 2, 3, 4)
    control_index: int = 0
    static_dim: int = FLUSIGHT_STATIC_DIM

    def validate(self) -> None:
        if self.n_samples < 1:
            raise ValueError("synthetic.n_samples must be positive.")
        if self.n_regions != FLUSIGHT_N_REGIONS:
            raise ValueError("The FluSight pretraining contract requires 53 regions.")
        if self.history_len != FLUSIGHT_HISTORY_LEN or self.horizon != FLUSIGHT_HORIZON:
            raise ValueError("The FluSight pretraining contract requires history=52 and horizon=4.")
        if len(self.feature_indices) != FLUSIGHT_INPUT_DIM or len(set(self.feature_indices)) != FLUSIGHT_INPUT_DIM:
            raise ValueError("synthetic.feature_indices must select exactly five distinct features.")
        if any(index < 0 or index >= 8 for index in self.feature_indices):
            raise ValueError("Synthetic feature indices must be in [0, 8).")
        if self.control_index < 0 or self.control_index >= 6:
            raise ValueError("synthetic.control_index must be in [0, 6).")
        if self.static_dim != FLUSIGHT_STATIC_DIM:
            raise ValueError("The FluSight pretraining contract requires static_dim=14.")


def _project_static(source: np.ndarray, rng: np.random.Generator, static_dim: int) -> np.ndarray:
    """Retain simulator statics and add deterministic region covariates.

    The original static matrix contains three domain indicators and two
    region-level covariates.  The remaining columns are synthetic population,
    density, demographic, and baseline-care covariates.  They are only meant to
    exercise the 14-dimensional static projection during pretraining.
    """

    n_regions, source_dim = source.shape
    if source_dim > static_dim:
        raise ValueError("static_dim cannot be smaller than the source static matrix.")
    static = np.zeros((n_regions, static_dim), dtype=np.float32)
    static[:, :source_dim] = source.astype(np.float32, copy=False)
    if static_dim > source_dim:
        extra = rng.normal(size=(n_regions, static_dim - source_dim)).astype(np.float32)
        extra[:, 0] = rng.lognormal(mean=10.0, sigma=0.45, size=n_regions)
        extra[:, 1] = rng.lognormal(mean=3.0, sigma=0.65, size=n_regions)
        static[:, source_dim:] = extra
    return static


def generate_synthetic_pretrain_data(
    config: SyntheticPretrainConfig,
    output_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Generate data matching ``history[N,52,53,5]`` and ``target[N,4,53]``.

    If ``output_path`` is supplied, the projected dataset is saved there as a
    compressed NPZ.  The returned dictionary is always safe in-memory data and
    does not contain pickle-dependent object arrays.
    """

    config.validate()
    with tempfile.TemporaryDirectory(prefix="epifoundation-synthetic-") as temporary_dir:
        source_path = Path(temporary_dir) / "source.npz"
        generate_synthetic_dataset(
            SyntheticConfig(
                n_samples=config.n_samples,
                n_regions=config.n_regions,
                history_len=config.history_len,
                horizon=config.horizon,
                seed=config.seed,
            ),
            source_path,
        )
        with np.load(source_path, allow_pickle=False) as handle:
            source = {key: handle[key] for key in handle.files}

    rng = np.random.default_rng(config.seed + 17)
    feature_indices = list(config.feature_indices)
    control = slice(config.control_index, config.control_index + 1)
    projected: dict[str, np.ndarray] = {
        "history": source["history"][..., feature_indices].astype(np.float32, copy=False),
        "history_interventions": source["history_interventions"][..., control].astype(np.float32, copy=False),
        "future_interventions": source["future_interventions"][..., control].astype(np.float32, copy=False),
        "target": source["target"].astype(np.float32, copy=False),
        "counterfactual_interventions": source["counterfactual_interventions"][..., control].astype(np.float32, copy=False),
        "counterfactual_target": source["counterfactual_target"].astype(np.float32, copy=False),
        "static": _project_static(source["static"], rng, config.static_dim),
        "adjacency": source["adjacency"].astype(np.float32, copy=False),
        "domains": source["domains"].astype(np.int64, copy=False),
        "region_names": source["region_names"].astype(str),
        "feature_names": source["feature_names"][feature_indices].astype(str),
        "dataset_id": np.asarray("epimech-flusight-shaped-synthetic"),
        "schema_id": np.asarray("epimech.flusight-pretrain.v1"),
        "target_unit": np.asarray("weekly_hospitalizations_per_100000"),
        "synthetic_seed": np.asarray(config.seed, dtype=np.int64),
    }

    expected_history = (config.n_samples, config.history_len, config.n_regions, FLUSIGHT_INPUT_DIM)
    expected_target = (config.n_samples, config.horizon, config.n_regions)
    if projected["history"].shape != expected_history or projected["target"].shape != expected_target:
        raise RuntimeError("Synthetic projection did not produce the FluSight tensor contract.")
    if projected["future_interventions"].shape != (config.n_samples, config.horizon, config.n_regions, FLUSIGHT_N_CONTROLS):
        raise RuntimeError("Synthetic controls do not match the FluSight tensor contract.")
    if projected["static"].shape != (config.n_regions, FLUSIGHT_STATIC_DIM):
        raise RuntimeError("Synthetic statics do not match the FluSight tensor contract.")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **projected)
    return projected


class _SyntheticPretrainDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], normalizer: Normalizer):
        self.arrays = arrays
        self.normalizer = normalizer

    def __len__(self) -> int:
        return len(self.arrays["history"])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        return {
            "history": torch.from_numpy(self.normalizer.history(self.arrays["history"][item])),
            "static": torch.from_numpy(self.arrays["static"]),
            "adjacency": torch.from_numpy(self.arrays["adjacency"]),
            "domains": torch.from_numpy(self.arrays["domains"]),
        }


def synthetic_pretrain_loader(
    arrays: dict[str, np.ndarray],
    batch_size: int,
    num_workers: int = 0,
) -> tuple[DataLoader, Normalizer]:
    """Build a deterministic pretraining loader and its synthetic-only scaler."""

    normalizer = Normalizer.fit(arrays["history"], arrays["target"])
    dataset = _SyntheticPretrainDataset(arrays, normalizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    return loader, normalizer


def masked_pretrain(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    mask_ratio: float,
    grad_clip: float,
) -> list[float]:
    """Run masked reconstruction pretraining and return epoch losses."""

    if epochs < 0:
        raise ValueError("pretrain_epochs must be non-negative.")
    if not 0.0 < mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be in (0, 1].")
    if epochs == 0:
        return []

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history: list[float] = []
    model.train()
    for epoch in range(epochs):
        loss_sum = 0.0
        count = 0
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            reconstruction, mask = model.pretrain_forward(batch, mask_ratio=mask_ratio)
            loss = masked_reconstruction_loss(reconstruction, batch["history"], mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            batch_size = len(batch["history"])
            loss_sum += float(loss.detach()) * batch_size
            count += batch_size
        epoch_loss = loss_sum / max(count, 1)
        history.append(epoch_loss)
        print(f"[pretrain] epoch {epoch + 1:02d}/{epochs} masked_reconstruction={epoch_loss:.6f}")
    return history


def iter_batch_sizes(loader: DataLoader) -> Iterator[int]:
    """Small introspection helper used by orchestration tests and reports."""

    for batch in loader:
        yield len(batch["history"])


__all__ = [
    "FLUSIGHT_HISTORY_LEN",
    "FLUSIGHT_HORIZON",
    "FLUSIGHT_N_REGIONS",
    "FLUSIGHT_INPUT_DIM",
    "FLUSIGHT_STATIC_DIM",
    "FLUSIGHT_N_CONTROLS",
    "SyntheticPretrainConfig",
    "generate_synthetic_pretrain_data",
    "synthetic_pretrain_loader",
    "masked_pretrain",
]
