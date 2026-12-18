"""Dataset loading, normalization, and train/validation/test splitting."""

from __future__ import annotations

import json
import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class Normalizer:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    target_mean: float
    target_std: float

    @classmethod
    def fit(cls, history: np.ndarray, target: np.ndarray) -> "Normalizer":
        feature_mean = history.mean(axis=(0, 1, 2), dtype=np.float64)
        feature_std = history.std(axis=(0, 1, 2), dtype=np.float64)
        feature_std = np.maximum(feature_std, 1e-6)
        target_mean = float(target.mean(dtype=np.float64))
        target_std = max(float(target.std(dtype=np.float64)), 1e-6)
        return cls(feature_mean.astype(np.float32), feature_std.astype(np.float32), target_mean, target_std)

    def history(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.feature_mean) / self.feature_std).astype(np.float32)

    def target(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.target_mean) / self.target_std).astype(np.float32)

    def inverse_target(self, values: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values * self.target_std + self.target_mean
        return values * self.target_std + self.target_mean

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }

    @classmethod
    def from_dict(cls, values: Dict[str, object]) -> "Normalizer":
        return cls(
            np.asarray(values["feature_mean"], dtype=np.float32),
            np.asarray(values["feature_std"], dtype=np.float32),
            float(values["target_mean"]),
            float(values["target_std"]),
        )


class EpiDataset(Dataset):
    def __init__(self, arrays: Dict[str, np.ndarray], indices: np.ndarray, normalizer: Normalizer):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)
        self.normalizer = normalizer

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        index = int(self.indices[item])
        anchor_rate = self.arrays.get("anchor_rate")
        if anchor_rate is not None:
            anchor = self.normalizer.target(anchor_rate[index])
        else:
            anchor = np.zeros(self.arrays["target"].shape[2], dtype=np.float32)
        return {
            "history": torch.from_numpy(self.normalizer.history(self.arrays["history"][index])),
            "history_interventions": torch.from_numpy(self.arrays["history_interventions"][index]),
            "future_interventions": torch.from_numpy(self.arrays["future_interventions"][index]),
            "target": torch.from_numpy(self.normalizer.target(self.arrays["target"][index])),
            "anchor": torch.from_numpy(anchor),
            "counterfactual_interventions": torch.from_numpy(self.arrays["counterfactual_interventions"][index]),
            "counterfactual_target": torch.from_numpy(self.normalizer.target(self.arrays["counterfactual_target"][index])),
            "static": torch.from_numpy(self.arrays["static"]),
            "adjacency": torch.from_numpy(self.arrays["adjacency"]),
            "domains": torch.from_numpy(self.arrays["domains"]),
        }


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu", trusted: bool = False) -> dict:
    """Load a checkpoint without pickle unless the caller explicitly trusts it.

    ``TorchVersion`` is a string-like metadata type emitted by some PyTorch
    releases.  It is safe to allow that known type while keeping
    ``weights_only=True`` as the default.  Legacy checkpoints containing other
    unsupported objects require an explicit ``trusted=True`` opt-in.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    safe_globals = []
    try:
        from torch.torch_version import TorchVersion

        safe_globals.append(TorchVersion)
    except ImportError:  # pragma: no cover - compatibility with older torch
        pass

    safe_globals_context = getattr(torch.serialization, "safe_globals", None)
    context = safe_globals_context(safe_globals) if safe_globals_context is not None and safe_globals else nullcontext()
    try:
        with context:
            return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        if not trusted:
            raise ValueError(
                "Checkpoint could not be loaded with weights_only=True. "
                "Only retry with trusted=True if the checkpoint source is trusted."
            ) from exc
        warnings.warn(
            "Loading checkpoint with pickle enabled because trusted=True; this can execute arbitrary code.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)


def _object_metadata_to_json(value: np.ndarray) -> np.ndarray:
    """Convert a trusted object metadata array to JSON strings without object dtype."""

    def encode(item: object) -> str:
        if isinstance(item, np.generic):
            item = item.item()
        return json.dumps(item, ensure_ascii=False, default=str)

    if value.shape == ():
        return np.asarray(encode(value.item()))
    encoded = [encode(item) for item in value.reshape(-1)]
    return np.asarray(encoded).reshape(value.shape)


def load_arrays(path: str | Path, trusted: bool = False) -> Dict[str, np.ndarray]:
    """Load NPZ arrays safely by default.

    Object arrays require pickle and are therefore skipped with a warning unless
    ``trusted=True`` is explicitly supplied.  Trusted object metadata is converted
    to JSON strings so downstream artifacts do not need object arrays.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    arrays: Dict[str, np.ndarray] = {}
    object_keys: list[str] = []
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            try:
                arrays[key] = data[key]
            except ValueError as exc:
                if "Object arrays cannot be loaded" not in str(exc):
                    raise
                object_keys.append(key)

    if object_keys:
        if not trusted:
            warnings.warn(
                "Skipped NPZ object metadata because allow_pickle=False: "
                + ", ".join(object_keys)
                + ". Regenerate it as JSON/Unicode or pass trusted=True for a trusted source.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "Loading NPZ object metadata with pickle enabled because trusted=True; "
                "this can execute arbitrary code.",
                RuntimeWarning,
                stacklevel=2,
            )
            with np.load(path, allow_pickle=True) as data:
                for key in object_keys:
                    arrays[key] = _object_metadata_to_json(data[key])
    return arrays


def _validate_split_ratios(train_ratio: float, val_ratio: float) -> None:
    if not np.isfinite(train_ratio) or not np.isfinite(val_ratio):
        raise ValueError("Split ratios must be finite.")
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Split ratios must satisfy 0 < train_ratio, val_ratio >= 0, and train_ratio + val_ratio < 1.")


def split_indices(n_samples: int, train_ratio: float = 0.7, val_ratio: float = 0.15, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _validate_split_ratios(train_ratio, val_ratio)
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    if n_train < 1 or n_train + n_val >= n_samples:
        raise ValueError("Split ratios produce an empty train or test partition.")
    return indices[:n_train], indices[n_train : n_train + n_val], indices[n_train + n_val :]


def split_indices_time(n_samples: int, train_ratio: float = 0.7, val_ratio: float = 0.15, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split ordered rolling windows into contiguous past/validation/future blocks."""

    del seed  # Chronological splitting is deterministic; seed is accepted for API compatibility.

    _validate_split_ratios(train_ratio, val_ratio)
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    if n_train < 1 or n_train + n_val >= n_samples:
        raise ValueError("Split ratios produce an empty train or test partition.")
    indices = np.arange(n_samples, dtype=np.int64)
    return indices[:n_train], indices[n_train : n_train + n_val], indices[n_train + n_val :]


def _build_loaders_from_indices(
    arrays: Dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    batch_size: int,
    num_workers: int,
    normalizer: Normalizer | None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Normalizer]:
    if normalizer is None:
        normalizer = Normalizer.fit(arrays["history"][train_idx], arrays["target"][train_idx])
    train_ds = EpiDataset(arrays, train_idx, normalizer)
    val_ds = EpiDataset(arrays, val_idx, normalizer)
    test_ds = EpiDataset(arrays, test_idx, normalizer)
    loader_args = {"batch_size": batch_size, "num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    return (
        DataLoader(train_ds, shuffle=True, **loader_args),
        DataLoader(val_ds, shuffle=False, **loader_args),
        DataLoader(test_ds, shuffle=False, **loader_args),
        normalizer,
    )


def build_loaders(
    arrays: Dict[str, np.ndarray],
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    normalizer: Normalizer | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Normalizer]:
    train_idx, val_idx, test_idx = split_indices(len(arrays["history"]), train_ratio, val_ratio, seed)
    return _build_loaders_from_indices(arrays, train_idx, val_idx, test_idx, batch_size, num_workers, normalizer)


def build_loaders_time(
    arrays: Dict[str, np.ndarray],
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    normalizer: Normalizer | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Normalizer]:
    """Build chronologically ordered loaders for rolling-window datasets."""

    del seed  # Kept for call-site compatibility; chronological splitting is deterministic.
    train_idx, val_idx, test_idx = split_indices_time(len(arrays["history"]), train_ratio, val_ratio)
    return _build_loaders_from_indices(arrays, train_idx, val_idx, test_idx, batch_size, num_workers, normalizer)
