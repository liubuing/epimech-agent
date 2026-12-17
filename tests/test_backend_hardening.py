import copy
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi import HTTPException
from pydantic import ValidationError

from epifoundation.api import ModelService, PredictRequest
from epifoundation.data.io import (
    Normalizer,
    build_loaders_time,
    load_arrays,
    load_checkpoint,
    split_indices_time,
)
from epifoundation.data.public import prepare_owid_sample
from epifoundation.evaluate import _load_evaluation_inputs, _use_time_split
from epifoundation.models import EpiMechConfig, EpiMechFoundation
from epifoundation.train import run


def _tiny_config() -> EpiMechConfig:
    return EpiMechConfig(
        input_dim=2,
        static_dim=2,
        n_controls=1,
        horizon=2,
        d_model=8,
        n_heads=2,
        n_layers=1,
        patch_len=2,
        dropout=0.0,
        quantiles=(0.1, 0.5, 0.9),
    )


def _write_checkpoint(path: Path, normalizer: Normalizer | None = None, metadata: dict | None = None) -> EpiMechConfig:
    config = _tiny_config()
    model = EpiMechFoundation(config)
    normalizer = normalizer or Normalizer(
        feature_mean=np.asarray([1.0, 2.0], dtype=np.float32),
        feature_std=np.asarray([1.0, 1.0], dtype=np.float32),
        target_mean=5.0,
        target_std=2.0,
    )
    metadata = metadata or {
        "region_names": ["a", "b"],
        "intervention_names": [["control"], ["control"]],
        "conformal_q": 0.0,
    }
    torch.save(
        {
            "config": asdict(config),
            "model_state_dict": model.state_dict(),
            "normalizer": normalizer.to_dict(),
            "metadata": metadata,
        },
        path,
    )
    return config


def _payload() -> dict:
    return {
        "history": [[[0.0, 10.0], [1.0, 20.0]], [[2.0, 11.0], [3.0, 21.0]]],
        "future_interventions": [[[0.0], [0.1]], [[0.2], [0.3]]],
        "static": [[1.0, 0.0], [0.0, 1.0]],
        "adjacency": [[0.0, 0.5], [0.5, 0.0]],
        "domains": [0, 1],
    }


def _tiny_arrays(n_samples: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    history = rng.uniform(0.0, 5.0, size=(n_samples, 2, 2, 2)).astype(np.float32)
    target = rng.uniform(0.0, 10.0, size=(n_samples, 2, 2)).astype(np.float32)
    future = rng.uniform(0.0, 1.0, size=(n_samples, 2, 2, 1)).astype(np.float32)
    return {
        "history": history,
        "history_interventions": rng.uniform(0.0, 1.0, size=(n_samples, 2, 2, 1)).astype(np.float32),
        "future_interventions": future,
        "target": target,
        "counterfactual_interventions": future.copy(),
        "counterfactual_target": target.copy(),
        "static": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "adjacency": np.asarray([[0.0, 0.5], [0.5, 0.0]], dtype=np.float32),
        "domains": np.asarray([0, 1], dtype=np.int64),
        "has_counterfactual": np.asarray(False),
        "region_names": np.asarray(["a", "b"]),
        "feature_names": np.asarray(["observed_burden", "covariate"]),
        "intervention_names": np.asarray([["control"], ["control"]]),
        "schema_id": np.asarray("test.schema.v1"),
        "target_unit": np.asarray("test_unit"),
        "split_method": np.asarray("time"),
        "data_as_of": np.asarray("2026-01-01"),
        "warnings": np.asarray(json.dumps(["test warning"])),
    }


def test_api_rejects_invalid_shapes_values_and_ranges(tmp_path):
    checkpoint = tmp_path / "model.pt"
    _write_checkpoint(checkpoint)
    service = ModelService(checkpoint, device="cpu")
    valid = _payload()

    invalid_values = [
        ("history", [[0.0, 10.0], [1.0, 20.0]]),
        ("history", [[[0.0, 10.0, 3.0], [1.0, 20.0, 3.0]], [[2.0, 11.0, 3.0], [3.0, 21.0, 3.0]]]),
        ("history", [[[float("nan"), 10.0], [1.0, 20.0]], [[2.0, 11.0], [3.0, 21.0]]]),
        ("history", [[[-1.0, 10.0], [1.0, 20.0]], [[2.0, 11.0], [3.0, 21.0]]]),
        ("future_interventions", [[[0.0], [0.1]]]),
        ("future_interventions", [[[0.0], [0.1]], [[float("inf")], [0.3]]]),
        ("future_interventions", [[[0.0], [0.1]], [[1.1], [0.3]]]),
        ("static", [[1.0, 0.0]]),
        ("static", [[1.0, 0.0], [0.0, 1.1]]),
        ("adjacency", [[0.0, 0.5]]),
        ("adjacency", [[0.0, -0.5], [0.5, 0.0]]),
        ("adjacency", [[0.1, 0.5], [0.5, 0.0]]),
        ("domains", [0]),
        ("domains", [0, 3]),
    ]
    for field, value in invalid_values:
        payload = copy.deepcopy(valid)
        payload[field] = value
        with pytest.raises((HTTPException, ValidationError)) as error:
            service.batch_from_request(PredictRequest(**payload))
        if isinstance(error.value, HTTPException):
            assert error.value.status_code == 422

    batch = service.batch_from_request(PredictRequest(**valid))
    assert batch["history"].shape == (1, 2, 2, 2)
    assert batch["future_interventions"].shape == (1, 2, 2, 1)
    with pytest.raises(HTTPException) as counterfactual_error:
        service.interventions_tensor("counterfactual_interventions", [[[0.0], [0.1]]], regions=2)
    assert counterfactual_error.value.status_code == 422
    with pytest.raises(HTTPException) as counterfactual_range_error:
        service.interventions_tensor(
            "counterfactual_interventions",
            [[[0.0], [0.1]], [[0.2], [float("nan")]]],
            regions=2,
        )
    assert counterfactual_range_error.value.status_code == 422


def test_model_service_serializes_concurrent_prediction_and_explanation(tmp_path):
    checkpoint = tmp_path / "model.pt"
    _write_checkpoint(checkpoint)
    service = ModelService(checkpoint, device="cpu")
    batch = service.batch_from_request(PredictRequest(**_payload()))
    expected_prediction = service.predict(batch)
    expected_explanation = service.explain(batch)

    original_forward = service.model.forward
    guard = threading.Lock()
    active = 0
    max_active = 0

    def tracked_forward(*args, **kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.002)
            return original_forward(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    service.model.forward = tracked_forward

    def invoke(index: int):
        if index % 2:
            return "explain", service.explain(batch)
        return "predict", service.predict(batch)

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(invoke, range(12)))

    assert max_active == 1
    for kind, result in results:
        expected = expected_prediction if kind == "predict" else expected_explanation
        if kind == "predict":
            assert np.allclose(result["median"], expected["median"])
        else:
            assert np.allclose(result["temporal_attention"], expected["temporal_attention"])
            assert np.allclose(result["leave_one_out_effects"], expected["leave_one_out_effects"])


def test_checkpoint_loading_is_safe_by_default_and_trusted_fallback_is_explicit(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({"metadata": {"unsupported": object()}}, path)
    with pytest.raises(ValueError, match="weights_only=True"):
        load_checkpoint(path)
    with pytest.warns(RuntimeWarning, match="trusted=True"):
        checkpoint = load_checkpoint(path, trusted=True)
    assert "metadata" in checkpoint


def test_npz_loading_skips_objects_unless_trusted_and_migrates_metadata(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(
        path,
        numeric=np.asarray([1, 2, 3]),
        object_metadata=np.asarray([["alpha", "beta"]], dtype=object),
    )
    with pytest.warns(RuntimeWarning, match="allow_pickle=False"):
        arrays = load_arrays(path)
    assert np.array_equal(arrays["numeric"], [1, 2, 3])
    assert "object_metadata" not in arrays

    with pytest.warns(RuntimeWarning, match="trusted=True"):
        trusted = load_arrays(path, trusted=True)
    assert trusted["object_metadata"].dtype.kind in {"U", "S"}
    assert json.loads(str(trusted["object_metadata"][0, 0])) == "alpha"
    assert json.loads(str(trusted["object_metadata"][0, 1])) == "beta"


def test_time_split_is_contiguous_and_loader_uses_supplied_normalizer():
    train_idx, val_idx, test_idx = split_indices_time(10, train_ratio=0.6, val_ratio=0.2, seed=123)
    assert np.array_equal(train_idx, np.arange(6))
    assert np.array_equal(val_idx, np.arange(6, 8))
    assert np.array_equal(test_idx, np.arange(8, 10))
    with pytest.raises(ValueError):
        split_indices_time(10, train_ratio=0.8, val_ratio=0.3)

    arrays = _tiny_arrays()
    normalizer = Normalizer(
        feature_mean=np.asarray([100.0, 200.0], dtype=np.float32),
        feature_std=np.asarray([10.0, 20.0], dtype=np.float32),
        target_mean=7.0,
        target_std=3.0,
    )
    _, _, test_loader, returned = build_loaders_time(
        arrays,
        batch_size=2,
        train_ratio=0.5,
        val_ratio=0.25,
        normalizer=normalizer,
    )
    assert returned is normalizer
    batch = next(iter(test_loader))
    expected = normalizer.target(arrays["target"][6:8])
    assert np.allclose(batch["target"].numpy(), expected)


def test_public_data_uses_only_forecast_time_known_interventions(tmp_path):
    dates = pd.date_range("2021-01-01", "2021-05-14", freq="D")
    rows = []
    for country in ("A", "B"):
        for date in dates:
            stringency = 10.0 if date < pd.Timestamp("2021-02-01") else 90.0
            rows.append(
                {
                    "date": date,
                    "location": country,
                    "new_cases_smoothed_per_million": 100.0 + date.dayofyear,
                    "new_tests_smoothed_7day_avg_per_thousand": 2.0,
                    "hosp_patients_per_million": 3.0,
                    "people_vaccinated_per_hundred": 4.0,
                    "stringency_index": stringency,
                    "population_density": 5.0,
                }
            )
    csv_path = tmp_path / "owid.csv"
    output_path = tmp_path / "owid.npz"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    dataset = prepare_owid_sample(
        csv_path,
        output_path,
        countries=["A", "B"],
        start="2021-01-01",
        end="2021-05-14",
        history_len=4,
        horizon=2,
        max_samples=10,
    )
    expected_future = np.repeat(dataset["history_interventions"][:, -1:, :, :], 2, axis=1)
    assert np.array_equal(dataset["future_interventions"], expected_future)
    assert np.count_nonzero(dataset["counterfactual_target"]) == 0
    assert dataset["intervention_names"].dtype.kind != "O"
    assert str(dataset["split_method"]) == "time"
    assert "future observed interventions are not used" in str(dataset["warnings"])

    loaded = load_arrays(output_path)
    assert "intervention_names" in loaded
    assert np.array_equal(loaded["future_interventions"], expected_future)


def test_evaluate_cli_inputs_keep_checkpoint_scaler_and_public_time_split(tmp_path):
    checkpoint = tmp_path / "model.pt"
    _write_checkpoint(checkpoint)
    arrays = _tiny_arrays()
    data_path = tmp_path / "owid_sample.npz"
    np.savez_compressed(data_path, **arrays)

    model, _, test_loader, normalizer, _, use_time_split = _load_evaluation_inputs(
        checkpoint,
        data_path,
        torch.device("cpu"),
        split="auto",
    )
    assert use_time_split
    assert normalizer.target_mean == 5.0
    assert normalizer.target_std == 2.0
    assert np.array_equal(test_loader.dataset.indices, np.arange(6, 8))
    batch = next(iter(test_loader))
    assert np.allclose(batch["target"].numpy(), normalizer.target(arrays["target"][6:8]))
    assert _use_time_split({"split_method": np.asarray("chronological")}, "generic.npz", "auto")


def test_train_writes_provenance_metadata_and_relative_paths(tmp_path):
    arrays = _tiny_arrays()
    data_path = tmp_path / "data.npz"
    np.savez_compressed(data_path, **arrays)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "seed": 7,
                "batch_size": 4,
                "epochs": 1,
                "pretrain_epochs": 0,
                "learning_rate": 0.001,
                "num_workers": 0,
                "model_id": "test-model",
                "schema_id": "test.schema.v1",
                "target_unit": "test_unit",
                "data": {"train_ratio": 0.5, "val_ratio": 0.25, "split": "time"},
                "model": {
                    "d_model": 8,
                    "n_heads": 2,
                    "n_layers": 1,
                    "patch_len": 2,
                    "dropout": 0.0,
                    "quantiles": [0.1, 0.5, 0.9],
                },
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "output"
    run(str(config_path), str(data_path), str(output_dir), device_value="cpu", epochs=1)

    checkpoint = load_checkpoint(output_dir / "checkpoints" / "best.pt")
    metadata = checkpoint["metadata"]
    assert metadata["model_id"] == "test-model"
    assert metadata["schema_id"] == "test.schema.v1"
    assert metadata["target_unit"] == "test_unit"
    assert metadata["data_as_of"] == "2026-01-01"
    assert metadata["data_hash"] == hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert metadata["split_method"] == "time"
    assert metadata["warnings"] == ["test warning"]
    assert not Path(metadata["data_path"]).is_absolute()
