from __future__ import annotations

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from epifoundation.data.flusight import (
    BASELINE_DIRNAME,
    DEFAULT_RAW_DIR,
    DOI,
    FIPS_TO_HHS,
    LICENSE,
    TRUTH_FILENAME,
    prepare_flusight_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = DEFAULT_RAW_DIR
EXPECTED_SPLIT_COUNTS = {
    "train": 24,
    "validation": 12,
    "calibration": 5,
    "test": 14,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_synthetic_raw(
    root: Path,
    *,
    missing_rows: set[tuple[str, str]] | None = None,
) -> Path:
    """Create a small, self-contained FluSight-shaped source tree."""

    missing_rows = missing_rows or set()
    (root / "data-truth").mkdir(parents=True)
    (root / "data-locations").mkdir(parents=True)
    baseline_dir = root / BASELINE_DIRNAME
    baseline_dir.mkdir(parents=True)

    location_rows = [
        {
            "abbreviation": code,
            "location": code,
            "location_name": f"Location {code}",
            "population": 1_000_000 + index * 100_000 + (index % 5) * 12_345,
        }
        for index, code in enumerate(FIPS_TO_HHS)
    ]
    location_rows.append(
        {
            "abbreviation": "US",
            "location": "US",
            "location_name": "United States",
            "population": 331_893_745,
        }
    )
    pd.DataFrame(location_rows).to_csv(
        root / "data-locations" / "locations.csv", index=False, encoding="utf-8-sig"
    )

    dates = pd.date_range("2021-01-02", "2023-06-10", freq="7D")
    truth_rows = []
    for week, date in enumerate(dates):
        for index, code in enumerate(FIPS_TO_HHS):
            if (date.strftime("%Y-%m-%d"), code) in missing_rows:
                continue
            truth_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "location": code,
                    "location_name": f"Location {code}",
                    "value": (week * 17 + index * 13) % 200,
                }
            )
        truth_rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "location": "US",
                "location_name": "United States",
                "value": 999_999,
            }
        )
    truth_path = root / "data-truth" / TRUTH_FILENAME
    pd.DataFrame(truth_rows).to_csv(truth_path, index=False)

    origin = pd.Timestamp("2022-01-10")
    forecast_rows = []
    for horizon in range(1, 5):
        target_end_date = origin + pd.Timedelta(days=5 + (horizon - 1) * 7)
        for code in [*FIPS_TO_HHS, "US"]:
            forecast_rows.append(
                {
                    "forecast_date": origin.strftime("%Y-%m-%d"),
                    "target": f"{horizon} wk ahead inc flu hosp",
                    "target_end_date": target_end_date.strftime("%Y-%m-%d"),
                    "location": code,
                    "type": "quantile",
                    "quantile": 0.5,
                    "value": 123,
                }
            )
    pd.DataFrame(forecast_rows).to_csv(
        baseline_dir / "2022-01-10-Flusight-baseline.csv", index=False
    )
    return root


@pytest.fixture(scope="module")
def real_bundle(tmp_path_factory):
    if not (RAW_DIR / "data-truth" / TRUTH_FILENAME).is_file():
        pytest.skip(f"FluSight raw data not found under {RAW_DIR}")
    output_path = tmp_path_factory.mktemp("flusight") / "data.npz"
    return prepare_flusight_dataset(RAW_DIR, output_path), output_path


def test_real_dataset_shapes_features_and_targets(real_bundle):
    data, _ = real_bundle
    n_samples = sum(EXPECTED_SPLIT_COUNTS.values())
    n_regions = 53

    assert data["history"].shape == (n_samples, 52, n_regions, 5)
    assert data["history_counts"].shape == (n_samples, 52, n_regions)
    assert data["target"].shape == (n_samples, 4, n_regions)
    assert data["target_counts"].shape == (n_samples, 4, n_regions)
    assert data["population"].shape == (n_regions,)
    assert data["static"].shape == (n_regions, 14)
    assert data["adjacency"].shape == (n_regions, n_regions)
    assert data["history_interventions"].shape == (n_samples, 52, n_regions, 1)
    assert data["future_interventions"].shape == (n_samples, 4, n_regions, 1)
    assert data["counterfactual_interventions"].shape == (n_samples, 4, n_regions, 1)
    assert data["counterfactual_target"].shape == (n_samples, 4, n_regions)
    assert data["forecast_dates"].shape == (n_samples,)
    assert data["target_end_dates"].shape == (n_samples, 4)
    assert data["history_dates"].shape == (n_samples, 52)
    assert data["split"].shape == (n_samples,)

    assert data["feature_names"].tolist() == [
        "log1p_count",
        "season_sin",
        "season_cos",
        "log_trend_4w",
        "missing_mask",
    ]
    assert np.isfinite(data["history"]).all()
    assert np.isfinite(data["history_counts"]).all()
    assert np.isfinite(data["target"]).all()
    assert np.isfinite(data["target_counts"]).all()
    assert (data["target"] >= 0).all()
    assert (data["target_counts"] >= 0).all()
    assert not data["target_missing_mask"].any()
    assert not data["history"][..., 4].any()
    assert np.allclose(data["history"][..., 1] ** 2 + data["history"][..., 2] ** 2, 1.0, atol=1e-6)

    expected_target = data["target_counts"].astype(np.float64) / data["population"][None, None, :] * 100_000.0
    np.testing.assert_allclose(data["target"], expected_target, rtol=1e-6, atol=1e-6)

    assert not data["has_counterfactual"].item()
    assert not data["future_interventions"].any()
    assert not data["history_interventions"].any()
    assert not data["counterfactual_interventions"].any()
    assert not data["counterfactual_target"].any()
    assert data["intervention_names"].tolist() == ["none"]
    assert set(data["domains"].tolist()) == {0}


def test_locations_static_features_and_adjacency(real_bundle):
    data, _ = real_bundle
    fips = data["fips"].tolist()
    assert len(fips) == 53
    assert set(fips) == set(FIPS_TO_HHS)
    np.testing.assert_array_equal(data["location"], fips)
    assert "US" not in data["region_names"].tolist()
    assert "PR" in data["region_names"].tolist()
    assert "VI" in data["region_names"].tolist()

    np.testing.assert_array_equal(data["static"][:, :3], np.tile([1.0, 0.0, 0.0], (53, 1)))
    np.testing.assert_array_equal(data["static"][:, 3:13].sum(axis=1), np.ones(53))
    expected_hhs = np.asarray([FIPS_TO_HHS[code] for code in fips])
    np.testing.assert_array_equal(data["hhs_regions"], expected_hhs)
    np.testing.assert_array_equal(
        data["static"][:, 3:13], np.eye(10, dtype=np.float32)[expected_hhs - 1]
    )

    log_population = np.log(data["population"])
    expected_standardized = (log_population - log_population.mean()) / log_population.std()
    np.testing.assert_allclose(data["static"][:, -1], expected_standardized, atol=1e-6)
    assert data["static"][:, -1].mean() == pytest.approx(0.0, abs=1e-6)
    assert data["static"][:, -1].std() == pytest.approx(1.0, abs=1e-6)

    same_hhs = expected_hhs[:, None] == expected_hhs[None, :]
    expected_adjacency = np.where(same_hhs, 1.0, 0.05).astype(np.float32)
    np.fill_diagonal(expected_adjacency, 0.0)
    np.testing.assert_array_equal(data["adjacency"], expected_adjacency)
    assert np.count_nonzero(data["adjacency"] == 1.0) > 53
    assert np.count_nonzero(data["adjacency"] == 0.05) > 0


def test_real_split_calendar_and_embargo(real_bundle):
    data, _ = real_bundle
    expected_dates = []
    expected_split = []
    for name, count in EXPECTED_SPLIT_COUNTS.items():
        start, end = {
            "train": ("2022-01-10", "2022-06-20"),
            "validation": ("2022-10-17", "2023-01-02"),
            "calibration": ("2023-01-09", "2023-02-06"),
            "test": ("2023-02-13", "2023-05-15"),
        }[name]
        expected_dates.extend(pd.date_range(start, end, freq="7D").strftime("%Y-%m-%d").tolist())
        expected_split.extend([name] * count)

    assert data["forecast_dates"].tolist() == expected_dates
    assert data["split"].tolist() == expected_split
    assert "2022-10-03" not in data["forecast_dates"].tolist()
    for name, count in EXPECTED_SPLIT_COUNTS.items():
        assert int((data["split"] == name).sum()) == count

    origins = pd.to_datetime(data["forecast_dates"])
    expected_target_dates = np.asarray(
        [
            [
                (origin + pd.Timedelta(days=5 + 7 * horizon)).strftime("%Y-%m-%d")
                for horizon in range(4)
            ]
            for origin in origins
        ]
    )
    np.testing.assert_array_equal(data["target_end_dates"], expected_target_dates)

    cutoffs = pd.to_datetime(data["reporting_cutoff_dates"])
    history_ends = pd.to_datetime(data["history_end_dates"])
    np.testing.assert_array_equal(cutoffs, origins - pd.Timedelta(days=7))
    assert (history_ends < cutoffs).all()
    target_dates = pd.to_datetime(data["target_end_dates"].ravel()).to_numpy().reshape(data["target_end_dates"].shape)
    assert (target_dates > origins.to_numpy()[:, None]).all()
    for row, cutoff in zip(data["history_dates"], cutoffs, strict=True):
        assert (pd.to_datetime(row) < cutoff).all()

    # Training labels must be available before any evaluation forecast origin.
    train_target_max = pd.to_datetime(data["target_end_dates"][data["split"] == "train"].ravel()).max()
    evaluation_origin_min = pd.to_datetime(data["forecast_dates"][data["split"] != "train"]).min()
    assert train_target_max < evaluation_origin_min
    assert (evaluation_origin_min - train_target_max).days >= 28
    embargo = json.loads(data["embargo"].item())
    assert embargo["training_targets_before_evaluation_origins"] is True
    assert embargo["train_to_evaluation_origin_gap_days"] == (evaluation_origin_min - train_target_max).days


def test_npz_is_pickle_free_and_metadata_is_complete(real_bundle):
    _, output_path = real_bundle
    with np.load(output_path, allow_pickle=False) as loaded:
        assert all(loaded[key].dtype.kind != "O" for key in loaded.files)
        assert loaded["doi"].item() == DOI
        assert loaded["license"].item() == LICENSE
        assert loaded["target_unit"].item() == "hospitalizations_per_100000_per_week"
        assert loaded["baseline_values_used"].item() is False
        assert loaded["allow_backward_fill"].item() is False
        assert loaded["has_counterfactual"].item() is False
        assert loaded["forecast_dates"].shape == (55,)
        assert loaded["target_end_dates"].shape == (55, 4)
        assert loaded["split"].shape == (55,)

        source_hashes = json.loads(loaded["source_file_sha256"].item())
        assert len(source_hashes) == 58  # truth + locations + 56 baseline files
        for relative_path, expected_hash in source_hashes.items():
            assert _sha256(RAW_DIR / relative_path) == expected_hash

        manifest = hashlib.sha256()
        for relative_path in sorted(source_hashes):
            manifest.update(relative_path.encode("utf-8"))
            manifest.update(b"\0")
            manifest.update(source_hashes[relative_path].encode("ascii"))
            manifest.update(b"\n")
        assert loaded["sha256"].item() == manifest.hexdigest()
        assert loaded["source_sha256"].item() == manifest.hexdigest()
        assert loaded["truth_sha256"].item() == source_hashes[f"data-truth/{TRUTH_FILENAME}"]
        assert loaded["locations_sha256"].item() == source_hashes["data-locations/locations.csv"]

        warnings = json.loads(loaded["source_warnings"].item())
        assert warnings == json.loads(loaded["warnings"].item())
        assert any("final 2023-06-23 revised snapshot" in warning for warning in warnings)
        assert any("forward-filled only" in warning for warning in warnings)
        assert any("counterfactual loss" in warning for warning in warnings)
        assert any("2022-10-03" in warning for warning in warnings)
        assert json.loads(loaded["split_ranges"].item())["test"]["count"] == 14


def test_future_truth_changes_do_not_change_history(tmp_path):
    raw_dir = _write_synthetic_raw(tmp_path / "raw")
    before = prepare_flusight_dataset(raw_dir)

    truth_path = raw_dir / "data-truth" / TRUTH_FILENAME
    truth = pd.read_csv(truth_path, dtype={"location": str})
    future = (pd.to_datetime(truth["date"]) >= pd.Timestamp("2022-01-03")) & (truth["location"] == "01")
    truth.loc[future, "value"] = 999_999
    truth.to_csv(truth_path, index=False)
    after = prepare_flusight_dataset(raw_dir)

    np.testing.assert_array_equal(before["history"], after["history"])
    np.testing.assert_array_equal(before["history_dates"], after["history_dates"])
    assert not np.array_equal(before["target"], after["target"])
    assert not np.array_equal(before["target_counts"], after["target_counts"])
    assert before["sha256"].item() != after["sha256"].item()


def test_baseline_values_do_not_affect_inputs_or_targets(tmp_path):
    raw_dir = _write_synthetic_raw(tmp_path / "raw")
    before = prepare_flusight_dataset(raw_dir)

    baseline_path = raw_dir / BASELINE_DIRNAME / "2022-01-10-Flusight-baseline.csv"
    baseline = pd.read_csv(baseline_path)
    baseline["value"] = 987_654
    baseline.to_csv(baseline_path, index=False)
    after = prepare_flusight_dataset(raw_dir)

    for key in ("history", "target", "target_counts", "forecast_dates", "target_end_dates"):
        np.testing.assert_array_equal(before[key], after[key])
    assert before["sha256"].item() != after["sha256"].item()


def test_missing_history_is_forward_filled_only_and_targets_are_not_imputed(tmp_path):
    raw_dir = _write_synthetic_raw(
        tmp_path / "raw",
        missing_rows={
            ("2021-12-18", "01"),
            ("2021-01-02", "02"),
            ("2021-01-09", "02"),
            ("2022-01-15", "01"),
        },
    )
    data = prepare_flusight_dataset(raw_dir)
    al_index = data["fips"].tolist().index("01")
    ak_index = data["fips"].tolist().index("02")
    history_dates = pd.to_datetime(data["history_dates"][0]).tolist()

    missing_index = history_dates.index(pd.Timestamp("2021-12-18"))
    assert data["history"][0, missing_index, al_index, 4] == 1.0
    assert data["history"][0, missing_index, al_index, 0] == data["history"][0, missing_index - 1, al_index, 0]
    assert data["history_counts"][0, missing_index, al_index] == data["history_counts"][0, missing_index - 1, al_index]

    # No earlier AK value exists at the first history date.  A later value must
    # not be backward-filled into this leading gap.
    assert data["history"][0, 0, ak_index, 4] == 1.0
    assert np.isnan(data["history"][0, 0, ak_index, 0])
    assert np.isnan(data["history_counts"][0, 0, ak_index])
    assert np.isfinite(data["history"][0, 1, ak_index, 0])

    assert data["target_missing_mask"][0, 0, al_index]
    assert np.isnan(data["target_counts"][0, 0, al_index])
    assert np.isnan(data["target"][0, 0, al_index])
    warnings = json.loads(data["source_warnings"].item())
    assert any("target truth cells are missing" in warning for warning in warnings)


def test_prepare_script_writes_safe_npz(tmp_path, monkeypatch):
    raw_dir = _write_synthetic_raw(tmp_path / "raw")
    output_path = tmp_path / "prepared.npz"
    script_path = PROJECT_ROOT / "scripts" / "prepare_flusight_data.py"
    namespace = runpy.run_path(str(script_path))
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script_path), "--raw-dir", str(raw_dir), "--output", str(output_path)],
    )

    assert namespace["main"]() == 0
    assert output_path.is_file()
    with np.load(output_path, allow_pickle=False) as loaded:
        assert loaded["history"].shape == (1, 52, 53, 5)
        assert loaded["target"].shape == (1, 4, 53)
        assert all(loaded[key].dtype.kind != "O" for key in loaded.files)
