"""Build leakage-conscious FluSight rolling-origin tensors.

The adapter uses the final-revised FluSight incident-hospitalization truth
snapshot and the official ``Flusight-baseline`` files only as a calendar of
forecast origins and target end dates.  Baseline forecast values are never
used as model inputs or labels.

For an origin on Monday, the reporting cutoff is the previous Monday.  Truth
dates strictly before that cutoff are eligible for the 52-week history, so the
last eligible truth date is the Saturday nine days before the origin.  Missing
historical counts are forward-filled only; missing target labels are never
imputed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


TRUTH_FILENAME = "truth-Incident Hospitalizations-2023-06-23.csv"
DEFAULT_RAW_DIR = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "raw"
    / "flusight"
    / "extracted"
    / "cdcepi-Flusight-forecast-data-c42804d"
)
BASELINE_DIRNAME = "data-forecasts/Flusight-baseline"
DOI = "10.5281/zenodo.12686773"
LICENSE = "CC BY 4.0"
SOURCE_URL = "https://doi.org/10.5281/zenodo.12686773"

# HHS Regions 1-10 for the 50 states, DC, Puerto Rico, and US Virgin Islands.
# PR and VI are in Region 2; territories without one of these 53 FIPS codes are
# intentionally outside this adapter's scope.
FIPS_TO_HHS = {
    "01": 1,
    "02": 10,
    "04": 9,
    "05": 6,
    "06": 9,
    "08": 8,
    "09": 1,
    "10": 3,
    "11": 3,
    "12": 4,
    "13": 4,
    "15": 9,
    "16": 10,
    "17": 5,
    "18": 5,
    "19": 7,
    "20": 7,
    "21": 4,
    "22": 6,
    "23": 1,
    "24": 3,
    "25": 1,
    "26": 5,
    "27": 5,
    "28": 4,
    "29": 7,
    "30": 8,
    "31": 7,
    "32": 9,
    "33": 1,
    "34": 2,
    "35": 6,
    "36": 2,
    "37": 4,
    "38": 8,
    "39": 5,
    "40": 6,
    "41": 10,
    "42": 3,
    "44": 1,
    "45": 4,
    "46": 8,
    "47": 4,
    "48": 6,
    "49": 8,
    "50": 1,
    "51": 3,
    "53": 10,
    "54": 3,
    "55": 5,
    "56": 8,
    "72": 2,
    "78": 2,
}

SPLIT_RANGES = {
    "train": ("2022-01-10", "2022-06-20"),
    "validation": ("2022-10-17", "2023-01-02"),
    "calibration": ("2023-01-09", "2023-02-06"),
    "test": ("2023-02-13", "2023-05-15"),
}

FEATURE_NAMES = [
    "log1p_count",
    "season_sin",
    "season_cos",
    "log_trend_4w",
    "missing_mask",
]
STATIC_FEATURE_NAMES = [
    "domain_human",
    "domain_animal",
    "domain_plant",
    *[f"hhs_region_{region}" for region in range(1, 11)],
    "standardized_log_population",
]


def _resolve_raw_dir(raw_dir: str | Path) -> Path:
    """Resolve either the extracted repository or its ``data/raw/flusight`` parent."""

    candidate = Path(raw_dir).expanduser().resolve()
    roots = [candidate]
    extracted = candidate / "extracted"
    if extracted.is_dir():
        roots.extend(sorted(path for path in extracted.iterdir() if path.is_dir()))
    for root in roots:
        if (root / "data-truth" / TRUTH_FILENAME).is_file():
            return root
    raise FileNotFoundError(
        f"Could not find data-truth/{TRUTH_FILENAME} under {candidate}."
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_scalar(value: object) -> np.ndarray:
    return np.asarray(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _read_locations(path: Path) -> pd.DataFrame:
    locations = pd.read_csv(
        path,
        dtype={"location": str, "abbreviation": str},
        encoding="utf-8-sig",
    )
    required = {"location", "abbreviation", "population"}
    missing = required.difference(locations.columns)
    if missing:
        raise ValueError(f"locations.csv is missing columns: {sorted(missing)}")

    locations["location"] = locations["location"].str.strip().str.zfill(2)
    locations = locations[locations["location"].isin(FIPS_TO_HHS)].copy()
    if len(locations) != len(FIPS_TO_HHS) or set(locations["location"]) != set(FIPS_TO_HHS):
        raise ValueError("locations.csv must contain exactly the 53 supported state/DC/PR/VI FIPS codes.")
    if locations["location"].duplicated().any():
        raise ValueError("locations.csv contains duplicate supported FIPS codes.")

    locations["population"] = pd.to_numeric(locations["population"], errors="raise")
    if not np.isfinite(locations["population"]).all() or (locations["population"] <= 0).any():
        raise ValueError("All supported locations must have a finite, positive population.")
    if "location_name" not in locations.columns:
        locations["location_name"] = locations["abbreviation"]
    return locations.reset_index(drop=True)


def _read_truth(path: Path, fips: list[str]) -> pd.DataFrame:
    truth = pd.read_csv(
        path,
        dtype={"location": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    required = {"date", "location", "value"}
    missing = required.difference(truth.columns)
    if missing:
        raise ValueError(f"Truth CSV is missing columns: {sorted(missing)}")

    truth["location"] = truth["location"].str.strip().str.zfill(2)
    truth = truth[truth["location"].isin(fips)].copy()
    if truth.empty:
        raise ValueError("Truth CSV contains no rows for the 53 supported locations.")
    truth["value"] = pd.to_numeric(truth["value"], errors="raise")
    if truth.duplicated(["date", "location"]).any():
        raise ValueError("Truth CSV contains duplicate date/location rows.")
    if (truth["value"] < 0).any():
        raise ValueError("Incident hospitalization counts cannot be negative.")
    if np.isinf(truth["value"].to_numpy(dtype=np.float64)).any():
        raise ValueError("Incident hospitalization counts must be finite or missing.")

    counts = truth.pivot(index="date", columns="location", values="value")
    counts = counts.reindex(columns=fips).sort_index()
    full_dates = pd.date_range(counts.index.min(), counts.index.max(), freq="7D")
    if not counts.index.isin(full_dates).all():
        raise ValueError("Truth dates must share a single seven-day weekly grid.")
    return counts.reindex(full_dates)


def _read_baseline_schedule(baseline_dir: Path, horizon: int) -> list[tuple[pd.Timestamp, pd.DatetimeIndex]]:
    paths = sorted(baseline_dir.glob("*-Flusight-baseline.csv"))
    if not paths:
        raise FileNotFoundError(f"No Flusight-baseline CSV files found in {baseline_dir}.")

    schedule: list[tuple[pd.Timestamp, pd.DatetimeIndex]] = []
    seen_origins: set[pd.Timestamp] = set()
    for path in paths:
        frame = pd.read_csv(path, usecols=["forecast_date", "target_end_date"], dtype="string")
        origins = pd.to_datetime(frame["forecast_date"], format="%Y-%m-%d", errors="raise")
        unique_origins = origins.dropna().unique()
        if len(unique_origins) != 1:
            raise ValueError(f"{path.name} must contain exactly one forecast_date.")
        origin = pd.Timestamp(unique_origins[0])
        if origin in seen_origins:
            raise ValueError(f"Duplicate baseline forecast origin: {origin.date()}.")
        seen_origins.add(origin)

        target_dates = pd.DatetimeIndex(
            pd.to_datetime(frame["target_end_date"], format="%Y-%m-%d", errors="raise").dropna().unique()
        ).sort_values()
        if len(target_dates) < horizon:
            raise ValueError(f"{path.name} has fewer than {horizon} target end dates.")
        target_dates = target_dates[:horizon]
        if (target_dates <= origin).any():
            raise ValueError(f"{path.name} has a target end date on or before its forecast origin.")
        if len(target_dates) > 1 and not (np.diff(target_dates.asi8) == pd.Timedelta(days=7).value).all():
            raise ValueError(f"{path.name} target end dates must be consecutive weekly Saturdays.")
        schedule.append((origin, target_dates))
    return sorted(schedule, key=lambda item: item[0])


def _split_for_origin(origin: pd.Timestamp, split_ranges: dict[str, tuple[str, str]] | None = None) -> str | None:
    for name, (start, end) in (split_ranges or SPLIT_RANGES).items():
        if pd.Timestamp(start) <= origin <= pd.Timestamp(end):
            return name
    return None


def _atomic_save(dataset: dict[str, np.ndarray], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **dataset)
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_flusight_dataset(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    output_path: str | Path | None = None,
    *,
    history_len: int = 52,
    horizon: int = 4,
    reporting_delay_days: int = 7,
    split_ranges: dict[str, tuple[str, str]] | None = None,
    drop_missing_targets: bool = False,
    fill_leading_missing: bool = False,
) -> dict[str, np.ndarray]:
    """Prepare the 53-location FluSight hospitalization benchmark.

    Parameters
    ----------
    raw_dir:
        Extracted FluSight repository, or ``data/raw/flusight`` containing an
        ``extracted/<repository>`` directory.
    output_path:
        Optional ``.npz`` destination.  Only non-object NumPy arrays are written,
        so the result can be loaded with ``allow_pickle=False``.
    history_len, horizon, reporting_delay_days:
        Rolling-window settings.  Defaults implement the requested 52-week,
        four-week, seven-day-delay benchmark.
    split_ranges:
        Optional forecast-origin ranges for train/validation/calibration/test.
        Defaults to the FluSight manuscript protocol.
    drop_missing_targets:
        If true, exclude origins with missing target cells.  Defaults to false
        so the original FluSight missing-label semantics are preserved.
    fill_leading_missing:
        If true, replace leading missing history with zero after forward fill.
        Defaults to false so missingness remains explicit.
    """
    split_ranges = dict(split_ranges or SPLIT_RANGES)

    if not isinstance(history_len, (int, np.integer)) or history_len < 5:
        raise ValueError("history_len must be an integer of at least 5 for the four-week trend.")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    if not isinstance(reporting_delay_days, (int, np.integer)) or reporting_delay_days < 0:
        raise ValueError("reporting_delay_days must be a non-negative integer.")
    if output_path is not None and Path(output_path).suffix.lower() != ".npz":
        raise ValueError("output_path must use the .npz suffix.")

    root = _resolve_raw_dir(raw_dir)
    truth_path = root / "data-truth" / TRUTH_FILENAME
    locations_path = root / "data-locations" / "locations.csv"
    baseline_dir = root / BASELINE_DIRNAME

    locations = _read_locations(locations_path)
    fips = locations["location"].tolist()
    counts = _read_truth(truth_path, fips)
    baseline_paths = sorted(baseline_dir.glob("*-Flusight-baseline.csv"))
    if baseline_paths:
        schedule = _read_baseline_schedule(baseline_dir, int(horizon))
    else:
        schedule = []
        for origin in pd.date_range(counts.index.min(), counts.index.max(), freq="W-MON"):
            target_dates = pd.DatetimeIndex(
                [origin + pd.Timedelta(days=5 + 7 * h) for h in range(int(horizon))]
            )
            schedule.append((origin, target_dates))

    selected: list[tuple[pd.Timestamp, pd.DatetimeIndex, str]] = []
    excluded_origins: list[str] = []
    for origin, target_dates in schedule:
        split = _split_for_origin(origin, split_ranges)
        if split is None:
            excluded_origins.append(origin.strftime("%Y-%m-%d"))
            continue
        if drop_missing_targets and (
            not target_dates.isin(counts.index).all() or counts.loc[target_dates].isna().any().any()
        ):
            excluded_origins.append(origin.strftime("%Y-%m-%d"))
            continue
        selected.append((origin, target_dates, split))
    if not selected:
        raise ValueError("No baseline forecast origins fall within the requested split ranges.")

    # The raw matrix retains missing cells for labels and masks.  A separate
    # forward-filled matrix is used only for historical features.
    filled_counts = counts.ffill()
    if fill_leading_missing:
        filled_counts = filled_counts.fillna(0.0)
    filled_counts = filled_counts.to_numpy(dtype=np.float64)
    log_counts = np.log1p(filled_counts)
    log_trend = np.full_like(log_counts, np.nan, dtype=np.float64)
    log_trend[4:] = log_counts[4:] - log_counts[:-4]
    missing = counts.isna().to_numpy(dtype=bool)

    phase = 2.0 * np.pi * counts.index.dayofyear.to_numpy(dtype=np.float64) / 365.25
    season = np.stack([np.sin(phase), np.cos(phase)], axis=-1)
    season_frame = pd.DataFrame(season, index=counts.index, columns=["sin", "cos"])
    filled_frame = pd.DataFrame(filled_counts, index=counts.index, columns=fips)
    log_frame = pd.DataFrame(log_counts, index=counts.index, columns=fips)
    trend_frame = pd.DataFrame(log_trend, index=counts.index, columns=fips)
    missing_frame = pd.DataFrame(missing, index=counts.index, columns=fips)

    history_samples: list[np.ndarray] = []
    history_count_samples: list[np.ndarray] = []
    target_samples: list[np.ndarray] = []
    history_dates: list[np.ndarray] = []
    target_end_dates: list[np.ndarray] = []
    forecast_dates: list[str] = []
    cutoff_dates: list[str] = []
    history_end_dates: list[str] = []
    split_names: list[str] = []
    missing_history_cells = 0
    unfillable_history_cells = 0

    for origin, target_dates, split in selected:
        cutoff = origin - pd.Timedelta(days=int(reporting_delay_days))
        eligible_dates = counts.index[counts.index < cutoff]
        if len(eligible_dates) == 0:
            raise ValueError(f"No truth is available before the reporting cutoff for {origin.date()}.")
        hist_dates = pd.date_range(end=eligible_dates[-1], periods=int(history_len), freq="7D")
        if hist_dates[0] < counts.index.min():
            raise ValueError(f"Insufficient truth history for forecast origin {origin.date()}.")

        hist_log = log_frame.reindex(hist_dates).to_numpy(dtype=np.float64)
        hist_season = season_frame.reindex(hist_dates).to_numpy(dtype=np.float64)
        hist_trend = trend_frame.reindex(hist_dates).to_numpy(dtype=np.float64)
        hist_missing = missing_frame.reindex(hist_dates).to_numpy(dtype=bool)
        history_count_samples.append(filled_frame.reindex(hist_dates).to_numpy(dtype=np.float32))
        history_samples.append(
            np.stack(
                [
                    hist_log,
                    np.broadcast_to(hist_season[:, 0, None], hist_log.shape),
                    np.broadcast_to(hist_season[:, 1, None], hist_log.shape),
                    hist_trend,
                    hist_missing,
                ],
                axis=-1,
            ).astype(np.float32)
        )
        target_samples.append(counts.reindex(target_dates).to_numpy(dtype=np.float64))

        missing_history_cells += int(hist_missing.sum())
        unfillable_history_cells += int((hist_missing & np.isnan(hist_log)).sum())
        history_dates.append(hist_dates.strftime("%Y-%m-%d").to_numpy(dtype=str))
        target_end_dates.append(target_dates.strftime("%Y-%m-%d").to_numpy(dtype=str))
        forecast_dates.append(origin.strftime("%Y-%m-%d"))
        cutoff_dates.append(cutoff.strftime("%Y-%m-%d"))
        history_end_dates.append(hist_dates[-1].strftime("%Y-%m-%d"))
        split_names.append(split)

    history = np.stack(history_samples)
    history_counts = np.stack(history_count_samples).astype(np.float32)
    target_counts_float = np.stack(target_samples)
    population = locations["population"].to_numpy(dtype=np.float64)
    target = (target_counts_float / population[None, None, :] * 100_000.0).astype(np.float32)
    target_counts = target_counts_float.astype(np.float32)
    target_missing_mask = np.isnan(target_counts_float)
    anchor_counts = history_counts[:, -1, :].astype(np.float64)
    anchor_rate = (anchor_counts / population[None, :] * 100_000.0).astype(np.float32)
    split_array = np.asarray(split_names, dtype=str)
    forecast_dates_array = np.asarray(forecast_dates, dtype=str)
    target_end_dates_array = np.stack(target_end_dates)
    n_samples = len(selected)
    n_regions = len(locations)

    domains = np.zeros(n_regions, dtype=np.int64)
    domain_one_hot = np.zeros((n_regions, 3), dtype=np.float32)
    domain_one_hot[:, 0] = 1.0
    hhs_regions = np.asarray([FIPS_TO_HHS[code] for code in fips], dtype=np.int64)
    hhs_one_hot = np.eye(10, dtype=np.float32)[hhs_regions - 1]
    log_population = np.log(population)
    log_population_mean = float(log_population.mean())
    log_population_std = float(log_population.std())
    if log_population_std <= 0.0:
        raise ValueError("Cannot standardize log population with zero variance.")
    standardized_log_population = ((log_population - log_population_mean) / log_population_std).astype(np.float32)
    static = np.concatenate([domain_one_hot, hhs_one_hot, standardized_log_population[:, None]], axis=1)

    same_hhs = hhs_regions[:, None] == hhs_regions[None, :]
    adjacency = np.where(same_hhs, 1.0, 0.05).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)

    future_interventions = np.zeros((n_samples, int(horizon), n_regions, 1), dtype=np.float32)
    dataset: dict[str, np.ndarray] = {
        "history": history,
        "history_counts": history_counts,
        "history_interventions": np.zeros((n_samples, int(history_len), n_regions, 1), dtype=np.float32),
        "future_interventions": future_interventions,
        "target": target,
        "target_counts": target_counts,
        "anchor_rate": anchor_rate,
        "anchor_counts": anchor_counts.astype(np.float32),
        "target_missing_mask": target_missing_mask,
        "population": population,
        "counterfactual_interventions": np.zeros_like(future_interventions),
        "counterfactual_target": np.zeros_like(target),
        "static": static.astype(np.float32),
        "adjacency": adjacency,
        "domains": domains,
        "has_counterfactual": np.asarray(False),
        "region_names": np.asarray(locations["abbreviation"].astype(str).tolist(), dtype=str),
        "location": np.asarray(fips, dtype=str),
        "location_names": np.asarray(locations["location_name"].astype(str).tolist(), dtype=str),
        "fips": np.asarray(fips, dtype=str),
        "hhs_regions": hhs_regions,
        "feature_names": np.asarray(FEATURE_NAMES, dtype=str),
        "static_feature_names": np.asarray(STATIC_FEATURE_NAMES, dtype=str),
        "intervention_names": np.asarray(["none"], dtype=str),
        "forecast_dates": forecast_dates_array,
        "target_end_dates": target_end_dates_array,
        "history_dates": np.stack(history_dates),
        "history_end_dates": np.asarray(history_end_dates, dtype=str),
        "reporting_cutoff_dates": np.asarray(cutoff_dates, dtype=str),
        "split": split_array,
        "sample_as_of": forecast_dates_array.copy(),
        "n_samples": np.asarray(n_samples, dtype=np.int64),
        "n_regions": np.asarray(n_regions, dtype=np.int64),
        "history_len": np.asarray(history_len, dtype=np.int64),
        "horizon": np.asarray(horizon, dtype=np.int64),
        "reporting_delay_days": np.asarray(reporting_delay_days, dtype=np.int64),
        "dataset_id": np.asarray("flusight-incident-hospitalizations"),
        "schema_id": np.asarray("epimech.tensor.v1"),
        "target_unit": np.asarray("hospitalizations_per_100000_per_week"),
        "target_counts_unit": np.asarray("hospitalizations_per_week"),
        "doi": np.asarray(DOI),
        "license": np.asarray(LICENSE),
        "source_url": np.asarray(SOURCE_URL),
        "source": np.asarray("cdcepi/Flusight-forecast-data"),
        "truth_snapshot_date": np.asarray("2023-06-23"),
        "data_as_of": np.asarray(counts.index.max().strftime("%Y-%m-%d")),
        "split_method": np.asarray("forecast_origin"),
        "baseline_values_used": np.asarray(False),
        "allow_backward_fill": np.asarray(False),
        "missing_policy": np.asarray(
            "forward_fill_history_only; leading_missing_remain_nan; targets_never_imputed"
        ),
        "season_formula": np.asarray("sin/cos(2*pi*day_of_year/365.25)"),
        "log_population_mean": np.asarray(log_population_mean, dtype=np.float64),
        "log_population_std": np.asarray(log_population_std, dtype=np.float64),
    }

    source_paths = [truth_path, locations_path, *baseline_paths]
    source_file_sha256 = {
        path.relative_to(root).as_posix(): _sha256_file(path) for path in source_paths
    }
    manifest_digest = hashlib.sha256()
    for relative_path in sorted(source_file_sha256):
        manifest_digest.update(relative_path.encode("utf-8"))
        manifest_digest.update(b"\0")
        manifest_digest.update(source_file_sha256[relative_path].encode("ascii"))
        manifest_digest.update(b"\n")
    source_sha256 = manifest_digest.hexdigest()
    dataset.update(
        {
            "sha256": np.asarray(source_sha256),
            "source_sha256": np.asarray(source_sha256),
            "source_file_sha256": _json_scalar(source_file_sha256),
            "truth_sha256": np.asarray(source_file_sha256[truth_path.relative_to(root).as_posix()]),
            "locations_sha256": np.asarray(source_file_sha256[locations_path.relative_to(root).as_posix()]),
            "sha256_algorithm": np.asarray(
                "SHA256 over sorted relative_path + NUL + file_SHA256 + LF"
            ),
        }
    )

    split_ranges = {
        name: {
            "start": start,
            "end": end,
            "count": int((split_array == name).sum()),
        }
        for name, (start, end) in SPLIT_RANGES.items()
    }
    split_indices = {
        name: np.flatnonzero(split_array == name).tolist() for name in SPLIT_RANGES
    }
    train_target_max = (
        pd.to_datetime(target_end_dates_array[split_array == "train"].ravel()).max()
        if (split_array == "train").any()
        else None
    )
    evaluation_origin_min = (
        pd.to_datetime(forecast_dates_array[split_array != "train"]).min()
        if (split_array != "train").any()
        else None
    )
    training_targets_embargoed = (
        train_target_max is None
        or evaluation_origin_min is None
        or train_target_max < evaluation_origin_min
    )
    embargo = {
        "policy": "strict forecast-origin ranges; no random shuffle",
        "training_target_end_max": None if train_target_max is None else train_target_max.strftime("%Y-%m-%d"),
        "evaluation_forecast_date_min": None if evaluation_origin_min is None else evaluation_origin_min.strftime("%Y-%m-%d"),
        "training_targets_before_evaluation_origins": bool(training_targets_embargoed),
        "train_to_evaluation_origin_gap_days": (
            None
            if train_target_max is None or evaluation_origin_min is None
            else int((evaluation_origin_min - train_target_max).days)
        ),
        "history_before_reporting_cutoff": True,
        "targets_after_forecast_origin": True,
    }
    dataset["split_ranges"] = _json_scalar(split_ranges)
    dataset["split_indices"] = _json_scalar(split_indices)
    dataset["embargo"] = _json_scalar(embargo)

    source_warnings = [
        "Truth is the final 2023-06-23 revised snapshot, not a point-in-time archive; "
        "the seven-day reporting cutoff reduces but cannot eliminate revision leakage.",
        "Baseline forecast values are not used; only forecast_date and target_end_date "
        "define rolling origins and target calendars.",
        "Missing historical counts are forward-filled only and marked by missing_mask; "
        "leading missing values remain NaN and target labels are never imputed.",
        "FluSight provides no intervention or counterfactual labels; all intervention "
        "channels are zero and counterfactual loss must remain disabled.",
        "The national US location and territories outside the 53 supported FIPS codes are excluded.",
    ]
    if excluded_origins:
        source_warnings.append(
            "Baseline origins outside the requested split ranges were excluded: "
            + ", ".join(excluded_origins)
            + "."
        )
    if missing_history_cells:
        source_warnings.append(
            f"{missing_history_cells} historical truth cells were missing; "
            f"{unfillable_history_cells} could not be forward-filled because no earlier value exists."
        )
    missing_target_cells = int(target_missing_mask.sum())
    if missing_target_cells:
        source_warnings.append(
            f"{missing_target_cells} target truth cells are missing and remain NaN."
        )
    dataset["source_warnings"] = _json_scalar(source_warnings)
    dataset["warnings"] = _json_scalar(source_warnings)

    if output_path is not None:
        _atomic_save(dataset, Path(output_path))
    return dataset


# A concise alias for callers that mirror the script name.
prepare_flusight_data = prepare_flusight_dataset


__all__ = [
    "BASELINE_DIRNAME",
    "DEFAULT_RAW_DIR",
    "DOI",
    "FEATURE_NAMES",
    "FIPS_TO_HHS",
    "LICENSE",
    "SPLIT_RANGES",
    "STATIC_FEATURE_NAMES",
    "TRUTH_FILENAME",
    "prepare_flusight_data",
    "prepare_flusight_dataset",
]
