"""Model-independent probabilistic forecast scoring with NumPy and pandas.

WIS uses the standard weighted interval-score formulation, including a
weighted median absolute error and symmetric prediction intervals.  Scores can
be computed from FluSight-style long tables, wide tables, or quantile arrays.
Confidence intervals use a paired cluster (block) bootstrap whose blocks are
forecast dates, so all targets issued on the same date are resampled together.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import pandas as pd


FLUSIGHT_QUANTILES = tuple(
    [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]
    + [0.5]
    + [0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
)
FLUSIGHT_INTERVAL_LEVELS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)

TARGET_KEYS = ("forecast_date", "target_end_date", "location", "horizon")
DEFAULT_GROUP_BY = ("horizon", "location", "season", "forecast_date")
_COVERAGE_LEVELS = (0.5, 0.9, 0.95)


@dataclass
class _PreparedForecasts:
    """One row per forecast target, with numeric quantile columns."""

    frame: pd.DataFrame
    quantile_levels: np.ndarray
    interval_levels: tuple[float, ...]


def _as_float_array(value: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_levels(levels: Sequence[float] | np.ndarray, name: str = "quantile_levels") -> np.ndarray:
    array = _as_float_array(levels, name)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if np.any((array < 0) | (array > 1)):
        raise ValueError(f"{name} must lie in [0, 1]")
    if np.unique(array).size != array.size:
        raise ValueError(f"{name} must not contain duplicates")
    return array


def _validate_interval_level(level: float) -> float:
    value = float(level)
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("interval levels must lie strictly between 0 and 1")
    return value


def _interval_pairs(
    quantile_levels: np.ndarray, interval_levels: Sequence[float] | np.ndarray | None
) -> tuple[float, ...]:
    """Return central interval levels whose two endpoints are available."""
    available = tuple(float(1 - 2 * q) for q in quantile_levels if q < 0.5)
    if interval_levels is None:
        return tuple(sorted(set(round(level, 12) for level in available)))
    requested = tuple(sorted(_validate_interval_level(level) for level in interval_levels))
    for level in requested:
        if not any(np.isclose(level, candidate, rtol=0, atol=1e-10) for candidate in available):
            endpoints = ((1 - level) / 2, (1 + level) / 2)
            raise ValueError(f"interval level {level:g} requires quantiles {endpoints[0]:g} and {endpoints[1]:g}")
    return requested


def _interval_indices(quantile_levels: np.ndarray, level: float) -> tuple[int, int]:
    lower_q, upper_q = (1 - level) / 2, (1 + level) / 2
    lower = np.flatnonzero(np.isclose(quantile_levels, lower_q, rtol=0, atol=1e-10))
    upper = np.flatnonzero(np.isclose(quantile_levels, upper_q, rtol=0, atol=1e-10))
    if lower.size != 1 or upper.size != 1:
        raise ValueError(f"quantiles {lower_q:g} and {upper_q:g} are required for a {level:g} interval")
    return int(lower[0]), int(upper[0])


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, level: float) -> np.ndarray:
    """Unweighted interval score: width plus calibrated under/over penalties."""
    level = _validate_interval_level(level)
    observed, low, high = np.broadcast_arrays(
        _as_float_array(actual, "actual"), _as_float_array(lower, "lower"), _as_float_array(upper, "upper")
    )
    if np.any(low > high):
        raise ValueError("lower interval bounds must not exceed upper bounds")
    return (high - low) + (2 / level) * np.maximum(low - observed, 0) + (2 / level) * np.maximum(observed - high, 0)


def pinball_score(actual: np.ndarray, prediction: np.ndarray, level: float) -> np.ndarray:
    """Quantile (pinball) loss for a single quantile level in [0, 1]."""
    level = float(level)
    if not np.isfinite(level) or not 0 <= level <= 1:
        raise ValueError("quantile levels must lie in [0, 1]")
    observed, predicted = np.broadcast_arrays(
        _as_float_array(actual, "actual"), _as_float_array(prediction, "prediction")
    )
    error = observed - predicted
    return np.maximum(level * error, (level - 1) * error)


def weighted_interval_score(
    actual: np.ndarray,
    quantile_values: np.ndarray,
    quantile_levels: Sequence[float] | np.ndarray,
    interval_levels: Sequence[float] | np.ndarray | None = None,
    *,
    median: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute WIS and its additive components for every forecast target.

    Parameters
    ----------
    actual : array of shape (n,)
    quantile_values : array of shape (n, n_quantiles)
    quantile_levels : quantile probabilities corresponding to the columns.
        A median quantile (0.5) is required unless ``median`` is supplied.
    interval_levels : optional central interval coverage levels to include in
        WIS.  By default every symmetric lower/upper quantile pair is used.
    median : optional explicit median when 0.5 is not in ``quantile_levels``.

    Returns
    -------
    dict of arrays
        ``wis``, ``wis_median``, ``wis_interval_width``,
        ``wis_underprediction``, ``wis_overprediction`` and their median /
        interval sub-components.  The components sum exactly to ``wis``.
    """
    levels = _validate_levels(quantile_levels)
    predictions = _as_float_array(quantile_values, "quantile_values")
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    if predictions.ndim != 2 or predictions.shape[1] != levels.size:
        raise ValueError("quantile_values must have shape (n_targets, n_quantiles)")
    if predictions.shape[0] == 0:
        raise ValueError("at least one forecast target is required")
    observed = _as_float_array(actual, "actual")
    try:
        observed = np.broadcast_to(observed, (predictions.shape[0],))
    except ValueError as exc:
        raise ValueError("actual must be scalar or have one value per forecast target") from exc
    if np.any(np.diff(predictions, axis=1) < 0):
        raise ValueError("quantile predictions must be non-decreasing across quantile_levels")

    median_indices = np.flatnonzero(levels == 0.5)
    if median is None:
        if median_indices.size != 1:
            raise ValueError("a median quantile (0.5) or an explicit median is required")
        median_values = predictions[:, median_indices[0]]
    else:
        if median_indices.size:
            median_values = predictions[:, median_indices[0]]
        else:
            median_values = _as_float_array(median, "median")
            try:
                median_values = np.broadcast_to(median_values, (predictions.shape[0],))
            except ValueError as exc:
                raise ValueError("median must be scalar or have one value per forecast target") from exc

    pairs = _interval_pairs(levels, interval_levels)
    denominator = len(pairs) + 0.5
    median_error = observed - median_values
    median_under = 0.5 * np.maximum(median_error, 0)
    median_over = 0.5 * np.maximum(-median_error, 0)
    width = np.zeros_like(observed, dtype=float)
    under = np.zeros_like(observed, dtype=float)
    over = np.zeros_like(observed, dtype=float)
    for level in pairs:
        low_index, high_index = _interval_indices(levels, level)
        lower, upper = predictions[:, low_index], predictions[:, high_index]
        if np.any(lower > upper):
            raise ValueError("lower interval bounds must not exceed upper bounds")
        weight = level / 2
        width += weight * (upper - lower)
        # (level / 2) * (2 / level) * penalty = penalty.
        under += np.maximum(observed - upper, 0)
        over += np.maximum(lower - observed, 0)

    result = {
        "wis_median": median_under + median_over,
        "wis_median_underprediction": median_under,
        "wis_median_overprediction": median_over,
        "wis_interval_width": width,
        "wis_interval_underprediction": under,
        "wis_interval_overprediction": over,
        "wis_underprediction": median_under + under,
        "wis_overprediction": median_over + over,
    }
    result = {key: value / denominator for key, value in result.items()}
    result["wis"] = result["wis_interval_width"] + result["wis_underprediction"] + result["wis_overprediction"]
    return result


def wis(
    actual: np.ndarray,
    quantile_values: np.ndarray,
    quantile_levels: Sequence[float] | np.ndarray = FLUSIGHT_QUANTILES,
    interval_levels: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float]:
    """Return mean WIS and mean additive components as scalar values."""
    components = weighted_interval_score(actual, quantile_values, quantile_levels, interval_levels)
    return {key: float(np.mean(value)) for key, value in components.items()}


def coverage_metrics(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-target empirical coverage and width for a central interval."""
    observed, low, high = np.broadcast_arrays(
        _as_float_array(actual, "actual"), _as_float_array(lower, "lower"), _as_float_array(upper, "upper")
    )
    if np.any(low > high):
        raise ValueError("lower interval bounds must not exceed upper bounds")
    return {"coverage": (observed >= low) & (observed <= high), "width": high - low}


def point_metrics(actual: np.ndarray, median: np.ndarray) -> dict[str, float]:
    """Return MAE, RMSE and WAPE for point (median) forecasts."""
    observed, predicted = np.broadcast_arrays(
        _as_float_array(actual, "actual"), _as_float_array(median, "median")
    )
    if observed.size == 0:
        raise ValueError("at least one observation is required")
    error = predicted - observed
    denominator = float(np.sum(np.abs(observed)))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.sum(np.abs(error)) / denominator) if denominator > 0 else float("nan"),
    }


def relative_wis(model_wis: np.ndarray, baseline_wis: np.ndarray) -> np.ndarray:
    """Paired relative WIS: ``(model - baseline) / baseline``.

    Negative values indicate an improvement.  A zero baseline yields ``0``
    when both scores are zero and ``inf`` when only the model score is positive.
    """
    model, baseline = np.broadcast_arrays(
        _as_float_array(model_wis, "model_wis"), _as_float_array(baseline_wis, "baseline_wis")
    )
    if np.any(model < 0) or np.any(baseline < 0):
        raise ValueError("WIS values must be non-negative")
    result = np.full(model.shape, np.nan, dtype=float)
    np.divide(model - baseline, baseline, out=result, where=baseline != 0)
    result[(baseline == 0) & (model == 0)] = 0.0
    result[(baseline == 0) & (model > 0)] = np.inf
    return result


def relative_weighted_interval_score(
    actual: np.ndarray,
    model_predictions: np.ndarray,
    baseline_predictions: np.ndarray,
    quantile_levels: Sequence[float] | np.ndarray = FLUSIGHT_QUANTILES,
) -> float:
    """Mean paired relative WIS directly from two quantile prediction arrays."""
    model = weighted_interval_score(actual, model_predictions, quantile_levels)["wis"]
    baseline = weighted_interval_score(actual, baseline_predictions, quantile_levels)["wis"]
    return float(np.mean(relative_wis(model, baseline)))


def interval_coverage(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    quantiles: Sequence[float] | None = None,
) -> float:
    """Mean empirical coverage; ``quantiles`` is accepted for API compatibility."""
    if quantiles is not None:
        levels = _validate_levels(quantiles)
        if levels.size != 2:
            raise ValueError("quantiles must contain the lower and upper endpoint probabilities")
    return float(np.mean(coverage_metrics(actual, lower, upper)["coverage"]))


def _quantile_from_column(name: Any) -> float | None:
    if isinstance(name, (int, float, np.integer, np.floating)) and not isinstance(name, (bool, np.bool_)):
        value = float(name)
        return value if 0 <= value <= 1 else None
    text = str(name).strip().lower()
    if text in {"median", "point", "prediction"}:
        return 0.5
    match = re.fullmatch(r"(?:q|quantile)[_-]?(0?(?:\.\d+)|1(?:\.0+)?)", text)
    if match:
        return float(match.group(1))
    match = re.fullmatch(r"(lower|upper)[_-](0?(?:\.\d+)|1(?:\.0+)?)", text)
    if match:
        level = float(match.group(2))
        if not 0 < level < 1:
            return None
        return (1 - level) / 2 if match.group(1) == "lower" else (1 + level) / 2
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0 <= value <= 1 else None


def _complete_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    defaults: dict[str, Any] = {
        "forecast_date": pd.Timestamp("2000-01-01"),
        "target_end_date": pd.Timestamp("2000-01-01"),
        "location": "all",
        "horizon": 1,
    }
    for column, default in defaults.items():
        if column not in frame:
            frame[column] = default
        if frame[column].isna().any():
            raise ValueError(f"{column} must not contain missing values")
    for column in ("forecast_date", "target_end_date"):
        frame[column] = pd.to_datetime(frame[column], errors="raise")
        if frame[column].isna().any():
            raise ValueError(f"{column} must contain valid dates")
    frame["location"] = frame["location"].astype(str)
    frame["horizon"] = pd.to_numeric(frame["horizon"], errors="raise").astype(float)
    if not np.isfinite(frame["horizon"].to_numpy()).all():
        raise ValueError("horizon must contain finite numeric values")
    return frame


def _add_season(frame: pd.DataFrame, season_start_month: int) -> pd.DataFrame:
    if not 1 <= season_start_month <= 12:
        raise ValueError("season_start_month must be between 1 and 12")
    if "season" not in frame:
        dates = frame["forecast_date"]
        years = dates.dt.year.to_numpy() - (dates.dt.month.to_numpy() < season_start_month)
        frame["season"] = [f"{year}/{str(year + 1)[-2:]}" for year in years]
    elif frame["season"].isna().any():
        raise ValueError("season must not contain missing values")
    return frame


def _numeric_series(series: pd.Series, name: str) -> pd.Series:
    try:
        values = pd.to_numeric(series, errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _from_long(frame: pd.DataFrame, season_start_month: int) -> pd.DataFrame:
    required = {"actual", "type", "value"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"long forecasts are missing columns: {sorted(missing)}")
    frame = _complete_metadata(frame)
    frame["actual"] = _numeric_series(frame["actual"], "actual")
    frame["value"] = _numeric_series(frame["value"], "value")
    frame["type"] = frame["type"].astype(str).str.strip().str.lower()
    if frame["type"].isin({"interval"}).any():
        interval_rows = frame["type"].eq("interval")
        if not {"lower", "upper"}.issubset(frame.columns):
            raise ValueError("long interval rows require lower and upper columns; quantile rows are preferred")
        levels = _numeric_series(frame.loc[interval_rows, "quantile"], "interval quantile")
        levels = levels.where(levels <= 1, levels / 100)
        if not levels.between(0, 1, inclusive="neither").all():
            raise ValueError("long interval quantiles must be coverage levels strictly between 0 and 1")
        lower_rows = frame.loc[interval_rows, TARGET_KEYS + ["actual", "lower"]].copy()
        upper_rows = frame.loc[interval_rows, TARGET_KEYS + ["actual", "upper"]].copy()
        metadata = [column for column in ("season",) if column in frame]
        if metadata:
            lower_rows[metadata] = frame.loc[interval_rows, metadata]
            upper_rows[metadata] = frame.loc[interval_rows, metadata]
        lower_rows["type"], upper_rows["type"] = "quantile", "quantile"
        lower_rows["quantile"] = (1 - levels.to_numpy()) / 2
        upper_rows["quantile"] = (1 + levels.to_numpy()) / 2
        lower_rows = lower_rows.rename(columns={"lower": "value"})
        upper_rows = upper_rows.rename(columns={"upper": "value"})
        frame = pd.concat([frame.loc[~interval_rows], lower_rows, upper_rows], ignore_index=True)
        frame["value"] = _numeric_series(frame["value"], "value")

    if frame.empty:
        raise ValueError("long forecasts must contain quantile or point rows")
    if not frame["type"].isin({"quantile", "point", "median"}).all():
        unknown = sorted(frame.loc[~frame["type"].isin({"quantile", "point", "median"}), "type"].unique())
        raise ValueError(f"unsupported forecast type(s): {unknown}")
    point_rows = frame["type"].ne("quantile")
    if "quantile" not in frame:
        frame["quantile"] = np.nan
    frame.loc[point_rows, "quantile"] = 0.5
    frame["quantile"] = _numeric_series(frame["quantile"], "quantile")
    if not frame["quantile"].between(0, 1, inclusive="both").all():
        raise ValueError("quantile values must lie in [0, 1]")

    actual_counts = frame.groupby(list(TARGET_KEYS), dropna=False)["actual"].nunique(dropna=False)
    if (actual_counts > 1).any():
        raise ValueError("each forecast target must have exactly one actual value")
    if frame.duplicated(list(TARGET_KEYS) + ["quantile"]).any():
        raise ValueError("duplicate quantile rows for the same forecast target")
    metadata = [column for column in ("season",) if column in frame]
    targets = frame[list(TARGET_KEYS) + metadata + ["actual"]].drop_duplicates(list(TARGET_KEYS))
    wide = frame.pivot(index=list(TARGET_KEYS), columns="quantile", values="value").reset_index()
    wide.columns = [str(column) if isinstance(column, (float, np.floating)) else column for column in wide.columns]
    return targets.merge(wide, on=list(TARGET_KEYS), how="left", validate="one_to_one")


def _from_wide(frame: pd.DataFrame, season_start_month: int) -> pd.DataFrame:
    frame = _complete_metadata(frame)
    if "actual" not in frame:
        raise ValueError("forecasts must contain an actual column")
    frame["actual"] = _numeric_series(frame["actual"], "actual")
    detected: dict[float, str] = {}
    for column in frame.columns:
        if column in TARGET_KEYS or column in {"actual", "season"}:
            continue
        level = _quantile_from_column(column)
        if level is not None:
            if level in detected and detected[level] != column:
                raise ValueError(f"multiple columns represent quantile {level:g}")
            detected[level] = column
    if not detected:
        raise ValueError("no quantile columns were found in the wide forecast table")
    quantile_columns = {str(level): detected[level] for level in sorted(detected)}
    return frame.rename(columns=quantile_columns)


def _from_array(
    forecasts: np.ndarray,
    actual: np.ndarray | None,
    quantile_levels: Sequence[float] | np.ndarray | None,
    metadata: Mapping[str, Any] | None,
) -> pd.DataFrame:
    values = _as_float_array(forecasts, "forecasts")
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("wide forecast arrays must have shape (n_targets, n_quantiles)")
    if actual is None:
        raise ValueError("actual is required when forecasts are supplied as an array")
    if quantile_levels is None:
        if values.shape[1] != 1:
            raise ValueError("quantile_levels are required for a wide forecast array")
        quantile_levels = (0.5,)
    levels = _validate_levels(quantile_levels)
    if values.shape[1] != levels.size:
        raise ValueError("the number of forecast array columns must match quantile_levels")
    observed = _as_float_array(actual, "actual").reshape(-1)
    if observed.size != values.shape[0]:
        raise ValueError("actual and forecasts must have the same number of targets")
    frame = pd.DataFrame(values, columns=[str(level) for level in levels])
    frame["actual"] = observed
    for column, default in {
        "forecast_date": pd.Timestamp("2000-01-01"),
        "target_end_date": pd.Timestamp("2000-01-01"),
        "location": "all",
        # Distinct default horizons keep independent array rows addressable.
        "horizon": np.arange(1, values.shape[0] + 1),
    }.items():
        value = (metadata or {}).get(column, default)
        if np.isscalar(value):
            frame[column] = value
        else:
            try:
                frame[column] = np.broadcast_to(np.asarray(value), (values.shape[0],))
            except ValueError as exc:
                raise ValueError(f"{column} must be scalar or have one value per target") from exc
    if "season" in (metadata or {}):
        frame["season"] = (metadata or {})["season"]
    return frame


def _prepare(
    forecasts: pd.DataFrame | Mapping[str, Any] | np.ndarray,
    actual: np.ndarray | None,
    quantile_levels: Sequence[float] | np.ndarray | None,
    interval_levels: Sequence[float] | np.ndarray | None,
    season_start_month: int,
    metadata: Mapping[str, Any] | None,
) -> _PreparedForecasts:
    if isinstance(forecasts, pd.DataFrame):
        is_long = {"type", "value"}.issubset(forecasts.columns)
        frame = _from_long(forecasts, season_start_month) if is_long else _from_wide(forecasts, season_start_month)
        if actual is not None:
            raise ValueError("actual must be a column when forecasts are a DataFrame")
    elif isinstance(forecasts, Mapping):
        mapping = forecasts.copy()
        if "quantiles" in mapping:
            observed = mapping.pop("actual", actual)
            array_metadata = {key: mapping.pop(key) for key in list(mapping) if key in {*TARGET_KEYS, "season"}}
            frame = _from_array(mapping.pop("quantiles"), observed, quantile_levels, array_metadata)
            for key, value in mapping.items():
                frame[key] = value
        else:
            frame = pd.DataFrame(mapping)
            is_long = {"type", "value"}.issubset(frame.columns)
            frame = _from_long(frame, season_start_month) if is_long else _from_wide(frame, season_start_month)
            if actual is not None:
                raise ValueError("actual must be a key when forecasts are a mapping")
    else:
        frame = _from_array(forecasts, actual, quantile_levels, metadata)

    frame = _add_season(frame, season_start_month)
    if frame.empty:
        raise ValueError("at least one forecast target is required")
    if frame.duplicated(list(TARGET_KEYS)).any():
        raise ValueError("each forecast target must appear exactly once")
    detected = {_quantile_from_column(column): column for column in frame.columns if _quantile_from_column(column) is not None}
    if 0.5 not in detected:
        raise ValueError("a median quantile (0.5) or median column is required")
    levels = np.array(sorted(detected), dtype=float)
    if quantile_levels is not None:
        requested = _validate_levels(quantile_levels)
        missing = set(requested).difference(levels)
        if missing:
            raise ValueError(f"forecasts are missing quantiles: {sorted(missing)}")
        # Retain the median even for an explicit point-only baseline.
        levels = np.array(sorted(set(requested).union({0.5})), dtype=float)
    quantile_columns = [detected[level] for level in levels]
    values = _as_float_array(frame[quantile_columns].to_numpy(), "quantile values")
    if np.any(np.diff(values, axis=1) < 0):
        raise ValueError("quantile predictions must be non-decreasing for every target")
    for column, level in zip(quantile_columns, levels):
        frame[column] = values[:, list(levels).index(level)]
    pairs = _interval_pairs(levels, interval_levels)
    return _PreparedForecasts(frame=frame, quantile_levels=levels, interval_levels=pairs)


def _score_rows(prepared: _PreparedForecasts, coverage_levels: Sequence[float] | None) -> pd.DataFrame:
    frame = prepared.frame
    levels = prepared.quantile_levels
    quantile_columns = [str(level) for level in levels]
    values = frame[quantile_columns].to_numpy(dtype=float)
    rows = frame.drop(columns=quantile_columns).copy()
    components = weighted_interval_score(
        frame["actual"].to_numpy(dtype=float), values, levels, prepared.interval_levels
    )
    for name, component in components.items():
        rows[name] = component

    error = frame["0.5"].to_numpy(dtype=float) - frame["actual"].to_numpy(dtype=float)
    rows["_absolute_error"] = np.abs(error)
    rows["_squared_error"] = error**2
    rows["_absolute_actual"] = np.abs(frame["actual"].to_numpy(dtype=float))

    requested_coverage = prepared.interval_levels if coverage_levels is None else tuple(
        sorted(_validate_interval_level(level) for level in coverage_levels)
    )
    for level in requested_coverage:
        low_index, high_index = _interval_indices(levels, level)
        coverage = coverage_metrics(frame["actual"].to_numpy(dtype=float), values[:, low_index], values[:, high_index])
        rows[f"coverage_{level:g}"] = coverage["coverage"].astype(float)
        rows[f"width_{level:g}"] = coverage["width"]
    return rows


def _attach_baseline(rows: pd.DataFrame, baseline: _PreparedForecasts, interval_levels: tuple[float, ...]) -> pd.DataFrame:
    # Re-score the baseline on the same targets and WIS interval set.
    baseline_rows = _score_rows(baseline, coverage_levels=None)
    baseline_wis = baseline_rows[list(TARGET_KEYS) + ["wis"]].rename(columns={"wis": "_baseline_wis"})
    result = rows.merge(baseline_wis, on=list(TARGET_KEYS), how="left", validate="one_to_one")
    result["relative_wis"] = relative_wis(result["wis"].to_numpy(), result["_baseline_wis"].to_numpy())
    result["wis_ratio"] = result["wis"] / result["_baseline_wis"].replace(0, np.nan)
    return result


def _mean_metrics(rows: pd.DataFrame) -> dict[str, float]:
    metrics = {column: float(rows[column].mean()) for column in rows.columns if column.startswith(("wis", "coverage_", "width_"))}
    metrics.update(
        mae=float(rows["_absolute_error"].mean()),
        rmse=float(np.sqrt(rows["_squared_error"].mean())),
    )
    denominator = float(rows["_absolute_actual"].sum())
    metrics["wape"] = float(rows["_absolute_error"].sum() / denominator) if denominator > 0 else float("nan")
    if "relative_wis" in rows:
        metrics["relative_wis"] = float(rows["relative_wis"].mean())
        metrics["wis_ratio"] = float(rows["wis_ratio"].mean())
    return metrics


def _bootstrap_distributions(
    rows: pd.DataFrame,
    n_bootstrap: int,
    confidence: float,
    seed: int | np.random.Generator | None,
) -> tuple[dict[str, float], dict[str, np.ndarray], np.ndarray] | None:
    """Bootstrap metric means, sampling whole forecast-date blocks."""
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    dates = rows["forecast_date"].to_numpy()
    clusters, codes = np.unique(dates, return_inverse=True)
    if clusters.size < 2:
        return None
    mean_columns = [
        column
        for column in rows.columns
        if column.startswith(("wis", "coverage_", "width_")) and column != "wis_ratio"
    ]
    matrix = rows[mean_columns].to_numpy(dtype=float)
    absolute_error = rows["_absolute_error"].to_numpy(dtype=float)
    squared_error = rows["_squared_error"].to_numpy(dtype=float)
    absolute_actual = rows["_absolute_actual"].to_numpy(dtype=float)
    has_relative = "relative_wis" in rows
    relative = rows["relative_wis"].to_numpy(dtype=float) if has_relative else None
    ratio = rows["wis_ratio"].to_numpy(dtype=float) if has_relative else None
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {column: [] for column in mean_columns}
    draws.update({"mae": [], "rmse": [], "wape": []})
    if has_relative:
        draws.update({"relative_wis": [], "wis_ratio": []})

    for _ in range(n_bootstrap):
        sampled = rng.integers(0, clusters.size, size=clusters.size)
        weights = np.bincount(sampled, minlength=clusters.size).astype(float)
        row_weights = weights[codes]
        total = float(row_weights.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            means = np.nansum(matrix * row_weights[:, None], axis=0) / total
        for column, value in zip(mean_columns, means):
            draws[column].append(float(value))
        draws["mae"].append(float(np.sum(absolute_error * row_weights) / total))
        draws["rmse"].append(float(np.sqrt(np.sum(squared_error * row_weights) / total)))
        denominator = float(np.sum(absolute_actual * row_weights))
        draws["wape"].append(float(np.sum(absolute_error * row_weights) / denominator) if denominator > 0 else float("nan"))
        if has_relative:
            valid = ~np.isnan(relative)
            valid_total = float(row_weights[valid].sum())
            draws["relative_wis"].append(
                float(np.sum(relative[valid] * row_weights[valid]) / valid_total) if valid_total > 0 else float("nan")
            )
            valid = ~np.isnan(ratio)
            valid_total = float(row_weights[valid].sum())
            draws["wis_ratio"].append(
                float(np.sum(ratio[valid] * row_weights[valid]) / valid_total) if valid_total > 0 else float("nan")
            )
    arrays = {metric: np.asarray(values, dtype=float) for metric, values in draws.items()}
    estimates = _mean_metrics(rows)
    return estimates, arrays, clusters


def score_forecasts(
    forecasts: pd.DataFrame | Mapping[str, Any] | np.ndarray,
    actual: np.ndarray | None = None,
    *,
    baseline: pd.DataFrame | Mapping[str, Any] | np.ndarray | None = None,
    quantile_levels: Sequence[float] | np.ndarray | None = None,
    interval_levels: Sequence[float] | np.ndarray | None = None,
    coverage_levels: Sequence[float] | np.ndarray | None = None,
    group_by: Sequence[str] | None = None,
    season_start_month: int = 10,
    n_bootstrap: int = 0,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = 42,
    metadata: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Score probabilistic forecasts and optionally compare with a baseline.

    ``forecasts`` may be a long table with ``type``, ``quantile`` and ``value``;
    a wide table with numeric or ``q0.025``-style quantile columns; a mapping of
    arrays; or a two-dimensional quantile array.  Tables use ``actual`` and
    target keys ``forecast_date``, ``target_end_date``, ``location``, and
    ``horizon``.  Missing table keys receive constant defaults; independent
    array rows receive distinct default horizons.  A missing ``season``
    is derived from ``forecast_date`` using ``season_start_month`` (October by
    default, producing labels such as ``2024/25``).

    WIS uses every symmetric quantile pair by default (all eleven FluSight
    intervals for the 23-level grid).  ``interval_levels`` can select a subset.
    Coverage and width are reported for all WIS intervals, or ``coverage_levels``
    when supplied.  Results are grouped by ``horizon``, ``location``, ``season``
    and ``forecast_date`` by default; pass ``group_by=[]`` for an overall score.

    ``baseline`` is aligned on the four target keys and evaluated with the same
    WIS intervals.  Relative WIS is the mean of paired per-target relative
    differences.  When ``n_bootstrap > 0``, percentile 95% (or ``confidence``)
    intervals are added as ``<metric>_ci_lower`` and ``<metric>_ci_upper``.
    Whole forecast dates are resampled together for both model and baseline.
    Groups with only one forecast date have NaN confidence intervals.
    """
    if group_by is None:
        group_by = DEFAULT_GROUP_BY
    group_by = list(group_by)
    prepared = _prepare(forecasts, actual, quantile_levels, interval_levels, season_start_month, metadata)
    rows = _score_rows(prepared, coverage_levels)
    if baseline is not None:
        baseline_prepared = _prepare(baseline, actual, quantile_levels, prepared.interval_levels, season_start_month, metadata)
        rows = _attach_baseline(rows, baseline_prepared, prepared.interval_levels)
    unknown = set(group_by).difference(rows.columns)
    if unknown:
        raise ValueError(f"unknown group_by columns: {sorted(unknown)}")

    grouped = rows.groupby(group_by, sort=True, dropna=False) if group_by else [(None, rows)]
    records: list[dict[str, Any]] = []
    for key, group in grouped:
        bootstrap_result = _bootstrap_distributions(group, n_bootstrap, confidence, seed) if n_bootstrap else None
        estimates, arrays, _ = bootstrap_result or (None, None, None)
        point = _mean_metrics(group)
        if arrays is not None:
            point = estimates
        record: dict[str, Any] = {}
        if group_by:
            record.update(zip(group_by, key if isinstance(key, tuple) else (key,)))
        record.update(point)
        record["n_obs"] = int(len(group))
        record["n_forecast_dates"] = int(group["forecast_date"].nunique())
        if arrays is not None:
            alpha = 1 - confidence
            for metric, samples in arrays.items():
                lower, upper = np.nanquantile(samples, [alpha / 2, 1 - alpha / 2])
                record[f"{metric}_ci_lower"] = float(lower)
                record[f"{metric}_ci_upper"] = float(upper)
        elif n_bootstrap:
            for metric in point:
                record[f"{metric}_ci_lower"] = float("nan")
                record[f"{metric}_ci_upper"] = float("nan")
        records.append(record)
    return pd.DataFrame(records)


def paired_block_bootstrap(
    forecasts: pd.DataFrame | Mapping[str, Any] | np.ndarray,
    actual: np.ndarray | None = None,
    *,
    baseline: pd.DataFrame | Mapping[str, Any] | np.ndarray | None = None,
    quantile_levels: Sequence[float] | np.ndarray | None = None,
    interval_levels: Sequence[float] | np.ndarray | None = None,
    group_by: Sequence[str] | None = (),
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int | np.random.Generator | None = 42,
    season_start_month: int = 10,
    metadata: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Return point estimates and paired cluster-bootstrap confidence intervals.

    The output has ``metric``, ``estimate``, ``ci_lower`` and ``ci_upper``
    columns (plus any requested group keys).  At least two distinct forecast
    dates are required for each group.  Resampling dates rather than individual
    rows preserves within-date dependence, and using the same sampled dates for
    model and baseline preserves their pairing.
    """
    prepared = _prepare(forecasts, actual, quantile_levels, interval_levels, season_start_month, metadata)
    rows = _score_rows(prepared, coverage_levels=None)
    if baseline is not None:
        baseline_prepared = _prepare(baseline, actual, quantile_levels, prepared.interval_levels, season_start_month, metadata)
        rows = _attach_baseline(rows, baseline_prepared, prepared.interval_levels)
    group_by = list(group_by or ())
    groups = rows.groupby(group_by, sort=True, dropna=False) if group_by else [(None, rows)]
    rng = np.random.default_rng(seed)
    records = []
    for key, group in groups:
        result = _bootstrap_distributions(group, n_bootstrap, confidence, rng)
        if result is None:
            raise ValueError("paired block bootstrap requires at least two distinct forecast_date values per group")
        estimates, arrays, _ = result
        alpha = 1 - confidence
        record = dict(zip(group_by, key if isinstance(key, tuple) else (key,))) if group_by else {}
        for metric, samples in arrays.items():
            lower, upper = np.nanquantile(samples, [alpha / 2, 1 - alpha / 2])
            records.append({**record, "metric": metric, "estimate": estimates[metric], "ci_lower": float(lower), "ci_upper": float(upper)})
    return pd.DataFrame(records)


__all__ = [
    "FLUSIGHT_QUANTILES",
    "FLUSIGHT_INTERVAL_LEVELS",
    "TARGET_KEYS",
    "wis",
    "weighted_interval_score",
    "interval_score",
    "pinball_score",
    "coverage_metrics",
    "point_metrics",
    "relative_wis",
    "relative_weighted_interval_score",
    "interval_coverage",
    "score_forecasts",
    "paired_block_bootstrap",
]
