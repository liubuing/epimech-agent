"""Public-data adapters.

The core demo uses synthetic data.  These adapters provide a reproducible path
to OWID/CDC-style long tables and weather covariates without making network
access a hard requirement for model tests.
"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


OWID_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"


def download_owid(output_path: str | Path, timeout: int = 60) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(OWID_URL, timeout=timeout) as response:
        payload = response.read()
    output_path.write_bytes(payload)
    return output_path


def prepare_owid_sample(
    csv_path: str | Path,
    output_path: str | Path,
    countries: list[str] | None = None,
    start: str = "2021-01-01",
    end: str = "2022-12-31",
    history_len: int = 52,
    horizon: int = 8,
    max_samples: int = 160,
) -> dict:
    """Convert OWID country-level data to the EpiMech weekly tensor schema.

    The full OWID schema uses smoothed weekly incidence per 10,000 people.  The
    Hugging Face EPI-Eval mirror has a reduced schema and is converted to weekly
    cases in thousands.  Both are incidence proxies, not SEIR prevalence; the
    adapter is intended for transfer experiments and must not be interpreted as
    a calibrated clinical forecast.
    """
    frame = pd.read_csv(csv_path, parse_dates=["date"])
    location_col = "location" if "location" in frame.columns else ("country" if "country" in frame.columns else "location_name")
    if location_col not in frame.columns:
        raise ValueError("Expected an OWID location, country, or location_name column.")
    if countries is None:
        countries = [
            "United States",
            "India",
            "Brazil",
            "Germany",
            "France",
            "Japan",
            "South Africa",
            "Australia",
            "Canada",
            "Italy",
            "Spain",
            "Mexico",
        ]
    frame = frame[frame[location_col].isin(countries) & (frame["date"] >= start) & (frame["date"] <= end)].copy()
    frame = frame.sort_values([location_col, "date"])

    full_schema = "new_cases_per_million" in frame.columns or "new_cases_smoothed_per_million" in frame.columns
    weekly = []
    for country, group in frame.groupby(location_col):
        group = group.set_index("date")
        if full_schema:
            source_col = "new_cases_per_million" if "new_cases_per_million" in group.columns else "new_cases_smoothed_per_million"
            aggregated = group.resample("W-SUN").mean(numeric_only=True)
            # Daily per-million values are summed to obtain weekly cases per
            # million, then converted to weekly cases per 10,000 below.
            aggregated["weekly_cases_per_million"] = group[source_col].resample("W-SUN").sum()
            aggregated["weekly_cases_per_1000"] = aggregated["weekly_cases_per_million"] / 100.0
            aggregated["new_tests_smoothed_7day_avg_per_thousand"] = group.get("new_tests", pd.Series(index=group.index, dtype=float)).resample("W-SUN").sum() / 1000.0
            aggregated["hosp_patients_per_million"] = group.get("hosp_patients", pd.Series(index=group.index, dtype=float)).resample("W-SUN").mean()
            aggregated["vaccination_feature"] = np.log1p(group.get("people_vaccinated", pd.Series(index=group.index, dtype=float)).resample("W-SUN").mean())
        else:
            aggregation = {name: "sum" for name in ["new_cases", "new_tests"] if name in group.columns}
            aggregation.update({name: "mean" for name in ["hosp_patients", "people_vaccinated"] if name in group.columns})
            aggregated = group.resample("W-SUN").agg(aggregation)
            aggregated["weekly_cases_per_1000"] = aggregated.get("new_cases", 0.0) / 1000.0
            aggregated["weekly_cases_per_million"] = aggregated["weekly_cases_per_1000"] * 1000.0
            aggregated["vaccination_feature"] = np.log1p(aggregated.get("people_vaccinated", 0.0))
            aggregated["new_tests_smoothed_7day_avg_per_thousand"] = aggregated.get("new_tests", 0.0) / 1000.0
            aggregated["hosp_patients_per_million"] = aggregated.get("hosp_patients", 0.0)
            aggregated["stringency_index"] = 0.0
            aggregated["population_density"] = 0.0
        aggregated = aggregated.reset_index()
        aggregated["location"] = country
        weekly.append(aggregated)
    weekly = pd.concat(weekly, ignore_index=True)

    value_columns = [
        "weekly_cases_per_1000",
        "new_tests_smoothed_7day_avg_per_thousand",
        "hosp_patients_per_million",
        "vaccination_feature",
        "stringency_index",
        "population_density",
    ]
    # Keep missing values explicit here.  Each forecast window below is
    # forward-filled independently using only observations available at its
    # origin; backward interpolation would leak future information.
    weekly[value_columns] = weekly[value_columns].replace([np.inf, -np.inf], np.nan)

    samples = []
    sample_as_of = []
    n_regions = len(countries)
    all_dates = pd.date_range(weekly["date"].min(), weekly["date"].max(), freq="W-SUN")
    country_series = []
    for country in countries:
        group = weekly[weekly["location"] == country].set_index("date")
        series = group[value_columns].reindex(all_dates)
        country_series.append(series.to_numpy(dtype=np.float32))
    values = np.stack(country_series, axis=1)  # [weeks, regions, values]

    for end_idx in range(history_len, len(values) - horizon + 1, 1):
        raw_window = values[end_idx - history_len : end_idx + horizon]
        # Forward fill is applied separately to each forecast window and can
        # only use values at or before that window's origin.
        filled = pd.DataFrame(raw_window.reshape(-1, len(value_columns))).ffill().fillna(0.0).to_numpy(dtype=np.float32)
        filled = filled.reshape(raw_window.shape)
        missing_target = np.isnan(raw_window[..., 0]).astype(np.float32)
        if np.isnan(raw_window[history_len:, ..., 0]).any():
            continue
        window = filled
        target = np.maximum(window[..., 0], 0.0)
        tests = np.maximum(window[..., 1], 0.0)
        hospital = np.maximum(window[..., 2], 0.0)
        vaccinated = np.maximum(window[..., 3], 0.0)
        stringency = np.clip(window[..., 4] / 100.0, 0, 1)
        density = np.log1p(np.maximum(window[..., 5], 0.0))
        control = np.clip(
            np.stack(
                [stringency, vaccinated / 100.0, np.clip(tests / 10.0, 0, 1), hospital / 1000.0, np.zeros_like(stringency), np.zeros_like(stringency)],
                axis=-1,
            ),
            0,
            1,
        )
        # Forecast-time interventions must not use values observed after the
        # forecast origin.  Persist the last historical control vector instead.
        future_control = np.repeat(control[history_len - 1 : history_len], horizon, axis=0)
        history = np.stack(
            [
                target[:history_len],
                tests[:history_len],
                hospital[:history_len],
                vaccinated[:history_len],
                stringency[:history_len],
                density[:history_len],
                missing_target[:history_len],
                control[:history_len].mean(axis=-1),
            ],
            axis=-1,
        )
        samples.append(
            {
                "history": history.astype(np.float32),
                "history_interventions": control[:history_len].astype(np.float32),
                "future_interventions": future_control.astype(np.float32),
                "target": target[history_len:].astype(np.float32),
                "counterfactual_interventions": future_control.astype(np.float32),
                "counterfactual_target": np.zeros_like(target[history_len:], dtype=np.float32),
            }
        )
        sample_as_of.append(all_dates[end_idx - 1].date().isoformat())
        if len(samples) >= max_samples:
            break

    if not samples:
        raise ValueError("No OWID windows could be built; check date range and country names.")

    dataset = {key: np.stack([sample[key] for sample in samples]) for key in samples[0]}
    static = np.zeros((n_regions, 5), dtype=np.float32)
    static[:, 0] = 1.0
    static[:, 3] = 0.5
    static[:, 4] = 0.5
    target_unit = "cases_per_10000_per_week" if full_schema else "cases_per_1000_per_week"
    warning_messages = [
        "future_interventions repeat the last observed historical control vector; future observed interventions are not used.",
        "History covariates are forward-filled within each forecast window; backward interpolation is prohibited.",
        "Public data has no observed counterfactual labels; counterfactual_target is a zero placeholder and counterfactual loss must remain disabled.",
    ]
    dataset.update(
        {
            "static": static,
            "adjacency": np.eye(n_regions, dtype=np.float32) * 0.0 + 0.05,
            "domains": np.zeros(n_regions, dtype=np.int64),
            "has_counterfactual": np.asarray(False),
            "region_names": np.asarray(countries, dtype=str),
            "feature_names": np.asarray(["observed_burden", "tests", "hospital", "vaccinated", "stringency", "log_density", "reserved", "control_burden"], dtype=str),
            "intervention_names": np.asarray([["stringency", "vaccination", "testing", "hospital_load", "reserved_1", "reserved_2"]] * n_regions, dtype=str),
            "dataset_id": np.asarray("owid-covid"),
            "schema_id": np.asarray("epimech.tensor.v1"),
            "target_unit": np.asarray(target_unit),
            "split_method": np.asarray("time"),
            "future_intervention_policy": np.asarray("last_observed"),
            "data_as_of": np.asarray(weekly["date"].max().date().isoformat()),
            "sample_as_of": np.asarray(sample_as_of, dtype=str),
            "warnings": np.asarray(json.dumps(warning_messages, ensure_ascii=False)),
        }
    )
    np.fill_diagonal(dataset["adjacency"], 0.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dataset)
    return dataset


def fetch_nasa_power(latitude: float, longitude: float, start: str, end: str) -> pd.DataFrame:
    """Fetch daily NASA POWER meteorology for one location."""
    url = (
        "https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters=T2M,RH2M,PRECTOTCORR&community=AG&longitude={longitude}"
        f"&latitude={latitude}&start={start.replace('-', '')}&end={end.replace('-', '')}&format=JSON"
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    parameters = payload["properties"]["parameter"]
    frame = pd.DataFrame(parameters)
    frame.index = pd.to_datetime(frame.index)
    return frame
