"""Download Delphi HHS influenza admissions and build a multi-season NPZ.

The Delphi API is a public research endpoint.  Raw responses are treated as
untrusted data and are never executed.  The derived weekly truth is an
approximation: the API signal is a seven-day average of daily admissions, so
each epiweek uses the Saturday value multiplied by seven.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from epifoundation.data.flusight import prepare_flusight_dataset


API_URL = "https://delphi.cmu.edu/epidata/covidcast/"
SIGNAL = "confirmed_admissions_influenza_1d_7dav"
SOURCE = "hhs"
CHUNKS = [
    ("20200101", "20201231"),
    ("20210101", "20211231"),
    ("20220101", "20221231"),
    ("20230101", "20231231"),
    ("20240101", "20240630"),
]
SPLIT_RANGES = {
    "train": ("2021-10-04", "2022-12-19"),
    "validation": ("2023-02-13", "2023-05-15"),
    "calibration": ("2024-01-01", "2024-02-05"),
    "test": ("2024-02-12", "2024-04-22"),
}
SPLIT_PROFILES = {
    "decline_2024": SPLIT_RANGES,
    "decline_2023": {
        "train": ("2021-01-25", "2021-12-20"),
        "validation": ("2022-02-14", "2022-05-16"),
        "calibration": ("2023-01-02", "2023-02-06"),
        "test": ("2023-02-13", "2023-05-15"),
    },
}


def fetch_chunk(start: str, end: str, raw_dir: Path, force: bool = False) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"hhs_flu_{start}_{end}.json"
    if path.exists() and not force:
        return path
    query = urllib.parse.urlencode(
        {
            "data_source": SOURCE,
            "signals": SIGNAL,
            "time_type": "day",
            "time_values": f"{start}-{end}",
            "geo_type": "state",
            "geo_values": "*",
        }
    )
    request = urllib.request.Request(f"{API_URL}?{query}", headers={"User-Agent": "EpiMech-Benchmark/0.2"})
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = response.read()
            parsed = json.loads(payload.decode("utf-8"))
            if parsed.get("result") != 1:
                raise RuntimeError(f"Delphi API returned result={parsed.get('result')}: {parsed.get('message')}")
            path.write_bytes(payload)
            return path
        except Exception as exc:
            last_error = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to fetch {start}-{end}: {last_error}")


def load_records(raw_dir: Path, force: bool = False) -> pd.DataFrame:
    frames = []
    for start, end in CHUNKS:
        path = fetch_chunk(start, end, raw_dir, force=force)
        payload = json.loads(path.read_text(encoding="utf-8"))
        frames.append(pd.DataFrame(payload["epidata"]))
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["time_value"].astype(str), format="%Y%m%d")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame


def build_truth(frame: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    daily = frame.pivot_table(index="date", columns="geo_value", values="value", aggfunc="last")
    weekly = daily.resample("W-SAT").last() * 7.0
    weekly = weekly.mask(weekly < 0)
    abbreviation_to_fips = dict(zip(locations["abbreviation"].str.lower(), locations["location"]))
    abbreviation_to_name = dict(zip(locations["abbreviation"].str.lower(), locations["location_name"]))
    rename = {key: abbreviation_to_fips[key] for key in weekly.columns if key in abbreviation_to_fips}
    weekly = weekly.rename(columns=rename)
    fips = [code for code in locations["location"] if code in weekly.columns]
    weekly = weekly.reindex(columns=fips)
    long = weekly.rename_axis("date").reset_index().melt(id_vars="date", var_name="location", value_name="value")
    long["location"] = long["location"].astype(str).str.zfill(2)
    long["location_name"] = long["location"].map(dict(zip(locations["location"], locations["location_name"])))
    return long[["date", "location", "location_name", "value"]].sort_values(["date", "location"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw/delphi_flu")
    parser.add_argument("--output", default="artifacts/delphi_flu_data.npz")
    parser.add_argument("--profile", choices=list(SPLIT_PROFILES), default="decline_2024")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    frame = load_records(raw_dir / "responses", force=args.force)
    locations = pd.read_csv(
        PROJECT_ROOT / "data/raw/flusight/extracted/cdcepi-Flusight-forecast-data-c42804d/data-locations/locations.csv",
        dtype={"location": str, "abbreviation": str},
    )
    truth = build_truth(frame, locations)

    prepared = raw_dir / "prepared"
    truth_dir = prepared / "data-truth"
    location_dir = prepared / "data-locations"
    truth_dir.mkdir(parents=True, exist_ok=True)
    location_dir.mkdir(parents=True, exist_ok=True)
    truth.to_csv(truth_dir / "truth-Incident Hospitalizations-2023-06-23.csv", index=False)
    shutil.copyfile(
        PROJECT_ROOT / "data/raw/flusight/extracted/cdcepi-Flusight-forecast-data-c42804d/data-locations/locations.csv",
        location_dir / "locations.csv",
    )

    dataset = prepare_flusight_dataset(
        prepared,
        output_path=None,
        history_len=52,
        horizon=4,
        reporting_delay_days=7,
        split_ranges=SPLIT_PROFILES[args.profile],
        drop_missing_targets=True,
        fill_leading_missing=True,
    )
    dataset["dataset_id"] = np.asarray("delphi-hhs-flu-admissions")
    dataset["source"] = np.asarray("CMU Delphi COVIDcast / HHS")
    dataset["source_url"] = np.asarray(API_URL)
    dataset["signal"] = np.asarray(SIGNAL)
    dataset["doi"] = np.asarray("")
    dataset["license"] = np.asarray("Public API; subject to CDC/HHS and Delphi terms")
    dataset["truth_snapshot_date"] = np.asarray(pd.Timestamp.now(tz="UTC").date().isoformat())
    dataset["data_as_of"] = np.asarray(truth["date"].max().date().isoformat())
    dataset["warnings"] = np.asarray(
        json.dumps(
            [
                "Weekly counts are approximated as Saturday seven-day-average daily admissions multiplied by seven.",
                "The API provides revised values with issue dates; this is not a complete as-of archive.",
                f"No official FluSight baseline exists for the {args.profile.replace('decline_', '20')} test season; compare against persistence and seasonal naive.",
            ]
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **dataset)
    counts = pd.Series(dataset["split"]).value_counts().to_dict()
    print(f"Wrote {output}: history={dataset['history'].shape}, target={dataset['target'].shape}, splits={counts}")
    print(f"rows={len(frame)}, date_range={frame['date'].min().date()}..{frame['date'].max().date()}, locations={len(dataset['location'])}")


if __name__ == "__main__":
    main()
