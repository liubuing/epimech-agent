"""Audit AMM-Flu surveillance data and compute a persistence baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit_nj_season(path: Path, history_len: int = 8, horizon: int = 4) -> dict:
    frame = pd.read_csv(path)
    frame = frame.sort_values(["year", "week"]).reset_index(drop=True)
    county_columns = [column for column in frame.columns if column not in {"year", "week", "state"}]
    values = frame[county_columns].to_numpy(dtype=np.float32)
    records = []
    for origin in range(history_len, len(frame) - horizon + 1):
        for h in range(1, horizon + 1):
            prediction = values[origin - 1]
            actual = values[origin + h - 1]
            for region, column in enumerate(county_columns):
                records.append(
                    {
                        "origin": int(origin),
                        "horizon": h,
                        "location": str(column),
                        "actual": float(actual[region]),
                        "prediction": float(prediction[region]),
                    }
                )
    result = pd.DataFrame(records)
    summary = {
        "file": path.name,
        "rows": int(len(frame)),
        "regions": int(len(county_columns)),
        "year_week_start": [int(frame.iloc[0]["year"]), int(frame.iloc[0]["week"])],
        "year_week_end": [int(frame.iloc[-1]["year"]), int(frame.iloc[-1]["week"])],
        "negative_values": int((values < 0).sum()),
        "missing_values": int(np.isnan(values).sum()),
        "persistence_mae_by_horizon": {
            str(h): float(result.loc[result["horizon"] == h, "actual"].sub(result.loc[result["horizon"] == h, "prediction"]).abs().mean())
            for h in range(1, horizon + 1)
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw/amm/extracted/AMMFluForecasting-main/data/surveillance")
    parser.add_argument("--output", default="artifacts/amm_audit.json")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    files = sorted(data_dir.glob("nj_flupositive_*.csv"))
    if not files:
        raise FileNotFoundError("No New Jersey AMM surveillance files found")
    result = {
        "source": "NSSAC/AMMFluForecasting",
        "license": "MIT",
        "note": "Persistence baseline only; original Google AMM mobility is not public.",
        "seasons": [audit_nj_season(path) for path in files],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
