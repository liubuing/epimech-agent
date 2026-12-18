import numpy as np
import pandas as pd

from epifoundation.data.public import prepare_owid_sample


def _write_csv(path: pd.PathLike, mutate_future: bool) -> None:
    dates = pd.date_range("2021-01-01", "2022-12-31", freq="D")
    rows = []
    for country in ["A", "B"]:
        for i, date in enumerate(dates):
            future = date >= pd.Timestamp("2021-06-01")
            factor = 100.0 if mutate_future and future else 1.0
            rows.append(
                {
                    "date": date,
                    "location": country,
                    "new_cases_per_million": (10.0 + i % 7) * factor,
                    "new_tests": 1000.0 + i,
                    "hosp_patients": 20.0 + i % 3,
                    "people_vaccinated": 100000.0 + i * 100.0,
                    "stringency_index": 20.0 + i % 5,
                    "population_density": 100.0,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_future_mutation_does_not_change_past_history(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    _write_csv(first, mutate_future=False)
    _write_csv(second, mutate_future=True)
    a = prepare_owid_sample(first, tmp_path / "a.npz", countries=["A", "B"], history_len=8, max_samples=80)
    b = prepare_owid_sample(second, tmp_path / "b.npz", countries=["A", "B"], history_len=8, max_samples=80)
    past = a["sample_as_of"] < "2021-06-01"
    assert past.any()
    assert np.array_equal(a["history"][past], b["history"][past])
    assert np.array_equal(a["history_interventions"][past], b["history_interventions"][past])
