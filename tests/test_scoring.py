import numpy as np
import pandas as pd
import pytest

from epifoundation.evaluation import (
    FLUSIGHT_QUANTILES,
    interval_score,
    paired_block_bootstrap,
    point_metrics,
    relative_wis,
    score_forecasts,
    weighted_interval_score,
)


def test_weighted_interval_score_hand_calculation_and_decomposition():
    actual = np.array([10.0])
    # Median=8, 50% interval=[6, 9], 90% interval=[5, 12].
    predictions = np.array([[5.0, 6.0, 8.0, 9.0, 12.0]])
    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    result = weighted_interval_score(actual, predictions, levels)

    # Median contribution: 0.5 * |10-8| = 1.
    # Interval contributions: (0.9/2)*7 + (0.5/2)*3 = 3.9.
    # Denominator: K + 1/2 = 2.5.
    # Above the 50% upper bound adds one calibrated penalty; inside the 90%.
    assert result["wis"][0] == pytest.approx((1 + 3.9 + 1) / 2.5)
    assert result["wis_median"][0] == pytest.approx(1 / 2.5)
    assert result["wis_interval_width"][0] == pytest.approx(3.9 / 2.5)
    assert result["wis_underprediction"][0] == pytest.approx((0.5 * 2 + 1) / 2.5)
    assert result["wis_overprediction"][0] == pytest.approx(0.0)
    assert result["wis"][0] == pytest.approx(
        result["wis_interval_width"][0]
        + result["wis_underprediction"][0]
        + result["wis_overprediction"][0]
    )


def test_weighted_interval_score_hand_calculation_overprediction():
    actual = np.array([10.0])
    # Median=12, 50% interval=[11, 13], 90% interval=[9, 15].
    predictions = np.array([[9.0, 11.0, 12.0, 13.0, 15.0]])
    result = weighted_interval_score(actual, predictions, [0.05, 0.25, 0.5, 0.75, 0.95])
    assert result["wis"][0] == pytest.approx((1 + 0.45 * 6 + 0.25 * 2 + 1) / 2.5)
    assert result["wis_overprediction"][0] == pytest.approx((0.5 * 2 + 1) / 2.5)
    assert result["wis_underprediction"][0] == pytest.approx(0.0)


def test_flusight_23_quantiles_match_hand_weighted_interval_formula():
    actual = np.array([3.0, 10.0, 20.0])
    # Strictly increasing quantiles with different errors for each target.
    predictions = 1.0 + 20.0 * np.asarray(FLUSIGHT_QUANTILES)[None, :] + actual[:, None] * 0.1
    result = weighted_interval_score(actual, predictions, FLUSIGHT_QUANTILES)
    median = predictions[:, FLUSIGHT_QUANTILES.index(0.5)]
    numerator = 0.5 * np.abs(actual - median)
    for index in range(len(FLUSIGHT_QUANTILES) // 2):
        level = 1 - 2 * FLUSIGHT_QUANTILES[index]
        numerator += (level / 2) * interval_score(actual, predictions[:, index], predictions[:, -index - 1], level)
    expected = numerator / (len(FLUSIGHT_QUANTILES) // 2 + 0.5)
    np.testing.assert_allclose(result["wis"], expected)

    scored = score_forecasts(predictions, actual, quantile_levels=FLUSIGHT_QUANTILES, group_by=[])
    assert scored.loc[0, "wis"] == pytest.approx(float(expected.mean()))
    for level in (0.5, 0.9, 0.95):
        assert 0 <= scored.loc[0, f"coverage_{level:g}"] <= 1
        assert scored.loc[0, f"width_{level:g}"] >= 0


def test_point_metrics_and_coverage_hand_calculation():
    actual = np.array([1.0, 3.0, 5.0])
    median = np.array([2.0, 1.0, 8.0])
    metrics = point_metrics(actual, median)
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((1 + 4 + 9) / 3))
    assert metrics["wape"] == pytest.approx(6 / 9)


def _wide_example():
    dates = pd.to_datetime(["2024-10-07", "2024-10-07", "2024-10-14", "2024-10-14"])
    frame = pd.DataFrame(
        {
            "forecast_date": dates,
            "target_end_date": dates + pd.Timedelta(days=7),
            "location": ["A", "B", "A", "B"],
            "horizon": [1, 1, 2, 2],
            "actual": [10.0, 20.0, 12.0, 18.0],
            "0.025": [5.0, 14.0, 6.0, 12.0],
            "0.5": [9.0, 18.0, 10.0, 17.0],
            "0.975": [15.0, 26.0, 18.0, 24.0],
        }
    )
    return frame


def test_long_wide_and_array_inputs_are_equivalent():
    wide = _wide_example()
    keys = ["forecast_date", "target_end_date", "location", "horizon", "actual"]
    long = wide.melt(id_vars=keys, var_name="quantile", value_vars=["0.025", "0.5", "0.975"], value_name="value")
    long["type"] = "quantile"
    array = wide[["0.025", "0.5", "0.975"]].to_numpy()
    metadata = {column: wide[column].to_numpy() for column in keys[:-1]}

    expected = score_forecasts(wide, group_by=[])
    pd.testing.assert_frame_equal(score_forecasts(long, group_by=[]), expected)
    pd.testing.assert_frame_equal(
        score_forecasts(array, wide["actual"].to_numpy(), quantile_levels=[0.025, 0.5, 0.975], metadata=metadata, group_by=[]),
        expected,
    )


def test_grouping_uses_horizon_location_season_and_forecast_date():
    wide = _wide_example()
    scored = score_forecasts(wide)
    assert list(scored.columns[:4]) == ["horizon", "location", "season", "forecast_date"]
    assert len(scored) == 4
    assert set(scored["season"]) == {"2024/25"}
    assert (scored["n_obs"] == 1).all()
    assert scored.loc[0, "mae"] == pytest.approx(1.0)
    assert scored.loc[0, "coverage_0.95"] == 1.0
    assert scored.loc[0, "width_0.95"] == pytest.approx(10.0)

    by_horizon = score_forecasts(wide, group_by=["horizon"])
    assert len(by_horizon) == 2
    assert (by_horizon["n_obs"] == 2).all()


def test_relative_wis_and_paired_baseline_alignment():
    model = _wide_example()
    baseline = model.copy()
    baseline[["0.025", "0.5", "0.975"]] = baseline[["0.025", "0.5", "0.975"]] * 1.1 + 0.5
    result = score_forecasts(model, baseline=baseline, group_by=[]).iloc[0]

    levels = [0.025, 0.5, 0.975]
    model_scores = weighted_interval_score(model["actual"], model[["0.025", "0.5", "0.975"]], levels)["wis"]
    baseline_scores = weighted_interval_score(baseline["actual"], baseline[["0.025", "0.5", "0.975"]], levels)["wis"]
    expected = np.mean((model_scores - baseline_scores) / baseline_scores)
    assert result["relative_wis"] == pytest.approx(expected)
    assert result["wis_ratio"] == pytest.approx(float(np.mean(model_scores / baseline_scores)))
    np.testing.assert_allclose(relative_wis([2.0, 0.0, 1.0], [4.0, 0.0, 0.0]), [-0.5, 0.0, np.inf])


def _bootstrap_example():
    rng = np.random.default_rng(12)
    rows = []
    for date_index, date in enumerate(pd.date_range("2024-10-07", periods=6, freq="7D")):
        for location_index, location in enumerate(("A", "B", "C")):
            actual = 10.0 + date_index + location_index + rng.normal(0, 2)
            median = actual + rng.normal(0, 3)
            rows.append(
                {
                    "forecast_date": date,
                    "target_end_date": date + pd.Timedelta(days=7),
                    "location": location,
                    "horizon": 1,
                    "actual": actual,
                    "0.025": median - 5.0,
                    "0.5": median,
                    "0.975": median + 5.0,
                }
            )
    return pd.DataFrame(rows)


def test_paired_block_bootstrap_is_reproducible_and_clusters_forecast_dates():
    forecasts = _bootstrap_example()
    baseline = forecasts.copy()
    baseline[["0.025", "0.5", "0.975"]] += 1.5
    first = paired_block_bootstrap(forecasts, baseline=baseline, n_bootstrap=200, seed=123)
    second = paired_block_bootstrap(forecasts, baseline=baseline, n_bootstrap=200, seed=123)
    different = paired_block_bootstrap(forecasts, baseline=baseline, n_bootstrap=200, seed=124)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(different)
    assert {"wis", "mae", "rmse", "wape", "coverage_0.95", "width_0.95", "relative_wis"}.issubset(first["metric"])

    relative = first.loc[first["metric"].eq("relative_wis")].iloc[0]
    expected = score_forecasts(forecasts, baseline=baseline, group_by=[]).loc[0, "relative_wis"]
    assert relative["estimate"] == pytest.approx(expected)
    assert relative["ci_lower"] <= relative["estimate"] <= relative["ci_upper"]


def test_score_forecasts_adds_bootstrap_intervals_and_handles_singleton_groups():
    forecasts = _bootstrap_example()
    overall = score_forecasts(forecasts, n_bootstrap=100, seed=5, group_by=[]).iloc[0]
    assert overall["wis_ci_lower"] <= overall["wis"] <= overall["wis_ci_upper"]
    assert overall["n_forecast_dates"] == 6
    assert overall["n_obs"] == 18

    by_date = score_forecasts(forecasts, n_bootstrap=100, seed=5, group_by=["forecast_date"])
    assert by_date["wis_ci_lower"].isna().all()
    with pytest.raises(ValueError, match="at least two distinct"):
        paired_block_bootstrap(forecasts.iloc[:3], n_bootstrap=10)


def test_invalid_quantiles_are_rejected():
    with pytest.raises(ValueError, match="non-decreasing"):
        weighted_interval_score([10.0], [[8.0, 7.0, 12.0]], [0.25, 0.5, 0.75])
    with pytest.raises(ValueError, match="median"):
        weighted_interval_score([10.0], [[5.0, 12.0]], [0.05, 0.95])
    with pytest.raises(ValueError, match="requires quantiles"):
        weighted_interval_score([10.0], [[5.0, 8.0, 12.0]], [0.05, 0.5, 0.95], interval_levels=[0.5])
