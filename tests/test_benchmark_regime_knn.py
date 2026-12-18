import numpy as np
import pandas as pd

from epifoundation.benchmark.regime_knn import QUANTILES, knn_predict, regime_features


def _arrays():
    rng = np.random.default_rng(11)
    n, h, r = 5, 4, 6
    anchor = rng.uniform(0.1, 1.0, size=(n, r)).astype(np.float32)
    population = np.linspace(100000.0, 600000.0, r).astype(np.float32)
    target = np.maximum(anchor[:, None, :] * rng.uniform(0.8, 1.2, size=(n, h, r)), 0).astype(np.float32)
    return {
        "anchor_rate": anchor,
        "population": population,
        "target": target,
        "target_counts": (target * population[None, None, :] / 100000.0).astype(np.float32),
        "history_counts": np.repeat((anchor * population[None, :] / 100000.0)[:, None, :], 52, axis=1).astype(np.float32),
        "forecast_dates": np.asarray(pd.date_range("2023-01-02", periods=n, freq="W-MON").strftime("%Y-%m-%d")),
    }


def test_regime_features_and_knn_shapes():
    arrays = _arrays()
    features = regime_features(arrays, np.arange(3))
    assert features.shape == (18, 5)
    prediction = knn_predict(arrays, np.arange(3), np.arange(3, 5), "rate", 5)
    assert prediction.shape == (2, 4, 6, len(QUANTILES))
    assert np.all(prediction >= 0)
