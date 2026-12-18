import numpy as np

from epifoundation.benchmark.hybrid import (
    QUANTILES,
    persistence_quantiles,
    residual_quantiles,
    scale_intervals,
    select_calibration_interval_scale,
    select_hybrid_configuration,
)


def _arrays():
    rng = np.random.default_rng(7)
    n, h, r = 4, 4, 3
    anchor_rate = rng.uniform(0.2, 1.0, size=(n, r)).astype(np.float32)
    population = np.asarray([100000.0, 200000.0, 300000.0], dtype=np.float32)
    target_rate = np.maximum(anchor_rate[:, None, :] * rng.uniform(0.7, 1.3, size=(n, h, r)), 0).astype(np.float32)
    anchor_counts = anchor_rate * population[None, :] / 100000.0
    target_counts = target_rate * population[None, None, :] / 100000.0
    return {
        "anchor_rate": anchor_rate,
        "anchor_counts": anchor_counts.astype(np.float32),
        "population": population,
        "target": target_rate,
        "target_counts": target_counts.astype(np.float32),
    }


def test_residual_and_persistence_quantile_shapes():
    arrays = _arrays()
    idx = np.arange(2)
    for mode in ("count", "rate", "ratio"):
        residual = residual_quantiles(arrays, idx, mode)
        assert residual.shape == (4, len(QUANTILES))
        quantiles = persistence_quantiles(arrays, idx, residual, mode)
        assert quantiles.shape == (2, 4, 3, len(QUANTILES))
        assert np.all(quantiles >= 0)


def test_scale_intervals_preserves_median():
    quantiles = np.broadcast_to(np.linspace(1.0, 5.0, len(QUANTILES)), (1, 4, 2, len(QUANTILES))).copy()
    scaled = scale_intervals(quantiles, 2.0)
    assert np.allclose(scaled[..., 11], 3.0)
    assert np.all(scaled[..., 0] <= scaled[..., 11])
    assert np.all(scaled[..., 11] <= scaled[..., -1])


def test_validation_selects_pure_persistence_when_neural_is_bad():
    arrays = _arrays()
    validation = np.arange(2)
    calibration = np.arange(2, 4)
    neural = np.full((2, 4, 3, len(QUANTILES)), 1000.0, dtype=np.float64)
    selected, records = select_hybrid_configuration(
        arrays,
        validation,
        calibration,
        neural,
        modes=["count"],
        model_weights=[0.0, 1.0],
        interval_scales=[1.0],
    )
    assert selected["model_weight"] == 0.0
    assert records


def test_calibration_interval_scale_selection_returns_records():
    arrays = _arrays()
    indices = np.arange(2)
    neural = np.zeros((2, 4, 3, len(QUANTILES)), dtype=np.float64)
    configuration = {"mode": "rate", "model_weight": 0.0}
    scale, records = select_calibration_interval_scale(
        arrays,
        indices,
        neural,
        configuration,
        interval_scales=[1.0, 2.0],
        coverage_weight=10.0,
    )
    assert scale in {1.0, 2.0}
    assert len(records) == 2
    assert all("objective" in record for record in records)
