import numpy as np

from epifoundation.benchmark.flusight import QUANTILES, _blend_persistence, select_persistence_weight


def _quantiles(median: float) -> np.ndarray:
    base = np.full((2, 4, 2, len(QUANTILES)), median, dtype=np.float64)
    return base


def test_blend_persistence_shifts_median_only():
    quantiles = _quantiles(2.0)
    anchor = np.ones((2, 2), dtype=np.float64)
    blended = _blend_persistence(quantiles, anchor, model_weight=0.25)
    assert np.allclose(blended[..., 11], 1.25)
    assert np.allclose(blended[..., 0], 1.25)


def test_validation_selection_can_choose_pure_persistence():
    quantiles = _quantiles(10.0)
    target = np.ones((2, 4, 2), dtype=np.float64)
    anchor = np.ones((2, 2), dtype=np.float64)
    population = np.ones(2, dtype=np.float64) * 100000.0
    weight, records = select_persistence_weight(
        quantiles,
        target,
        anchor,
        population,
        weights=[0.0, 0.5, 1.0],
    )
    assert weight == 0.0
    assert records[0]["validation_wis"] < records[-1]["validation_wis"]
