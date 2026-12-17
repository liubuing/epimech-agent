import numpy as np

from epifoundation.data.synthetic import SyntheticConfig, generate_synthetic_dataset


def test_synthetic_dataset_shapes_and_finiteness(tmp_path):
    path = tmp_path / "data.npz"
    data = generate_synthetic_dataset(SyntheticConfig(n_samples=4, n_regions=12, seed=7), path)
    assert data["history"].shape == (4, 52, 12, 8)
    assert data["target"].shape == (4, 8, 12)
    assert data["future_interventions"].shape == (4, 8, 12, 6)
    assert data["counterfactual_target"].shape == (4, 8, 12)
    assert np.isfinite(data["history"]).all()
    assert np.isfinite(data["target"]).all()
    assert (data["target"] >= 0).all()
    assert set(data["domains"].tolist()) == {0, 1, 2}
