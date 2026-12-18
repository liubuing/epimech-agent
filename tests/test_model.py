import torch

from epifoundation.data.io import EpiDataset, Normalizer
from epifoundation.models import EpiMechConfig, EpiMechFoundation


def make_batch():
    generator = torch.Generator().manual_seed(42)
    return {
        "history": torch.randn(2, 52, 12, 8, generator=generator),
        "history_interventions": torch.rand(2, 52, 12, 6, generator=generator),
        "future_interventions": torch.rand(2, 8, 12, 6, generator=generator),
        "target": torch.randn(2, 8, 12, generator=generator),
        "counterfactual_interventions": torch.rand(2, 8, 12, 6, generator=generator),
        "counterfactual_target": torch.randn(2, 8, 12, generator=generator),
        "static": torch.randn(12, 5, generator=generator),
        "adjacency": torch.rand(12, 12, generator=generator),
        "domains": torch.tensor([0] * 5 + [1] * 3 + [2] * 4),
    }


def test_forward_shapes_and_quantile_order():
    model = EpiMechFoundation(EpiMechConfig())
    output = model(make_batch())
    assert output["quantiles"].shape == (2, 8, 12, 3)
    assert output["median"].shape == (2, 8, 12)
    assert torch.all(output["quantiles"][..., 1:] >= output["quantiles"][..., :-1])


def test_mechanism_intervention_monotonicity():
    model = EpiMechFoundation(EpiMechConfig())
    batch = make_batch()
    encoded = model.encode(batch)
    zero = torch.zeros_like(batch["future_interventions"])
    one = torch.ones_like(batch["future_interventions"])
    without = model.mechanism(encoded["latent"], zero, batch["adjacency"])["trajectory"]
    with_control = model.mechanism(encoded["latent"], one, batch["adjacency"])["trajectory"]
    assert torch.all(with_control <= without + 1e-5)


def test_anchor_to_persistence_uses_anchor_as_base():
    model = EpiMechFoundation(
        EpiMechConfig(anchor_to_persistence=True, anchor_weight=1.0, residual_scale=0.0)
    )
    batch = make_batch()
    batch["anchor"] = torch.linspace(0.1, 0.8, 12).unsqueeze(0).expand(2, -1)
    output = model(batch)
    expected = batch["anchor"].unsqueeze(1).expand_as(output["median"])
    assert torch.allclose(output["median"], expected)


def test_checkpoint_round_trip(tmp_path):
    model = EpiMechFoundation(EpiMechConfig(d_model=32, n_heads=4, n_layers=1))
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = EpiMechFoundation(EpiMechConfig(d_model=32, n_heads=4, n_layers=1))
    restored.load_state_dict(torch.load(path, weights_only=True))
    batch = make_batch()
    model.eval(); restored.eval()
    with torch.no_grad():
        assert torch.allclose(model(batch)["median"], restored(batch)["median"])
