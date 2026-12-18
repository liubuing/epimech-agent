import torch

from epifoundation.benchmark.distill import interval_width_loss, resolve_coverage_weight, soft_pinball_loss
from epifoundation.benchmark.flusight import QUANTILES


def test_soft_pinball_and_width_losses_are_zero_for_matching_quantiles():
    target = torch.linspace(0.0, 5.0, len(QUANTILES)).expand(2, 4, 3, len(QUANTILES)).clone()
    prediction = target.clone()
    quantiles = tuple(float(value) for value in QUANTILES)
    assert soft_pinball_loss(prediction, target, quantiles).item() == 0.0
    assert interval_width_loss(prediction, target, quantiles).item() == 0.0


def test_interval_width_loss_penalizes_narrower_intervals():
    target = torch.linspace(0.0, 5.0, len(QUANTILES)).expand(1, 4, 2, len(QUANTILES)).clone()
    prediction = target.clone()
    prediction[..., 0] += 1.0
    prediction[..., -1] -= 1.0
    quantiles = tuple(float(value) for value in QUANTILES)
    assert interval_width_loss(prediction, target, quantiles).item() > 0.0


def test_auto_coverage_weight_scales_with_teacher_undercoverage():
    severe = {"wis": 200.0, "coverage_90": 0.02, "coverage_95": 0.03}
    moderate = {"wis": 120.0, "coverage_90": 0.43, "coverage_95": 0.44}
    assert resolve_coverage_weight(severe, "auto") > resolve_coverage_weight(moderate, "auto")
    assert resolve_coverage_weight(severe, 25.0) == 25.0
