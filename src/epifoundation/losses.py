"""Training losses for forecasting, pretraining, and counterfactual consistency."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pinball_loss(prediction: torch.Tensor, target: torch.Tensor, quantiles: tuple[float, ...] | list[float]) -> torch.Tensor:
    target = target.unsqueeze(-1)
    error = target - prediction
    q = torch.tensor(quantiles, device=prediction.device, dtype=prediction.dtype)
    return torch.maximum(q * error, (q - 1.0) * error).mean()


def masked_reconstruction_loss(reconstruction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 3 and reconstruction.dim() == 4:
        mask = mask.permute(0, 2, 1)
        patch_len = reconstruction.shape[1] // mask.shape[1]
        mask = mask.repeat_interleave(patch_len, dim=1)
    expanded = mask.unsqueeze(-1).expand_as(reconstruction)
    if expanded.sum() == 0:
        return reconstruction.sum() * 0.0
    return F.mse_loss(reconstruction[expanded], target[expanded])


def intervention_consistency_loss(
    factual: torch.Tensor,
    counterfactual: torch.Tensor,
    factual_target: torch.Tensor,
    counterfactual_target: torch.Tensor,
) -> torch.Tensor:
    effect_prediction = counterfactual - factual
    effect_target = counterfactual_target - factual_target
    effect_loss = F.mse_loss(effect_prediction, effect_target)
    # Stronger controls should not increase the median burden on average.
    monotonic = F.relu(counterfactual - factual).mean()
    return effect_loss + 0.05 * monotonic


def total_loss(
    model_output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    quantiles: tuple[float, ...] | list[float],
    counterfactual_output: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    forecast = pinball_loss(model_output["quantiles"], batch["target"], quantiles)
    mechanism = F.mse_loss(model_output["mechanism"]["trajectory"], batch["target"])
    losses = {"forecast": forecast, "mechanism": mechanism}
    total = forecast + 0.15 * mechanism
    if counterfactual_output is not None:
        consistency = intervention_consistency_loss(
            model_output["median"],
            counterfactual_output["median"],
            batch["target"],
            batch["counterfactual_target"],
        )
        losses["consistency"] = consistency
        total = total + 0.25 * consistency
    losses["total"] = total
    return losses
