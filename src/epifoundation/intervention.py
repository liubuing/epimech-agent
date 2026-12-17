"""Counterfactual, attribution, and budgeted intervention utilities."""

from __future__ import annotations

import itertools
from typing import Iterable

import torch


def leave_one_out_effects(model, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    model.eval()
    local = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        base = model(local, return_aux=False)["median"]
        effects = []
        for control in range(local["future_interventions"].shape[-1]):
            modified = dict(local)
            interventions = local["future_interventions"].clone()
            interventions[..., control] = 0.0
            modified["future_interventions"] = interventions
            without = model(modified, return_aux=False)["median"]
            effects.append((base - without).mean(dim=(1, 2)))
    return torch.stack(effects, dim=-1)


def summarize_attention(output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    temporal = output.get("temporal_attention")
    spatial = output.get("spatial_attention")
    temporal_summary = None
    spatial_summary = None
    if temporal is not None:
        temporal_summary = temporal.mean(dim=(0, 1, 2))
    if spatial is not None:
        spatial_summary = spatial.mean(dim=(0, 1))
        spatial_summary = spatial_summary / spatial_summary.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return {
        "temporal_attention": temporal_summary,
        "spatial_attention": spatial_summary,
        "rt": output["mechanism"]["rt"].mean(dim=0),
        "intervention_effects": output["mechanism"]["intervention_effects"].mean(dim=0),
    }


def optimize_interventions(
    model,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    costs: Iterable[float],
    budget: float,
    levels: Iterable[float] = (0.0, 1.0),
    max_combinations: int = 256,
    target_mean: float = 0.0,
    target_std: float = 1.0,
) -> list[dict]:
    model.eval()
    local = {key: value.to(device) for key, value in batch.items()}
    costs = [float(value) for value in costs]
    levels = [float(value) for value in levels]
    n_controls = len(costs)
    if n_controls != local["future_interventions"].shape[-1]:
        raise ValueError("Cost count must match the number of intervention channels.")
    combinations = itertools.product(levels, repeat=n_controls)
    candidates = []
    with torch.no_grad():
        for combination in combinations:
            cost = sum(c * l for c, l in zip(costs, combination))
            if cost > budget + 1e-8:
                continue
            level_tensor = torch.tensor(combination, device=device, dtype=local["future_interventions"].dtype)
            interventions = local["future_interventions"] * (1.0 - level_tensor) + level_tensor
            output = model(local, future_interventions=interventions, return_aux=False)
            burden = float(((output["median"] * target_std + target_mean).sum(dim=(1, 2))).mean())
            candidates.append({"cost": cost, "predicted_burden": burden, "levels": list(combination)})
            if len(candidates) >= max_combinations:
                break
    if not candidates:
        return []
    candidates.sort(key=lambda item: (item["cost"], item["predicted_burden"]))
    frontier = []
    best_burden = float("inf")
    for candidate in candidates:
        if candidate["predicted_burden"] < best_burden:
            frontier.append(candidate)
            best_burden = candidate["predicted_burden"]
    return frontier
