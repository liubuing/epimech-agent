"""Differentiable SEIR/SEI mechanism decoder with constrained interventions."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MechanismDecoder(nn.Module):
    def __init__(self, d_model: int, n_controls: int, horizon: int, dropout: float = 0.1):
        super().__init__()
        self.horizon = horizon
        self.n_controls = n_controls
        self.initial_state = nn.Linear(d_model, 4)
        self.horizon_embedding = nn.Embedding(horizon, d_model)
        self.parameter_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 4),
        )
        self.intervention_effect = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_controls))
        self.reporting_scale = nn.Parameter(torch.tensor(0.0))

    def _decode_parameters(self, latent: torch.Tensor, interventions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, regions, dim = latent.shape
        effects = F.softplus(self.intervention_effect(latent))
        outputs = []
        for h in range(self.horizon):
            horizon = self.horizon_embedding.weight[h].view(1, 1, dim).expand(batch, regions, dim)
            outputs.append(self.parameter_mlp(latent + horizon))
        raw = torch.stack(outputs, dim=1)
        beta = 0.02 + 0.98 * torch.sigmoid(raw[..., 0])
        sigma = 0.02 + 0.78 * torch.sigmoid(raw[..., 1])
        gamma = 0.01 + 0.69 * torch.sigmoid(raw[..., 2])
        reporting = 0.05 + 0.90 * torch.sigmoid(raw[..., 3] + self.reporting_scale)
        return beta, sigma, gamma, reporting, effects

    def forward(
        self,
        latent: torch.Tensor,
        interventions: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, regions, dim = latent.shape
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0).expand(batch, -1, -1)
        beta, sigma, gamma, reporting, effects = self._decode_parameters(latent, interventions)
        raw_state = self.initial_state(latent)
        infected = 0.0005 * torch.sigmoid(raw_state[..., 2])
        exposed = 0.0010 * torch.sigmoid(raw_state[..., 1])
        removed = 0.0200 * torch.sigmoid(raw_state[..., 3])
        susceptible = (1.0 - infected - exposed - removed).clamp_min(1e-4)
        state = torch.stack([susceptible, exposed, infected, removed], dim=-1)
        state = state / state.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        row_sum = adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        trajectory = []
        rt = []
        states = []
        for h in range(self.horizon):
            susceptible, exposed, infected, removed = state.unbind(dim=-1)
            spatial_pressure = torch.bmm(adjacency, infected.unsqueeze(-1)).squeeze(-1) / row_sum.squeeze(-1)
            control = (interventions[:, h] * effects).sum(dim=-1)
            beta_eff = beta[:, h] * torch.exp(-1.8 * control)
            gamma_eff = (gamma[:, h] + 0.45 * control).clamp(0.0, 0.95)
            incidence = ((beta_eff * infected + 0.10 * spatial_pressure) * susceptible).clamp(0.0, 1.0)
            new_s = susceptible - incidence
            new_e = exposed + sigma[:, h] * incidence - sigma[:, h] * exposed
            new_i = infected + sigma[:, h] * exposed - gamma_eff * infected
            new_r = removed + gamma_eff * infected
            state = torch.stack([new_s, new_e, new_i, new_r], dim=-1).clamp(0.0, 1.0)
            state = state / state.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            observed = state[..., 2] * reporting[:, h] * 10000.0
            trajectory.append(observed)
            rt.append(beta_eff * state[..., 0] / gamma_eff.clamp_min(1e-3))
            states.append(state)
        return {
            "trajectory": torch.stack(trajectory, dim=1),
            "rt": torch.stack(rt, dim=1),
            "states": torch.stack(states, dim=1),
            "beta": beta,
            "sigma": sigma,
            "gamma": gamma,
            "reporting": reporting,
            "intervention_effects": effects,
        }
