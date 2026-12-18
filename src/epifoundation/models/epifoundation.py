"""EpiMech-FM model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .encoder import EncoderConfig, SpatioTemporalEncoder
from .mechanism import MechanismDecoder


@dataclass
class EpiMechConfig:
    input_dim: int = 8
    static_dim: int = 5
    n_controls: int = 6
    horizon: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    patch_len: int = 4
    dropout: float = 0.1
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    residual_scale: float = 0.35
    anchor_to_persistence: bool = False
    anchor_weight: float = 1.0

    @property
    def encoder_config(self) -> EncoderConfig:
        return EncoderConfig(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            patch_len=self.patch_len,
            dropout=self.dropout,
            static_dim=self.static_dim,
        )


class QuantileHead(nn.Module):
    def __init__(self, config: EpiMechConfig):
        super().__init__()
        self.config = config
        self.horizon_embedding = nn.Embedding(config.horizon, config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model * 2 + config.n_controls, config.d_model * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model * 2, len(config.quantiles)),
        )

    def forward(self, latent: torch.Tensor, interventions: torch.Tensor) -> torch.Tensor:
        batch, regions, dim = latent.shape
        outputs = []
        for h in range(self.config.horizon):
            horizon = self.horizon_embedding.weight[h].view(1, 1, dim).expand(batch, regions, dim)
            outputs.append(self.mlp(torch.cat([latent, horizon, interventions[:, h]], dim=-1)))
        residual = torch.stack(outputs, dim=1)
        return torch.tanh(residual) * self.config.residual_scale


class EpiMechFoundation(nn.Module):
    def __init__(self, config: EpiMechConfig):
        super().__init__()
        self.config = config
        self.encoder = SpatioTemporalEncoder(config.input_dim, config.encoder_config)
        self.mechanism = MechanismDecoder(config.d_model, config.n_controls, config.horizon, config.dropout)
        self.quantile_head = QuantileHead(config)
        self.register_buffer("target_mean", torch.tensor(0.0))
        self.register_buffer("target_std", torch.tensor(1.0))

    def set_target_scaling(self, mean: float, std: float) -> None:
        self.target_mean.fill_(float(mean))
        self.target_std.fill_(float(std))

    def encode(self, batch: dict[str, torch.Tensor], mask_ratio: float = 0.0) -> dict[str, torch.Tensor | None]:
        return self.encoder(
            batch["history"],
            batch["domains"],
            batch["static"],
            batch["adjacency"],
            mask_ratio=mask_ratio,
        )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        future_interventions: torch.Tensor | None = None,
        return_aux: bool = True,
    ) -> dict[str, torch.Tensor]:
        interventions = future_interventions if future_interventions is not None else batch["future_interventions"]
        encoded = self.encode(batch)
        mechanism = self.mechanism(encoded["latent"], interventions, batch["adjacency"])
        mechanism["trajectory"] = (mechanism["trajectory"] - self.target_mean) / self.target_std.clamp_min(1e-6)
        residual = self.quantile_head(encoded["latent"], interventions)
        base = mechanism["trajectory"]
        if self.config.anchor_to_persistence and "anchor" in batch:
            anchor = batch["anchor"].unsqueeze(1).expand_as(base)
            weight = float(self.config.anchor_weight)
            base = weight * anchor + (1.0 - weight) * base
        quantiles = base.unsqueeze(-1) + residual
        quantiles = torch.sort(quantiles, dim=-1).values
        result = {
            "quantiles": quantiles,
            "median": quantiles[..., len(self.config.quantiles) // 2],
            "lower": quantiles[..., 0],
            "upper": quantiles[..., -1],
            "mechanism": mechanism,
            "latent": encoded["latent"],
            "anchor": batch.get("anchor"),
        }
        if return_aux:
            result.update(
                {
                    "temporal_attention": encoded["temporal_attention"],
                    "spatial_attention": encoded["spatial_attention"],
                }
            )
        return result

    def pretrain_forward(self, batch: dict[str, torch.Tensor], mask_ratio: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode(batch, mask_ratio=mask_ratio)
        reconstruction = encoded["reconstruction"]
        mask = encoded["mask"]
        if reconstruction is None or mask is None:
            raise ValueError("Pretraining requires a positive mask ratio.")
        return reconstruction, mask
