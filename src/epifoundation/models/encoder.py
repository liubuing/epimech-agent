"""Patch-temporal and graph-spatial encoders."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class EncoderConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    patch_len: int = 4
    dropout: float = 0.1
    n_domains: int = 3
    static_dim: int = 5


class TemporalBlock(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model * 2, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, attention = self.attention(x, x, x, need_weights=True, average_attn_weights=False)
        self.last_attention = attention
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class PatchTemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.patch_len = config.patch_len
        self.input_dim = input_dim
        self.embedding = nn.Linear(config.patch_len * input_dim, config.d_model)
        self.domain_embedding = nn.Embedding(config.n_domains, config.d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, 512, config.d_model))
        self.blocks = nn.ModuleList([TemporalBlock(config) for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.reconstruction_head = nn.Linear(config.d_model, config.patch_len * input_dim)
        self.last_attention: torch.Tensor | None = None

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, regions, features = x.shape
        pad = (-time) % self.patch_len
        if pad:
            x = F.pad(x, (0, 0, 0, 0, 0, pad))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(batch, regions, -1, self.patch_len, features)
        return x.flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        domains: torch.Tensor,
        mask_ratio: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch, time, regions, features = x.shape
        if domains.dim() == 1:
            domains = domains.unsqueeze(0).expand(batch, -1)
        patches = self._patchify(x)
        n_patches = patches.shape[2]
        mask = torch.rand(patches.shape[:3], device=x.device) < mask_ratio if mask_ratio > 0 else None
        if mask is not None:
            patches = patches.masked_fill(mask.unsqueeze(-1), 0.0)

        h = self.embedding(patches)
        h = h + self.position_embedding[:, :n_patches].unsqueeze(1)
        domain = self.domain_embedding(domains).unsqueeze(2)
        h = self.dropout(h + domain)
        h = h.view(batch * regions, n_patches, self.config.d_model)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        self.last_attention = self.blocks[-1].last_attention

        latent = h.mean(dim=1).view(batch, regions, self.config.d_model)
        reconstruction = None
        if mask is not None:
            reconstruction = self.reconstruction_head(h)
            reconstruction = reconstruction.view(batch, regions, n_patches, self.patch_len, features)
            reconstruction = reconstruction.permute(0, 2, 1, 3, 4).contiguous()
            reconstruction = reconstruction.view(batch, regions, -1, features).permute(0, 2, 1, 3)
            reconstruction = reconstruction[:, :time]
        return latent, reconstruction, mask


class GraphAttentionEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.qkv = nn.Linear(config.d_model, config.d_model * 3)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model * 2, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        batch, regions, dim = x.shape
        qkv = self.qkv(x).view(batch, regions, 3, self.config.n_heads, dim // self.config.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (dim // self.config.n_heads) ** 0.5
        edge_bias = torch.log(adjacency.clamp_min(1e-4)).unsqueeze(1)
        eye = torch.eye(regions, device=x.device, dtype=torch.bool).unsqueeze(0)
        allowed = (adjacency > 0).unsqueeze(1) | eye
        scores = scores.masked_fill(~allowed, -1e4) + edge_bias
        attention = torch.softmax(scores, dim=-1)
        self.last_attention = attention
        attended = torch.matmul(attention, v).transpose(1, 2).contiguous().view(batch, regions, dim)
        x = self.norm1(x + self.dropout(self.out(attended)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class SpatioTemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, config: EncoderConfig):
        super().__init__()
        self.temporal = PatchTemporalEncoder(input_dim, config)
        self.graph = GraphAttentionEncoder(config)
        self.static_projection = nn.Linear(config.static_dim, config.d_model)
        self.fusion = nn.Sequential(
            nn.Linear(config.d_model * 2, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.d_model),
        )

    def forward(
        self,
        history: torch.Tensor,
        domains: torch.Tensor,
        static: torch.Tensor,
        adjacency: torch.Tensor,
        mask_ratio: float = 0.0,
    ) -> dict[str, torch.Tensor | None]:
        temporal, reconstruction, mask = self.temporal(history, domains, mask_ratio=mask_ratio)
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0).expand(history.shape[0], -1, -1)
        if static.dim() == 2:
            static_embedding = self.static_projection(static).unsqueeze(0)
        else:
            static_embedding = self.static_projection(static)
        temporal = temporal + static_embedding
        spatial = self.graph(temporal, adjacency)
        latent = self.fusion(torch.cat([temporal, spatial], dim=-1))
        return {
            "latent": latent,
            "reconstruction": reconstruction,
            "mask": mask,
            "temporal_attention": self.temporal.last_attention,
            "spatial_attention": self.graph.last_attention,
        }
