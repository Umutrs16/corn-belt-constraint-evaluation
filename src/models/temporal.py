from __future__ import annotations

import torch
import torch.nn as nn


class TemporalTransformer(nn.Module):
    def __init__(self, n_features: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.input = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, stage_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, F]
        t = x.size(1)
        h = self.input(x) + self.pos[:, :t]
        key_padding = None
        if stage_mask is not None:
            if stage_mask.ndim == 3:
                observed = stage_mask.mean(dim=-1) > 0
            else:
                observed = stage_mask > 0
            key_padding = ~observed
        h = self.encoder(h, src_key_padding_mask=key_padding)
        if stage_mask is not None:
            weights = observed.float().unsqueeze(-1)
            h = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        else:
            h = h.mean(dim=1)
        return self.norm(h)


class LSTMEncoder(nn.Module):
    def __init__(self, n_features: int, d_model: int = 128, n_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, stage_mask: torch.Tensor | None = None) -> torch.Tensor:
        h, _ = self.lstm(x)
        if stage_mask is not None:
            if stage_mask.ndim == 3:
                observed = (stage_mask.mean(dim=-1) > 0).float().unsqueeze(-1)
            else:
                observed = (stage_mask > 0).float().unsqueeze(-1)
            h = (h * observed).sum(dim=1) / observed.sum(dim=1).clamp_min(1.0)
        else:
            h = h[:, -1]
        return self.norm(h)
