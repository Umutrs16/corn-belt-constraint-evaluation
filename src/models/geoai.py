from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """Dense GAT over a county adjacency mask. Labels are never used as features."""

    def __init__(self, d_in: int, d_out: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_out // n_heads
        self.w = nn.Linear(d_in, self.d_head * n_heads, bias=False)
        self.attn = nn.Parameter(torch.randn(n_heads, 2 * self.d_head) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(self.d_head * n_heads, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [N, D], adj: [N, N] in {0,1}
        n = x.size(0)
        h = self.w(x).view(n, self.n_heads, self.d_head)
        src = h.unsqueeze(2).expand(n, self.n_heads, n, self.d_head)
        dst = h.unsqueeze(1).expand(n, n, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        cat = torch.cat([src, dst], dim=-1)
        e = torch.einsum("nhmd,hd->nhm", cat, self.attn)
        mask = adj.bool().unsqueeze(1)
        e = e.masked_fill(~mask, -1e9)
        alpha = self.dropout(torch.softmax(e, dim=-1))
        out = torch.einsum("nhm,mhd->nhd", alpha, h).reshape(n, -1)
        out = self.proj(out)
        if x.size(-1) == out.size(-1):
            out = out + x
        return self.norm(F.gelu(out))


class SpatialEncoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.ModuleList([GATLayer(d_model, d_model, n_heads, dropout) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None) -> torch.Tensor:
        if adj is None:
            return x
        for layer in self.layers:
            x = layer(x, adj)
        return x


class StaticContextEncoder(nn.Module):
    def __init__(self, n_static: int, n_aef: int, d_model: int, aef_pca_dim: int = 12, use_aef: bool = True) -> None:
        super().__init__()
        self.use_aef = use_aef and n_aef > 1
        self.soil = nn.Sequential(nn.Linear(max(n_static, 1), d_model), nn.GELU(), nn.LayerNorm(d_model))
        if self.use_aef:
            self.aef = nn.Sequential(
                nn.Linear(n_aef, aef_pca_dim),
                nn.GELU(),
                nn.Linear(aef_pca_dim, d_model),
                nn.LayerNorm(d_model),
            )
            self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.out = nn.LayerNorm(d_model)

    def forward(self, static: torch.Tensor, aef: torch.Tensor) -> torch.Tensor:
        h_s = self.soil(static)
        if not self.use_aef:
            return self.out(h_s)
        h_a = self.aef(aef)
        g = self.gate(torch.cat([h_s, h_a], dim=-1))
        return self.out(g * h_s + (1 - g) * h_a)
