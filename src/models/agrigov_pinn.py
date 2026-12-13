from __future__ import annotations

import torch
import torch.nn as nn

from src.models.geoai import SpatialEncoder, StaticContextEncoder
from src.models.physics import PhysicsHead, PhysicsHeadV2
from src.models.temporal import LSTMEncoder, TemporalTransformer


class AgriGovPINN(nn.Module):
    def __init__(
        self,
        n_dynamic: int,
        n_static: int,
        n_aef: int,
        n_stages: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
        gat_layers: int = 2,
        gat_heads: int = 4,
        aef_pca_dim: int = 12,
        use_graph: bool = True,
        use_physics: bool = True,
        use_aef: bool = True,
        use_uncertainty: bool = True,
        temporal: str = "transformer",
        physics_version: str = "v1",
    ) -> None:
        super().__init__()
        self.use_graph = use_graph
        self.use_physics = use_physics
        self.use_uncertainty = use_uncertainty
        self._physics_version = physics_version
        if temporal == "lstm":
            self.temporal = LSTMEncoder(n_dynamic, d_model, max(1, n_layers - 1), dropout)
        else:
            self.temporal = TemporalTransformer(n_dynamic, d_model, n_heads, n_layers, dropout)
        self.static = StaticContextEncoder(n_static, n_aef, d_model, aef_pca_dim, use_aef=use_aef)
        self.spatial = SpatialEncoder(d_model, gat_layers, gat_heads, dropout) if use_graph else nn.Identity()
        self.fuse_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.residual_head = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.unc_head = nn.Sequential(
            nn.Linear(d_model + 1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.direct_head = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        phys_cls = PhysicsHeadV2 if str(getattr(self, "_physics_version", "v1")) == "v2" else PhysicsHead
        self.physics = phys_cls(n_stages) if use_physics else None
        self._zero_last(self.residual_head)
        self._zero_last(self.direct_head)
        nn.init.constant_(self.direct_head[-1].bias, 9000.0)

    @staticmethod
    def _zero_last(seq: nn.Sequential) -> None:
        last = seq[-1]
        nn.init.zeros_(last.weight)
        if last.bias is not None:
            nn.init.zeros_(last.bias)

    def encode(self, dynamic, static, aef, stage_mask, adj=None):
        h_t = self.temporal(dynamic, stage_mask)
        h_s = self.static(static, aef)
        gate = self.fuse_gate(torch.cat([h_t, h_s], dim=-1))
        fused = self.fuse(gate * h_t + (1 - gate) * h_s)
        if self.use_graph and adj is not None:
            fused = self.spatial(fused, adj)
        return fused

    def forward(
        self,
        dynamic: torch.Tensor,
        static: torch.Tensor,
        aef: torch.Tensor,
        gqs: torch.Tensor,
        et_pet: torch.Tensor,
        gpp: torch.Tensor,
        tmean: torch.Tensor,
        stage_mask: torch.Tensor,
        adj: torch.Tensor | None = None,
        enable_mono: bool = False,
        fpar: torch.Tensor | None = None,
        srad: torch.Tensor | None = None,
        gdd: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if enable_mono and not et_pet.requires_grad:
            et_pet = et_pet.detach().requires_grad_(True)
        fused = self.encode(dynamic, static, aef, stage_mask, adj)
        gqs_feat = gqs.clamp(0, 1).unsqueeze(-1)
        feat = torch.cat([fused, gqs_feat], dim=-1)
        delta = self.residual_head(feat).squeeze(-1)
        log_var = self.unc_head(feat).squeeze(-1).clamp(-4, 4) if self.use_uncertainty else fused.new_zeros(fused.size(0))
        if self.physics is not None:
            phys = self.physics(gpp, et_pet, tmean, stage_mask, fpar=fpar, srad=srad, gdd=gdd)
            y_phys = phys["y_phys"]
            y_hat = y_phys + delta
            range_penalty = self.physics.range_penalty()
            extras = phys
        else:
            y_hat = self.direct_head(feat).squeeze(-1)
            y_phys = y_hat.detach()
            range_penalty = y_hat.new_zeros(())
            extras = {"ws": et_pet.clamp(0, 1)}
        out = {
            "y_hat": y_hat,
            "y_phys": y_phys,
            "delta_y": delta,
            "log_var": log_var,
            "range_penalty": range_penalty,
            "et_pet": et_pet,
            "fused": fused,
        }
        out.update(extras)
        return out


def build_model(cfg, n_dynamic: int, n_static: int, n_aef: int, overrides: dict | None = None) -> AgriGovPINN:
    m = cfg.model
    kwargs = dict(
        n_dynamic=n_dynamic,
        n_static=n_static,
        n_aef=n_aef,
        n_stages=len(cfg.gdd.bins) - 1,
        d_model=int(m.d_model),
        n_heads=int(m.n_heads),
        n_layers=int(m.n_layers),
        dropout=float(m.dropout),
        gat_layers=int(m.gat_layers),
        gat_heads=int(m.gat_heads),
        aef_pca_dim=int(cfg.features.aef_pca_dim),
        use_graph=bool(m.use_graph),
        use_physics=bool(m.use_physics),
        use_aef=bool(m.use_aef),
        use_uncertainty=bool(m.use_uncertainty),
        physics_version=str(m["physics_version"]) if "physics_version" in m else "v1",
    )
    if overrides:
        kwargs.update(overrides)
    return AgriGovPINN(**kwargs)
