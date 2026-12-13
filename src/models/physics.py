from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def temperature_suitability(tmean_c: torch.Tensor, t_opt: float = 28.0, t_min: float = 10.0, t_max: float = 38.0) -> torch.Tensor:
    left = (tmean_c - t_min) / max(t_opt - t_min, 1e-6)
    right = (t_max - tmean_c) / max(t_max - t_opt, 1e-6)
    return torch.clamp(torch.minimum(left, right), 0.0, 1.0)


class PhysicsHeadV1(nn.Module):
    """Legacy GPP × temperature × ET/PET head (stress may double-count MOD17)."""

    def __init__(self, n_stages: int, ky_max: float = 0.45) -> None:
        super().__init__()
        self.n_stages = n_stages
        self.ky_max = ky_max
        # GPP is ingested as gC/m^2/8d (MODIS kgC/m^2/8d × 1000). Seasonal sum ≈ 200–350.
        # softplus(1.0)*12 ≈ 15.8 → 15.8*260 + 8000 ≈ 12.1 t/ha, near Corn Belt mean.
        self.raw_a = nn.Parameter(torch.tensor(1.0))
        self.a_scale = 12.0
        self.b = nn.Parameter(torch.tensor(8000.0))
        self.raw_ky = nn.Parameter(torch.linspace(-1.2, 0.4, n_stages))

    @property
    def a(self) -> torch.Tensor:
        return F.softplus(self.raw_a) * self.a_scale

    @property
    def ky(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_ky) * self.ky_max

    def forward(
        self,
        gpp: torch.Tensor,
        et_pet: torch.Tensor,
        tmean: torch.Tensor,
        stage_mask: torch.Tensor,
        **_unused,
    ) -> dict[str, torch.Tensor]:
        # gpp/et_pet/tmean: [B, T]
        mask = stage_mask
        if mask.ndim == 3:
            mask = mask.mean(dim=-1).clamp(0, 1)
        f_t = temperature_suitability(tmean)
        gpp_eff = gpp * f_t * mask
        y_p = self.a * gpp_eff.sum(dim=1) + self.b
        ws = torch.clamp(et_pet, 0.0, 1.0)
        deficit = (1.0 - ws) * mask
        ky = self.ky.to(deficit.dtype)
        stress = (deficit * ky.unsqueeze(0)).sum(dim=1)
        y_phys = y_p * (1.0 - stress)
        return {
            "y_phys": y_phys,
            "y_potential": y_p,
            "ws": ws,
            "ky": ky,
            "stress": stress,
            "a": self.a,
            "b": self.b,
        }

    def range_penalty(self) -> torch.Tensor:
        ky = self.ky
        return (F.relu(ky - self.ky_max) ** 2).mean() + F.relu(-self.a).pow(2)


class PhysicsHead(nn.Module):
    """V2 radiation-use head: APAR → biomass → harvest index.

    APAR_t = 0.45 * SW_t * FPAR_t * days_t
    B_t    = RUE * APAR_t * f_T(T_t) * f_W(ET/PET)_t
    Y_phys = HI * sum_t B_t
    Units: SW in MJ m-2 d-1, FPAR in [0,1], biomass converted g m-2 → kg/ha.
    """

    def __init__(self, n_stages: int, ky_max: float = 0.45) -> None:
        super().__init__()
        self.n_stages = n_stages
        self.ky_max = ky_max
        self.raw_rue = nn.Parameter(torch.tensor(0.85))
        self.rue_scale = 3.8
        self.raw_hi = nn.Parameter(torch.tensor(0.90))
        self.bias = nn.Parameter(torch.tensor(2200.0))
        self.raw_ky = nn.Parameter(torch.linspace(-1.2, 0.4, n_stages))

    @property
    def rue(self) -> torch.Tensor:
        return F.softplus(self.raw_rue) * self.rue_scale

    @property
    def hi(self) -> torch.Tensor:
        return 0.15 + 0.55 * torch.sigmoid(self.raw_hi)

    @property
    def ky(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_ky) * self.ky_max

    def forward(
        self,
        gpp: torch.Tensor,
        et_pet: torch.Tensor,
        tmean: torch.Tensor,
        stage_mask: torch.Tensor,
        fpar: torch.Tensor | None = None,
        srad: torch.Tensor | None = None,
        gdd: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        mask = stage_mask
        if mask.ndim == 3:
            mask = mask.mean(dim=-1).clamp(0, 1)
        if fpar is None or srad is None:
            fpar = torch.zeros_like(tmean)
            srad = torch.zeros_like(tmean)
        days = (gdd / 12.0).clamp(6.0, 40.0) if gdd is not None else tmean.new_full(tmean.shape, 16.0)
        apar = 0.45 * srad.clamp(min=0.0) * fpar.clamp(0.0, 1.0) * days * mask
        f_t = temperature_suitability(tmean)
        ws = torch.clamp(et_pet, 0.0, 1.0)
        ky = self.ky.to(ws.dtype).unsqueeze(0)
        f_w = 1.0 - ky * (1.0 - ws)
        biomass = self.rue * apar * f_t * f_w
        # 1 g/m² = 10 kg/ha; bias absorbs management residue not in RUE×HI
        y_phys = self.hi * biomass.sum(dim=1) * 10.0 + self.bias
        y_p = self.hi * (self.rue * apar * f_t).sum(dim=1) * 10.0 + self.bias
        return {
            "y_phys": y_phys,
            "y_potential": y_p,
            "ws": ws,
            "ky": self.ky,
            "stress": (ky * (1.0 - ws) * mask).sum(dim=1),
            "a": self.rue,
            "b": self.hi,
            "apar": apar,
        }

    def range_penalty(self) -> torch.Tensor:
        return F.relu(self.hi - 0.99).pow(2) + F.relu(0.10 - self.hi).pow(2) + F.relu(-self.rue).pow(2)


PhysicsHeadV2 = PhysicsHead
PhysicsHead = PhysicsHeadV1
