from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AgriGovLoss(nn.Module):
    def __init__(
        self,
        lambda_phys: float = 0.2,
        lambda_mono: float = 0.1,
        lambda_range: float = 0.05,
        lambda_res: float = 0.05,
        lambda_unc: float = 0.1,
        huber_delta: float = 1.0,
        warmup_epochs: int = 10,
        gqs_mode: str = "linear",
        gqs_eta: float = 1.0,
        gqs_eps: float = 0.0,
    ) -> None:
        super().__init__()
        self.lambda_phys = lambda_phys
        self.lambda_mono = lambda_mono
        self.lambda_range = lambda_range
        self.lambda_res = lambda_res
        self.lambda_unc = lambda_unc
        self.huber_delta = huber_delta
        self.warmup_epochs = warmup_epochs
        self.gqs_mode = gqs_mode
        self.gqs_eta = gqs_eta
        self.gqs_eps = gqs_eps

    def lambdas(self, epoch: int) -> dict[str, float]:
        warm = min(1.0, max(epoch - 1, 0) / max(self.warmup_epochs, 1))
        return {
            "phys": self.lambda_phys * warm,
            "mono": self.lambda_mono * warm,
            "range": self.lambda_range,
            "res": self.lambda_res,
            "unc": self.lambda_unc,
        }

    def forward(
        self,
        out: dict[str, torch.Tensor],
        y: torch.Tensor,
        gqs: torch.Tensor,
        epoch: int = 1,
    ) -> dict[str, torch.Tensor]:
        y_hat = out["y_hat"]
        y_phys = out["y_phys"]
        delta = out["delta_y"]
        log_var = out["log_var"]
        g = gqs.clamp(0.0, 1.0)
        if self.gqs_mode == "none":
            w = torch.ones_like(g)
        elif self.gqs_mode == "power":
            w = self.gqs_eps + (1.0 - self.gqs_eps) * torch.pow(g, self.gqs_eta)
        else:
            w = 0.5 + 0.5 * g

        residual = y_hat - y
        huber = torch.where(
            residual.abs() <= self.huber_delta,
            0.5 * residual**2,
            self.huber_delta * (residual.abs() - 0.5 * self.huber_delta),
        )
        l_data = (w * huber).mean()
        # Pull the physics pathway toward labels (y_hat = y_phys + delta is an identity otherwise).
        l_phys = F.smooth_l1_loss(y_phys, y)
        l_mono = _monotonic_penalty(y_hat, out.get("et_pet"))
        l_range = out.get("range_penalty", y_hat.new_zeros(()))
        y_var = y.var().clamp_min(1.0)
        y_std = y.std().clamp_min(1.0)
        l_res = (delta**2).mean() / y_var
        resid_n = residual / y_std
        l_unc = (0.5 * torch.exp(-log_var) * resid_n**2 + 0.5 * log_var).mean()

        coef = self.lambdas(epoch)
        loss = (
            l_data
            + coef["phys"] * l_phys
            + coef["mono"] * l_mono
            + coef["range"] * l_range
            + coef["res"] * l_res
            + coef["unc"] * l_unc
        )
        return {
            "loss": loss,
            "l_data": l_data.detach(),
            "l_phys": l_phys.detach(),
            "l_mono": l_mono.detach(),
            "l_range": l_range.detach() if torch.is_tensor(l_range) else y_hat.new_zeros(()),
            "l_res": l_res.detach(),
            "l_unc": l_unc.detach(),
        }


def _monotonic_penalty(y_hat: torch.Tensor, et_pet: torch.Tensor | None) -> torch.Tensor:
    if et_pet is None or not et_pet.requires_grad:
        return y_hat.new_zeros(())
    grads = torch.autograd.grad(
        y_hat.sum(),
        et_pet,
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grads is None:
        return y_hat.new_zeros(())
    return F.relu(-grads.mean(dim=1)).mean()
