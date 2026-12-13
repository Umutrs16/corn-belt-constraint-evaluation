"""Pre-specified temperature x moisture factorial on two carbon proxies.

This is an extension analysis. It does not replace, retrain, or overwrite the
frozen Core / matched / temporal predictions in results/review_rev.

The design below is fixed before any test metric from these runs is read.
Do not retune the initialisation, loss, or functional form after seeing the
2022 or 2023-2025 test errors.

Shared head, for every cell:
    Y = b + W * a * sum_s C_s * f_T,s * m_s
    a = softplus(raw_a) * 12, raw_a starts at 1, b starts at 8000
    f_T = the fixed temperature suitability if temperature is on, else 1
    W = 1 if moisture is off, else
        1 - sigmoid(eta) * sum_s softmax(theta)_s * (1 - WS_s) * m_s
    theta starts at 0, eta starts at 0 (so rho starts at 0.5)
The intercept is not multiplied by W. Stage weights are a softmax, and rho is
a sigmoid, so W is in [0, 1] when each stage mask and water-stress term is in
[0, 1]. The monotonicity term is not used (weight 0, and the ET/PET tensor is
not marked for that penalty).

C is either the same GPP tensor the frozen Core head receives, or
FPAR x ERA5-Land shortwave on stages where both are observed. Missing APAR
stages are 0, not the dataset's constant fill. FPAR x shortwave is an absorbed-
light proxy, not an unstressed GPP.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.revlib import (  # noqa: E402
    SEEDS,
    _forward,
    base_cfg,
    make_datasets,
    make_loss,
    per_seed_metrics,
    predict,
)
from scripts.run_review_revision import _split  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.data.dataset import CountyYearDataset  # noqa: E402
from src.evaluate import regression_metrics  # noqa: E402
from src.models.physics import temperature_suitability  # noqa: E402
from src.train import device, set_seed  # noqa: E402

OUT = ROOT / "results" / "factor_tw"
for _d in (OUT, OUT / "preds", OUT / "logs", OUT / "ckpt"):
    _d.mkdir(parents=True, exist_ok=True)

CELLS = {
    "00": (False, False),
    "10": (True, False),
    "01": (False, True),
    "11": (True, True),
}


class FactorHead(nn.Module):
    def __init__(self, n_stages: int, use_t: bool, use_w: bool, carbon: str) -> None:
        super().__init__()
        if carbon not in {"gpp", "apar"}:
            raise ValueError(carbon)
        self.use_t = use_t
        self.use_w = use_w
        self.carbon = carbon
        self.raw_a = nn.Parameter(torch.tensor(1.0))
        self.a_scale = 12.0
        self.b = nn.Parameter(torch.tensor(8000.0))
        # Always registered, so the four cells have the same head parameter count.
        # Moisture-off cells do not use them in the forward pass.
        self.theta = nn.Parameter(torch.zeros(n_stages))
        self.eta = nn.Parameter(torch.tensor(0.0))

    def forward(self, gpp, et_pet, tmean, stage_mask, fpar=None, srad=None, **_):
        mask = stage_mask.mean(dim=-1).clamp(0, 1) if stage_mask.ndim == 3 else stage_mask
        f_t = temperature_suitability(tmean) if self.use_t else torch.ones_like(tmean)
        if self.carbon == "gpp":
            carbon = gpp
        else:
            if fpar is None or srad is None:
                raise RuntimeError("APAR arm requires observed FPAR and shortwave")
            carbon = fpar.clamp(0.0, 1.0) * srad.clamp(min=0.0)
        a = F.softplus(self.raw_a) * self.a_scale
        carbon_sum = (carbon * f_t * mask).sum(dim=1)
        ws = torch.clamp(et_pet, 0.0, 1.0)
        omega = torch.softmax(self.theta, dim=0)
        deficit = (omega.unsqueeze(0) * (1.0 - ws) * mask).sum(dim=1)
        rho = torch.sigmoid(self.eta)
        weight = 1.0 - rho * deficit if self.use_w else torch.ones_like(carbon_sum)
        y = self.b + weight * a * carbon_sum
        return {
            "y_phys": y,
            "y_potential": self.b + a * carbon_sum,
            "ws": ws,
            "stress": 1.0 - weight,
            "a": a,
            "b": self.b,
            "rho": rho,
            "w_mult": weight,
        }

    def range_penalty(self) -> torch.Tensor:
        return self.b.new_zeros(())


def _variant(carbon: str, bits: str) -> str:
    return f"fx_{carbon}_{bits}"


def _install_variants() -> None:
    import scripts.revlib as revlib

    for carbon in ("gpp", "apar"):
        for bits in CELLS:
            revlib.VARIANTS[_variant(carbon, bits)] = {
                "use_physics": True,
                "lambda_mono": 0.0,
                "head": "factor",
            }

    def build_variant(cfg, ds, variant: str):
        spec = revlib.VARIANTS[variant]
        model = revlib.build_model(
            cfg,
            n_dynamic=ds.dynamic.shape[-1],
            n_static=ds.static.shape[-1],
            n_aef=ds.aef.shape[-1],
            overrides={"use_graph": False, "use_aef": False, "use_physics": True},
        )
        carbon = variant.split("_")[1]
        use_t, use_w = CELLS[variant.split("_")[2]]
        model.physics = FactorHead(len(cfg.gdd.bins) - 1, use_t, use_w, carbon)
        return model

    revlib.build_variant = build_variant


def _observed_apar(ds: CountyYearDataset) -> float:
    n = ds.n_bins
    f = np.column_stack([pd.to_numeric(ds.samples[f"fpar_t{i}"], errors="coerce").to_numpy() for i in range(n)])
    s = np.column_stack([pd.to_numeric(ds.samples[f"srad_t{i}"], errors="coerce").to_numpy() for i in range(n)])
    valid = np.isfinite(f) & np.isfinite(s)
    ds.fpar = np.where(valid, np.clip(f, 0, 1), 0).astype(np.float32)
    ds.srad = np.where(valid, np.clip(s, 0, None), 0).astype(np.float32)
    return float(valid.mean())


def fit_one(cfg, tr, va, variant: str, seed: int, tag: str):
    import scripts.revlib as revlib

    set_seed(seed)
    dev = device()
    model = revlib.build_variant(cfg, tr, variant).to(dev)
    loss_fn = make_loss(cfg, variant)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, int(cfg.train.max_epochs) + 1):
        model.train()
        losses = []
        for year in tr.grouped_years():
            b = tr.make_year_batch(year, dev)
            out = _forward(model, b, enable_mono=False)
            ls = loss_fn(out, b.y, torch.ones_like(b.gqs), epoch=epoch)
            opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            opt.step()
            losses.append(float(ls["loss"].detach().cpu()))
        vp = predict(model, va)
        vm = regression_metrics(vp["y_true"], vp["y_pred"])
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rmse": vm["rmse"]})
        if vm["rmse"] < best:
            best, bad = vm["rmse"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg.train.patience):
                break
    model.load_state_dict(best_state)
    hist_df = pd.DataFrame(hist)
    hist_df.to_csv(OUT / "logs" / f"train_{tag}_{variant}_seed{seed}.csv", index=False)
    torch.save(
        {"state_dict": model.state_dict(), "variant": variant, "seed": seed, "tag": tag,
         "best_epoch": int(hist_df["val_rmse"].idxmin() + 1)},
        OUT / "ckpt" / f"{tag}_{variant}_seed{seed}.pt",
    )
    return model, hist_df


def run_protocol(samples: pd.DataFrame, cfg, protocol: str, cutoffs: tuple[str, ...]) -> None:
    frames = []
    for cutoff in cutoffs:
        tr, va, te = make_datasets(samples, cfg, cutoff)
        observed = {split: _observed_apar(ds) for split, ds in (("train", tr), ("val", va), ("test", te))}
        print(f"[{protocol} {cutoff}] APAR observed-stage fraction {observed}", flush=True)
        tag = f"{protocol}_{cutoff.replace('-', '')}"
        for carbon in ("gpp", "apar"):
            for bits in CELLS:
                variant = _variant(carbon, bits)
                for seed in SEEDS:
                    t0 = time.time()
                    model, hist = fit_one(cfg, tr, va, variant, seed, tag)
                    for split, ds in (("val", va), ("test", te)):
                        p = predict(model, ds)
                        p["model"] = variant
                        p["carbon"] = carbon
                        p["temperature"] = int(bits[0])
                        p["moisture"] = int(bits[1])
                        p["seed"] = seed
                        p["split"] = split
                        p["tag"] = tag
                        p["protocol"] = protocol
                        p["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
                        frames.append(p)
                    phys = model.physics
                    print(
                        f"[{tag}] {variant} seed={seed} ep={int(hist['val_rmse'].idxmin()+1)} "
                        f"val={hist['val_rmse'].min():.0f} a={float(phys.raw_a.detach().cpu()):.3f} "
                        f"rho={float(torch.sigmoid(phys.eta).detach().cpu()):.3f} "
                        f"{time.time()-t0:.0f}s",
                        flush=True,
                    )
        pd.concat(frames, ignore_index=True).to_csv(OUT / "preds" / f"{protocol}.csv", index=False)
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(OUT / "preds" / f"{protocol}.csv", index=False)
    tab = per_seed_metrics(pred[pred["split"].eq("test")], ["protocol", "cutoff", "model"])
    tab.to_csv(OUT / f"metrics_{protocol}.csv", index=False)
    print(tab[["cutoff", "model", "n", "rmse", "rmse_sd", "r2"]].to_string(index=False), flush=True)


def main() -> int:
    _install_variants()
    cfg = base_cfg()
    protocol = {
        "name": "factor_tw_extension",
        "locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "replaces_frozen_results": False,
        "label": "extension analysis; the cell definitions were fixed from the review, not chosen on the test years",
        "formula": "Y = b + W * a * sum_s(C_s * f_T,s * m_s)",
        "moisture": "W = 1 - sigmoid(eta) * sum_s softmax(theta)_s * (1-WS_s) * m_s; off means W = 1",
        "temperature": "fixed suitability (10, 28, 38 C) or 1",
        "carbons": ["gpp", "fpar_times_era5_shortwave"],
        "init": {"raw_a": 1.0, "a_scale": 12.0, "b": 8000.0, "theta": 0.0, "eta": 0.0},
        "lambda_mono": 0.0,
        "enable_mono": False,
        "lambda_phys": float(cfg.loss.lambda_phys),
        "huber_delta": 400.0,
        "max_epochs": int(cfg.train.max_epochs),
        "patience": int(cfg.train.patience),
        "lr": float(cfg.train.lr),
        "seeds": SEEDS,
        "protocols": {
            "dev2022": "rev_strict; train 2017-2020; early stop 2021; test 2022",
            "ext_frozen": "rev_confirm; train 2017-2021; early stop 2022; test 2023-2025",
        },
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    dev = load_cube("rev_strict")
    ext = _split(load_cube("rev_confirm"), [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
    t0 = time.time()
    run_protocol(dev, cfg, "dev2022", ("08-01", "07-01"))
    run_protocol(ext, cfg, "ext_frozen", ("08-01", "07-01"))
    protocol["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    protocol["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"elapsed {protocol['runtime_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
