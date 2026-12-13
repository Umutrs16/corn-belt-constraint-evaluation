"""Shared helpers for the 2026-09-28 revision experiments (training, prediction, metrics)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.dataset import CountyYearDataset  # noqa: E402
from src.evaluate import regression_metrics  # noqa: E402
from src.models.agrigov_pinn import build_model  # noqa: E402
from src.models.losses import AgriGovLoss  # noqa: E402
from src.models.physics import temperature_suitability  # noqa: E402
from src.train import device, set_seed  # noqa: E402

OUT = ROOT / "results" / "review_rev"
PRED_DIR = OUT / "preds"
TAB_DIR = OUT / "tables"
CKPT_DIR = OUT / "ckpt"
LOG_DIR = OUT / "logs"
for _d in (PRED_DIR, TAB_DIR, CKPT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
CUTOFFS = ["06-15", "07-01", "07-15", "08-01"]
STATES = ["IA", "IL", "IN", "MN", "NE", "SD"]
STATE_NAMES = {"IA": "Iowa", "IL": "Illinois", "IN": "Indiana", "MN": "Minnesota", "NE": "Nebraska", "SD": "South Dakota"}


class VariantHead(nn.Module):
    """Physics-path variants used for the stepwise decomposition.

    gpp     Y = a * sum(GPP * m) + b
    gpp_ft  Y = a * sum(GPP * f_T * m) + b
    linear  Y = a * sum(GPP * m) + b - sum_s k_s (1 - WS_s) m_s   (same 10 parameters as V1, no
            temperature response, additive stress, no sign/range constraint)
    """

    def __init__(self, n_stages: int, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.raw_a = nn.Parameter(torch.tensor(1.0))
        self.a_scale = 12.0
        self.b = nn.Parameter(torch.tensor(8000.0))
        if kind == "linear":
            self.k = nn.Parameter(torch.zeros(n_stages))

    def forward(self, gpp, et_pet, tmean, stage_mask, **_):
        mask = stage_mask.mean(dim=-1).clamp(0, 1) if stage_mask.ndim == 3 else stage_mask
        a = F.softplus(self.raw_a) * self.a_scale if self.kind != "linear" else self.raw_a * self.a_scale
        f_t = temperature_suitability(tmean) if self.kind == "gpp_ft" else torch.ones_like(tmean)
        y = a * (gpp * f_t * mask).sum(dim=1) + self.b
        ws = torch.clamp(et_pet, 0.0, 1.0)
        stress = torch.zeros_like(y)
        if self.kind == "linear":
            stress = ((1.0 - ws) * mask * self.k.unsqueeze(0)).sum(dim=1)
            y = y - stress
        return {"y_phys": y, "y_potential": y + stress, "ws": ws, "stress": stress}

    def range_penalty(self) -> torch.Tensor:
        return self.b.new_zeros(())


VARIANTS = {
    "core": {"use_physics": True},
    "temporal": {"use_physics": False},
    "core_aef": {"use_physics": True, "use_aef": True},
    "phys_gpp": {"use_physics": True, "head": "gpp"},
    "phys_gpp_ft": {"use_physics": True, "head": "gpp_ft"},
    "matched_linear": {"use_physics": True, "head": "linear"},
    "phys_nomono": {"use_physics": True, "lambda_mono": 0.0},
    "phys_nolphys": {"use_physics": True, "lambda_phys": 0.0},
}


def base_cfg():
    cfg = load_config("phase1_real")
    cfg.loss.gqs_mode = "none"
    return cfg


def make_datasets(samples: pd.DataFrame, cfg, cutoff: str, split_col: str = "temporal_split"):
    work = samples.copy()
    if split_col != "temporal_split":
        work["temporal_split"] = work[split_col]
    tr = CountyYearDataset(work, cfg, split="train", cutoff=cutoff, graph=None, fit_scaler=True)
    va = CountyYearDataset(work, cfg, split="val", cutoff=cutoff, graph=None, scaler=tr.scaler)
    te = CountyYearDataset(work, cfg, split="test", cutoff=cutoff, graph=None, scaler=tr.scaler)
    return tr, va, te


def _forward(model, batch, enable_mono: bool, et_pet=None, dynamic=None):
    return model(
        dynamic=batch.dynamic if dynamic is None else dynamic,
        static=batch.static,
        aef=batch.aef,
        gqs=torch.ones_like(batch.gqs),
        et_pet=batch.et_pet if et_pet is None else et_pet,
        gpp=batch.gpp,
        tmean=batch.tmean,
        stage_mask=batch.stage_mask,
        adj=None,
        enable_mono=enable_mono,
        fpar=batch.fpar,
        srad=batch.srad,
        gdd=batch.gdd,
    )


def build_variant(cfg, ds: CountyYearDataset, variant: str):
    spec = VARIANTS[variant]
    overrides = {"use_graph": False, "use_aef": bool(spec.get("use_aef", False)), "use_physics": bool(spec["use_physics"])}
    model = build_model(cfg, n_dynamic=ds.dynamic.shape[-1], n_static=ds.static.shape[-1], n_aef=ds.aef.shape[-1], overrides=overrides)
    if spec.get("head"):
        model.physics = VariantHead(len(cfg.gdd.bins) - 1, spec["head"])
    return model


def make_loss(cfg, variant: str) -> AgriGovLoss:
    spec = VARIANTS[variant]
    return AgriGovLoss(
        lambda_phys=float(spec.get("lambda_phys", cfg.loss.lambda_phys)),
        lambda_mono=float(spec.get("lambda_mono", cfg.loss.lambda_mono)),
        lambda_range=float(cfg.loss.lambda_range),
        lambda_res=float(cfg.loss.lambda_res),
        lambda_unc=float(cfg.loss.lambda_unc),
        huber_delta=400.0,
        warmup_epochs=int(cfg.loss.warmup_epochs),
        gqs_mode="none",
    )


@torch.no_grad()
def predict(model, ds: CountyYearDataset, perturb: str | None = None, delta: float = 0.1) -> pd.DataFrame:
    """Predict per county-year; perturb in {None, 'phys', 'dyn', 'both'} adds delta to ET/PET."""
    model.eval()
    dev = next(model.parameters()).device
    rows = []
    names = list(ds.temporal_names)
    i_ratio = names.index("et_pet") if "et_pet" in names else None
    i_et = names.index("et") if "et" in names else None
    i_pet = names.index("pet") if "pet" in names else None
    for year in ds.grouped_years():
        b = ds.make_year_batch(year, dev)
        et_pet = b.et_pet
        dyn = b.dynamic
        if perturb in {"phys", "both"}:
            et_pet = (b.et_pet + delta).clamp(0, 1)
        if perturb in {"dyn", "both"} and i_ratio is not None:
            mu = torch.as_tensor(ds.scaler["dynamic_mean"], device=dev).reshape(-1)
            sd = torch.as_tensor(ds.scaler["dynamic_std"], device=dev).reshape(-1)
            dyn = b.dynamic.clone()
            obs = b.stage_mask[..., i_ratio] > 0
            raw_r = dyn[..., i_ratio] * sd[i_ratio] + mu[i_ratio]
            dyn[..., i_ratio] = torch.where(obs, (raw_r + delta - mu[i_ratio]) / sd[i_ratio], dyn[..., i_ratio])
            if i_et is not None and i_pet is not None:
                raw_pet = dyn[..., i_pet] * sd[i_pet] + mu[i_pet]
                raw_et = dyn[..., i_et] * sd[i_et] + mu[i_et]
                dyn[..., i_et] = torch.where(obs, (raw_et + delta * raw_pet - mu[i_et]) / sd[i_et], dyn[..., i_et])
        out = _forward(model, b, enable_mono=False, et_pet=et_pet, dynamic=dyn)
        part = b.meta[["county_fips", "year", "cutoff", "state_alpha"]].copy()
        part["y_true"] = b.y.cpu().numpy()
        part["y_pred"] = out["y_hat"].cpu().numpy()
        part["y_phys"] = out["y_phys"].cpu().numpy()
        part["delta_y"] = out["delta_y"].cpu().numpy()
        part["log_var"] = out["log_var"].cpu().numpy()
        if "stress" in out:
            part["stress"] = out["stress"].cpu().numpy()
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def fit(cfg, tr, va, variant: str, seed: int, tag: str, es_fips: set | None = None, save: bool = True):
    set_seed(seed)
    dev = device()
    model = build_variant(cfg, tr, variant).to(dev)
    loss_fn = make_loss(cfg, variant)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, int(cfg.train.max_epochs) + 1):
        model.train()
        losses = []
        for year in tr.grouped_years():
            b = tr.make_year_batch(year, dev)
            out = _forward(model, b, enable_mono=True)
            ls = loss_fn(out, b.y, torch.ones_like(b.gqs), epoch=epoch)
            opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            opt.step()
            losses.append(float(ls["loss"].detach().cpu()))
        vp = predict(model, va)
        if es_fips is not None:
            vp = vp[vp["county_fips"].isin(es_fips)]
        vm = regression_metrics(vp["y_true"], vp["y_pred"])
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rmse": vm["rmse"], "val_r2": vm["r2"]})
        if vm["rmse"] < best:
            best, bad = vm["rmse"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg.train.patience):
                break
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(LOG_DIR / f"train_{tag}_{variant}_seed{seed}.csv", index=False)
    if save:
        torch.save({"state_dict": model.state_dict(), "variant": variant, "seed": seed, "tag": tag,
                    "best_epoch": int(pd.DataFrame(hist)["val_rmse"].idxmin() + 1)},
                   CKPT_DIR / f"{tag}_{variant}_seed{seed}.pt")
    return model, pd.DataFrame(hist)


def run_block(samples, cfg, cutoff, variants, tag, split_col="temporal_split", seeds=SEEDS, es_fips=None, keep_models=False):
    tr, va, te = make_datasets(samples, cfg, cutoff, split_col)
    frames, models = [], {}
    for variant in variants:
        for seed in seeds:
            model, hist = fit(cfg, tr, va, variant, seed, tag, es_fips=es_fips)
            for split, ds in (("val", va), ("test", te)):
                p = predict(model, ds)
                p["model"], p["seed"], p["split"], p["tag"] = variant, seed, split, tag
                p["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
                frames.append(p)
            if keep_models:
                models[(variant, seed)] = model
            print(f"[{tag}] {variant} seed={seed} best_ep={int(hist['val_rmse'].idxmin() + 1)} "
                  f"val_rmse={hist['val_rmse'].min():.0f}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    return (out, models, (tr, va, te)) if keep_models else out


def per_seed_metrics(preds: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    rows = []
    for key, part in preds.groupby(group, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        seed_rows = [regression_metrics(sp["y_true"], sp["y_pred"]) for _, sp in part.groupby("seed")]
        rec = dict(zip(group, key))
        rec["n"] = int(seed_rows[0]["n"])
        rec["n_seeds"] = len(seed_rows)
        for k in ["r2", "rmse", "mae", "mape"]:
            vals = [r[k] for r in seed_rows]
            rec[k] = float(np.mean(vals))
            rec[f"{k}_sd"] = float(np.std(vals, ddof=0))
            if k == "rmse":
                rec["rmse_seeds"] = json.dumps([round(v, 1) for v in vals])
        rows.append(rec)
    return pd.DataFrame(rows)


def ensemble(preds: pd.DataFrame, keys=("county_fips", "year")) -> pd.DataFrame:
    keys = list(keys)
    extra = [c for c in ["state_alpha"] if c in preds.columns]
    return preds.groupby(keys + extra, as_index=False).agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))


def paired_boot(y, a, b, n_boot=2000, seed=42, blocks=None):
    """RMSE(a) - RMSE(b); county bootstrap, or cluster bootstrap when blocks is given."""
    rng = np.random.default_rng(seed)
    y, a, b = (np.asarray(v, float) for v in (y, a, b))
    ea, eb = (y - a) ** 2, (y - b) ** 2
    diffs = np.empty(n_boot)
    if blocks is None:
        n = len(y)
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            diffs[i] = np.sqrt(ea[idx].mean()) - np.sqrt(eb[idx].mean())
    else:
        blocks = np.asarray(blocks)
        ub = np.unique(blocks)
        members = {k: np.where(blocks == k)[0] for k in ub}
        for i in range(n_boot):
            pick = rng.choice(ub, size=len(ub), replace=True)
            idx = np.concatenate([members[k] for k in pick])
            diffs[i] = np.sqrt(ea[idx].mean()) - np.sqrt(eb[idx].mean())
    point = float(np.sqrt(ea.mean()) - np.sqrt(eb.mean()))
    return {"diff": point, "ci025": float(np.quantile(diffs, 0.025)), "ci975": float(np.quantile(diffs, 0.975)),
            "p_a_better": float(np.mean(diffs < 0)), "n": int(len(y)), "n_blocks": int(len(np.unique(blocks))) if blocks is not None else int(len(y))}
