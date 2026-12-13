from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import Config, ensure_dirs
from src.data.dataset import CountyYearDataset, move_batch
from src.evaluate import regression_metrics
from src.models.agrigov_pinn import build_model
from src.models.losses import AgriGovLoss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


ABLATIONS = {
    "full": {},
    "no_gov": {"use_gqs": False},
    "no_phys": {"use_physics": False},
    "no_graph": {"use_graph": False},
    "core": {"use_graph": False, "use_aef": False},
    "core_unweighted": {"use_graph": False, "use_aef": False, "use_gqs": False},
    "core_weighted": {"use_graph": False, "use_aef": False},
    "temporal": {"use_graph": False, "use_physics": False, "use_aef": False, "use_gqs": False},
    "no_aef": {"use_aef": False},
    "temporal_only": {"use_graph": False, "use_physics": False, "use_aef": False},
    "lstm": {"temporal": "lstm", "use_graph": False, "use_physics": False, "use_aef": False},
}


def _forward(model, batch, enable_mono: bool):
    gqs = batch.gqs
    if hasattr(model, "training") and getattr(model, "_disable_gqs", False):
        gqs = torch.ones_like(batch.gqs)
    return model(
        dynamic=batch.dynamic,
        static=batch.static,
        aef=batch.aef,
        gqs=gqs,
        et_pet=batch.et_pet,
        gpp=batch.gpp,
        tmean=batch.tmean,
        stage_mask=batch.stage_mask,
        adj=batch.adj,
        enable_mono=enable_mono,
        fpar=getattr(batch, "fpar", None),
        srad=getattr(batch, "srad", None),
        gdd=getattr(batch, "gdd", None),
    )


@torch.no_grad()
def predict_dataset(model, dataset: CountyYearDataset, dev: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    for year in dataset.grouped_years():
        batch = dataset.make_year_batch(year, dev)
        out = _forward(model, batch, enable_mono=False)
        part = batch.meta.copy()
        part["y_true"] = batch.y.detach().cpu().numpy()
        part["y_pred"] = out["y_hat"].detach().cpu().numpy()
        part["y_phys"] = out["y_phys"].detach().cpu().numpy()
        part["delta_y"] = out["delta_y"].detach().cpu().numpy()
        part["log_var"] = out["log_var"].detach().cpu().numpy()
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


@torch.no_grad()
def counterfactual_ws(model, dataset: CountyYearDataset, dev: torch.device, delta: float = 0.1) -> pd.DataFrame:
    model.eval()
    rows = []
    for year in dataset.grouped_years():
        batch = dataset.make_year_batch(year, dev)
        base = _forward(model, batch, enable_mono=False)
        batch.et_pet = (batch.et_pet + delta).clamp(0, 1)
        plus = _forward(model, batch, enable_mono=False)
        part = batch.meta.copy()
        part["y_base"] = base["y_hat"].detach().cpu().numpy()
        part["y_plus"] = plus["y_hat"].detach().cpu().numpy()
        part["consistent"] = part["y_plus"] >= part["y_base"] - 1e-6
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def train_one(
    cfg: Config,
    train_ds: CountyYearDataset,
    val_ds: CountyYearDataset,
    ablation: str = "full",
    seed: int = 42,
    tag: str = "demo",
) -> tuple[torch.nn.Module, pd.DataFrame, Path]:
    set_seed(seed)
    dev = device()
    overrides = dict(ABLATIONS.get(ablation, {}))
    use_gqs = overrides.pop("use_gqs", True)
    model = build_model(
        cfg,
        n_dynamic=train_ds.dynamic.shape[-1],
        n_static=train_ds.static.shape[-1],
        n_aef=train_ds.aef.shape[-1],
        overrides=overrides,
    ).to(dev)
    model._disable_gqs = not use_gqs
    # use_gqs=False must disable both the GQS covariate and the sample weight.
    # Older no_gov only zeroed the covariate; the loss still used linear GQS weights.
    gqs_mode = "none" if not use_gqs else str(getattr(cfg.loss, "gqs_mode", "linear"))
    loss_fn = AgriGovLoss(
        lambda_phys=float(cfg.loss.lambda_phys),
        lambda_mono=float(cfg.loss.lambda_mono),
        lambda_range=float(cfg.loss.lambda_range),
        lambda_res=float(cfg.loss.lambda_res),
        lambda_unc=float(cfg.loss.lambda_unc),
        huber_delta=400.0,
        warmup_epochs=int(cfg.loss.warmup_epochs),
        gqs_mode=gqs_mode,
        gqs_eta=float(getattr(cfg.loss, "gqs_eta", 1.0)),
        gqs_eps=float(getattr(cfg.loss, "gqs_eps", 0.0)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    paths = ensure_dirs()
    history = []
    best_rmse = float("inf")
    best_state = None
    patience = int(cfg.train.patience)
    bad = 0
    max_epochs = int(cfg.train.max_epochs if tag != "demo" else min(int(cfg.train.max_epochs), int(cfg.demo.epochs)))

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = []
        for year in train_ds.grouped_years():
            batch = train_ds.make_year_batch(year, dev)
            out = _forward(model, batch, enable_mono=True)
            gqs_w = batch.gqs if use_gqs else torch.ones_like(batch.gqs)
            losses = loss_fn(out, batch.y, gqs_w, epoch=epoch)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            opt.step()
            epoch_loss.append(float(losses["loss"].detach().cpu()))
        val_pred = predict_dataset(model, val_ds, dev)
        val_m = regression_metrics(val_pred["y_true"], val_pred["y_pred"])
        rec = {"epoch": epoch, "train_loss": float(np.mean(epoch_loss)), **{f"val_{k}": v for k, v in val_m.items()}}
        history.append(rec)
        print(f"[{ablation} seed={seed}] epoch {epoch:03d} loss={rec['train_loss']:.3f} val_rmse={val_m['rmse']:.1f} val_r2={val_m['r2']:.3f}")
        if val_m["rmse"] < best_rmse:
            best_rmse = val_m["rmse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = paths["results"] / f"model_{tag}_{ablation}_seed{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "ablation": ablation, "seed": seed, "scaler": train_ds.scaler}, ckpt)
    hist_path = paths["logs"] / f"train_{tag}_{ablation}_seed{seed}.csv"
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(hist_path, index=False)
    return model, hist_df, ckpt


def train_and_eval(
    cfg: Config,
    samples: pd.DataFrame,
    graph: dict,
    ablations: list[str],
    tag: str,
    cutoff: str | None = None,
) -> pd.DataFrame:
    cutoff = cutoff or cfg.study.primary_cutoff
    seeds = list(cfg.train.seeds if tag != "demo" else [int(cfg.demo.seed)])
    train_ds = CountyYearDataset(samples, cfg, split="train", cutoff=cutoff, graph=graph, fit_scaler=True)
    val_ds = CountyYearDataset(samples, cfg, split="val", cutoff=cutoff, graph=graph, scaler=train_ds.scaler)
    test_ds = CountyYearDataset(samples, cfg, split="test", cutoff=cutoff, graph=graph, scaler=train_ds.scaler)
    all_preds = []
    paths = ensure_dirs()
    for ablation in ablations:
        for seed in seeds:
            model, _, _ = train_one(cfg, train_ds, val_ds, ablation=ablation, seed=seed, tag=tag)
            pred = predict_dataset(model, test_ds, device())
            pred["model"] = ablation
            pred["seed"] = seed
            pred["split"] = "test"
            all_preds.append(pred)
            val_pred = predict_dataset(model, val_ds, device())
            val_pred["model"] = ablation
            val_pred["seed"] = seed
            val_pred["split"] = "val"
            all_preds.append(val_pred)
    out = pd.concat(all_preds, ignore_index=True)
    out_path = paths["preds"] / f"preds_{tag}_{cutoff.replace('-', '')}.csv"
    out.to_csv(out_path, index=False)
    return out
