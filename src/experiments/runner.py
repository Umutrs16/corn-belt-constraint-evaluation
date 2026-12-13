from __future__ import annotations

import pandas as pd

from src.config import Config, ensure_dirs
from src.data.dataset import CountyYearDataset
from src.data.splits import add_split_flags, filter_cutoff
from src.evaluate import interval_coverage, metrics_by_group, paired_bootstrap_rmse, physics_consistency, regression_metrics
from src.models.baselines import run_ml_baselines
from src.train import ABLATIONS, counterfactual_ws, device, predict_dataset, train_and_eval, train_one


def summarize_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, seed, split), part in preds.groupby(["model", "seed", "split"]):
        rec = {"model": model, "seed": seed, "split": split}
        rec.update(regression_metrics(part["y_true"], part["y_pred"]))
        rows.append(rec)
    return pd.DataFrame(rows)


def run_cutoff_sweep(cfg: Config, samples: pd.DataFrame, graph: dict, tag: str) -> pd.DataFrame:
    frames = []
    for cutoff in cfg.study.cutoffs:
        preds = train_and_eval(cfg, samples, graph, ablations=["full"], tag=f"{tag}_c{cutoff.replace('-', '')}", cutoff=cutoff)
        frames.append(preds)
    out = pd.concat(frames, ignore_index=True)
    ensure_dirs()["preds"].joinpath(f"cutoff_sweep_{tag}.csv").write_text("")  # touch
    out.to_csv(ensure_dirs()["preds"] / f"cutoff_sweep_{tag}.csv", index=False)
    return out


def run_loso(cfg: Config, samples: pd.DataFrame, graph: dict, tag: str) -> pd.DataFrame:
    frames = []
    cutoff = cfg.study.primary_cutoff
    for state in cfg.splits.loso_states:
        tagged = add_split_flags(samples, cfg, loso_state=state)
        tagged = tagged.copy()
        tagged["temporal_split"] = tagged["loso_split"]
        preds = train_and_eval(cfg, tagged, graph, ablations=["full", "temporal_only"], tag=f"{tag}_loso_{state}", cutoff=cutoff)
        preds["loso_state"] = state
        frames.append(preds)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(ensure_dirs()["preds"] / f"loso_{tag}.csv", index=False)
    return out


def run_full_suite(cfg: Config, samples: pd.DataFrame, graph: dict, tag: str, quick: bool = False) -> dict[str, pd.DataFrame]:
    paths = ensure_dirs()
    cutoff = cfg.study.primary_cutoff
    ablations = ["full", "no_gov", "no_phys", "no_graph", "no_aef", "temporal_only"] if not quick else ["full", "no_phys", "temporal_only"]
    dl_preds = train_and_eval(cfg, samples, graph, ablations=ablations, tag=tag, cutoff=cutoff)
    ml_preds = run_ml_baselines(samples, cfg, cutoff=cutoff)
    ml_preds["seed"] = int(cfg.project.seed)
    if "split" not in ml_preds.columns:
        ml_preds["split"] = "test"

    summary = pd.concat(
        [summarize_predictions(dl_preds), summarize_predictions(ml_preds.assign(split=ml_preds["split"]))],
        ignore_index=True,
    )
    summary.to_csv(paths["tables"] / f"table3_main_{tag}.csv", index=False)

    grouped = metrics_by_group(dl_preds[dl_preds["split"].eq("test")], ["model", "year"])
    grouped.to_csv(paths["tables"] / f"metrics_by_year_{tag}.csv", index=False)

    # bootstrap Full vs strongest ML baseline on shared test rows
    full = dl_preds[(dl_preds["model"].eq("full")) & (dl_preds["split"].eq("test")) & (dl_preds["seed"] == dl_preds["seed"].min())]
    xgb = ml_preds[ml_preds["model"].eq("xgboost")]
    merged = full.merge(xgb[["county_fips", "year", "cutoff", "y_pred"]], on=["county_fips", "year", "cutoff"], suffixes=("_full", "_xgb"))
    boot = {}
    if len(merged):
        boot = paired_bootstrap_rmse(merged["y_true"], merged["y_pred_full"], merged["y_pred_xgb"], n_boot=int(cfg.evaluation.n_bootstrap))
        pd.DataFrame([boot]).to_csv(paths["tables"] / f"table4_bootstrap_{tag}.csv", index=False)

    # uncertainty
    if "log_var" in full.columns:
        unc = interval_coverage(full["y_true"], full["y_pred"], full["log_var"], float(cfg.evaluation.pi_level))
        pd.DataFrame([unc]).to_csv(paths["tables"] / f"uncertainty_{tag}.csv", index=False)

    # counterfactual on the last trained full model via a fresh eval dataset
    test_ds = CountyYearDataset(
        samples,
        cfg,
        split="test",
        cutoff=cutoff,
        graph=graph,
        scaler=CountyYearDataset(samples, cfg, split="train", cutoff=cutoff, graph=graph, fit_scaler=True).scaler,
    )
    # reuse last checkpoint if present
    ckpts = sorted(paths["results"].glob(f"model_{tag}_full_seed*.pt"))
    cf = pd.DataFrame()
    if ckpts:
        import torch

        from src.models.agrigov_pinn import build_model

        blob = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
        model = build_model(cfg, n_dynamic=test_ds.dynamic.shape[-1], n_static=test_ds.static.shape[-1], n_aef=test_ds.aef.shape[-1])
        model.load_state_dict(blob["state_dict"])
        model.to(device())
        cf = counterfactual_ws(model, test_ds, device(), float(cfg.evaluation.counterfactual_delta))
        cf.to_csv(paths["preds"] / f"counterfactual_{tag}.csv", index=False)
        pd.DataFrame([{"physics_consistency": physics_consistency(cf["y_base"], cf["y_plus"])}]).to_csv(
            paths["tables"] / f"physics_consistency_{tag}.csv", index=False
        )

    dl_preds.to_csv(paths["preds"] / f"dl_preds_{tag}.csv", index=False)
    ml_preds.to_csv(paths["preds"] / f"ml_preds_{tag}.csv", index=False)
    return {"dl": dl_preds, "ml": ml_preds, "summary": summary, "counterfactual": cf, "bootstrap": pd.DataFrame([boot])}
