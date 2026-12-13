"""Finish remaining experiments on the current cube, then optional AEF/cutoff.

Phase A (no new GEE): Physics V2 Core + ablations, GQS sensitivity,
rolling-origin, conformal calibration.
Phase B (after AEF CSVs): Core vs Core+AEF.
Phase C (after early-cutoff CSVs): 6-state lead-time curve.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.data.cube import load_cube
from src.data.dataset import CountyYearDataset
from src.data.graph import ensure_graph_from_samples
from src.evaluate import conformal_calibrate, interval_metrics, regression_metrics
from src.train import ABLATIONS, device, predict_dataset, train_one

CUTOFF = "08-01"


def _mean_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, split), part in preds.groupby(["model", "split"]):
        seed_rows = []
        for _, seed_part in part.groupby("seed"):
            seed_rows.append(regression_metrics(seed_part["y_true"], seed_part["y_pred"]))
        rec = {"model": model, "split": split, "n": int(seed_rows[0]["n"]), "protocol": "mean_of_per_seed_metrics"}
        for key in ["r2", "rmse", "mae", "nrmse", "mape"]:
            rec[key] = float(np.mean([r[key] for r in seed_rows]))
            rec[f"{key}_sd"] = float(np.std([r[key] for r in seed_rows]))
        rows.append(rec)
    return pd.DataFrame(rows)


def _fit_eval(cfg, samples, graph, tag, ablation, cutoff, seeds):
    train_ds = CountyYearDataset(samples, cfg, split="train", cutoff=cutoff, graph=graph, fit_scaler=True)
    val_ds = CountyYearDataset(samples, cfg, split="val", cutoff=cutoff, graph=graph, scaler=train_ds.scaler)
    test_ds = CountyYearDataset(samples, cfg, split="test", cutoff=cutoff, graph=graph, scaler=train_ds.scaler)
    frames = []
    last_model = None
    for seed in seeds:
        model, _, _ = train_one(cfg, train_ds, val_ds, ablation=ablation, seed=int(seed), tag=tag)
        last_model = model
        for split_name, ds in (("val", val_ds), ("test", test_ds)):
            pred = predict_dataset(model, ds, device())
            pred["model"] = ablation
            pred["seed"] = int(seed)
            pred["split"] = split_name
            pred["cutoff"] = cutoff
            pred["tag"] = tag
            frames.append(pred)
    return pd.concat(frames, ignore_index=True), last_model, train_ds.scaler


def phase_physics_v2(cfg, samples, graph, paths, seeds):
    print("=== Phase A1: Physics V2 Core + ablations ===")
    frames = []
    for ablation in ["no_graph", "no_phys", "no_gov", "temporal_only", "full"]:
        pred, _, _ = _fit_eval(cfg, samples, graph, tag=f"v2_{ablation}", ablation=ablation, cutoff=CUTOFF, seeds=seeds)
        pred["experiment"] = "physics_v2"
        frames.append(pred)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "dl_preds_v2.csv", index=False)
    summary = _mean_metrics(out[out["split"].eq("test")])
    summary.to_csv(paths["tables"] / "physics_v2_test_mean.csv", index=False)
    print(summary.to_string(index=False))
    return out


def phase_gqs(cfg, samples, graph, paths, seeds):
    print("=== Phase A2: GQS sensitivity ===")
    specs = [
        ("unweighted", "none", 1.0, None),
        ("linear", "linear", 1.0, None),
        ("power_0.5", "power", 0.5, None),
        ("power_1", "power", 1.0, None),
        ("power_2", "power", 2.0, None),
        ("hard_filter", "linear", 1.0, "median"),
    ]
    frames = []
    for name, mode, eta, hard in specs:
        work = samples.copy()
        cfg.loss.gqs_mode = mode
        cfg.loss.gqs_eta = eta
        cfg.loss.gqs_eps = 0.05 if mode == "power" else 0.0
        if hard == "median":
            thr = float(work.loc[work["temporal_split"].eq("train") & work["cutoff"].astype(str).eq(CUTOFF), "gqs"].median())
            drop = work["temporal_split"].eq("train") & work["cutoff"].astype(str).eq(CUTOFF) & (work["gqs"] < thr)
            work = work.loc[~drop].copy()
        pred, _, _ = _fit_eval(cfg, work, graph, tag=f"gqs_{name}", ablation="no_graph", cutoff=CUTOFF, seeds=seeds)
        pred["gqs_strategy"] = name
        frames.append(pred)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "gqs_sensitivity_preds.csv", index=False)
    rows = []
    for name, part in out[out["split"].eq("test")].groupby("gqs_strategy"):
        rec = {"gqs_strategy": name}
        rec.update(_mean_metrics(part.assign(model=name)).iloc[0].to_dict())
        rows.append(rec)
    table = pd.DataFrame(rows)
    table.to_csv(paths["tables"] / "gqs_sensitivity.csv", index=False)
    print(table.to_string(index=False))
    cfg.loss.gqs_mode = "linear"
    cfg.loss.gqs_eta = 1.0
    cfg.loss.gqs_eps = 0.0
    return out


def phase_rolling(cfg, samples, graph, paths, seeds):
    print("=== Phase A3: rolling-origin 2019-2022 ===")
    frames = []
    for test_year in [2019, 2020, 2021, 2022]:
        for mode, label in (("linear", "gqs_weighted"), ("none", "unweighted")):
            work = samples.copy()
            work["temporal_split"] = "other"
            work.loc[work["year"] < test_year - 1, "temporal_split"] = "train"
            work.loc[work["year"] == test_year - 1, "temporal_split"] = "val"
            work.loc[work["year"] == test_year, "temporal_split"] = "test"
            cfg.loss.gqs_mode = mode
            pred, _, _ = _fit_eval(
                cfg, work, graph, tag=f"roll_{test_year}_{label}", ablation="no_graph", cutoff=CUTOFF, seeds=seeds
            )
            pred["test_year"] = test_year
            pred["gqs_strategy"] = label
            frames.append(pred)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "rolling_origin_preds.csv", index=False)
    rows = []
    for (year, strat), part in out[out["split"].eq("test")].groupby(["test_year", "gqs_strategy"]):
        rec = {"test_year": int(year), "gqs_strategy": strat}
        rec.update(_mean_metrics(part.assign(model=strat)).iloc[0].to_dict())
        rows.append(rec)
    table = pd.DataFrame(rows)
    table.to_csv(paths["tables"] / "rolling_origin.csv", index=False)
    print(table.to_string(index=False))
    cfg.loss.gqs_mode = "linear"
    return out


def phase_conformal(paths):
    print("=== Phase A4: conformal calibration ===")
    pred_path = paths["preds"] / "dl_preds_real.csv"
    if not pred_path.exists():
        pred_path = paths["preds"] / "dl_preds_v2.csv"
    preds = pd.read_csv(pred_path, dtype={"county_fips": str})
    core = preds[preds["model"].eq("no_graph")].copy()
    if core.empty:
        core = preds[preds["model"].eq("full")].copy()
    y_std = float(np.std(core.loc[core["split"].eq("val"), "y_true"])) if core["split"].eq("val").any() else 1706.15
    rows = []
    for seed, part in core.groupby("seed"):
        val = part[part["split"].eq("val")]
        test = part[part["split"].eq("test")]
        if val.empty or test.empty or "log_var" not in part.columns:
            continue
        raw = interval_metrics(test["y_true"], test["y_pred"], test["log_var"], y_std, 0.90, q=1.0)
        raw.update({"seed": int(seed), "method": "raw_heteroscedastic"})
        q = conformal_calibrate(val["y_true"], val["y_pred"], val["log_var"], y_std, alpha=0.10)
        cal = interval_metrics(test["y_true"], test["y_pred"], test["log_var"], y_std, 0.90, q=q)
        cal.update({"seed": int(seed), "method": "conformalized"})
        rows.extend([raw, cal])
    table = pd.DataFrame(rows)
    if len(table):
        summary = table.groupby("method", as_index=False)[["coverage", "mean_width", "coverage_gap", "interval_score", "q"]].mean()
        summary.to_csv(paths["tables"] / "conformal_uncertainty.csv", index=False)
        table.to_csv(paths["tables"] / "conformal_uncertainty_by_seed.csv", index=False)
        print(summary.to_string(index=False))
    return table


def _aef_csv_valid(dest: Path) -> bool:
    if not dest.exists() or dest.stat().st_size < 2000:
        return False
    try:
        df = pd.read_csv(dest, nrows=20)
    except Exception:
        return False
    cols = [c for c in df.columns if c.startswith("aef_") and c != "aef_year"]
    return len(cols) >= 8 and bool(df[cols].notna().any().any())


def aef_ready() -> bool:
    folder = ensure_dirs()["gee_raw"]
    files = [p for p in folder.glob("aef_tminus1_*.csv") if _aef_csv_valid(p)]
    return len(files) >= 25


def write_cutoff_tables(out: pd.DataFrame, paths) -> pd.DataFrame:
    rows = []
    test = out[out["split"].eq("test")].copy()
    for cutoff, part in test.groupby("cutoff"):
        rec = {"cutoff": cutoff}
        rec.update(_mean_metrics(part.assign(model="core")).iloc[0].to_dict())
        if "state_alpha" in part.columns:
            for st, sp in part.groupby("state_alpha"):
                g = sp.groupby(["county_fips", "year"], as_index=False)[["y_true", "y_pred"]].mean()
                m = regression_metrics(g["y_true"], g["y_pred"])
                rec[f"rmse_{st}"] = m["rmse"]
                rec[f"r2_{st}"] = m["r2"]
        rows.append(rec)
    table = pd.DataFrame(rows)
    table.to_csv(paths["tables"] / "cutoff_sixstate.csv", index=False)
    sets = [set(part["county_fips"]) for _, part in test.groupby("cutoff")]
    common = set.intersection(*sets) if sets else set()
    fair_rows = []
    for cutoff, part in test.groupby("cutoff"):
        sub = part[part["county_fips"].isin(common)]
        rec = {"cutoff": cutoff, "n": int(sub["county_fips"].nunique())}
        rec.update(_mean_metrics(sub.assign(model="core")).iloc[0].to_dict())
        rec["n"] = int(sub["county_fips"].nunique())
        fair_rows.append(rec)
    fair = pd.DataFrame(fair_rows)
    fair.to_csv(paths["tables"] / "cutoff_common_counties.csv", index=False)
    print("six-state table\n", table.to_string(index=False))
    print("common-county table\n", fair.to_string(index=False))
    return table


def cutoff_ready() -> bool:
    folder = ensure_dirs()["gee_raw"]
    need = 0
    for cutoff in ("0615", "0701", "0715"):
        for prod in ("era5_daily", "modis_lai", "modis_gpp", "modis_et"):
            need += len(list(folder.glob(f"{prod}_*_{cutoff}.csv")))
    # 6 states * 6 years * 3 cutoffs * 4 products = 432
    return need >= 350


def phase_aef(cfg, paths, seeds):
    print("=== Phase B: Core vs Core+AEF ===")
    from src.data.ingest_gee import ingest_gee_exports

    ingest_gee_exports(cfg)
    samples = load_cube("real")
    graph = ensure_graph_from_samples(samples, cfg)
    aef_cols = [c for c in samples.columns if c.startswith("aef_") and c != "aef_year"]
    filled = int(samples[aef_cols].notna().any(axis=1).sum()) if aef_cols else 0
    print(f"AEF columns={len(aef_cols)} rows_with_any_aef={filled}")
    if len(aef_cols) < 8 or filled < 200:
        raise RuntimeError("AEF features are missing or still empty after ingest")
    frames = []
    for ablation, name in (("no_graph", "core_plus_aef"), ("core", "core_no_aef")):
        pred, _, _ = _fit_eval(cfg, samples, graph, tag=f"aef_{name}", ablation=ablation, cutoff=CUTOFF, seeds=seeds)
        pred["experiment"] = name
        frames.append(pred)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "aef_core_preds.csv", index=False)
    summary = _mean_metrics(out[out["split"].eq("test")])
    summary["subset"] = "all_years_2017_zero_filled"
    # 2016 annual layer is missing, so 2017 train rows have no t-1 embedding.
    fair = samples[samples["year"] >= 2018].copy()
    fair_graph = ensure_graph_from_samples(fair, cfg)
    fair_frames = []
    for ablation, name in (("no_graph", "core_plus_aef"), ("core", "core_no_aef")):
        pred, _, _ = _fit_eval(cfg, fair, fair_graph, tag=f"aef18_{name}", ablation=ablation, cutoff=CUTOFF, seeds=seeds)
        pred["experiment"] = name
        fair_frames.append(pred)
    fair_out = pd.concat(fair_frames, ignore_index=True)
    fair_out.to_csv(paths["preds"] / "aef_core_preds_2018plus.csv", index=False)
    fair_sum = _mean_metrics(fair_out[fair_out["split"].eq("test")])
    fair_sum["subset"] = "years_2018_plus"
    both = pd.concat([summary, fair_sum], ignore_index=True)
    both.to_csv(paths["tables"] / "aef_core_test.csv", index=False)
    print(both.to_string(index=False))
    return out


def phase_cutoff(cfg, paths, seeds):
    print("=== Phase C: 6-state early-cutoff curve ===")
    from src.data.ingest_gee import ingest_gee_exports

    ingest_gee_exports(cfg)
    samples = load_cube("real")
    graph = ensure_graph_from_samples(samples, cfg)
    frames = []
    for cutoff in ["06-15", "07-01", "07-15", "08-01"]:
        part = samples[samples["cutoff"].astype(str).eq(cutoff)]
        if part["county_fips"].nunique() < 200:
            print(f"skip {cutoff}: only {part['county_fips'].nunique()} counties")
            continue
        pred, _, _ = _fit_eval(cfg, samples, graph, tag=f"cut_{cutoff.replace('-', '')}", ablation="core", cutoff=cutoff, seeds=seeds)
        pred["experiment"] = "cutoff"
        frames.append(pred)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "cutoff_sweep_sixstate.csv", index=False)
    write_cutoff_tables(out, paths)
    return out


def main() -> int:
    cfg = load_config("phase1_real")
    paths = ensure_dirs()
    samples = load_cube("real")
    graph = ensure_graph_from_samples(samples, cfg)
    seeds = list(cfg.train.seeds)
    only = sys.argv[1] if len(sys.argv) > 1 else "all"

    if only in {"all", "a", "v2"}:
        phase_physics_v2(cfg, samples, graph, paths, seeds)
        phase_gqs(cfg, samples, graph, paths, seeds)
        phase_rolling(cfg, samples, graph, paths, seeds)
        phase_conformal(paths)
    if only in {"gqs", "gov"}:
        phase_gqs(cfg, samples, graph, paths, seeds)
        phase_rolling(cfg, samples, graph, paths, seeds)
        phase_conformal(paths)
    if only in {"conformal"}:
        phase_conformal(paths)
    if only in {"all", "aef"} and aef_ready():
        phase_aef(cfg, paths, seeds)
    elif only == "aef":
        print("AEF CSVs not ready yet")
    if only in {"all", "cutoff"} and cutoff_ready():
        phase_cutoff(cfg, paths, seeds)
    elif only == "cutoff":
        print("early-cutoff CSVs not ready yet")
    print("remaining experiments finished for requested phase:", only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
