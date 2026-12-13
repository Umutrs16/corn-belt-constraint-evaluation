"""Orthogonal attribution, LOSO chain, and Core-centered bootstrap.

Does not call ingest_gee_exports. Reuses official 08-01 predictions where they
already isolate a single factor. New runs fill the missing Temporal cell and
the LOSO chain Temporal -> +Physics -> +GovWeight -> +Graph.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs, load_config
from src.data.cube import load_cube
from src.data.dataset import CountyYearDataset
from src.data.graph import ensure_graph_from_samples
from src.data.splits import add_split_flags
from src.evaluate import paired_bootstrap_rmse, regression_metrics
from src.train import device, predict_dataset, train_one

CUTOFF = "08-01"
KEEP = ["county_fips", "year", "cutoff", "state_alpha", "y_true", "y_pred", "log_var", "model", "seed", "split"]


def _mean_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = [c for c in ["model", "split", "loso_state"] if c in preds.columns]
    group = keys if "model" in keys else ["model"]
    for gkey, part in preds.groupby(group, dropna=False):
        seed_rows = [regression_metrics(sp["y_true"], sp["y_pred"]) for _, sp in part.groupby("seed")]
        rec = dict(zip(group, gkey if isinstance(gkey, tuple) else (gkey,)))
        rec["n"] = int(seed_rows[0]["n"])
        rec["protocol"] = "mean_of_per_seed_metrics"
        for key in ["r2", "rmse", "mae", "nrmse", "mape"]:
            rec[key] = float(np.mean([r[key] for r in seed_rows]))
            rec[f"{key}_sd"] = float(np.std([r[key] for r in seed_rows], ddof=0))
        rows.append(rec)
    return pd.DataFrame(rows)


def _slim(pred: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in KEEP if c in pred.columns]
    extra = [c for c in ["loso_state", "tag"] if c in pred.columns]
    return pred[cols + extra].copy()


def _fit_eval(cfg, samples, graph, tag, ablation, cutoff, seeds, split_col="temporal_split"):
    work = samples.copy()
    if split_col != "temporal_split" and split_col in work.columns:
        work["temporal_split"] = work[split_col]
    train_ds = CountyYearDataset(work, cfg, split="train", cutoff=cutoff, graph=graph, fit_scaler=True)
    val_ds = CountyYearDataset(work, cfg, split="val", cutoff=cutoff, graph=graph, scaler=train_ds.scaler)
    test_ds = CountyYearDataset(work, cfg, split="test", cutoff=cutoff, graph=graph, scaler=train_ds.scaler)
    frames = []
    for seed in seeds:
        print(f"=== {tag} {ablation} seed={seed} n_train={len(train_ds.samples)} n_test={len(test_ds.samples)} ===", flush=True)
        model, _, _ = train_one(cfg, train_ds, val_ds, ablation=ablation, seed=int(seed), tag=tag)
        for split_name, ds in (("val", val_ds), ("test", test_ds)):
            pred = predict_dataset(model, ds, device())
            pred["model"] = ablation
            pred["seed"] = int(seed)
            pred["split"] = split_name
            pred["cutoff"] = cutoff
            pred["tag"] = tag
            frames.append(_slim(pred))
    return pd.concat(frames, ignore_index=True)


def phase_temporal(cfg, samples, graph, paths, seeds):
    pred = _fit_eval(cfg, samples, graph, "ortho_temporal", "temporal", CUTOFF, seeds)
    pred.to_csv(paths["preds"] / "ortho_temporal_preds.csv", index=False)
    table = _mean_metrics(pred[pred["split"].eq("test")])
    table.to_csv(paths["tables"] / "ortho_temporal_test.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return pred


def phase_loso(cfg, samples, graph, paths, seeds):
    frames = []
    for state in list(cfg.splits.loso_states):
        tagged = add_split_flags(samples, cfg, loso_state=state)
        for ablation in ["temporal", "core_unweighted", "core_weighted"]:
            pred = _fit_eval(
                cfg, tagged, graph, f"ortho_loso_{state}_{ablation}", ablation, CUTOFF, seeds, split_col="loso_split"
            )
            pred["loso_state"] = state
            frames.append(pred)
            mid = pd.concat(frames, ignore_index=True)
            mid.to_csv(paths["preds"] / "ortho_loso_preds.csv", index=False)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "ortho_loso_preds.csv", index=False)
    table = _mean_metrics(out[out["split"].eq("test")])
    # Attach previously finished Graph Extension / temporal_only LOSO, labeled as-is.
    old = pd.read_csv(paths["preds"] / "loso_real.csv", dtype={"county_fips": str})
    old_test = old[old["split"].eq("test")][["model", "seed", "loso_state", "y_true", "y_pred"]].copy()
    old_sum = _mean_metrics(old_test.assign(split="test"))
    both = pd.concat([table, old_sum], ignore_index=True)
    both.to_csv(paths["tables"] / "loso_orthogonal.csv", index=False)
    print(both.to_string(index=False), flush=True)
    return out


def write_orthogonal_table(paths):
    rows = []

    def add(name, graph, phys, gov, src, model, extra=None):
        rec = {"model": name, "graph": graph, "physics": phys, "gqs_weight": gov, "source": src}
        rec.update({k: model[k] for k in ["n", "r2", "r2_sd", "rmse", "rmse_sd", "mae", "mape"] if k in model})
        if extra:
            rec.update(extra)
        rows.append(rec)

    master = pd.read_csv(paths["tables"] / "master_results.csv")
    gqs = pd.read_csv(paths["tables"] / "gqs_sensitivity.csv")
    tempo_path = paths["tables"] / "ortho_temporal_test.csv"
    tempo = pd.read_csv(tempo_path) if tempo_path.exists() else pd.DataFrame()

    uw = gqs[gqs["gqs_strategy"].eq("unweighted")].iloc[0]
    add("AgriGov-PINN-Core", False, True, False, "gqs_sensitivity.unweighted", uw, {"role": "main"})
    add("Core+GQS-weight", False, True, True, "master_results.no_graph", master[master["model"].eq("no_graph")].iloc[0], {"role": "negative_gov_weight"})
    add("Graph Extension", True, True, True, "master_results.full", master[master["model"].eq("full")].iloc[0], {"role": "negative_graph"})
    add("Graph-NoPhys", True, False, True, "master_results.no_phys", master[master["model"].eq("no_phys")].iloc[0], {"role": "ablation"})
    add("Graph+Phys, GQS-feature-off", True, True, True, "master_results.no_gov_legacy", master[master["model"].eq("no_gov")].iloc[0], {"role": "legacy_confounded", "note": "old no_gov zeroed GQS covariate only; loss still linear-weighted"})
    add("Temporal+GQS-weight", False, False, True, "master_results.temporal_only", master[master["model"].eq("temporal_only")].iloc[0], {"role": "ablation"})
    add("historical_mean", False, False, False, "master_results.historical_mean", master[master["model"].eq("historical_mean")].iloc[0], {"role": "baseline"})
    add("xgboost", False, False, False, "master_results.xgboost", master[master["model"].eq("xgboost")].iloc[0], {"role": "baseline"})
    if not tempo.empty:
        add("Temporal", False, False, False, "ortho_temporal_test", tempo.iloc[0], {"role": "ablation"})
    table = pd.DataFrame(rows)
    table.to_csv(paths["tables"] / "orthogonal_ablation.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return table


def _ensemble_pred(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["county_fips", "year"], as_index=False)
        .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
    )


def write_bootstrap(paths):
    dl = pd.read_csv(paths["preds"] / "dl_preds_real.csv", dtype={"county_fips": str})
    ml = pd.read_csv(paths["preds"] / "ml_preds_real.csv", dtype={"county_fips": str})
    gqs = pd.read_csv(paths["preds"] / "gqs_sensitivity_preds.csv", dtype={"county_fips": str})
    core = _ensemble_pred(gqs[(gqs["gqs_strategy"].eq("unweighted")) & (gqs["split"].eq("test"))])
    graph = _ensemble_pred(dl[(dl["model"].eq("full")) & (dl["split"].eq("test"))])
    weighted = _ensemble_pred(dl[(dl["model"].eq("no_graph")) & (dl["split"].eq("test"))])
    temporal_gqs = _ensemble_pred(dl[(dl["model"].eq("temporal_only")) & (dl["split"].eq("test"))])
    if "split" not in ml.columns:
        ml["split"] = "test"
    hist = ml[ml["model"].eq("historical_mean")][["county_fips", "year", "y_true", "y_pred"]].copy()
    xgb = ml[ml["model"].eq("xgboost")][["county_fips", "year", "y_true", "y_pred"]].copy()

    tempo_path = paths["preds"] / "ortho_temporal_preds.csv"
    temporal = None
    if tempo_path.exists():
        temporal = _ensemble_pred(pd.read_csv(tempo_path, dtype={"county_fips": str}).query("split=='test'"))

    pairs = [
        ("Core", core, "historical_mean", hist),
        ("Core", core, "xgboost", xgb),
        ("Core", core, "Graph Extension", graph),
        ("Core", core, "Core+GQS-weight", weighted),
        ("Core", core, "Temporal+GQS-weight", temporal_gqs),
    ]
    if temporal is not None:
        pairs.append(("Core", core, "Temporal", temporal))

    rows = []
    for a_name, a, b_name, b in pairs:
        merged = a.merge(b, on=["county_fips", "year"], suffixes=("_a", "_b"))
        boot = paired_bootstrap_rmse(merged["y_true_a"], merged["y_pred_a"], merged["y_pred_b"], n_boot=2000)
        boot.update({"model_a": a_name, "model_b": b_name, "n": int(len(merged)), "protocol": "ensemble_then_paired_bootstrap"})
        rows.append(boot)
    table = pd.DataFrame(rows)
    table.to_csv(paths["tables"] / "bootstrap_core.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return table


def write_cutoff_provenance(paths):
    official = pd.read_csv(paths["tables"] / "master_results.csv")
    scan = pd.read_csv(paths["tables"] / "cutoff_common_counties.csv")
    gqs = pd.read_csv(paths["tables"] / "gqs_sensitivity.csv")
    core_w = official[official["model"].eq("no_graph")].iloc[0]
    core_u = gqs[gqs["gqs_strategy"].eq("unweighted")].iloc[0]
    scan08 = scan[scan["cutoff"].astype(str).eq("08-01")].iloc[0]
    rec = {
        "official_cube_core_weighted_rmse": float(core_w["rmse"]),
        "official_cube_core_unweighted_rmse": float(core_u["rmse"]),
        "cutoff_scan_0801_rmse": float(scan08["rmse"]),
        "cutoff_scan_ablation": "core (use_graph=False, use_aef=False, gqs_mode=linear)",
        "official_ablation_weighted": "no_graph (use_graph=False, gqs_mode=linear)",
        "official_ablation_unweighted": "no_graph + gqs_mode=none",
        "why_1252_ne_1309": (
            "Cutoff scan 08-01 was retrained after ingest_gee_exports wrote t-1 AEF columns "
            "and rebuilt county_year_cutoff_real.*; official Table 4 / GQS sensitivity used the "
            "pre-AEF-ingest 08-01 snapshot. Same n=463, same seeds, same model class, different cube snapshot. "
            "Do not write 1252 into Table 4. Cutoff conclusions use only within-scan relative differences."
        ),
    }
    (paths["tables"] / "cutoff_cube_provenance.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rec, indent=2, ensure_ascii=False), flush=True)
    return rec


def main() -> int:
    cfg = load_config("phase1_real")
    paths = ensure_dirs()
    samples = load_cube("real")
    graph = ensure_graph_from_samples(samples, cfg)
    seeds = list(cfg.train.seeds)
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only in {"temporal", "all"}:
        phase_temporal(cfg, samples, graph, paths, seeds)
    if only in {"loso", "all"}:
        phase_loso(cfg, samples, graph, paths, seeds)
    if only in {"tables", "temporal", "loso", "all"}:
        write_orthogonal_table(paths)
        write_bootstrap(paths)
        write_cutoff_provenance(paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
