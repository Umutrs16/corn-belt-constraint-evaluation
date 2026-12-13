"""Compute extra real-run tables from saved predictions + cube. No invented numbers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs
from src.evaluate import regression_metrics


def _fips(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "county_fips" in out.columns:
        out["county_fips"] = out["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    return out


def main() -> None:
    paths = ensure_dirs()
    cube = _fips(pd.read_parquet(paths["cube"] / "county_year_cutoff_real.parquet"))
    preds = _fips(pd.read_csv(paths["preds"] / "dl_preds_real.csv", dtype={"county_fips": str}))
    ml = _fips(pd.read_csv(paths["preds"] / "ml_preds_real.csv", dtype={"county_fips": str}))
    summary = pd.read_csv(paths["tables"] / "table3_main_real.csv")

    cube08 = cube[cube["cutoff"].astype(str).eq("08-01")].copy()
    full_test = preds[(preds["model"].eq("full")) & (preds["split"].eq("test"))].copy()
    # seed-averaged prediction on shared keys
    keys = ["county_fips", "year", "cutoff"]
    avg = full_test.groupby(keys, as_index=False).agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean"), log_var=("log_var", "mean"))
    avg = avg.merge(
        cube08[keys + ["gqs", "purity", "completeness", "area_agreement", "state_alpha", "yield_kg_ha"]].drop_duplicates(keys),
        on=keys,
        how="left",
    )
    avg["abs_err"] = (avg["y_pred"] - avg["y_true"]).abs()
    y_std = float(cube08.loc[cube08["temporal_split"].eq("train"), "yield_kg_ha"].std())

    # Table: model means
    test = summary[summary["split"].eq("test")]
    means = test.groupby("model", as_index=False)[["n", "r2", "rmse", "mae", "nrmse", "mape"]].mean()
    means.to_csv(paths["tables"] / "table3_test_mean_real.csv", index=False)

    # Governance
    gov = {
        "n_county_year_0801": int(len(cube08)),
        "gqs_q25": float(cube08["gqs"].quantile(0.25)),
        "gqs_q50": float(cube08["gqs"].quantile(0.50)),
        "gqs_q75": float(cube08["gqs"].quantile(0.75)),
        "gqs_mean": float(cube08["gqs"].mean()),
        "area_ratio_outlier_20pct": float((np.abs(np.log(np.clip(cube08["cdl_area_ha"] / cube08["harvested_ha"].clip(lower=1), 1e-6, 1e6))) > np.log(1.2)).mean()),
        "gqs_abserr_corr": float(avg["gqs"].corr(avg["abs_err"])),
    }
    avg["gqs_q"] = pd.qcut(avg["gqs"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    qrows = []
    for q, part in avg.groupby("gqs_q", observed=False):
        rec = {"gqs_quartile": str(q), **regression_metrics(part["y_true"], part["y_pred"])}
        rec["gqs_mean"] = float(part["gqs"].mean())
        qrows.append(rec)
    pd.DataFrame(qrows).to_csv(paths["tables"] / "gqs_quartile_error_real.csv", index=False)
    pd.DataFrame([gov]).to_csv(paths["tables"] / "governance_stats_real.csv", index=False)

    # Extreme climate on 08-01 test
    heat_cols = [c for c in cube08.columns if c.startswith("heatwave_days_")]
    et_cols = [c for c in cube08.columns if c.startswith("et_pet_")]
    cube08["heat_sum"] = cube08[heat_cols].sum(axis=1) if heat_cols else 0.0
    cube08["et_pet_mean"] = cube08[et_cols].mean(axis=1) if et_cols else np.nan
    test_cube = cube08[cube08["temporal_split"].eq("test")]
    heat_thr = float(np.nanpercentile(cube08["heat_sum"], 75))
    et_thr = float(np.nanpercentile(cube08["et_pet_mean"], 25))
    tagged = avg.merge(test_cube[keys + ["heat_sum", "et_pet_mean"]], on=keys, how="left")
    tagged["extreme_heat"] = tagged["heat_sum"] >= heat_thr
    tagged["low_et"] = tagged["et_pet_mean"] <= et_thr
    ext_rows = []
    for name, mask in [
        ("all_test", np.ones(len(tagged), dtype=bool)),
        ("extreme_heat", tagged["extreme_heat"].fillna(False)),
        ("not_extreme_heat", ~tagged["extreme_heat"].fillna(False)),
        ("low_et_pet", tagged["low_et"].fillna(False)),
        ("not_low_et_pet", ~tagged["low_et"].fillna(False)),
    ]:
        part = tagged[mask]
        rec = {"subset": name, "heat_thr": heat_thr, "et_thr": et_thr, **regression_metrics(part["y_true"], part["y_pred"])}
        ext_rows.append(rec)
    # no_phys on same keys, seed-averaged
    nophys = (
        preds[(preds["model"].eq("no_phys")) & (preds["split"].eq("test"))]
        .groupby(keys, as_index=False)
        .agg(y_pred_nophys=("y_pred", "mean"))
    )
    merged = tagged.merge(nophys, on=keys, how="inner")
    for name, mask in [("extreme_heat", merged["extreme_heat"].fillna(False)), ("not_extreme_heat", ~merged["extreme_heat"].fillna(False))]:
        part = merged[mask]
        ext_rows.append({"subset": f"no_phys_{name}", **regression_metrics(part["y_true"], part["y_pred_nophys"])})
        ext_rows.append({"subset": f"full_{name}", **regression_metrics(part["y_true"], part["y_pred"])})
    pd.DataFrame(ext_rows).to_csv(paths["tables"] / "extreme_subset_real.csv", index=False)

    # Uncertainty: log_var was trained on standardized residuals
    z = float(norm.ppf(0.5 + 0.90 / 2.0))
    sigma = np.exp(0.5 * avg["log_var"].to_numpy()) * y_std
    lo, hi = avg["y_pred"] - z * sigma, avg["y_pred"] + z * sigma
    cover = float(np.mean((avg["y_true"] >= lo) & (avg["y_true"] <= hi)))
    unc = {
        "y_std_train": y_std,
        "coverage_90_scaled": cover,
        "mean_width_scaled": float(np.mean(hi - lo)),
        "err_sigma_corr_scaled": float(np.corrcoef(avg["abs_err"], sigma)[0, 1]),
        "gqs_sigma_corr": float(np.corrcoef(avg["gqs"], sigma)[0, 1]),
    }
    pd.DataFrame([unc]).to_csv(paths["tables"] / "uncertainty_scaled_real.csv", index=False)

    # State-wise full test
    state_rows = []
    for st, part in avg.groupby("state_alpha"):
        rec = {"state": st, **regression_metrics(part["y_true"], part["y_pred"])}
        state_rows.append(rec)
    pd.DataFrame(state_rows).to_csv(paths["tables"] / "metrics_by_state_real.csv", index=False)

    print("Wrote extra tables.")
    print("test means:\n", means.to_string(index=False))
    print("governance", gov)
    print("uncertainty_scaled", unc)


if __name__ == "__main__":
    main()
