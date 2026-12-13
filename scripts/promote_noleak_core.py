"""Promote leakage-clean core_unweighted 08-01 to official Core.

Official 1287 (gqs_sensitivity unweighted) used ablation=no_graph + gqs_mode=none:
sample weights were uniform, but sample-specific GQS was still concatenated
into residual/uncertainty heads. GQS embeds A_i = f(same-year NASS harvested area).

cutoff_unweighted 08-01 already trained ablation=core_unweighted (use_gqs=False),
which replaces GQS with ones. That run is the leakage-clean official Core.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_dirs
from src.evaluate import conformal_calibrate, interval_metrics, regression_metrics
from scripts.build_final_master import KEYS, _fips, bootstrap_mean_of_seeds, mean_of_seed_rmse


def _mean_table(pred: pd.DataFrame) -> dict:
    rows = [regression_metrics(g["y_true"], g["y_pred"]) for _, g in pred.groupby("seed")]
    out = {"n": int(rows[0]["n"]), "protocol": "mean_of_per_seed_metrics"}
    for k in ["r2", "rmse", "mae", "nrmse", "mape"]:
        out[k] = float(np.mean([r[k] for r in rows]))
        out[f"{k}_sd"] = float(np.std([r[k] for r in rows]))
    return out


def main() -> None:
    paths = ensure_dirs()
    cut = _fips(pd.read_csv(paths["preds"] / "cutoff_unweighted_core_preds.csv", dtype={"county_fips": str}))
    core = cut[(cut["cutoff"].astype(str).eq("08-01")) & (cut["split"].eq("test"))].copy()
    val = cut[(cut["cutoff"].astype(str).eq("08-01")) & (cut["split"].eq("val"))].copy()
    assert core["county_fips"].nunique() == 463
    assert set(core["seed"].unique()) == {42, 43, 44}

    official = _mean_table(core)
    official.update({"model": "AgriGov-PINN-Core", "role": "official_main_noleak", "source": "cutoff_unweighted_core_preds.csv:08-01"})
    pd.DataFrame([official]).to_csv(paths["tables"] / "official_core_noleak.csv", index=False)

    # state
    state_rows = []
    for state, part in core.groupby("state_alpha"):
        rec = {"state": state, "n": int(part["county_fips"].nunique())}
        rec.update(_mean_table(part))
        state_rows.append(rec)
    pd.DataFrame(state_rows).to_csv(paths["tables"] / "core_state_test.csv", index=False)

    # extremes
    heat_cols = [c for c in core.columns if c.startswith("heatwave_days_")]
    et_cols = [c for c in core.columns if c.startswith("et_pet_")]
    core["heat_sum"] = core[heat_cols].sum(axis=1)
    core["et_pet_mean"] = core[et_cols].mean(axis=1)
    one = core.drop_duplicates(KEYS)
    heat_thr = float(np.nanpercentile(one["heat_sum"], 75))
    et_thr = float(np.nanpercentile(one["et_pet_mean"], 25))
    ext_rows = []
    for name, fn in [
        ("all_test", lambda d: np.ones(len(d), dtype=bool)),
        ("extreme_heat", lambda d: d["heat_sum"] >= heat_thr),
        ("not_extreme_heat", lambda d: d["heat_sum"] < heat_thr),
        ("low_et_pet", lambda d: d["et_pet_mean"] <= et_thr),
        ("not_low_et_pet", lambda d: d["et_pet_mean"] > et_thr),
    ]:
        seed_rows = []
        n_c = None
        for _, sp in core.groupby("seed"):
            part = sp[fn(sp)]
            n_c = int(part["county_fips"].nunique())
            seed_rows.append(regression_metrics(part["y_true"], part["y_pred"]))
        rec = {"subset": name, "model": "core_noleak", "n": n_c, "heat_thr": heat_thr, "et_thr": et_thr, "protocol": "mean_of_per_seed_metrics"}
        for k in ["r2", "rmse", "mae"]:
            rec[k] = float(np.mean([r[k] for r in seed_rows]))
        ext_rows.append(rec)
    pd.DataFrame(ext_rows).to_csv(paths["tables"] / "extreme_subset_core.csv", index=False)

    y_std = float(np.std(val["y_true"]))
    z = float(norm.ppf(0.5 + 0.90 / 2.0))
    unc_rows, conf_rows = [], []
    for seed, sp in core.groupby("seed"):
        sigma = np.exp(0.5 * sp["log_var"].to_numpy()) * y_std
        lo, hi = sp["y_pred"].to_numpy() - z * sigma, sp["y_pred"].to_numpy() + z * sigma
        cover = float(np.mean((sp["y_true"] >= lo) & (sp["y_true"] <= hi)))
        err = np.abs(sp["y_true"] - sp["y_pred"])
        unc_rows.append(
            {
                "seed": int(seed),
                "coverage_90": cover,
                "mean_width": float((hi - lo).mean()),
                "err_sigma_corr": float(np.corrcoef(err, sigma)[0, 1]),
                "gqs_sigma_corr": float(np.corrcoef(sp["gqs"], sigma)[0, 1]),
            }
        )
        v = val[val["seed"].eq(seed)]
        q = conformal_calibrate(v["y_true"].to_numpy(), v["y_pred"].to_numpy(), v["log_var"].to_numpy(), y_std)
        raw = interval_metrics(sp["y_true"].to_numpy(), sp["y_pred"].to_numpy(), sp["log_var"].to_numpy(), y_std, q=1.0)
        conf = interval_metrics(sp["y_true"].to_numpy(), sp["y_pred"].to_numpy(), sp["log_var"].to_numpy(), y_std, q=q)
        raw.update({"method": "raw_heteroscedastic", "seed": int(seed)})
        conf.update({"method": "conformalized", "seed": int(seed), "q": q})
        conf_rows.extend([raw, conf])
    unc = pd.DataFrame(unc_rows)
    unc_mean = {k: float(unc[k].mean()) for k in ["coverage_90", "mean_width", "err_sigma_corr", "gqs_sigma_corr"]}
    unc_mean.update({"protocol": "mean_of_per_seed_metrics", "model": "core_noleak"})
    pd.DataFrame([unc_mean]).to_csv(paths["tables"] / "uncertainty_core.csv", index=False)
    conf_df = pd.DataFrame(conf_rows)
    conf_sum = []
    for method, part in conf_df.groupby("method"):
        rec = {"method": method, "model": "core_noleak", "protocol": "mean_of_per_seed_metrics"}
        for k in ["coverage", "mean_width", "coverage_gap", "interval_score"]:
            rec[k] = float(part[k].mean())
        if "q" in part.columns:
            rec["q"] = float(part["q"].mean())
        conf_sum.append(rec)
    pd.DataFrame(conf_sum).to_csv(paths["tables"] / "conformal_core.csv", index=False)

    dl = _fips(pd.read_csv(paths["preds"] / "dl_preds_real.csv", dtype={"county_fips": str}))
    ml = _fips(pd.read_csv(paths["preds"] / "ml_preds_real.csv", dtype={"county_fips": str}))
    if "split" not in ml.columns:
        ml["split"] = "test"
    tempo = _fips(pd.read_csv(paths["preds"] / "ortho_temporal_preds.csv", dtype={"county_fips": str}))
    gqs = _fips(pd.read_csv(paths["preds"] / "gqs_sensitivity_preds.csv", dtype={"county_fips": str}))
    others = {
        "legacy_gqs_covariate_core": gqs[(gqs["gqs_strategy"].eq("unweighted")) & (gqs["split"].eq("test"))],
        "historical_mean": ml[(ml["model"].eq("historical_mean")) & (ml["split"].eq("test"))],
        "xgboost": ml[(ml["model"].eq("xgboost")) & (ml["split"].eq("test"))],
        "Core+GQS-weight": dl[(dl["model"].eq("no_graph")) & (dl["split"].eq("test"))],
        "Graph Extension": dl[(dl["model"].eq("full")) & (dl["split"].eq("test"))],
        "Temporal": tempo[tempo["split"].eq("test")],
    }
    boot_rows = []
    for name, other in others.items():
        rec = bootstrap_mean_of_seeds(core, other)
        rec.update(
            {
                "model_a": "Core_noleak",
                "model_b": name,
                "point_delta_main_protocol": mean_of_seed_rmse(core) - (
                    mean_of_seed_rmse(other) if "seed" in other.columns and other["seed"].nunique() > 1 else regression_metrics(other.drop_duplicates("county_fips")["y_true"], other.drop_duplicates("county_fips")["y_pred"])["rmse"]
                ),
            }
        )
        boot_rows.append(rec)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(paths["tables"] / "bootstrap_core.csv", index=False)

    audit = {
        "verdict": "situation_B_then_fixed",
        "legacy_official": {
            "rmse": 1287.22,
            "r2": 0.647644,
            "source": "gqs_sensitivity unweighted + ablation=no_graph",
            "sample_weights": "uniform (gqs_mode=none)",
            "gqs_covariate": "sample-specific GQS still concatenated in residual/unc heads",
            "why_leak": "GQS=(P C A)^{1/3} and A uses same-year NASS harvested area",
        },
        "noleak_official": {
            "rmse": official["rmse"],
            "r2": official["r2"],
            "mae": official["mae"],
            "source": "cutoff_unweighted_core_preds.csv 08-01, ablation=core_unweighted",
            "sample_weights": "uniform",
            "gqs_covariate": "replaced with ones; P/C/A/CDL area/NASS area not in static tensor",
            "static_input": ["soc_5", "ph_15", "clay_15", "sand_15", "bd_15"],
            "xgboost_input": "same temporal flatten + soil static; no GQS/P/C/A",
        },
        "cdl_l2": {
            "2022_cdl_publication_date": "2023-01-30",
            "source": "https://www.nass.usda.gov/Research_and_Science/Cropland/metadata/metadata_ia22.htm",
            "role": "ex-post crop mask for spatial aggregation; L2 availability leakage",
        },
    }
    (paths["tables"] / "core_input_leakage_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(official, indent=2))
    print(pd.DataFrame(state_rows).to_string(index=False))
    print(pd.DataFrame(ext_rows).to_string(index=False))
    print(unc_mean)
    print(pd.DataFrame(conf_sum).to_string(index=False))
    print(boot[["model_b", "point_delta_main_protocol", "rmse_diff_ci025", "rmse_diff_ci975", "p_rmse_a_better"]].to_string(index=False))


if __name__ == "__main__":
    main()
