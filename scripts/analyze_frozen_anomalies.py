"""Extra scores on the archived frozen predictions. Does not retrain anything.

Anomaly correlation uses one reference for both the observation and the
prediction: the county mean yield in the training years, with the global
training mean where a county has no training yield. RMSE of those anomalies
equals the yield RMSE, so it is not reported as a separate skill measure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_review_revision import _split  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.models.baselines import historical_mean  # noqa: E402

OUT = ROOT / "results" / "factor_tw"
OUT.mkdir(parents=True, exist_ok=True)
PRED = ROOT / "results" / "review_rev" / "preds" / "confirm_rev_confirm.csv"


def _metrics(part: pd.DataFrame, ref: np.ndarray) -> dict:
    err = part["y_pred"].to_numpy(float) - part["y_true"].to_numpy(float)
    yt = part["y_true"].to_numpy(float) - ref
    yp = part["y_pred"].to_numpy(float) - ref
    if np.std(yt) < 1e-8 or np.std(yp) < 1e-8:
        corr = float("nan")
    else:
        corr = float(np.corrcoef(yt, yp)[0, 1])
    return {
        "n": int(len(part)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "anomaly_r": corr,
        "mse": float(np.mean(err**2)),
    }


def main() -> int:
    pred = pd.read_csv(PRED, dtype={"county_fips": str})
    pred = pred[pred["split"].eq("test")].copy()
    cube = _split(load_cube("rev_confirm"), [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
    rows = []
    for cutoff in ("08-01", "07-01"):
        base = cube[cube["cutoff"].astype(str).eq(cutoff)]
        train = base[base["temporal_split"].eq("train")][["county_fips", "yield_kg_ha"]]
        for model, mp in pred[pred["cutoff"].eq(cutoff)].groupby("model"):
            seed_rows = []
            for seed, sp in mp.groupby("seed"):
                ref = historical_mean(train, sp)
                seed_rows.append(_metrics(sp, ref))
            hist = mp[mp["seed"].eq(mp["seed"].min())]
            href = historical_mean(train, hist)
            hist_mse = float(np.mean((hist["y_true"].to_numpy(float) - href) ** 2))
            rec = {"cutoff": cutoff, "model": model, "n": seed_rows[0]["n"], "n_seeds": len(seed_rows)}
            for key in ("rmse", "mae", "bias", "anomaly_r", "mse"):
                vals = [r[key] for r in seed_rows]
                rec[key] = float(np.nanmean(vals))
                rec[f"{key}_sd"] = float(np.nanstd(vals))
            rec["hist_mse"] = hist_mse
            rec["skill"] = float(1.0 - rec["mse"] / hist_mse) if hist_mse > 0 else float("nan")
            rows.append(rec)
    tab = pd.DataFrame(rows).sort_values(["cutoff", "rmse"])
    tab.to_csv(OUT / "frozen_anomaly_metrics.csv", index=False)
    print(tab.to_string(index=False))

    # Descriptive association: frozen August error by CDL corn-area fraction.
    # Predictors stay county means. This is not a maize-masked re-extraction.
    pur = cube[cube["cutoff"].astype(str).eq("08-01")][
        ["county_fips", "year", "purity", "cdl_area_ha", "harvested_ha"]
    ].drop_duplicates(["county_fips", "year"])
    aug = pred[pred["cutoff"].eq("08-01")].merge(pur, on=["county_fips", "year"], how="left")
    aug["purity_bin"] = pd.qcut(aug["purity"], 3, labels=["low", "mid", "high"])
    strat_rows = []
    for (model, seed, bin_name), sp in aug.groupby(["model", "seed", "purity_bin"], observed=True):
        err = sp["y_pred"].to_numpy(float) - sp["y_true"].to_numpy(float)
        strat_rows.append({
            "model": model,
            "seed": int(seed),
            "purity_bin": str(bin_name),
            "n": int(len(sp)),
            "purity_min": float(sp["purity"].min()),
            "purity_max": float(sp["purity"].max()),
            "rmse": float(np.sqrt(np.mean(err**2))),
        })
    strat = pd.DataFrame(strat_rows)
    summary = strat.groupby(["model", "purity_bin"], observed=True).agg(
        n=("n", "mean"), purity_min=("purity_min", "mean"), purity_max=("purity_max", "mean"),
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
    ).reset_index()
    summary.to_csv(OUT / "frozen_purity_tertiles.csv", index=False)
    print(summary.to_string(index=False))
    (OUT / "anomaly_note.json").write_text(json.dumps({
        "source": str(PRED),
        "reference": "county training-year mean, global training mean if the county is unseen",
        "bias": "prediction minus observed yield",
        "skill": "1 - mean_seed(MSE) / MSE of the historical-mean baseline",
        "purity": "CDL corn area divided by county area; predictors were not re-extracted under a corn mask",
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
