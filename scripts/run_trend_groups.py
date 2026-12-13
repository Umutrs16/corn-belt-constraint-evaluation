"""Fixed XGBoost on the yield anomaly, split into weather and remote sensing.

B0 is the shrinkage trend already stored with the rows. B1 adds weather and
static soil. B2 adds satellite inputs and static soil. B3 adds both. Static
soil is in every fitted model. Does not overwrite trend_residual.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_factor_tw import _order_and_blocks  # noqa: E402
from scripts.analyze_review_revision import se_matrix  # noqa: E402
from scripts.analyze_round3_stats import _draws, _pack, _rmse  # noqa: E402
from scripts.revlib import base_cfg, make_datasets  # noqa: E402
from scripts.run_round3_models import PRED, XGB_FIXED, _append, _aug, _have, _trend_map, _xgb  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.models.baselines import _flat_matrix  # noqa: E402

OUT = ROOT / "results" / "round3"
PATH = PRED / "trend_groups.csv"
WEATHER = {"gdd", "precip", "tmean", "tmax", "vpd", "srad", "sm_0_7", "sm_0_28", "heatwave_days", "dry_days"}
REMOTE = {
    "ndvi_median", "evi_median", "ndre_median", "gndvi_median", "lswi_median", "nirv_median",
    "s2_coverage", "lai", "fpar", "gpp", "et", "pet", "et_pet",
}
STATIC = {"soc_5", "ph_15", "clay_15", "sand_15", "bd_15"}


def _keep(names: list[str], groups: set[str]) -> np.ndarray:
    idx = []
    for i, name in enumerate(names):
        stem = name.rsplit("_t", 1)[0] if "_t" in name else name
        if stem in groups or name in groups:
            idx.append(i)
    return np.array(idx, dtype=int)


def _prepare():
    cfg = base_cfg()
    cube = _aug("rev_confirm")
    year = cube["year"].astype(int)
    cube["temporal_split"] = "other"
    cube.loc[year.between(2017, 2021), "temporal_split"] = "train"
    cube.loc[year.eq(2022), "temporal_split"] = "val"
    cube.loc[year.isin([2023, 2024, 2025]), "temporal_split"] = "test"
    cube = cube[cube["temporal_split"].ne("other")].copy()
    trend = _trend_map(cube[["county_fips", "year", "state_alpha"]].drop_duplicates())
    cube = cube.merge(trend, on=["county_fips", "year"], how="left")
    cube = cube[np.isfinite(cube["pred_shrink"])].copy()
    cube["yield_kg_ha_obs"] = cube["yield_kg_ha"]
    cube["yield_kg_ha"] = cube["yield_kg_ha"] - cube["pred_shrink"]
    tr, _, te = make_datasets(cube, cfg, "08-01")
    return tr, te


def main() -> int:
    tr, te = _prepare()
    xtr, ytr, names = _flat_matrix(tr.samples, tr.cfg)
    xte, _, _ = _flat_matrix(te.samples, te.cfg)
    masks = {
        "trend_weather": _keep(names, WEATHER | STATIC),
        "trend_remote": _keep(names, REMOTE | STATIC),
        "trend_all": _keep(names, WEATHER | REMOTE | STATIC),
    }
    for label, idx in masks.items():
        print(label, "columns", len(idx), flush=True)
        if len(idx) < 5:
            raise SystemExit(f"{label} has too few columns")
    rows = []
    for label, idx in masks.items():
        for seed in (42, 43, 44):
            if _have(PATH, label, seed):
                print("skip", label, seed, flush=True)
                continue
            model = _xgb(XGB_FIXED, seed).fit(xtr[:, idx], ytr)
            part = te.samples[["county_fips", "year", "cutoff", "state_alpha", "pred_shrink", "yield_kg_ha_obs"]].copy()
            part["y_pred"] = model.predict(xte[:, idx]) + part["pred_shrink"].to_numpy(float)
            part["y_true"] = part["yield_kg_ha_obs"]
            part["model"] = label
            part["seed"] = seed
            part["split"] = "test"
            rows.append(part)
            err = part["y_true"] - part["y_pred"]
            print(f"{label} seed={seed} rmse={float(np.sqrt(np.mean(err ** 2))):.1f}", flush=True)
    if rows:
        _append(PATH, pd.concat(rows, ignore_index=True))
    _score()
    return 0


def _score() -> None:
    pred = pd.read_csv(PATH, dtype={"county_fips": str})
    cube = load_cube("rev_confirm")
    renamed, order, _, spatial = _order_and_blocks(pred, cube)
    se = {model: se_matrix(renamed, model, order) for model in ("trend_weather", "trend_remote", "trend_all")}
    trend = pred.drop_duplicates(["county_fips", "year"]).copy()
    trend["key"] = trend["county_fips"].astype(str) + "_" + trend["year"].astype(str)
    trend = trend.drop_duplicates("key").set_index("key").reindex(order)
    trend_se = np.square(trend["pred_shrink"].to_numpy(float) - trend["y_true"].to_numpy(float))[:, None]
    rng = np.random.default_rng(42)
    n = trend_se.shape[0]
    draws, nb = _draws(n, spatial, rng)
    point_models = {k: _rmse(v, np.arange(n)) for k, v in se.items()}
    point_trend = _rmse(trend_se, np.arange(n))
    point = {
        "weather_minus_trend": point_models["trend_weather"] - point_trend,
        "remote_minus_trend": point_models["trend_remote"] - point_trend,
        "all_minus_trend": point_models["trend_all"] - point_trend,
        "rs_given_weather": point_models["trend_all"] - point_models["trend_weather"],
        "weather_given_rs": point_models["trend_all"] - point_models["trend_remote"],
    }
    boot_rows = {k: [] for k in point}
    for idx in draws:
        e = {k: _rmse(v, idx) for k, v in se.items()}
        t = _rmse(trend_se, idx)
        boot_rows["weather_minus_trend"].append(e["trend_weather"] - t)
        boot_rows["remote_minus_trend"].append(e["trend_remote"] - t)
        boot_rows["all_minus_trend"].append(e["trend_all"] - t)
        boot_rows["rs_given_weather"].append(e["trend_all"] - e["trend_weather"])
        boot_rows["weather_given_rs"].append(e["trend_all"] - e["trend_remote"])
    out_rows = []
    for name, value in point.items():
        out_rows.append({"contrast": name, "scheme": "spatial", **_pack(value, np.asarray(boot_rows[name]), n, nb)})
    extra = []
    for model, part in pred.groupby("model"):
        biases, rs, skills = [], [], []
        for _, sp in part.groupby("seed"):
            err = sp["y_pred"] - sp["y_true"]
            biases.append(float(err.mean()))
            rs.append(float(np.corrcoef(sp["y_pred"] - sp["pred_shrink"], sp["y_true"] - sp["pred_shrink"])[0, 1]))
            skills.append(float(1 - np.mean(np.square(err)) / np.mean(np.square(sp["pred_shrink"] - sp["y_true"]))))
        extra.append({
            "model": model,
            "rmse": point_models[model],
            "bias": float(np.mean(biases)),
            "anomaly_r": float(np.mean(rs)),
            "skill_vs_trend": float(np.mean(skills)),
        })
    pd.DataFrame(out_rows).to_csv(OUT / "trend_groups.csv", index=False)
    pd.DataFrame(extra).to_csv(OUT / "trend_groups_scores.csv", index=False)
    print(pd.DataFrame(out_rows)[["contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))
    print(pd.DataFrame(extra).round(3).to_string(index=False))
    print("trend", round(point_trend, 1))


if __name__ == "__main__":
    raise SystemExit(main())
