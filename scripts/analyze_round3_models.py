"""Intervals for the round-3 models that have already been trained.

Does not read the QC-cross predictions. Those are scored after that export finishes.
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
from scripts.analyze_round3_stats import joint_effects  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

OUT = ROOT / "results" / "round3"
PRED = OUT / "preds"


def _rmse_table(path: Path, group=("model",)) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"county_fips": str})
    df = df[df["split"].eq("test")] if "split" in df.columns else df
    rows = []
    for keys, part in df.groupby(list(group)):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rmses = []
        for _, sp in part.groupby("seed"):
            err = sp["y_true"] - sp["y_pred"]
            rmses.append(float(np.sqrt(np.mean(np.square(err)))))
        rec = {name: value for name, value in zip(group, keys)}
        rec.update({
            "n": int(part.drop_duplicates(["county_fips", "year"]).shape[0]),
            "rmse": float(np.mean(rmses)),
            "rmse_sd": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
            "seeds": len(rmses),
            "rmse_seeds": " ".join(f"{v:.1f}" for v in rmses),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def _factor_file(path: Path, cube: pd.DataFrame, carbon: str = "gpp") -> pd.DataFrame:
    pred = pd.read_csv(path, dtype={"county_fips": str})
    pred = pred[pred["split"].eq("test")].copy()
    pred["carbon"] = carbon
    renamed, order, county_blocks, spatial = _order_and_blocks(pred, cube)
    se = {}
    for bits in ("00", "10", "01", "11"):
        se[bits] = se_matrix(renamed, f"fx_{carbon}_{bits}", order)
    rows = []
    n_counties = len({k.split("_")[0] for k in order})
    schemes = [("county", county_blocks)]
    if n_counties >= 40:
        schemes.append(("spatial", spatial))
    for scheme, blocks in schemes:
        for row in joint_effects(se, blocks):
            rows.append({"file": path.name, "carbon": carbon, "scheme": scheme, **row})
    return pd.DataFrame(rows)


def _residual_vs_trend() -> pd.DataFrame:
    from scripts.analyze_review_revision import boot_diff

    pred = pd.read_csv(PRED / "trend_residual.csv", dtype={"county_fips": str})
    pred = pred[pred["split"].eq("test")].copy()
    pred["county_fips"] = pred["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    pred["year"] = pred["year"].astype(int)
    cube = load_cube("rev_confirm")
    renamed, order, county_blocks, spatial = _order_and_blocks(pred, cube)
    src = pred[pred["model"].eq("fx_gpp_00") & pred["seed"].eq(42)].copy()
    src["key"] = src["county_fips"] + "_" + src["year"].astype(str)
    src = src.drop_duplicates("key").set_index("key").reindex(order)
    if src["pred_shrink"].isna().any():
        raise SystemExit("trend column missing on residual keys")
    trend_sq = ((src["y_true"] - src["pred_shrink"]) ** 2).to_numpy(float)
    point = float(np.sqrt(np.mean(trend_sq)))
    print(f"residual trend RMSE {point:.1f} n={len(order)}")
    rows = []
    for model in sorted(pred["model"].unique()):
        se_m = se_matrix(renamed, model, order)
        base = np.repeat(trend_sq.reshape(-1, 1), se_m.shape[1], axis=1)
        for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
            rec = boot_diff(se_m, base, blocks)
            rec.update({"model": model, "scheme": scheme, "contrast": "model_minus_trend", "trend_rmse": point})
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> int:
    tables = []
    for name in ("stability10_aug.csv", "ohio_gpp_factor.csv", "c61_gf.csv", "c61_nrt.csv", "trend_residual.csv"):
        tab = _rmse_table(PRED / name)
        tab["file"] = name
        tables.append(tab)
        print(name)
        print(tab.round(1).to_string(index=False))
    pd.concat(tables, ignore_index=True).to_csv(OUT / "round3_rmse.csv", index=False)
    cube = load_cube("rev_confirm")
    ohio = load_cube("ohio_ext")
    effects = [
        _factor_file(PRED / "stability10_aug.csv", cube, "gpp"),
        _factor_file(PRED / "stability10_aug.csv", cube, "apar"),
        _factor_file(PRED / "ohio_gpp_factor.csv", ohio, "gpp"),
        _factor_file(PRED / "c61_gf.csv", cube, "gpp"),
        _factor_file(PRED / "c61_nrt.csv", cube, "gpp"),
    ]
    eff = pd.concat(effects, ignore_index=True)
    eff.to_csv(OUT / "round3_effects.csv", index=False)
    keep = eff[eff["contrast"].isin(["simple_T", "simple_W", "marginal_T", "marginal_W", "interaction"]) & eff["scheme"].isin(["spatial", "county"])]
    print(keep[["file", "carbon", "scheme", "contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))
    vs = _residual_vs_trend()
    vs.to_csv(OUT / "residual_vs_trend.csv", index=False)
    print(vs.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
