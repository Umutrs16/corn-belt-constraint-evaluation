"""Statistics that do not need new imagery.

Writes results/round3/ and does not overwrite factor_tw, review_rev, or round2.
Point estimates average per-seed RMSE. One seed-42 stream of 2,000 draws
produces the simple effects, the marginal main effects and the interaction
together. Holm adjusted p-values are a sensitivity, not a replacement of the
uncorrected intervals.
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
from src.data.cube import load_cube  # noqa: E402

OUT = ROOT / "results" / "round3"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000


def _draws(n: int, blocks, rng: np.random.Generator):
    if blocks is None:
        return [rng.integers(0, n, n) for _ in range(N_BOOT)], n
    blocks = np.asarray(blocks)
    ub = np.unique(blocks)
    members = {k: np.where(blocks == k)[0] for k in ub}
    draws = [np.concatenate([members[k] for k in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(N_BOOT)]
    return draws, len(ub)


def _rmse(mat: np.ndarray, idx: np.ndarray) -> float:
    return float(np.sqrt(mat[idx].mean(axis=0)).mean())


def _pack(point: float, diffs: np.ndarray, n: int, nb: int) -> dict:
    p = float(2 * min(np.mean(diffs < 0), np.mean(diffs > 0)))
    return {
        "diff": point,
        "ci025": float(np.quantile(diffs, 0.025)),
        "ci975": float(np.quantile(diffs, 0.975)),
        "share_boot_lt0": float(np.mean(diffs < 0)),
        "p_twosided": min(p, 1.0),
        "n": int(n),
        "n_blocks": int(nb),
    }


def joint_effects(se: dict, blocks) -> list[dict]:
    rng = np.random.default_rng(42)
    n = se["00"].shape[0]
    draws, nb = _draws(n, blocks, rng)
    names = ("simple_T", "simple_W", "marginal_T", "marginal_W", "interaction")

    def stats(idx):
        e = {k: _rmse(se[k], idx) for k in ("00", "10", "01", "11")}
        return {
            "simple_T": e["10"] - e["00"],
            "simple_W": e["01"] - e["00"],
            "marginal_T": ((e["10"] - e["00"]) + (e["11"] - e["01"])) / 2,
            "marginal_W": ((e["01"] - e["00"]) + (e["11"] - e["10"])) / 2,
            "interaction": e["11"] - e["10"] - e["01"] + e["00"],
            "rmse_00": e["00"],
            "rmse_10": e["10"],
            "rmse_01": e["01"],
            "rmse_11": e["11"],
        }

    point = stats(np.arange(n))
    boot = [stats(i) for i in draws]
    rows = []
    for name in names:
        diffs = np.array([b[name] for b in boot])
        row = {"contrast": name, **_pack(point[name], diffs, n, nb)}
        rows.append(row)
    for bits in ("00", "10", "01", "11"):
        rows.append({"contrast": f"rmse_{bits}", "diff": point[f"rmse_{bits}"], "n": n, "n_blocks": nb})
    return rows


def holm(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * float(p[i]))
        adj[i] = min(running, 1.0)
    return adj


def factorial() -> None:
    pred = pd.read_csv(ROOT / "results" / "factor_tw" / "preds" / "ext_frozen.csv", dtype={"county_fips": str})
    cube = load_cube("rev_confirm")
    rows = []
    test = pred[pred["split"].eq("test")].copy()
    for cutoff in ("08-01", "07-01"):
        for carbon in ("gpp", "apar"):
            part = test[(test["cutoff"].eq(cutoff)) & (test["carbon"].eq(carbon))]
            renamed, order, county_blocks, spatial = _order_and_blocks(part, cube)
            se = {bits: se_matrix(renamed, f"fx_{carbon}_{bits}", order) for bits in ("00", "10", "01", "11")}
            for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                for row in joint_effects(se, blocks):
                    rows.append({"scope": "pooled", "year": "2023-2025", "cutoff": cutoff, "carbon": carbon, "scheme": scheme, **row})
            aug = part[part["year"].isin([2023, 2024, 2025])]
            for year, ypart in aug.groupby("year"):
                renamed_y, order_y, county_y, spatial_y = _order_and_blocks(ypart, cube)
                se_y = {bits: se_matrix(renamed_y, f"fx_{carbon}_{bits}", order_y) for bits in ("00", "10", "01", "11")}
                n_counties = order_y.str.split("_").str[0].nunique()
                schemes = [("county", county_y)]
                if n_counties >= 40:
                    schemes.append(("spatial", spatial_y))
                for scheme, blocks in schemes:
                    for row in joint_effects(se_y, blocks):
                        rows.append({"scope": "year", "year": int(year), "cutoff": cutoff, "carbon": carbon, "scheme": scheme, **row})
    out = pd.DataFrame(rows)
    family = out[
        (out["scope"].eq("pooled"))
        & (out["cutoff"].eq("08-01"))
        & (out["scheme"].eq("spatial"))
        & (out["contrast"].isin(["simple_T", "simple_W", "marginal_T", "marginal_W", "interaction"]))
    ].copy()
    family["holm_p"] = holm(family["p_twosided"].to_numpy())
    family["family"] = "August pooled spatial effects, both carbon proxies, 10 tests"
    out.to_csv(OUT / "factorial_effects.csv", index=False)
    family.to_csv(OUT / "holm_sensitivity.csv", index=False)
    print("factorial rows", len(out))


def common_trend() -> None:
    trend = pd.read_csv(ROOT / "results" / "round2" / "trend_predictions.csv", dtype={"county_fips": str})
    frozen = pd.read_csv(ROOT / "results" / "review_rev" / "preds" / "confirm_rev_confirm.csv", dtype={"county_fips": str})
    frozen = frozen[(frozen["split"].eq("test")) & (frozen["cutoff"].eq("08-01"))].copy()
    frozen["key"] = frozen["county_fips"] + "_" + frozen["year"].astype(str)
    trend["key"] = trend["county_fips"].astype(str) + "_" + trend["year"].astype(str)
    keep = set(trend.loc[np.isfinite(trend["pred_shrink"]), "key"])
    common = frozen[frozen["key"].isin(keep)]
    rows = []
    y = trend.set_index("key")["pred_shrink"]
    obs = trend.set_index("key")["y_true"]
    sub = obs.loc[obs.index.isin(keep)]
    pred = y.loc[sub.index]
    rows.append({"model": "shrinkage_trend", "n": int(len(sub)), "rmse": float(np.sqrt(np.mean((pred - sub) ** 2)))})
    for model, part in common.groupby("model"):
        rmses = []
        for _, sp in part.groupby("seed"):
            s = sp.drop_duplicates("key").set_index("key").reindex(sub.index)
            err = s["y_pred"] - s["y_true"]
            if err.isna().any():
                continue
            rmses.append(float(np.sqrt(np.mean(err ** 2))))
        if rmses:
            rows.append({"model": model, "n": int(len(sub)), "rmse_mean_of_seeds": float(np.mean(rmses)), "seeds": len(rmses)})
    # skill on the common keys, mean across seeds of 1 - mse/mse_trend
    trend_mse = float(np.mean((pred - sub) ** 2))
    for model, part in common.groupby("model"):
        skills = []
        for _, sp in part.groupby("seed"):
            s = sp.drop_duplicates("key").set_index("key").reindex(sub.index)
            if s["y_pred"].isna().any():
                continue
            mse = float(np.mean((s["y_pred"] - s["y_true"]) ** 2))
            skills.append(1 - mse / trend_mse)
        if skills:
            rows.append({"model": model + "_skill", "n": int(len(sub)), "skill_vs_shrinkage": float(np.mean(skills))})
    pd.DataFrame(rows).to_csv(OUT / "common_sample_trend.csv", index=False)
    print("common n", len(sub), "dropped", frozen["key"].nunique() - len(sub))


def coverage() -> None:
    cube = load_cube("rev_confirm")
    part = cube[cube["cutoff"].astype(str).eq("08-01")].copy()
    bins = range(8)
    rows = []
    for label, years in (("train_2017_2021", range(2017, 2022)), ("val_2022", [2022]), ("test_2023_2025", range(2023, 2026))):
        sub = part[part["year"].isin(years)]
        reached = np.column_stack([np.isfinite(sub[f"gdd_t{i}"]) for i in bins])
        gpp = np.column_stack([np.isfinite(sub[f"gpp_t{i}"]) for i in bins])
        fpar = np.column_stack([np.isfinite(sub[f"fpar_t{i}"]) for i in bins])
        srad = np.column_stack([np.isfinite(sub[f"srad_t{i}"]) for i in bins])
        both = fpar & srad
        n_cells = int(reached.size)
        n_reached = int(reached.sum())
        rows.append({
            "split": label,
            "n_rows": int(len(sub)),
            "stage_cells": n_cells,
            "reached_share": n_reached / n_cells,
            "gpp_among_reached": float(gpp[reached].mean()) if n_reached else np.nan,
            "fpar_srad_among_reached": float(both[reached].mean()) if n_reached else np.nan,
            "gpp_and_light_among_reached": float((gpp & both)[reached].mean()) if n_reached else np.nan,
            "fpar_srad_among_all_cells": float(both.mean()),
            "reached_but_gpp_missing": float((reached & ~gpp).sum() / n_reached) if n_reached else np.nan,
            "reached_but_light_missing": float((reached & ~both).sum() / n_reached) if n_reached else np.nan,
        })
    pd.DataFrame(rows).to_csv(OUT / "stage_coverage.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def irrigation() -> None:
    irr = pd.read_csv(ROOT / "data_raw" / "nass_qs" / "census_irrigated_share.csv", dtype={"county_fips": str})
    irr = irr[irr["year"].eq(2017)][["county_fips", "irrigated_share"]]
    frozen = pd.read_csv(ROOT / "results" / "review_rev" / "preds" / "confirm_rev_confirm.csv", dtype={"county_fips": str})
    test = frozen[(frozen["split"].eq("test")) & (frozen["cutoff"].eq("08-01")) & (frozen["model"].isin(["core", "matched_linear"]))].copy()
    test = test.merge(irr, on="county_fips", how="left")
    known = test["irrigated_share"].notna()
    test.loc[known, "irr_group"] = pd.cut(
        test.loc[known, "irrigated_share"], [-0.01, 0.10, 0.50, 1.01], labels=["<10%", "10-50%", ">=50%"]
    ).astype(str)
    test.loc[~known, "irr_group"] = "missing"
    rows = []
    for group, part in test.groupby("irr_group"):
        for model, mp in part.groupby("model"):
            rmses = []
            for _, sp in mp.groupby("seed"):
                err = sp["y_true"] - sp["y_pred"]
                rmses.append(float(np.sqrt(np.mean(err ** 2))))
            rows.append({
                "irr_group": group,
                "model": model,
                "n_rows": int(mp["county_fips"].astype(str).str.cat(mp["year"].astype(str), sep="_").nunique()),
                "rmse_mean": float(np.mean(rmses)),
                "note": "missing census share is its own group; it is not coded as zero",
            })
    pd.DataFrame(rows).to_csv(OUT / "irrigation_strata.csv", index=False)


def year_drop() -> None:
    frozen = pd.read_csv(ROOT / "results" / "review_rev" / "preds" / "confirm_rev_confirm.csv", dtype={"county_fips": str})
    test = frozen[(frozen["split"].eq("test")) & (frozen["cutoff"].eq("08-01"))].copy()
    models = ["core", "matched_linear", "temporal", "xgb_fixed", "xgb_tuned", "historical_mean"]
    rows = []
    for year in (2023, 2024, 2025):
        for label, part in ((f"only_{year}", test[test["year"].eq(year)]), (f"without_{year}", test[test["year"].ne(year)])):
            for model in models:
                mp = part[part["model"].eq(model)]
                if mp.empty:
                    continue
                rmses = []
                for _, sp in mp.groupby("seed"):
                    err = sp["y_true"] - sp["y_pred"]
                    rmses.append(float(np.sqrt(np.mean(np.square(err)))))
                rows.append({"subset": label, "model": model, "n": int(len(mp) / max(mp["seed"].nunique(), 1)), "rmse_mean": float(np.mean(rmses))})
    pd.DataFrame(rows).to_csv(OUT / "year_drop_frozen.csv", index=False)


def main() -> int:
    factorial()
    common_trend()
    coverage()
    irrigation()
    year_drop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
