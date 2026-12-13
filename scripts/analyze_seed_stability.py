"""Per-seed and two-level intervals for the ten-seed August factorial.

Reads results/round3/preds/stability10_aug.csv. Does not retrain and does not
overwrite factor_tw. The two-sided tail share is the smaller bootstrap tail
around zero, doubled. Those draws are not recentered at zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_factor_tw import _order_and_blocks  # noqa: E402
from scripts.analyze_qc_cross import _se  # noqa: E402
from scripts.analyze_review_revision import boot_diff, se_matrix  # noqa: E402
from scripts.analyze_round3_stats import _draws, _pack, _rmse, holm  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

OUT = ROOT / "results" / "round3"
PRED = OUT / "preds"


def _effects(e: dict) -> dict:
    return {
        "rmse_00": e["00"],
        "rmse_10": e["10"],
        "rmse_01": e["01"],
        "rmse_11": e["11"],
        "simple_T": e["10"] - e["00"],
        "simple_W": e["01"] - e["00"],
        "marginal_T": ((e["10"] - e["00"]) + (e["11"] - e["01"])) / 2,
        "marginal_W": ((e["01"] - e["00"]) + (e["11"] - e["10"])) / 2,
        "interaction": e["11"] - e["10"] - e["01"] + e["00"],
        "both_minus_neither": e["11"] - e["00"],
    }


def _seed_table(gpp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, part in gpp.groupby("seed"):
        e = {}
        for bits in ("00", "10", "01", "11"):
            sp = part[part["model"].eq(f"fx_gpp_{bits}")]
            err = sp["y_true"] - sp["y_pred"]
            e[bits] = float(np.sqrt(np.mean(np.square(err))))
        rec = {"seed": int(seed), "group": "42-44" if int(seed) <= 44 else "45-51", **_effects(e)}
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("seed")


def _subset_spatial(gpp: pd.DataFrame, cube: pd.DataFrame, seeds: list[int], label: str) -> pd.DataFrame:
    part = gpp[gpp["seed"].isin(seeds)].copy()
    renamed, order, _, spatial = _order_and_blocks(part, cube)
    se = {bits: se_matrix(renamed, f"fx_gpp_{bits}", order) for bits in ("00", "10", "01", "11")}
    rng = np.random.default_rng(42)
    n = se["00"].shape[0]
    draws, nb = _draws(n, spatial, rng)

    def stats(idx):
        e = {k: _rmse(se[k], idx) for k in ("00", "10", "01", "11")}
        return _effects(e)

    point = stats(np.arange(n))
    boot = [stats(i) for i in draws]
    rows = []
    for name, value in point.items():
        diffs = np.array([b[name] for b in boot])
        rows.append({"group": label, "contrast": name, **_pack(value, diffs, n, nb)})
    tab = pd.DataFrame(rows)
    family = tab[tab["contrast"].isin(["simple_T", "simple_W", "marginal_T", "marginal_W", "interaction", "both_minus_neither"])].copy()
    family["holm_tail"] = holm(family["p_twosided"].to_numpy())
    return family


def _two_level(gpp: pd.DataFrame, cube: pd.DataFrame) -> pd.DataFrame:
    renamed, order, _, spatial = _order_and_blocks(gpp, cube)
    se = {bits: se_matrix(renamed, f"fx_gpp_{bits}", order) for bits in ("00", "10", "01", "11")}
    n, nseed = se["00"].shape
    rng = np.random.default_rng(42)
    blocks = np.asarray(spatial)
    ub = np.unique(blocks)
    members = {k: np.where(blocks == k)[0] for k in ub}

    def stats(idx, seed_idx):
        e = {}
        for k in ("00", "10", "01", "11"):
            rmses = np.sqrt(se[k][idx][:, seed_idx].mean(axis=0))
            e[k] = float(np.mean(rmses))
        return _effects(e)

    full_seeds = np.arange(nseed)
    point = stats(np.arange(n), full_seeds)
    boot = []
    for _ in range(2000):
        idx = np.concatenate([members[k] for k in rng.choice(ub, size=len(ub), replace=True)])
        seed_idx = rng.choice(nseed, size=nseed, replace=True)
        boot.append(stats(idx, seed_idx))
    rows = []
    for name, value in point.items():
        diffs = np.array([b[name] for b in boot])
        rows.append({"group": "seeds_42_51_spatial_and_seed", "contrast": name, **_pack(value, diffs, n, len(ub)), "n_seeds": nseed})
    return pd.DataFrame(rows)


def _loso(seed_tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed in seed_tab["seed"]:
        kept = seed_tab[seed_tab["seed"].ne(seed)]
        rec = {"left_out": int(seed)}
        for col in ("simple_T", "simple_W", "marginal_T", "marginal_W", "interaction", "both_minus_neither"):
            rec[col] = float(kept[col].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def _joint() -> pd.DataFrame:
    rows = []
    for path in sorted((ROOT / "results" / "round2" / "preds").glob("joint_*.csv")):
        df = pd.read_csv(path, dtype={"county_fips": str})
        df = df[df["split"].eq("test")].copy()
        state = str(df["held_out"].iloc[0])
        df["key"] = df["county_fips"].astype(str).str.zfill(5) + "_" + df["year"].astype(int).astype(str)
        order = pd.Index(sorted(df["key"].unique()))
        renamed = df.drop(columns="county_fips").rename(columns={"key": "county_fips"})
        se_core = se_matrix(renamed, "core", order)
        se_matched = se_matrix(renamed, "matched_linear", order)
        counties = np.array([k.split("_")[0] for k in order])
        _, blocks = np.unique(counties, return_inverse=True)
        rec = boot_diff(se_core, se_matched, blocks)
        rec.update({"held_out": state, "contrast": "core_minus_matched", "n": int(len(order))})
        rows.append(rec)
    return pd.DataFrame(rows)


def _residual_scores() -> pd.DataFrame:
    pred = pd.read_csv(PRED / "trend_residual.csv", dtype={"county_fips": str})
    pred = pred[pred["split"].eq("test")].copy()
    rows = []
    for model, part in pred.groupby("model"):
        biases, rs, skills, rmses = [], [], [], []
        for _, sp in part.groupby("seed"):
            err = sp["y_pred"] - sp["y_true"]
            anom_p = sp["y_pred"] - sp["pred_shrink"]
            anom_o = sp["y_true"] - sp["pred_shrink"]
            trend_err = sp["pred_shrink"] - sp["y_true"]
            biases.append(float(err.mean()))
            rs.append(float(np.corrcoef(anom_p, anom_o)[0, 1]))
            skills.append(float(1 - np.mean(np.square(err)) / np.mean(np.square(trend_err))))
            rmses.append(float(np.sqrt(np.mean(np.square(err)))))
        rows.append({
            "model": model,
            "n": int(part.drop_duplicates(["county_fips", "year"]).shape[0]),
            "rmse": float(np.mean(rmses)),
            "bias": float(np.mean(biases)),
            "anomaly_r": float(np.mean(rs)),
            "skill_vs_trend": float(np.mean(skills)),
            "seeds": len(rmses),
        })
    return pd.DataFrame(rows)


def main() -> int:
    gpp = pd.read_csv(PRED / "stability10_aug.csv", dtype={"county_fips": str})
    gpp = gpp[(gpp["split"].eq("test")) & (gpp["carbon"].eq("gpp")) & (gpp["cutoff"].astype(str).eq("08-01"))].copy()
    cube = load_cube("rev_confirm")
    seeds = _seed_table(gpp)
    seeds.to_csv(OUT / "seed_level_gpp.csv", index=False)
    print(seeds.round(1).to_string(index=False))
    print("means 42-44", seeds[seeds["group"].eq("42-44")][["simple_T", "simple_W", "interaction", "both_minus_neither"]].mean().round(1).to_dict())
    print("means 45-51", seeds[seeds["group"].eq("45-51")][["simple_T", "simple_W", "interaction", "both_minus_neither"]].mean().round(1).to_dict())
    print("means 42-51", seeds[["simple_T", "simple_W", "interaction", "both_minus_neither"]].mean().round(1).to_dict())
    for col in ("simple_T", "simple_W", "interaction", "both_minus_neither"):
        print(col, "neg", int((seeds[col] < 0).sum()), "pos", int((seeds[col] > 0).sum()))
    loso = _loso(seeds)
    loso.to_csv(OUT / "seed_loso_gpp.csv", index=False)
    print("loso simple_T", round(loso["simple_T"].min(), 1), round(loso["simple_T"].max(), 1))
    print("loso simple_W", round(loso["simple_W"].min(), 1), round(loso["simple_W"].max(), 1))
    print("loso interaction", round(loso["interaction"].min(), 1), round(loso["interaction"].max(), 1))
    spatial = pd.concat([
        _subset_spatial(gpp, cube, list(range(42, 45)), "seeds_42_44"),
        _subset_spatial(gpp, cube, list(range(45, 52)), "seeds_45_51"),
        _subset_spatial(gpp, cube, list(range(42, 52)), "seeds_42_51"),
    ], ignore_index=True)
    spatial.to_csv(OUT / "seed_group_spatial.csv", index=False)
    keep = ["simple_T", "simple_W", "marginal_T", "marginal_W", "interaction", "both_minus_neither"]
    print(spatial[spatial["contrast"].isin(keep)][["group", "contrast", "diff", "ci025", "ci975", "p_twosided", "holm_tail"]].round(3).to_string(index=False))
    two = _two_level(gpp, cube)
    two.to_csv(OUT / "seed_two_level.csv", index=False)
    print(two[two["contrast"].isin(keep)][["contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))
    joint = _joint()
    joint.to_csv(OUT / "joint_core_minus_matched.csv", index=False)
    print(joint[["held_out", "diff", "ci025", "ci975", "n"]].round(1).to_string(index=False))
    scores = _residual_scores()
    scores.to_csv(OUT / "residual_skill.csv", index=False)
    print(scores.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
