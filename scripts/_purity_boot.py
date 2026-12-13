"""Core minus matched RMSE by CDL corn-area tertile on the frozen August test.

Tertiles are assigned once on unique county-years. This does not re-extract
maize-masked predictors.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_review_revision import boot_diff, se_matrix  # noqa: E402
from scripts.run_review_revision import _split  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

pred = pd.read_csv(ROOT / "results" / "review_rev" / "preds" / "confirm_rev_confirm.csv", dtype={"county_fips": str})
pred = pred[(pred["split"].eq("test")) & (pred["cutoff"].eq("08-01")) & (pred["model"].isin(["core", "matched_linear"]))]
cube = _split(load_cube("rev_confirm"), [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
pur = cube[cube["cutoff"].astype(str).eq("08-01")][["county_fips", "year", "purity"]].drop_duplicates(["county_fips", "year"])
base = pur.copy()
base["bin"] = pd.qcut(base["purity"], 3, labels=["low", "mid", "high"])
aug = pred.merge(base, on=["county_fips", "year"], how="left")
rows = []
for bin_name, part in aug.groupby("bin", observed=True):
    part = part.assign(key=part["county_fips"] + "_" + part["year"].astype(str))
    order = pd.Index(sorted(part["key"].unique()))
    renamed = part.drop(columns="county_fips").rename(columns={"key": "county_fips"})
    fips = np.array([k.split("_")[0] for k in order])
    core = se_matrix(renamed, "core", order)
    matched = se_matrix(renamed, "matched_linear", order)
    r = boot_diff(core, matched, fips, n_boot=2000, seed=42)
    rows.append({
        "bin": str(bin_name),
        "n": int(part.drop_duplicates(["county_fips", "year"]).shape[0]),
        "purity_min": float(part["purity"].min()),
        "purity_max": float(part["purity"].max()),
        "diff": r["diff"], "ci025": r["ci025"], "ci975": r["ci975"],
    })
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "factor_tw" / "purity_core_minus_matched.csv", index=False)
print(out.to_string(index=False))
