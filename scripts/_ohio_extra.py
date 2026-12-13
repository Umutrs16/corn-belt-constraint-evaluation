"""Bias and Core-minus-shrinkage interval for the Ohio extension."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_factor_tw import _order_and_blocks
from scripts.analyze_review_revision import boot_diff, se_matrix
from scripts.run_mask_ext import _shrinkage
from src.data.cube import load_cube

pred = pd.read_csv(ROOT / "results/mask_ext/preds/ohio_external.csv", dtype={"county_fips": str})
pred["county_fips"] = pred["county_fips"].astype(str).str.zfill(5)
for model, part in pred.groupby("model"):
    bias = float((part["y_pred"] - part["y_true"]).mean())
    print(model, "bias", round(bias, 1), "y", round(float(part["y_true"].mean()), 1))

one = pred[(pred["model"].eq("core")) & (pred["seed"].eq(42))][["county_fips", "year", "y_true"]]
shrink = _shrinkage(one)
shrink = shrink[shrink["y_pred"].notna()].copy()
frames = []
for seed in (42, 43, 44):
    s = shrink.copy()
    s["model"] = "shrink"
    s["seed"] = seed
    frames.append(s)
base = pd.concat(frames, ignore_index=True)
both = pd.concat([pred, base], ignore_index=True)
cube = load_cube("ohio_ext")
renamed, order, county, spatial = _order_and_blocks(both, cube)
for scheme, blocks in (("county", county), ("spatial", spatial)):
    rec = boot_diff(se_matrix(renamed, "core", order), se_matrix(renamed, "shrink", order), blocks=blocks)
    print(scheme, round(rec["diff"], 1), round(rec["ci025"], 1), round(rec["ci975"], 1), rec["n"])
