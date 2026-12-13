"""Spatial-block intervals for the stress-gate extension. County intervals already exist."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_factor_tw import _order_and_blocks
from scripts.analyze_review_revision import boot_diff, se_matrix
from src.data.cube import load_cube

pred = pd.read_csv(ROOT / "results/round2/preds/gate_frozen.csv", dtype={"county_fips": str})
pred["county_fips"] = pred["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
cube = load_cube("rev_confirm")
cube["county_fips"] = cube["county_fips"].astype(str).str.zfill(5)
renamed, order, county_blocks, spatial = _order_and_blocks(pred, cube)
pairs = (
    ("gate_learned", "gate_shut", "learned_minus_shut"),
    ("gate_learned", "gate_open", "learned_minus_open"),
    ("gate_open", "gate_shut", "open_minus_shut"),
)
rows = []
for a, b, name in pairs:
    se_a = se_matrix(renamed, a, order)
    se_b = se_matrix(renamed, b, order)
    for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
        rec = boot_diff(se_a, se_b, blocks=blocks)
        rec["contrast"] = name
        rec["scheme"] = scheme
        rows.append(rec)
out = pd.DataFrame(rows)
print(out[["contrast", "scheme", "diff", "ci025", "ci975", "n"]].to_string(index=False))
out.to_csv(ROOT / "results/round2/gate_spatial_contrasts.csv", index=False)
