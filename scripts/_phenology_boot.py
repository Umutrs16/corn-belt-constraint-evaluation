"""County-cluster interval for Core minus matched inside August silking classes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_review_revision import boot_diff, se_matrix

preds = pd.read_csv(ROOT / "results/review_rev/preds/confirm_rev_confirm.csv", dtype={"county_fips": str})
silk = pd.read_csv(ROOT / "results/round2/silking_at_cutoff.csv")
preds["county_fips"] = preds["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
aug = preds[(preds["cutoff"].astype(str) == "08-01") & (preds["split"] == "test") & preds["model"].isin(["core", "matched_linear"])]
aug = aug.merge(silk[(silk["cutoff"] == "08-01") & silk["year"].between(2023, 2025)][["state_alpha", "year", "stage_class", "silking_pct"]], on=["state_alpha", "year"], how="left")
rows = []
for klass, part in aug.groupby("stage_class"):
    work = part.copy()
    work["row_id"] = work["county_fips"] + "_" + work["year"].astype(str)
    order = pd.Index(sorted(work["row_id"].unique()))
    renamed = work.drop(columns="county_fips").rename(columns={"row_id": "county_fips"})
    blocks = np.array([r.split("_")[0] for r in order])
    codes, _ = pd.factorize(blocks)
    se_a = se_matrix(renamed, "core", order)
    se_b = se_matrix(renamed, "matched_linear", order)
    state_of = work.drop_duplicates("row_id").set_index("row_id")["state_alpha"]
    state_codes, _ = pd.factorize(state_of.reindex(order).to_numpy())
    for scheme, blocks in (("county", codes), ("state", state_codes)):
        rec = boot_diff(se_a, se_b, blocks=blocks)
        rec["stage_class"] = klass
        rec["scheme"] = scheme
        rec["n_state_years"] = int(part.drop_duplicates(["state_alpha", "year"]).shape[0])
        rows.append(rec)
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(ROOT / "results/round2/phenology_contrasts.csv", index=False)
