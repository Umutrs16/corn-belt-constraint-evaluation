"""Inventory what the round-2 experiments can use without printing secrets."""
from pathlib import Path
import gzip

import pandas as pd

ROOT = Path(r"C:\Users\3SOBS\Desktop\AI论文比赛")

lab = pd.read_csv(ROOT / "data_raw" / "nass_qs" / "county_year_label_qs.csv", dtype={"county_fips": str})
print("labels", lab["year"].min(), lab["year"].max(), "rows", len(lab), "states", sorted(lab["STATE_ALPHA"].unique()) if "STATE_ALPHA" in lab.columns else "no-state")
print("label cols", list(lab.columns)[:12])

nrt = pd.read_parquet(ROOT / "data_processed" / "cube" / "county_year_cutoff_nrt.parquet")
print("nrt", nrt.shape, "years", sorted(nrt["year"].unique())[:20], "cut", sorted(nrt["cutoff"].astype(str).unique()) if "cutoff" in nrt.columns else None)
print("nrt states", sorted(nrt["state_alpha"].unique()) if "state_alpha" in nrt.columns else None)
gpp_cols = [c for c in nrt.columns if c.startswith("gpp_")]
print("nrt gpp cols", gpp_cols[:12], "n", len(gpp_cols))

gee = ROOT / "data_raw" / "gee"
nrt_files = list(ROOT.rglob("nrt_modis_*.csv"))
print("nrt csv", len(nrt_files))

src = sorted((ROOT / "data_raw" / "nass_qs").glob("qs.crops_*.txt.gz"))[-1]
needles = ("SILKING", "PCT PLANTED", "PROGRESS")
found = {k: 0 for k in needles}
with gzip.open(src, "rt", encoding="utf-8", errors="replace") as fh:
    for i, line in enumerate(fh):
        for k in needles:
            if k in line:
                found[k] += 1
        if i > 400000 and any(found.values()):
            break
        if i > 2000000:
            break
print("progress hits in first lines", found, "scanned", i)
