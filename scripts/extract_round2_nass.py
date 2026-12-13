"""State crop progress, and Ohio/Wisconsin county yields, from the NASS bulk file already on disk."""
from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = sorted((ROOT / "data_raw" / "nass_qs").glob("qs.crops_*.txt.gz"))[-1]
OUT = ROOT / "results" / "round2"
OUT.mkdir(parents=True, exist_ok=True)
PROGRESS_STATES = ["IA", "IL", "IN", "MN", "NE", "SD", "OH", "WI"]
YIELD_STATES = ["OH", "WI"]
YIELD_DESC = {
    "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
    "CORN, GRAIN - ACRES HARVESTED",
}
USE = [
    "SOURCE_DESC", "COMMODITY_DESC", "SHORT_DESC", "DOMAIN_DESC", "AGG_LEVEL_DESC",
    "STATE_FIPS_CODE", "STATE_ALPHA", "COUNTY_ANSI", "COUNTY_NAME", "YEAR",
    "FREQ_DESC", "REFERENCE_PERIOD_DESC", "WEEK_ENDING", "VALUE",
]
BU_ACRE_TO_KG_HA = 62.7675
ACRE_TO_HA = 0.404685642


def _num(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(t.where(~t.str.startswith("(")), errors="coerce")


def main() -> int:
    progress, yields = [], []
    with gzip.open(SRC, "rt", encoding="utf-8", errors="replace") as fh:
        reader = pd.read_csv(fh, sep="\t", usecols=USE, dtype=str, chunksize=400_000, low_memory=False)
        for i, chunk in enumerate(reader):
            corn = chunk["COMMODITY_DESC"].eq("CORN")
            prog = (
                corn
                & chunk["AGG_LEVEL_DESC"].eq("STATE")
                & chunk["STATE_ALPHA"].isin(PROGRESS_STATES)
                & chunk["SHORT_DESC"].str.contains("PROGRESS", na=False)
                & chunk["DOMAIN_DESC"].eq("TOTAL")
            )
            yld = (
                corn
                & chunk["AGG_LEVEL_DESC"].eq("COUNTY")
                & chunk["STATE_ALPHA"].isin(YIELD_STATES)
                & chunk["SHORT_DESC"].isin(YIELD_DESC)
                & chunk["DOMAIN_DESC"].eq("TOTAL")
                & chunk["SOURCE_DESC"].eq("SURVEY")
                & chunk["REFERENCE_PERIOD_DESC"].eq("YEAR")
            )
            if prog.any():
                progress.append(chunk.loc[prog])
            if yld.any():
                yields.append(chunk.loc[yld])
            if i % 20 == 0:
                print(f"chunk {i}", flush=True)
    prog_df = pd.concat(progress, ignore_index=True)
    prog_df["value_num"] = _num(prog_df["VALUE"])
    prog_df["year"] = prog_df["YEAR"].astype(int)
    prog_df["week_ending"] = pd.to_datetime(prog_df["WEEK_ENDING"], errors="coerce")
    prog_df.to_csv(OUT / "crop_progress_state.csv", index=False)
    print("progress rows", len(prog_df), "states", sorted(prog_df["STATE_ALPHA"].unique()), flush=True)
    print(prog_df["SHORT_DESC"].value_counts().head(12).to_string(), flush=True)

    ydf = pd.concat(yields, ignore_index=True)
    ydf["value_num"] = _num(ydf["VALUE"])
    ydf["year"] = ydf["YEAR"].astype(int)
    ydf["county_fips"] = ydf["STATE_FIPS_CODE"].str.zfill(2) + ydf["COUNTY_ANSI"].str.zfill(3)
    y = ydf[ydf["SHORT_DESC"].eq("CORN, GRAIN - YIELD, MEASURED IN BU / ACRE")]
    a = ydf[ydf["SHORT_DESC"].eq("CORN, GRAIN - ACRES HARVESTED")]
    labels = y.merge(
        a[["county_fips", "year", "value_num"]],
        on=["county_fips", "year"],
        how="inner",
        suffixes=("_yield", "_acres"),
    )
    labels["yield_kg_ha"] = labels["value_num_yield"] * BU_ACRE_TO_KG_HA
    labels["harvested_ha"] = labels["value_num_acres"] * ACRE_TO_HA
    keep = ["county_fips", "year", "STATE_ALPHA", "COUNTY_NAME", "yield_kg_ha", "harvested_ha"]
    labels[keep].rename(columns={"STATE_ALPHA": "state_alpha", "COUNTY_NAME": "county_name"}).to_csv(
        OUT / "external_state_labels.csv", index=False
    )
    print("external county-years", labels.groupby("STATE_ALPHA")["year"].agg(["min", "max", "count"]).to_string(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
