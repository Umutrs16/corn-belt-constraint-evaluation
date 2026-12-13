"""Extract county corn records for the six study states from the NASS Quick Stats bulk file.

Input : data_raw/nass_qs/qs.crops_YYYYMMDD.txt.gz (public bulk download, no API key)
Output: data_raw/nass_qs/corn_county_6states.csv   (all matching raw rows, VALUE kept as text)
        data_raw/nass_qs/county_year_label_qs.csv   (survey yield + harvested area, kg/ha and ha)
        data_raw/nass_qs/census_irrigated_share.csv (Census of Agriculture irrigated share of corn-grain area)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QS_DIR = ROOT / "data_raw" / "nass_qs"
STATES = ["IA", "IL", "IN", "MN", "NE", "SD"]
BU_ACRE_TO_KG_HA = 62.7675
ACRE_TO_HA = 0.404685642
MIN_HARVESTED_HA = 500.0
SHORT_DESCS = {
    "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
    "CORN, GRAIN - ACRES HARVESTED",
    "CORN, GRAIN - PRODUCTION, MEASURED IN BU",
    "CORN, GRAIN, IRRIGATED - ACRES HARVESTED",
    "CORN, GRAIN, IRRIGATED - YIELD, MEASURED IN BU / ACRE",
    "CORN, GRAIN, NON-IRRIGATED - YIELD, MEASURED IN BU / ACRE",
}
USECOLS = [
    "SOURCE_DESC", "SECTOR_DESC", "COMMODITY_DESC", "SHORT_DESC", "DOMAIN_DESC", "AGG_LEVEL_DESC",
    "STATE_FIPS_CODE", "STATE_ALPHA", "COUNTY_ANSI", "COUNTY_NAME", "YEAR", "FREQ_DESC",
    "REFERENCE_PERIOD_DESC", "LOAD_TIME", "VALUE", "CV_%",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(t.where(~t.str.startswith("(")), errors="coerce")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    src = sorted(QS_DIR.glob("qs.crops_*.txt.gz"))[-1]
    parts = []
    with gzip.open(src, "rt", encoding="utf-8", errors="replace") as fh:
        reader = pd.read_csv(fh, sep="\t", usecols=USECOLS, dtype=str, chunksize=500_000, low_memory=False)
        for i, chunk in enumerate(reader):
            m = (
                chunk["COMMODITY_DESC"].eq("CORN")
                & chunk["AGG_LEVEL_DESC"].eq("COUNTY")
                & chunk["STATE_ALPHA"].isin(STATES)
                & chunk["SHORT_DESC"].isin(SHORT_DESCS)
                & chunk["DOMAIN_DESC"].eq("TOTAL")
            )
            if m.any():
                parts.append(chunk.loc[m])
            if i % 10 == 0:
                print(f"chunk {i}: kept {sum(len(p) for p in parts)}", flush=True)
    raw = pd.concat(parts, ignore_index=True)
    raw = raw[raw["COUNTY_ANSI"].fillna("").str.strip().ne("")].copy()
    raw["county_fips"] = raw["STATE_FIPS_CODE"].str.zfill(2) + raw["COUNTY_ANSI"].str.zfill(3)
    raw["year"] = raw["YEAR"].astype(int)
    raw["value_num"] = _num(raw["VALUE"])
    raw.to_csv(QS_DIR / "corn_county_6states.csv", index=False)

    survey = raw[raw["SOURCE_DESC"].eq("SURVEY") & raw["REFERENCE_PERIOD_DESC"].eq("YEAR")]
    y = survey[survey["SHORT_DESC"].eq("CORN, GRAIN - YIELD, MEASURED IN BU / ACRE")]
    a = survey[survey["SHORT_DESC"].eq("CORN, GRAIN - ACRES HARVESTED")]
    y = y[["county_fips", "year", "STATE_ALPHA", "COUNTY_NAME", "value_num", "LOAD_TIME"]].rename(
        columns={"STATE_ALPHA": "state_alpha", "COUNTY_NAME": "county_name", "value_num": "yield_bu_acre", "LOAD_TIME": "load_time"}
    )
    a = a[["county_fips", "year", "value_num"]].rename(columns={"value_num": "harvested_acres"})
    lab = y.dropna(subset=["yield_bu_acre"]).merge(a.drop_duplicates(["county_fips", "year"]), on=["county_fips", "year"], how="left")
    lab["yield_kg_ha"] = lab["yield_bu_acre"] * BU_ACRE_TO_KG_HA
    lab["harvested_ha"] = lab["harvested_acres"] * ACRE_TO_HA
    lab = lab.drop_duplicates(["county_fips", "year"]).sort_values(["year", "county_fips"])
    lab.to_csv(QS_DIR / "county_year_label_qs_all.csv", index=False)
    cohort = lab[lab["harvested_ha"].fillna(0) >= MIN_HARVESTED_HA]
    cohort.to_csv(QS_DIR / "county_year_label_qs.csv", index=False)

    census = raw[raw["SOURCE_DESC"].eq("CENSUS")]
    tot = census[census["SHORT_DESC"].eq("CORN, GRAIN - ACRES HARVESTED")][["county_fips", "year", "value_num"]]
    irr = census[census["SHORT_DESC"].eq("CORN, GRAIN, IRRIGATED - ACRES HARVESTED")][["county_fips", "year", "value_num"]]
    share = tot.rename(columns={"value_num": "acres_total"}).merge(
        irr.rename(columns={"value_num": "acres_irrigated"}), on=["county_fips", "year"], how="left"
    )
    share["irrigated_share"] = (share["acres_irrigated"] / share["acres_total"]).clip(0, 1)
    share.to_csv(QS_DIR / "census_irrigated_share.csv", index=False)

    meta = {
        "source_file": src.name,
        "source_sha256": _sha256(src),
        "source_url": f"https://www.nass.usda.gov/datasets/{src.name}",
        "rows_kept": int(len(raw)),
        "label_rows_by_year": {int(k): int(v) for k, v in cohort.groupby("year").size().items()},
        "census_years": sorted(int(v) for v in census["year"].unique()),
        "load_time_range_by_year": {
            int(k): [str(v.min()), str(v.max())] for k, v in lab.groupby("year")["load_time"]
        },
    }
    (QS_DIR / "extract_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
