from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config, ensure_dirs

BU_ACRE_TO_KG_HA = 62.7675
ACRE_TO_HA = 0.404685642

STATE_NAME_TO_ALPHA = {
    "IOWA": "IA",
    "ILLINOIS": "IL",
    "INDIANA": "IN",
    "MINNESOTA": "MN",
    "NEBRASKA": "NE",
    "SOUTH DAKOTA": "SD",
    "NORTH DAKOTA": "ND",
    "MISSOURI": "MO",
    "KANSAS": "KS",
    "WISCONSIN": "WI",
    "OHIO": "OH",
    "MICHIGAN": "MI",
}


def parse_cropnet_labels(cfg: Config) -> pd.DataFrame:
    paths = ensure_dirs()
    frames = []
    for path in sorted(paths["nass"].glob("USDA_Corn_County_*.csv")):
        raw = pd.read_csv(path)
        raw = raw.rename(
            columns={
                "YIELD, MEASURED IN BU / ACRE": "yield_bu_acre",
                "PRODUCTION, MEASURED IN BU": "production_bu",
            }
        )
        raw["state_alpha"] = raw["state_name"].astype(str).str.upper().map(STATE_NAME_TO_ALPHA)
        raw = raw[raw["state_alpha"].isin(list(cfg.study.states))]
        raw["county_fips"] = raw["state_ansi"].astype(int).map(lambda x: f"{x:02d}") + raw[
            "county_ansi"
        ].astype(int).map(lambda x: f"{x:03d}")
        raw["year"] = raw["year"].astype(int)
        raw["yield_bu_acre"] = pd.to_numeric(raw["yield_bu_acre"], errors="coerce")
        raw["production_bu"] = pd.to_numeric(raw["production_bu"], errors="coerce")
        raw = raw.dropna(subset=["yield_bu_acre"])
        raw["harvested_acres"] = raw["production_bu"] / raw["yield_bu_acre"].clip(lower=1e-3)
        raw["yield_kg_ha"] = raw["yield_bu_acre"] * BU_ACRE_TO_KG_HA
        raw["harvested_ha"] = raw["harvested_acres"] * ACRE_TO_HA
        raw = raw[raw["harvested_ha"].fillna(0) >= float(cfg.governance.min_harvested_ha)]
        frames.append(
            raw[
                [
                    "county_fips",
                    "year",
                    "state_alpha",
                    "county_name",
                    "yield_bu_acre",
                    "yield_kg_ha",
                    "harvested_acres",
                    "harvested_ha",
                    "production_bu",
                ]
            ]
        )
    if not frames:
        raise FileNotFoundError("No USDA_Corn_County_*.csv files in data_raw/nass")
    labels = pd.concat(frames, ignore_index=True).drop_duplicates(["county_fips", "year"])
    out = paths["nass"] / "county_year_label.csv"
    labels.to_csv(out, index=False)
    return labels
