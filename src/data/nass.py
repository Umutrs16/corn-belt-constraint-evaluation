from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import Config, ensure_dirs

NASS_URL = "https://quickstats.nass.usda.gov/api/api_GET/"
BU_ACRE_TO_KG_HA = 62.7675
ACRE_TO_HA = 0.404685642


def _get_key() -> str:
    key = os.environ.get("NASS_API_KEY", "").strip()
    if not key:
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("NASS_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def _query(params: dict, key: str, retries: int = 3) -> pd.DataFrame:
    payload = {"key": key, "format": "JSON", **params}
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(NASS_URL, params=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            return pd.DataFrame(data.get("data", []))
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"NASS request failed: {last_exc}")


def _clean_value(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(",", "", regex=False).str.strip()
    text = text.replace({"": None, "nan": None, "(D)": None, "(Z)": None, "(NA)": None})
    return pd.to_numeric(text, errors="coerce")


def _fips(df: pd.DataFrame) -> pd.Series:
    state = df["state_fips_code"].astype(str).str.zfill(2)
    county = df["county_ansi"].astype(str).str.zfill(3)
    return state + county


def download_nass_labels(cfg: Config) -> pd.DataFrame:
    """Download county corn yield and harvested area, convert to kg/ha and ha."""
    key = _get_key()
    paths = ensure_dirs()
    out_path = paths["nass"] / "county_year_label.csv"
    if not key:
        if out_path.exists():
            return pd.read_csv(out_path, dtype={"county_fips": str})
        raise RuntimeError(
            "Missing NASS_API_KEY. Apply at https://quickstats.nass.usda.gov/api "
            "and put it in .env or the environment."
        )

    frames: list[pd.DataFrame] = []
    for state in cfg.study.states:
        for year in cfg.study.years:
            for statistic, short_desc in (
                ("YIELD", "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE"),
                ("AREA HARVESTED", "CORN, GRAIN - ACRES HARVESTED"),
            ):
                params = {
                    "source_desc": "SURVEY",
                    "sector_desc": "CROPS",
                    "group_desc": "FIELD CROPS",
                    "commodity_desc": "CORN",
                    "agg_level_desc": "COUNTY",
                    "state_alpha": state,
                    "year": str(year),
                    "statisticcat_desc": statistic,
                    "freq_desc": "ANNUAL",
                    "reference_period_desc": "YEAR",
                }
                chunk = _query(params, key)
                if chunk.empty:
                    continue
                chunk["statistic"] = statistic
                frames.append(chunk)
            time.sleep(0.25)

    if not frames:
        raise RuntimeError("NASS returned no county corn records for the configured states/years.")

    raw = pd.concat(frames, ignore_index=True)
    raw_path = paths["nass"] / "nass_quickstats_raw.csv"
    raw.to_csv(raw_path, index=False)

    raw["county_fips"] = _fips(raw)
    raw["value_num"] = _clean_value(raw["Value"])
    raw["year"] = raw["year"].astype(int)
    raw["state_alpha"] = raw["state_alpha"].astype(str)

    yield_df = raw[raw["statistic"].str.upper().eq("YIELD")][
        ["county_fips", "year", "state_alpha", "county_name", "value_num"]
    ].rename(columns={"value_num": "yield_bu_acre"})
    area_df = raw[raw["statistic"].str.upper().eq("AREA HARVESTED")][
        ["county_fips", "year", "value_num"]
    ].rename(columns={"value_num": "harvested_acres"})

    labels = yield_df.merge(area_df, on=["county_fips", "year"], how="left")
    labels = labels.dropna(subset=["yield_bu_acre"])
    labels["yield_kg_ha"] = labels["yield_bu_acre"] * float(cfg.governance.bu_acre_to_kg_ha)
    labels["harvested_ha"] = labels["harvested_acres"] * float(cfg.governance.acre_to_ha)
    labels = labels[labels["harvested_ha"].fillna(0) >= float(cfg.governance.min_harvested_ha)]
    labels = labels.drop_duplicates(["county_fips", "year"])
    labels.to_csv(out_path, index=False)
    return labels


def load_labels(cfg: Config | None = None) -> pd.DataFrame:
    paths = ensure_dirs()
    path = paths["nass"] / "county_year_label.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"county_fips": str})
    cropnet = list(paths["nass"].glob("USDA_Corn_County_*.csv"))
    if cropnet:
        from src.data.parse_cropnet_nass import parse_cropnet_labels
        if cfg is None:
            from src.config import load_config

            cfg = load_config("default")
        return parse_cropnet_labels(cfg)
    if cfg is None:
        raise FileNotFoundError(path)
    return download_nass_labels(cfg)
