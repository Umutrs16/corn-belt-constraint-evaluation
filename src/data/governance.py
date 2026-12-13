from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def area_agreement(area_cdl_ha: np.ndarray, area_nass_ha: np.ndarray) -> np.ndarray:
    """A_i = exp(-|ln(A_CDL / A_NASS)|). 1 means perfect agreement."""
    cdl = np.asarray(area_cdl_ha, dtype=float)
    nass = np.asarray(area_nass_ha, dtype=float)
    ratio = np.divide(cdl, nass, out=np.ones_like(cdl), where=(cdl > 0) & (nass > 0))
    ratio = np.clip(ratio, 1e-6, 1e6)
    return np.exp(-np.abs(np.log(ratio)))


def governance_quality_score(
    purity: np.ndarray,
    completeness: np.ndarray,
    agreement: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """GQS_i = (P^α · C^β · A^γ)^(1/(α+β+γ)). Proxy quality, not label confidence."""
    p = np.clip(np.asarray(purity, dtype=float), 1e-6, 1.0)
    c = np.clip(np.asarray(completeness, dtype=float), 1e-6, 1.0)
    a = np.clip(np.asarray(agreement, dtype=float), 1e-6, 1.0)
    denom = alpha + beta + gamma
    return np.exp((alpha * np.log(p) + beta * np.log(c) + gamma * np.log(a)) / denom)


def sample_weights(gqs: np.ndarray, floor: float = 0.5) -> np.ndarray:
    gqs = np.clip(np.asarray(gqs, dtype=float), 0.0, 1.0)
    return floor + (1.0 - floor) * gqs


def leakage_audit(frame: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Flag any row whose feature_date is after the forecast cutoff."""
    out = frame.copy()
    year = out["year"].astype(int)
    cutoff_ts = pd.to_datetime(year.astype(str) + "-" + cutoff)
    if "feature_date" in out.columns:
        feat_ts = pd.to_datetime(out["feature_date"])
        out["leakage_flag"] = feat_ts > cutoff_ts
    else:
        out["leakage_flag"] = False
    if "aef_year" in out.columns:
        aef_col = out["aef_year"]
        if isinstance(aef_col, pd.DataFrame):
            aef_col = aef_col.iloc[:, 0]
        aef_y = pd.to_numeric(aef_col, errors="coerce")
        out["aef_leakage_flag"] = aef_y.notna() & (aef_y >= year)
    else:
        out["aef_leakage_flag"] = False
    return out


def build_lineage(
    cfg: dict[str, Any],
    script_hash: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "project": cfg.get("project", {}),
        "datasets": {
            "cdl": "USDA/NASS/CDL",
            "s2": "COPERNICUS/S2_SR_HARMONIZED",
            "lai": "MODIS/061/MCD15A3H",
            "gpp": "MODIS/061/MOD17A2HGF",
            "et": "MODIS/061/MOD16A2GF",
            "era5": "ECMWF/ERA5_LAND/DAILY_AGGR",
            "solus": "USDA/SOLUS100/V0",
            "aef": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
            "counties": "TIGER/2018/Counties",
            "nass": "USDA NASS Quick Stats",
        },
        "cutoff_rule": "All dynamic features are filtered to [season_start, cutoff).",
        "aef_rule": "Only year-1 annual embeddings are allowed in early-forecast models.",
        "script_hash": script_hash,
    }
    if extra:
        record.update(extra)
    return record


def write_lineage(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def data_dictionary() -> pd.DataFrame:
    rows = [
        ("county_fips", "5-digit county FIPS", "code", "TIGER/NASS"),
        ("year", "Forecast target year", "year", "NASS"),
        ("cutoff", "Early-forecast information cutoff MM-DD", "date", "study design"),
        ("gdd_bin", "GDD phenology bin index", "index", "ERA5-Land GDD"),
        ("yield_kg_ha", "NASS corn grain yield", "kg/ha", "NASS Quick Stats"),
        ("harvested_ha", "NASS harvested area", "ha", "NASS Quick Stats"),
        ("cdl_area_ha", "CDL corn pixel area in county", "ha", "USDA/NASS/CDL"),
        ("purity", "P_i corn mask purity / valid fraction", "0-1", "CDL ∩ QC"),
        ("completeness", "C_i temporal completeness before cutoff", "0-1", "S2/MODIS QC"),
        ("area_agreement", "A_i CDL vs NASS area agreement", "0-1", "CDL + NASS"),
        ("gqs", "Governance Quality Score", "0-1", "AgriEO-Gov"),
        ("et_pet", "Stage actual/potential ET ratio", "0-1", "MOD16A2GF"),
        ("gpp", "Stage mean/sum GPP", "kgC/m2", "MOD17A2HGF"),
        ("aef_*", "t-1 AlphaEarth embedding dimensions", "unitless", "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"),
    ]
    return pd.DataFrame(rows, columns=["variable", "description", "unit", "source"])
