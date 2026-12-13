"""Audit MODIS GEE assets vs catalog cards. Writes a lineage record, no invented facts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "hallowed-chain-458005-g9"


def main() -> None:
    ee.Initialize(project=PROJECT)
    records = []
    for asset, years in (
        ("MODIS/061/MOD17A2HGF", range(2017, 2023)),
        ("MODIS/061/MOD16A2GF", range(2017, 2023)),
        ("MODIS/061/MCD15A3H", range(2017, 2023)),
    ):
        col = ee.ImageCollection(asset)
        for year in years:
            subset = col.filterDate(f"{year}-04-01", f"{year}-08-01")
            n = int(subset.size().getInfo())
            first = subset.first().getInfo() if n else None
            records.append(
                {
                    "asset": asset,
                    "year": year,
                    "n_images_apr_jul": n,
                    "first_id": None if first is None else first.get("id"),
                    "gap_filled_product": asset.endswith("GF"),
                }
            )
    catalog = {
        "MODIS/061/MOD17A2HGF": {
            "catalog_card_availability": "2021-01-01 to present (developers.google.com, checked 2026-09-11)",
            "catalog_url": "https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD17A2HGF",
            "asset_has_2017_2020_granules": True,
            "note": "Catalog card and live asset disagree. Local CSVs for 2017-2020 contain valid GPP and GEE returns 15 Apr-Jul granules/year.",
        },
        "MODIS/061/MOD16A2GF": {
            "catalog_card_availability": "2000-01-01 to present",
            "catalog_url": "https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD16A2GF",
            "year_end_gap_filled": True,
            "availability_leakage": "filterDate(Apr 1, Aug 1) only constrains nominal composite date, not the year-end production time. Not operationally available on 1 August.",
        },
        "MODIS/061/MOD17A2H": {
            "catalog_card_availability": "2021-01-01 to present",
            "year_end_gap_filled": False,
            "note": "Non-GF V6.1 GPP also catalogued from 2021 only.",
        },
    }
    out = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gee_project": PROJECT,
        "catalog": catalog,
        "live_asset_counts": records,
        "leakage_layers": [
            "L1 observation-time: feature_date < cutoff",
            "L2 product-availability: year-end gap-filled MOD16A2GF/MOD17A2HGF are retrospective, not 1 Aug operational",
            "L3 training leakage: scaler fit on train only; no same-year AlphaEarth",
        ],
        "study_status": "retrospective hindcast with explicit L2 availability leakage, not an operational early-warning deployment",
    }
    dest = ROOT / "data_processed" / "metadata" / "product_lineage_audit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(records).to_csv(ROOT / "results" / "tables" / "modis_asset_counts.csv", index=False)
    print(dest)
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
