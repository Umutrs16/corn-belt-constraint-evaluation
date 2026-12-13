"""Count MODIS assets by year and list the strict August composite starts.

The public catalog summary for MOD17A2HGF.061 says 2021 onward. This probe
asks Earth Engine what is actually in the collection, including 2017-2020.
"""
from __future__ import annotations

import sys
import warnings

import ee

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_gee_mvp import PROJECT  # noqa: E402

COLLECTIONS = (
    "MODIS/061/MOD17A2HGF",
    "MODIS/006/MOD17A2HGF",
    "MODIS/061/MOD17A2H",
    "MODIS/006/MOD17A2H",
    "MODIS/061/MOD16A2GF",
    "MODIS/061/MCD15A3H",
)


def main() -> int:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ee.Initialize(project=PROJECT)
    for cid in COLLECTIONS:
        try:
            col = ee.ImageCollection(cid)
            for year in (2017, 2018, 2020, 2021, 2024, 2025):
                n = col.filterDate(f"{year}-04-01", f"{year}-08-01").size().getInfo()
                print(f"{cid} {year} Apr-Aug images={n}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{cid} ERR {type(exc).__name__}: {str(exc)[:180]}", flush=True)
    col = ee.ImageCollection("MODIS/061/MOD17A2HGF").filterDate("2025-07-01", "2025-08-01")
    dates = col.aggregate_array("system:time_start").getInfo()
    from datetime import datetime, timezone

    starts = sorted(datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date().isoformat() for ms in dates)
    print("MOD17A2HGF 2025 July starts", starts, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
