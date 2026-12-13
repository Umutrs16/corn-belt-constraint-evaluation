"""Build the rolling five-year August cube. Does not overwrite other cubes."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_mask_cubes import _apply, _era5  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.data.ingest_gee import _map_modis_or_s2  # noqa: E402

SRC = ROOT / "data_raw" / "gee_roll"
MONTHS = (4, 5, 6, 7)
VARS = ("gpp", "fpar", "lai", "et", "pet")


def main() -> int:
    files = sorted(SRC.glob("modis_roll_*_0801.csv"))
    if len(files) != 54:
        raise SystemExit(f"expected 54 rolling files, found {len(files)}")
    raw = pd.concat([pd.read_csv(p, dtype={"county_fips": str}) for p in files], ignore_index=True)
    raw["county_fips"] = raw["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    raw["year"] = raw["year"].astype(int)
    rows = []
    for month in MONTHS:
        keep = {
            "county_fips": raw["county_fips"],
            "year": raw["year"],
            "cutoff": "08-01",
            "feature_date": raw["year"].astype(str) + f"-{month:02d}-01",
        }
        for name in VARS:
            vw = raw[f"{name}_roll_m{month:02d}_vw"]
            w = raw[f"{name}_roll_m{month:02d}_w"]
            keep[name] = vw / w.where(w > 0)
        rows.append(pd.DataFrame(keep))
    long = pd.concat(rows, ignore_index=True)
    cfg = load_config("phase1_real")
    mapped = _map_modis_or_s2(long, _era5(), cfg, list(VARS))
    _apply(load_cube("rev_confirm"), mapped, list(VARS), "qc_roll", True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
