"""Build August cubes for the corrected QC cross.

Does not overwrite rev_confirm, the bits-0-2 mask cubes, or nrt_gpp_swap.
Requires all 54 state-year exports in data_raw/gee_qc_cross.
"""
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

SRC = ROOT / "data_raw" / "gee_qc_cross"
MONTHS = (4, 5, 6, 7)
VARS = ("gpp", "fpar", "lai", "et", "pet")
SCHEMES = (
    ("qc_county", "county_qc", False),
    ("qc_weight_noqc", "weight_noqc", True),
    ("qc_weight", "weight_qc", True),
    ("qc_sameyear", "sameyear", True),
    ("qc_samepure", "samepure", False),
)


def _long(prefix: str, weighted: bool) -> pd.DataFrame:
    files = sorted(SRC.glob("modis_cross_*_0801.csv"))
    if len(files) != 54:
        raise SystemExit(f"expected 54 QC-cross files, found {len(files)}")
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
            if weighted:
                vw = f"{name}_{prefix}_m{month:02d}_vw"
                w = f"{name}_{prefix}_m{month:02d}_w"
                keep[name] = raw[vw] / raw[w].where(raw[w] > 0)
            else:
                keep[name] = raw[f"{name}_{prefix}_m{month:02d}"]
        rows.append(pd.DataFrame(keep))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    cfg = load_config("phase1_real")
    era5 = _era5()
    base = load_cube("rev_confirm")
    for tag, prefix, weighted in SCHEMES:
        long = _long(prefix, weighted)
        mapped = _map_modis_or_s2(long, era5, cfg, list(VARS))
        _apply(base, mapped, list(VARS), tag, True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
