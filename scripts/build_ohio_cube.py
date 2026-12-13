"""Ohio August cube with the same columns as the frozen six-state cube.

Training rows stay the six Corn Belt states. Ohio is appended and is not
used until the external-split script labels it as the test. Sentinel-2 and
AlphaEarth columns are absent from the frozen cube, so they are absent here.
Same-year CDL, when the export has it, is stored only as a descriptive
corn-area fraction. It is not a model feature.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_mask_cubes import _from_files  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.cube import feature_columns, load_cube  # noqa: E402
from src.data.ingest_gee import _map_modis_or_s2, _standardize_era5  # noqa: E402

MASK = ROOT / "data_raw" / "gee_mask"
SUPPORT = MASK / "ohio_support"
LABELS = ROOT / "results" / "round2" / "external_state_labels.csv"
DEST = ROOT / "data_processed" / "cube" / "county_year_cutoff_ohio_ext.parquet"
MIN_HA = 500.0


def _need(pattern: str, folder: Path) -> list[Path]:
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"missing {folder / pattern}")
    return files


def _wide(long: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    pieces = []
    for col in cols:
        if col not in long.columns:
            continue
        wide = long.pivot_table(
            index=["county_fips", "year", "cutoff"], columns="gdd_bin", values=col, aggfunc="mean"
        )
        wide.columns = [f"{col}_t{int(c)}" for c in wide.columns]
        pieces.append(wide)
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, axis=1).reset_index()


def main() -> int:
    cfg = load_config("phase1_real")
    base = load_cube("rev_confirm")
    base["county_fips"] = base["county_fips"].astype(str).str.zfill(5)
    august = base[base["cutoff"].astype(str).eq("08-01")].copy()
    labels = pd.read_csv(LABELS, dtype={"county_fips": str})
    labels["county_fips"] = labels["county_fips"].astype(str).str.zfill(5)
    labels = labels[labels["state_alpha"].eq("OH") & labels["year"].between(2017, 2025)].copy()
    n_before_fips = int(len(labels))
    labels = labels[labels["county_fips"].str.fullmatch(r"\d{5}")]
    n_raw = int(len(labels))
    labels = labels[labels["yield_kg_ha"].notna() & labels["harvested_ha"].notna() & labels["harvested_ha"].ge(MIN_HA)]
    labels = labels.drop_duplicates(["county_fips", "year"], keep="first")
    era_files = _need("era5_daily_39_*_0801.csv", SUPPORT)
    mod_files = _need("modis_county_39_*_0801.csv", MASK)
    soil_files = _need("solus_prev_39_*.csv", SUPPORT)
    era = pd.concat([pd.read_csv(p, dtype={"county_fips": str}) for p in era_files], ignore_index=True)
    era["county_fips"] = era["county_fips"].astype(str).str.zfill(5)
    era["cutoff"] = era["cutoff"].astype(str)
    era_bins = _standardize_era5(era, cfg)
    mod = _from_files(mod_files, "county")
    mod = mod.rename(columns={"gpp_nrt": "gpp_nrt_unused"})
    mapped = _map_modis_or_s2(mod, era, cfg, ["gpp", "fpar", "lai", "et", "pet"])
    if {"et", "pet"}.issubset(mapped.columns):
        mapped["et_pet"] = mapped["et"] / mapped["pet"].clip(lower=1e-3)
    era_wide = _wide(era_bins, ["gdd", "precip", "tmean", "tmax", "vpd", "srad", "sm_0_7", "sm_0_28", "heatwave_days", "dry_days"])
    mod_wide = _wide(mapped, ["gpp", "fpar", "lai", "et", "pet", "et_pet"])
    soil = pd.concat([pd.read_csv(p, dtype={"county_fips": str}) for p in soil_files], ignore_index=True)
    soil["county_fips"] = soil["county_fips"].astype(str).str.zfill(5)
    soil["year"] = soil["year"].astype(int)
    cdl_files = sorted(SUPPORT.glob("cdl_area_39_*.csv"))
    ohio = labels.merge(era_wide, on=["county_fips", "year"], how="left")
    ohio = ohio.merge(mod_wide, on=["county_fips", "year", "cutoff"], how="left")
    ohio = ohio.merge(soil[["county_fips", "year", "soc_5", "ph_15", "clay_15", "sand_15", "bd_15"]], on=["county_fips", "year"], how="left")
    if cdl_files:
        cdl = pd.concat([pd.read_csv(p, dtype={"county_fips": str}) for p in cdl_files], ignore_index=True)
        cdl["county_fips"] = cdl["county_fips"].astype(str).str.zfill(5)
        keep = [c for c in ["county_fips", "year", "cdl_area_ha", "purity"] if c in cdl.columns]
        ohio = ohio.merge(cdl[keep], on=["county_fips", "year"], how="left")
    latlon = era.groupby(["county_fips", "year"], as_index=False)[["lat", "lon"]].mean()
    ohio = ohio.drop(columns=[c for c in ("lat", "lon") if c in ohio.columns], errors="ignore")
    ohio = ohio.merge(latlon, on=["county_fips", "year"], how="left")
    ohio["cutoff"] = "08-01"
    ohio["state_alpha"] = "OH"
    ohio["gqs"] = 1.0
    ohio = ohio.reindex(columns=list(august.columns))
    out = pd.concat([august, ohio], ignore_index=True)
    out.to_parquet(DEST, index=False)
    test = ohio[ohio["year"].between(2023, 2025)]
    info = {
        "n_label_rows_before_fips_filter": n_before_fips,
        "n_bad_fips_dropped": int(n_before_fips - n_raw),
        "n_label_rows_2017_2025": n_raw,
        "n_kept_harvested_ge_500ha": int(len(labels)),
        "n_dropped": int(n_raw - len(labels)),
        "n_test_2023_2025": int(len(test)),
        "test_missing_gpp_t3": float(test["gpp_t3"].isna().mean()) if len(test) else None,
        "test_missing_soil": float(test["soc_5"].isna().mean()) if len(test) else None,
        "test_missing_lat": float(test["lat"].isna().mean()) if len(test) else None,
        "six_temporal": feature_columns(august, cfg)["temporal_names"],
        "combined_temporal": feature_columns(out, cfg)["temporal_names"],
    }
    (ROOT / "results" / "round2" / "ohio_cube_audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)
    if info["six_temporal"] != info["combined_temporal"]:
        raise SystemExit("Ohio cube changed the feature list")
    if not test["gpp_t0"].notna().all() or not test["soc_5"].notna().all() or not test["lat"].notna().all():
        raise SystemExit("Ohio test rows are missing early-season GPP, soil, or coordinates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
