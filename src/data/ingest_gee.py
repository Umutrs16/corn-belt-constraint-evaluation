from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import Config, ensure_dirs
from src.data.cube import DYNAMIC_FEATURES, build_processed_cube
from src.data.gdd import assign_gdd_bin, growing_degree_days
from src.data.nass import load_labels


def _read_glob(folder: Path, pattern: str) -> pd.DataFrame:
    files = sorted(folder.glob(pattern))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_csv(p, dtype={"county_fips": str, "state_fips": str}, low_memory=False) for p in files]
    out = pd.concat(frames, ignore_index=True)
    if "county_fips" in out.columns:
        out["county_fips"] = out["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    return out


def _standardize_era5(era5: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = era5.copy()
    df["feature_date"] = pd.to_datetime(df["feature_date"])
    df["year"] = df["year"].astype(int)
    rename = {
        "tmin_c": "tmin_c",
        "tmax_c": "tmax_c",
        "tmean_c": "tmean",
        "gdd": "gdd",
        "vpd_kpa": "vpd",
        "precip_mm": "precip",
        "srad_mj": "srad",
        "sm_0_7": "sm_0_7",
        "sm_0_28": "sm_0_28",
        "heatwave_day": "heatwave_days",
        "dry_day": "dry_days",
    }
    df = df.rename(columns=rename)
    if "tmax" not in df.columns and "tmax_c" in df.columns:
        df["tmax"] = df["tmax_c"]
    if "tmin" not in df.columns and "tmin_c" in df.columns:
        df["tmin"] = df["tmin_c"]
    df["tmin_c"] = df.get("tmin_c", df.get("tmean") - 6)
    df["tmax_c"] = df.get("tmax_c", df.get("tmean") + 6)
    if "tmax" not in df.columns:
        df["tmax"] = df["tmax_c"]
    if "gdd" not in df.columns:
        df["gdd"] = growing_degree_days(df["tmin_c"], df["tmax_c"], cfg.gdd.tbase_c, cfg.gdd.tupper_c)
    if "cutoff" not in df.columns:
        df["cutoff"] = "08-01"
    group_keys = ["county_fips", "year", "cutoff"]
    df = df.sort_values(group_keys + ["feature_date"])
    df["cum_gdd"] = df.groupby(group_keys, sort=False)["gdd"].cumsum()
    df["gdd_bin"] = assign_gdd_bin(df["cum_gdd"].to_numpy(), cfg.gdd.bins)
    agg = {
        "gdd": "sum",
        "precip": "sum",
        "tmean": "mean",
        "tmax": "max",
        "vpd": "mean",
        "srad": "mean",
        "sm_0_7": "mean",
        "sm_0_28": "mean",
        "heatwave_days": "sum",
        "dry_days": "sum",
        "lat": "mean",
        "lon": "mean",
    }
    present = {k: v for k, v in agg.items() if k in df.columns}
    out = df.groupby(["county_fips", "year", "cutoff", "gdd_bin"], as_index=False).agg(present)
    return out


def _map_modis_or_s2(obs: pd.DataFrame, era5_daily: pd.DataFrame, cfg: Config, value_cols: list[str]) -> pd.DataFrame:
    if obs.empty:
        return pd.DataFrame()
    daily = era5_daily.copy()
    daily["feature_date"] = pd.to_datetime(daily["feature_date"])
    if "cutoff" not in daily.columns:
        daily["cutoff"] = "08-01"
    daily = daily.sort_values(["county_fips", "year", "cutoff", "feature_date"])
    if "gdd" not in daily.columns:
        daily["gdd"] = growing_degree_days(
            daily.get("tmin_c", daily.get("tmean", 15)),
            daily.get("tmax_c", daily.get("tmean", 25)),
            cfg.gdd.tbase_c,
            cfg.gdd.tupper_c,
        )
    if "cutoff" not in daily.columns:
        daily["cutoff"] = "08-01"
    daily["cum_gdd"] = daily.groupby(["county_fips", "year", "cutoff"], sort=False)["gdd"].cumsum()
    daily["gdd_bin"] = assign_gdd_bin(daily["cum_gdd"].to_numpy(), cfg.gdd.bins)
    lookup = daily[["county_fips", "year", "cutoff", "feature_date", "gdd_bin"]].drop_duplicates()
    obs = obs.copy()
    obs["feature_date"] = pd.to_datetime(obs["feature_date"], errors="coerce")
    obs = obs.dropna(subset=["feature_date"])
    obs["county_fips"] = obs["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    lookup["county_fips"] = lookup["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    if "cutoff" not in obs.columns:
        obs["cutoff"] = "08-01"
    obs["year"] = obs["year"].astype(int)
    lookup["year"] = lookup["year"].astype(int)
    obs["cutoff"] = obs["cutoff"].astype(str)
    lookup["cutoff"] = lookup["cutoff"].astype(str)
    by_keys = ["county_fips", "year", "cutoff"]
    obs = obs.dropna(subset=by_keys + ["feature_date"])
    lookup = lookup.dropna(subset=by_keys + ["feature_date"])
    obs["month"] = pd.to_datetime(obs["feature_date"]).dt.month
    lookup["month"] = pd.to_datetime(lookup["feature_date"]).dt.month
    bin_by_month = (
        lookup.groupby(by_keys + ["month"], as_index=False)["gdd_bin"]
        .median()
        .assign(gdd_bin=lambda d: d["gdd_bin"].round().astype(int))
    )
    merged = obs.merge(bin_by_month, on=by_keys + ["month"], how="left")
    cols = [c for c in value_cols if c in merged.columns]
    return merged.dropna(subset=["gdd_bin"]).groupby(["county_fips", "year", "cutoff", "gdd_bin"], as_index=False)[cols].mean()


def ingest_gee_exports(
    cfg: Config,
    folder: Path | None = None,
    tag: str = "real",
    gpp_glob: str = "modis_gpp_*.csv",
    et_glob: str = "modis_et_*.csv",
) -> Path:
    """Join downloaded GEE CSVs + NASS labels into the analysis-ready cube."""
    paths = ensure_dirs()
    folder = folder or paths["gee_raw"]
    labels = load_labels(cfg)
    cdl = _read_glob(folder, "cdl_area_*.csv")
    era5_daily = _read_glob(folder, "era5_daily_*.csv")
    if era5_daily.empty:
        raise FileNotFoundError(f"No ERA5 daily CSVs in {folder}. Export gee/02_export_era5_daily.js first.")
    era5_bins = _standardize_era5(era5_daily, cfg)

    lai = _read_glob(folder, "modis_lai_*.csv")
    gpp = _read_glob(folder, gpp_glob)
    if not gpp.empty and "gpp" not in gpp.columns and "mean" in gpp.columns:
        gpp = gpp.rename(columns={"mean": "gpp"})
    et = _read_glob(folder, et_glob)
    s2 = _read_glob(folder, "s2_dekad_*.csv")
    soil = _read_glob(folder, "solus_*.csv")
    aef = _read_glob(folder, "aef_tminus1_*.csv")

    lai_bins = _map_modis_or_s2(lai, era5_daily, cfg, ["lai", "fpar"])
    gpp_bins = _map_modis_or_s2(gpp, era5_daily, cfg, ["gpp"])
    et_bins = _map_modis_or_s2(et, era5_daily, cfg, ["et", "pet", "et_pet"])
    s2_cols = [c for c in s2.columns if any(k in c.lower() for k in ["ndvi", "evi", "ndre", "gndvi", "lswi", "nirv", "coverage"])]
    s2_bins = _map_modis_or_s2(s2, era5_daily, cfg, s2_cols)

    keys = ["county_fips", "year", "cutoff", "gdd_bin"]
    cube = era5_bins
    for extra in (lai_bins, gpp_bins, et_bins, s2_bins):
        if extra is not None and not extra.empty:
            cube = cube.merge(extra, on=keys, how="left")

    # rename S2 median-like columns if GEE used reducer suffixes
    rename = {}
    for col in cube.columns:
        low = col.lower()
        if low.startswith("ndvi") and "median" not in low and "ndvi_median" not in cube.columns:
            rename[col] = "ndvi_median" if col == "ndvi" or col.endswith("_mean") and "ndvi" in low else col
        if col == "ndvi":
            rename[col] = "ndvi_median"
        if col == "evi":
            rename[col] = "evi_median"
        if col == "ndre":
            rename[col] = "ndre_median"
        if col == "gndvi":
            rename[col] = "gndvi_median"
        if col == "lswi":
            rename[col] = "lswi_median"
        if col == "nirv":
            rename[col] = "nirv_median"
    cube = cube.rename(columns=rename)
    if "et_pet" not in cube.columns and {"et", "pet"}.issubset(cube.columns):
        cube["et_pet"] = cube["et"] / cube["pet"].clip(lower=1e-3)

    if not cdl.empty:
        cdl = cdl.rename(columns={"crop_purity": "purity"})
        cdl_keep = [c for c in ["county_fips", "year", "cdl_area_ha", "purity", "lat", "lon"] if c in cdl.columns]
        cube = cube.merge(cdl[cdl_keep], on=["county_fips", "year"], how="left", suffixes=("", "_cdl"))
        if "lat" not in cube.columns and "lat_cdl" in cube.columns:
            cube["lat"] = cube["lat_cdl"]
            cube["lon"] = cube["lon_cdl"]
    if not soil.empty:
        soil_cols = ["county_fips", "year"] + [c for c in ["soc_5", "ph_15", "clay_15", "sand_15", "bd_15"] if c in soil.columns]
        cube = cube.merge(soil[soil_cols].drop_duplicates(["county_fips", "year"]), on=["county_fips", "year"], how="left")
    if not aef.empty:
        aef = aef.copy()
        aef_map = {f"A{i:02d}": f"aef_{i:02d}" for i in range(64) if f"A{i:02d}" in aef.columns}
        aef = aef.rename(columns=aef_map)
        keep = ["county_fips", "year"] + [c for c in aef.columns if c.startswith("aef_") and c != "aef_year"]
        if "aef_year" in aef.columns:
            keep.append("aef_year")
        cube = cube.merge(aef[keep].drop_duplicates(["county_fips", "year"]), on=["county_fips", "year"], how="left")
        if "aef_year" not in cube.columns:
            cube["aef_year"] = cube["year"] - 1

    labels = labels.copy()
    labels["county_fips"] = labels["county_fips"].astype(str)
    cube = cube.merge(labels[["county_fips", "year", "state_alpha", "yield_kg_ha", "harvested_ha"]], on=["county_fips", "year"], how="inner")

    # completeness: share of GDD bins that have any satellite (not weather) observation
    sat_cols = [c for c in ["lai", "fpar", "gpp", "et", "pet"] if c in cube.columns]
    cube["observed"] = cube[sat_cols].notna().any(axis=1) if sat_cols else True
    comp = cube.groupby(["county_fips", "year", "cutoff"], as_index=False)["observed"].mean().rename(columns={"observed": "completeness"})
    cube = cube.merge(comp, on=["county_fips", "year", "cutoff"], how="left")
    if "purity" not in cube.columns:
        cube["purity"] = 0.6
    if "cdl_area_ha" not in cube.columns:
        cube["cdl_area_ha"] = cube["harvested_ha"]
    cube["feature_date"] = pd.NaT
    return build_processed_cube(cube, cfg, tag=tag)
