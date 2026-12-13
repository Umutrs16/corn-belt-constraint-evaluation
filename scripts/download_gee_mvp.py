"""Download phase-1 Corn Belt features from GEE via getInfo (no Drive wait).

Project: hallowed-chain-458005-g9
Writes CSVs into data_raw/gee/. Safe to re-run; existing files are skipped.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, ensure_dirs  # noqa: E402

PROJECT = "hallowed-chain-458005-g9"
PHASE1 = {"IA": "19", "IL": "17", "IN": "18", "MN": "27", "NE": "31", "SD": "46"}
YEARS = list(range(2017, 2023))
CUTOFFS = ["07-01", "07-15", "08-01", "08-15", "09-01"]
CORN = 1


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def fc_to_df(fc: ee.FeatureCollection, extra: dict | None = None) -> pd.DataFrame:
    data = fc.getInfo()
    rows = []
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        if extra:
            props.update(extra)
        rows.append(props)
    return pd.DataFrame(rows)


def counties(state_fips: str) -> ee.FeatureCollection:
    return (
        ee.FeatureCollection("TIGER/2018/Counties")
        .filter(ee.Filter.eq("STATEFP", state_fips))
        .map(
            lambda f: f.set(
                {
                    "county_fips": ee.String(f.get("STATEFP")).cat(ee.String(f.get("COUNTYFP"))),
                    "lon": f.geometry().centroid(1).coordinates().get(0),
                    "lat": f.geometry().centroid(1).coordinates().get(1),
                    "county_name": f.get("NAME"),
                }
            )
        )
    )


def corn_mask(year: int) -> ee.Image:
    cdl = (
        ee.ImageCollection("USDA/NASS/CDL")
        .filter(ee.Filter.calendarRange(year, year, "year"))
        .first()
    )
    return cdl.select("cropland").eq(CORN)


def pull_cdl(state: str, sf: str, year: int, out: Path) -> None:
    dest = out / f"cdl_area_{sf}_{year}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return
    corn = corn_mask(year)
    pixel_ha = ee.Image.pixelArea().divide(10000)
    stats = (
        corn.multiply(pixel_ha)
        .rename("cdl_area_ha")
        .addBands(corn.rename("corn_pixels"))
        .addBands(pixel_ha.rename("county_area_ha"))
    )
    table = stats.reduceRegions(
        collection=counties(sf),
        reducer=ee.Reducer.sum(),
        scale=30,
        tileScale=4,
    )
    df = fc_to_df(table, {"year": year, "state_alpha": state})
    if "cdl_area_ha" in df.columns and "county_area_ha" in df.columns:
        df["purity"] = df["cdl_area_ha"] / df["county_area_ha"].clip(lower=1e-6)
    keep = [c for c in ["county_fips", "state_alpha", "county_name", "year", "lat", "lon", "cdl_area_ha", "corn_pixels", "county_area_ha", "purity"] if c in df.columns]
    df[keep].to_csv(dest, index=False)
    log(f"CDL {state} {year} n={len(df)}")


def pull_solus(state: str, sf: str, year: int, out: Path) -> None:
    dest = out / f"solus_{sf}_{year}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return
    corn = corn_mask(year)
    soil = (
        ee.Image("USDA/SOLUS100/V0/soc").select("r_5_cm_p").rename("soc_5")
        .addBands(ee.Image("USDA/SOLUS100/V0/ph1to1h2o").select("r_15_cm_p").rename("ph_15"))
        .addBands(ee.Image("USDA/SOLUS100/V0/claytotal").select("r_15_cm_p").rename("clay_15"))
        .addBands(ee.Image("USDA/SOLUS100/V0/sandtotal").select("r_15_cm_p").rename("sand_15"))
        .addBands(ee.Image("USDA/SOLUS100/V0/dbovendry").select("r_15_cm_p").rename("bd_15"))
        .updateMask(corn)
    )
    table = soil.reduceRegions(
        collection=counties(sf).map(lambda f: f.set("year", year)),
        reducer=ee.Reducer.mean(),
        scale=100,
        tileScale=2,
    )
    df = fc_to_df(table, {"state_alpha": state})
    keep = [c for c in ["county_fips", "year", "state_alpha", "soc_5", "ph_15", "clay_15", "sand_15", "bd_15"] if c in df.columns]
    df[keep].to_csv(dest, index=False)
    log(f"SOLUS {state} {year} n={len(df)}")


def _era5_derived(img: ee.Image) -> ee.Image:
    tmin = img.select("temperature_2m_min").subtract(273.15).rename("tmin_c")
    tmax = img.select("temperature_2m_max").subtract(273.15).rename("tmax_c")
    tdew = img.select("dewpoint_temperature_2m").subtract(273.15)
    tmean = tmin.add(tmax).divide(2).rename("tmean")
    gdd = tmin.clamp(10, 30).add(tmax.clamp(10, 30)).divide(2).subtract(10).max(0).rename("gdd")
    es = tmean.multiply(17.27).divide(tmean.add(237.3)).exp().multiply(0.6108)
    ea = tdew.multiply(17.27).divide(tdew.add(237.3)).exp().multiply(0.6108)
    vpd = es.subtract(ea).max(0).rename("vpd")
    precip = img.select("total_precipitation_sum").multiply(1000).rename("precip")
    srad = img.select("surface_solar_radiation_downwards_sum").divide(1e6).rename("srad")
    heat = tmax.gt(32).rename("heatwave_days")
    dry = precip.lt(1).And(vpd.gt(1.8)).rename("dry_days")
    return ee.Image.cat(
        [
            tmin,
            tmax,
            tmean,
            gdd,
            vpd,
            precip,
            srad,
            img.select("volumetric_soil_water_layer_1").rename("sm_0_7"),
            img.select("volumetric_soil_water_layer_2").rename("sm_0_28"),
            heat,
            dry,
        ]
    ).copyProperties(img, ["system:time_start"])


def pull_era5(state: str, sf: str, year: int, cutoff: str, out: Path) -> None:
    dest = out / f"era5_daily_{sf}_{year}_{cutoff.replace('-', '')}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return
    start = ee.Date.fromYMD(year, 4, 1)
    end = ee.Date.parse("yyyy-MM-dd", f"{year}-{cutoff}")
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": cutoff}))
    col = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterDate(start, end)
        .filterBounds(feats)
        .map(_era5_derived)
    )
    bands = [
        "tmin_c",
        "tmax_c",
        "tmean",
        "gdd",
        "vpd",
        "precip",
        "srad",
        "sm_0_7",
        "sm_0_28",
        "heatwave_days",
        "dry_days",
    ]
    # 10-day composites keep getInfo small but preserve seasonality for GDD bins
    n_days = end.difference(start, "day")
    offsets = ee.List.sequence(0, n_days.subtract(1), 10)
    composites = ee.FeatureCollection(
        offsets.map(
            lambda off: _era5_window(col, start, end, off, feats, bands)
        )
    ).flatten()
    df = fc_to_df(composites, {"state_alpha": state})
    df.to_csv(dest, index=False)
    log(f"ERA5 {state} {year} {cutoff} n={len(df)}")


def _era5_window(col, start, end, off, feats, bands):
    off = ee.Number(off)
    t0 = start.advance(off, "day")
    t1 = ee.Date(t0.advance(10, "day").millis().min(end.millis()))
    img = col.filterDate(t0, t1).select(bands)
    mean = img.mean()
    summed = img.select(["gdd", "precip", "heatwave_days", "dry_days"]).sum()
    stacked = mean.addBands(summed, overwrite=True)
    return stacked.reduceRegions(
        collection=feats,
        reducer=ee.Reducer.mean(),
        scale=11132,
        tileScale=2,
    ).map(
        lambda f: f.set(
            {
                "feature_date": t0.format("YYYY-MM-dd"),
                "dekad_end": t1.format("YYYY-MM-dd"),
            }
        )
    )


def _good_lai(img: ee.Image) -> ee.Image:
    good = img.select("FparLai_QC").bitwiseAnd(7).eq(0)
    lai = img.select("Lai").multiply(0.1).updateMask(good).rename("lai")
    fpar = img.select("Fpar").multiply(0.01).updateMask(good).rename("fpar")
    return ee.Image.cat([lai, fpar]).copyProperties(img, ["system:time_start"])


def _good_gpp(img: ee.Image) -> ee.Image:
    good = img.select("Psn_QC").bitwiseAnd(7).eq(0)
    return img.select("Gpp").multiply(0.0001).updateMask(good).rename("gpp").copyProperties(img, ["system:time_start"])


def _good_et(img: ee.Image) -> ee.Image:
    good = img.select("ET_QC").bitwiseAnd(7).eq(0)
    et = img.select("ET").multiply(0.1).updateMask(good).rename("et")
    pet = img.select("PET").multiply(0.1).updateMask(good).rename("pet")
    ratio = et.divide(pet.max(1e-3)).clamp(0, 1.5).rename("et_pet")
    return ee.Image.cat([et, pet, ratio]).copyProperties(img, ["system:time_start"])


def pull_modis_scaled(name: str, collection_id: str, band_map: dict, state: str, sf: str, year: int, cutoff: str, out: Path) -> None:
    dest = out / f"modis_{name}_{sf}_{year}_{cutoff.replace('-', '')}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return
    start = ee.Date.fromYMD(year, 4, 1)
    end = ee.Date.parse("yyyy-MM-dd", f"{year}-{cutoff}")
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": cutoff}))
    src = ee.ImageCollection(collection_id).filterDate(start, end).filterBounds(feats)
    month = 4
    cutoff_month = int(cutoff.split("-")[0])
    frames = []
    raw_names = list(band_map.keys())
    while month <= cutoff_month:
        t0 = f"{year}-{month:02d}-01"
        if month == 12:
            t1 = f"{year + 1}-01-01"
        else:
            t1 = f"{year}-{month + 1:02d}-01"
        if t1 > f"{year}-{cutoff}":
            t1 = f"{year}-{cutoff}"
        if t0 >= t1:
            break
        img = src.filterDate(t0, t1).select(raw_names).mean()
        renamed = []
        for raw, (out_name, scale) in band_map.items():
            renamed.append(img.select(raw).multiply(scale).rename(out_name))
        stacked = ee.Image.cat(renamed)
        table = stacked.reduceRegions(
            collection=feats,
            reducer=ee.Reducer.mean(),
            scale=500,
            tileScale=4,
        )
        part = fc_to_df(
            table,
            {
                "feature_date": t0,
                "dekad_end": t1,
                "product": name,
                "state_alpha": state,
            },
        )
        frames.append(part)
        month += 1
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if name == "gpp" and not df.empty and "gpp" not in df.columns and "mean" in df.columns:
        df = df.rename(columns={"mean": "gpp"})
    if name == "et" and not df.empty and {"et", "pet"}.issubset(df.columns):
        df["et_pet"] = df["et"] / df["pet"].clip(lower=1e-3)
    df.to_csv(dest, index=False)
    log(f"MODIS {name} {state} {year} {cutoff} n={len(df)}")


def _safe(name: str, fn, retries: int = 4) -> None:
    delay = 8
    for attempt in range(1, retries + 1):
        try:
            fn()
            return
        except Exception as exc:  # noqa: BLE001
            transient = "concurrent" in str(exc).lower() or "timeout" in str(exc).lower() or "429" in str(exc)
            log(f"WARN {name} (try {attempt}/{retries}): {exc}")
            if attempt == retries or not transient:
                time.sleep(2)
                return
            time.sleep(delay)
            delay = min(delay * 2, 60)
            try:
                ee.Initialize(project=PROJECT)
            except Exception:
                pass


def run_one(state: str, sf: str, year: int, cutoff: str, out: Path) -> None:
    _safe(f"CDL {state} {year}", lambda: pull_cdl(state, sf, year, out))
    _safe(f"SOLUS {state} {year}", lambda: pull_solus(state, sf, year, out))
    _safe(f"ERA5 {state} {year} {cutoff}", lambda: pull_era5(state, sf, year, cutoff, out))
    _safe(
        f"LAI {state} {year} {cutoff}",
        lambda: pull_modis_scaled("lai", "MODIS/061/MCD15A3H", {"Lai": ("lai", 0.1), "Fpar": ("fpar", 0.01)}, state, sf, year, cutoff, out),
    )
    _safe(
        f"GPP {state} {year} {cutoff}",
        lambda: pull_modis_scaled("gpp", "MODIS/061/MOD17A2HGF", {"Gpp": ("gpp", 0.0001)}, state, sf, year, cutoff, out),
    )
    _safe(
        f"ET {state} {year} {cutoff}",
        lambda: pull_modis_scaled("et", "MODIS/061/MOD16A2GF", {"ET": ("et", 0.1), "PET": ("pet", 0.1)}, state, sf, year, cutoff, out),
    )


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoffs", nargs="*", default=None)
    parser.add_argument("--states", nargs="*", default=None)
    parser.add_argument("--years", nargs="*", type=int, default=None)
    args = parser.parse_args()
    ee.Initialize(project=PROJECT)
    paths = ensure_dirs()
    out = paths["gee_raw"]
    log_path = paths["logs"] / "gee_download.log"
    failures = []
    states = {k: v for k, v in PHASE1.items() if args.states is None or k in args.states}
    years = args.years or YEARS
    cutoffs = args.cutoffs or CUTOFFS
    ordered_cutoffs = ["08-01"] + [c for c in cutoffs if c != "08-01"] if "08-01" in cutoffs else list(cutoffs)
    jobs = [(st, sf, y, c) for st, sf in states.items() for y in years for c in ordered_cutoffs]
    log(f"Jobs={len(jobs)} project={PROJECT}")
    for i, (st, sf, y, c) in enumerate(jobs, 1):
        try:
            log(f"[{i}/{len(jobs)}] {st} {y} {c}")
            run_one(st, sf, y, c, out)
        except Exception as exc:  # noqa: BLE001
            failures.append({"state": st, "year": y, "cutoff": c, "error": str(exc)})
            log(f"FAIL {st} {y} {c}: {exc}")
            traceback.print_exc()
            time.sleep(3)
            try:
                ee.Initialize(project=PROJECT)
            except Exception:
                pass
    (paths["logs"] / "gee_download_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    log(f"Done. failures={len(failures)}")
    log_path.write_text(f"finished {datetime.now().isoformat()} failures={len(failures)}\n", encoding="utf-8")
    return 0 if len(failures) < len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
