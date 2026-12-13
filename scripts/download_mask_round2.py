"""Corn-mask / QC / non-gap-filled MODIS county series for the round-2 extension.

Does not overwrite gee/, gee_strict_final/, gee_newyears/, or any frozen cube.

One state-year writes three files, each resumable:

  county    unweighted county mean, no quality mask
  weighted  2012-2016 CDL corn frequency as the spatial weight, good-QC pixels
  pure50    mean inside pixels with that frequency >= 0.5, good-QC pixels

The carbon and water bands are MOD17A2HGF, MCD15A3H, and MOD16A2GF, plus the
non-gap-filled MOD17A2H and MOD16A2 where collection 061 exists (2021 onward).
Windows use the same strict start-time rule as scripts/download_strict_revision.py.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_gee_mvp import PHASE1, PROJECT, counties, fc_to_df, log  # noqa: E402

OUT = ROOT / "data_raw" / "gee_mask"
OUT.mkdir(parents=True, exist_ok=True)
STATES = {**PHASE1, "OH": "39"}
YEARS = list(range(2017, 2026))
CUTOFF = "08-01"
MODES = ("county", "weighted", "pure50")
MONTHS = (4, 5, 6, 7)


def _end(t1: str, year: int, period: int) -> str:
    bound = date.fromisoformat(f"{year}-{CUTOFF}") - timedelta(days=period - 1)
    return min(date.fromisoformat(t1), bound).isoformat()


def _window(year: int, month: int, period: int) -> tuple[str, str, str] | None:
    t0 = f"{year}-{month:02d}-01"
    t1 = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"
    if t1 > f"{year}-{CUTOFF}":
        t1 = f"{year}-{CUTOFF}"
    end = _end(t1, year, period)
    if t0 >= end:
        return None
    return t0, t1, end


def corn_frequency() -> ee.Image:
    imgs = []
    for year in range(2012, 2017):
        cdl = ee.ImageCollection("USDA/NASS/CDL").filter(ee.Filter.calendarRange(year, year, "year")).first()
        imgs.append(cdl.select("cropland").eq(1).unmask(0).rename("corn"))
    return ee.ImageCollection.fromImages(imgs).mean().rename("freq")


def _specs(year: int) -> list[tuple]:
    """name, collection, band, scale, qc band or None, period days."""
    rows = [
        ("gpp", "MODIS/061/MOD17A2HGF", "Gpp", 0.0001, "Psn_QC", 8),
        ("fpar", "MODIS/061/MCD15A3H", "Fpar", 0.01, "FparLai_QC", 4),
        ("lai", "MODIS/061/MCD15A3H", "Lai", 0.1, "FparLai_QC", 4),
        ("et", "MODIS/061/MOD16A2GF", "ET", 0.1, "ET_QC", 8),
        ("pet", "MODIS/061/MOD16A2GF", "PET", 0.1, "ET_QC", 8),
    ]
    if year >= 2021:
        rows.append(("gpp_nrt", "MODIS/061/MOD17A2H", "Gpp", 0.0001, "Psn_QC", 8))
        rows.append(("et_nrt", "MODIS/061/MOD16A2", "ET", 0.1, "ET_QC", 8))
        rows.append(("pet_nrt", "MODIS/061/MOD16A2", "PET", 0.1, "ET_QC", 8))
    return rows


def _temporal_mean(cid: str, band: str, scale: float, qc: str | None, year: int, month: int, period: int, use_qc: bool, spatial: ee.Image | None):
    window = _window(year, month, period)
    if window is None:
        return None
    t0, _t1, end = window
    col = ee.ImageCollection(cid).filterDate(t0, end)

    def prep(img: ee.Image) -> ee.Image:
        raw = img.select(band)
        x = raw.multiply(scale).updateMask(raw.gte(0).And(raw.lt(32760)))
        if use_qc and qc:
            x = x.updateMask(img.select(qc).bitwiseAnd(7).eq(0))
        if spatial is not None:
            x = x.updateMask(spatial)
        return x

    return col.map(prep).mean()


def _image(year: int, mode: str, freq: ee.Image) -> ee.Image:
    use_qc = mode != "county"
    spatial = freq.gte(0.5) if mode == "pure50" else None
    bands = []
    for month in MONTHS:
        for name, cid, band, scale, qc, period in _specs(year):
            x = _temporal_mean(cid, band, scale, qc, year, month, period, use_qc, spatial)
            if x is None:
                continue
            tag = f"{name}_m{month:02d}"
            if mode == "weighted":
                bands.append(x.multiply(freq).rename(tag + "_vw"))
                bands.append(freq.updateMask(x.mask()).rename(tag + "_w"))
            else:
                bands.append(x.rename(tag))
    if not bands:
        raise RuntimeError(f"no bands for {year} {mode}")
    return ee.Image.cat(bands)


def _dest(mode: str, sf: str, year: int) -> Path:
    return OUT / f"modis_{mode}_{sf}_{year}_0801.csv"


def export_one(state: str, sf: str, year: int, mode: str, freq: ee.Image) -> str:
    dest = _dest(mode, sf, year)
    if dest.exists() and dest.stat().st_size > 500:
        return f"skip {dest.name}"
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": CUTOFF, "state_alpha": state, "mode": mode}))
    img = _image(year, mode, freq)
    reducer = ee.Reducer.sum() if mode == "weighted" else ee.Reducer.mean()
    table = img.reduceRegions(collection=feats, reducer=reducer, scale=500, crs="EPSG:5070", tileScale=4)
    df = fc_to_df(table, {"state_alpha": state, "year": year, "cutoff": CUTOFF, "mode": mode})
    if df.empty:
        raise RuntimeError(f"empty table {dest.name}")
    df.to_csv(dest, index=False)
    return f"ok {dest.name} rows={len(df)} cols={df.shape[1]}"


def export_frequency() -> None:
    freq = corn_frequency()
    img = ee.Image.cat(
        [
            freq.rename("freq_mean"),
            freq.gte(0.5).toFloat().rename("frac_ge_50"),
            freq.gte(0.7).toFloat().rename("frac_ge_70"),
        ]
    )
    for state, sf in STATES.items():
        dest = OUT / f"corn_freq_{sf}.csv"
        if dest.exists() and dest.stat().st_size > 200:
            log(f"skip {dest.name}")
            continue
        table = img.reduceRegions(collection=counties(sf), reducer=ee.Reducer.mean(), scale=500, crs="EPSG:5070", tileScale=4)
        df = fc_to_df(table, {"state_alpha": state, "freq_years": "2012-2016"})
        df.to_csv(dest, index=False)
        log(f"ok {dest.name} rows={len(df)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="One Iowa 2024 county export, then stop.")
    parser.add_argument("--states", nargs="*", default=None)
    parser.add_argument("--years", nargs="*", type=int, default=None)
    args = parser.parse_args()
    ee.Initialize(project=PROJECT)
    freq = corn_frequency()
    if args.smoke:
        t0 = time.time()
        msg = export_one("IA", "19", 2024, "county", freq)
        log(f"SMOKE {msg} in {time.time() - t0:.0f}s")
        return 0
    export_frequency()
    states = {k: v for k, v in STATES.items() if args.states is None or k in args.states}
    years = args.years or YEARS
    jobs = [(st, sf, y, mode) for st, sf in states.items() for y in years for mode in MODES]
    log(f"mask jobs={len(jobs)} workers=2")
    failures = []

    def _run(job):
        st, sf, year, mode = job
        t0 = time.time()
        msg = export_one(st, sf, year, mode, freq)
        return f"{msg} {time.time() - t0:.0f}s"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_run, job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            st, _sf, year, mode = futs[fut]
            try:
                log(f"[{i}/{len(jobs)}] {fut.result()}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{st}-{year}-{mode}: {exc}")
                log(f"[{i}/{len(jobs)}] FAIL {st} {year} {mode}: {exc}")
                traceback.print_exc()
    (OUT / "failures.txt").write_text("\n".join(failures), encoding="utf-8")
    log(f"done failures={len(failures)}")
    if not failures:
        export_ohio_support()
    return 0 if not failures else 1


def export_ohio_support() -> None:
    """ERA5, previous-year CDL soil, and CDL area for Ohio. August cutoff only."""
    from scripts.download_gee_mvp import pull_cdl, pull_era5
    from scripts.download_strict_revision import job_solus_prev

    support = OUT / "ohio_support"
    support.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        try:
            pull_era5("OH", "39", year, CUTOFF, support)
            pull_cdl("OH", "39", year, support)
            log(job_solus_prev("OH", "39", year, support))
        except Exception as exc:  # noqa: BLE001
            log(f"FAIL ohio support {year}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
