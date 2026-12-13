"""Product-specific MODIS QC, separated from the maize-frequency weight.

The previous weighted export required bits 0-2 of every quality band to be 0.
Bit 1 is the sensor flag. For MCD15A3H that drops Aqua retrievals. Bits 3-7
were not used, so cloud and algorithm confidence were not screened.

This script does not overwrite data_raw/gee_mask or any frozen cube.

Schemes, all August, six Corn Belt states, 2017-2025:
  county_qc     no maize weight, corrected QC
  weight_noqc   2012-2016 corn frequency weight, range mask only
  weight_qc     that weight and corrected QC
  sameyear_qc   target-year CDL corn pixels and corrected QC
                (retrospective; CDL for a year is released the next year)

Corrected QC, from the Earth Engine band descriptions retrieved 2026-12-10:
  bit 0 == 0          MODLAND good
  bit 1 is not used   Terra/Aqua sensor, not a quality flag
  bit 2 == 0          dead-detector flag clear
  bits 3-4 == 0       significant cloud not present
  bits 5-7 in {0, 1}  main algorithm, best or good
"""
from __future__ import annotations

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

OUT = ROOT / "data_raw" / "gee_qc_cross"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2017, 2026))
CUTOFF = "08-01"
MONTHS = (4, 5, 6, 7)
SPECS = (
    ("gpp", "MODIS/061/MOD17A2HGF", "Gpp", 0.0001, "Psn_QC", 8),
    ("fpar", "MODIS/061/MCD15A3H", "Fpar", 0.01, "FparLai_QC", 4),
    ("lai", "MODIS/061/MCD15A3H", "Lai", 0.1, "FparLai_QC", 4),
    ("et", "MODIS/061/MOD16A2GF", "ET", 0.1, "ET_QC", 8),
    ("pet", "MODIS/061/MOD16A2GF", "PET", 0.1, "ET_QC", 8),
)


def _good_qc(img: ee.Image, qc_band: str) -> ee.Image:
    qc = img.select(qc_band)
    modland = qc.bitwiseAnd(1).eq(0)
    dead = qc.rightShift(2).bitwiseAnd(1).eq(0)
    cloud = qc.rightShift(3).bitwiseAnd(3).eq(0)
    scf = qc.rightShift(5).bitwiseAnd(7)
    return modland.And(dead).And(cloud).And(scf.lte(1))


def _window(year: int, month: int, period: int):
    t0 = f"{year}-{month:02d}-01"
    t1 = f"{year}-{month + 1:02d}-01"
    if t1 > f"{year}-{CUTOFF}":
        t1 = f"{year}-{CUTOFF}"
    # Exclusive filterDate end. time_start + period <= cutoff.
    end = min(date.fromisoformat(t1), date.fromisoformat(f"{year}-{CUTOFF}") - timedelta(days=period - 1)).isoformat()
    if t0 >= end:
        return None
    return t0, end


def _area_fraction(year: int) -> ee.Image:
    """Mean of 30 m CDL corn indicators inside each 500 m cell.

    reduceResolution is required. Sampling the 30 m mask at 500 m would not
    be an area fraction.
    """
    cdl = ee.ImageCollection("USDA/NASS/CDL").filter(ee.Filter.calendarRange(year, year, "year")).first()
    corn = cdl.select("cropland").eq(1).unmask(0)
    # 500 m / 30 m needs about 278 input pixels. Some CDL tiles request more
    # after reprojection, so the cap is set above the 2,500 pixels Earth Engine asked for.
    return corn.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=8192).reproject(crs="EPSG:5070", scale=500)


def _freq_fixed() -> ee.Image:
    imgs = [_area_fraction(year).rename("corn") for year in range(2012, 2017)]
    return ee.ImageCollection.fromImages(imgs).mean().rename("freq")


def _mean(cid, band, scale, qc, year, month, period, use_qc, spatial):
    window = _window(year, month, period)
    if window is None:
        return None
    t0, end = window

    def prep(img: ee.Image, band=band, scale=scale, qc=qc, use_qc=use_qc, spatial=spatial) -> ee.Image:
        raw = img.select(band)
        x = raw.multiply(scale).updateMask(raw.gte(0).And(raw.lt(32760)))
        if use_qc and qc:
            x = x.updateMask(_good_qc(img, qc))
        if spatial is not None:
            x = x.updateMask(spatial)
        return x

    return ee.ImageCollection(cid).filterDate(t0, end).map(prep).mean()


def _image(year: int, freq: ee.Image, part: str) -> ee.Image:
    same = _area_fraction(year)
    # (tag, use_qc, spatial mask, weight image or None)
    # weight_noqc / weight_qc use the 2012-2016 area fraction.
    # sameyear is the target-year area fraction (retrospective).
    # samepure is the mean inside cells whose target-year corn fraction is at least 0.5.
    if part == "cross":
        plans = (
            ("county_qc", True, None, None),
            ("weight_noqc", False, freq, freq),
            ("weight_qc", True, freq, freq),
        )
    else:
        plans = (
            ("sameyear", True, same, same),
            ("samepure", True, same.gte(0.5), None),
        )
    bands = []
    for month in MONTHS:
        for name, cid, band, scale, qc, period in SPECS:
            for tag, use_qc, spatial, weight in plans:
                x = _mean(cid, band, scale, qc, year, month, period, use_qc, spatial)
                if x is None:
                    continue
                stem = f"{name}_{tag}_m{month:02d}"
                if weight is not None:
                    bands.append(x.multiply(weight).rename(stem + "_vw"))
                    bands.append(weight.updateMask(x.mask()).rename(stem + "_w"))
                else:
                    bands.append(x.rename(stem))
    return ee.Image.cat(bands)


def _reduce(feats, image: ee.Image) -> pd.DataFrame:
    table = image.reduceRegions(
        collection=feats, reducer=ee.Reducer.mean(), scale=500, crs="EPSG:5070", tileScale=4
    )
    return fc_to_df(table, {})


def export_one(state: str, sf: str, year: int, freq: ee.Image) -> str:
    dest = OUT / f"modis_cross_{sf}_{year}_0801.csv"
    if dest.exists() and dest.stat().st_size > 500:
        return f"skip {dest.name}"
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": CUTOFF, "state_alpha": state}))
    left = _reduce(feats, _image(year, freq, "cross"))
    right = _reduce(feats, _image(year, freq, "same"))
    if left.empty or right.empty:
        raise RuntimeError(f"empty {dest.name}")
    key = "GEOID"
    df = left.merge(right, on=key, how="inner", suffixes=("", "_dup"))
    df = df[[c for c in df.columns if not c.endswith("_dup")]]
    df["state_alpha"] = state
    df["year"] = year
    df["cutoff"] = CUTOFF
    df.to_csv(dest, index=False)
    return f"ok {dest.name} rows={len(df)} cols={df.shape[1]}"


def main() -> int:
    ee.Initialize(project=PROJECT)
    freq = _freq_fixed()
    jobs = [(st, sf, year) for st, sf in PHASE1.items() for year in YEARS]
    log(f"qc-cross jobs={len(jobs)} workers=2")
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(export_one, *job, freq): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            st, _sf, year = futs[fut]
            try:
                log(f"[{i}/{len(jobs)}] {fut.result()}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{st}-{year}: {exc}")
                log(f"[{i}/{len(jobs)}] FAIL {st} {year}: {exc}")
                traceback.print_exc()
    (OUT / "failures.txt").write_text("\n".join(failures), encoding="utf-8")
    log(f"qc-cross done failures={len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
