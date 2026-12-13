"""Collection-6 non-gap-filled MOD17 and MOD16 for 2017-2020.

Collection 061 of MOD17A2H and MOD16A2 starts in 2021. The 2021-2025
non-gap-filled series is written by scripts/download_mask_round2.py.
This script does not overwrite those files. County mean, no quality mask,
no maize mask, same strict pre-cutoff window.
"""
from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_gee_mvp import PROJECT, counties, fc_to_df, log  # noqa: E402
from scripts.download_mask_round2 import STATES  # noqa: E402

OUT = ROOT / "data_raw" / "gee_mask"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2017, 2021))
CUTOFF = "08-01"
SPECS = (
    ("gpp_nrt", "MODIS/006/MOD17A2H", "Gpp", 0.0001, 8),
    ("et_nrt", "MODIS/006/MOD16A2", "ET", 0.1, 8),
    ("pet_nrt", "MODIS/006/MOD16A2", "PET", 0.1, 8),
)


def _window(year: int, month: int, period: int):
    t0 = f"{year}-{month:02d}-01"
    t1 = f"{year}-{month + 1:02d}-01"
    if t1 > f"{year}-{CUTOFF}":
        t1 = f"{year}-{CUTOFF}"
    end = min(date.fromisoformat(t1), date.fromisoformat(f"{year}-{CUTOFF}") - timedelta(days=period - 1)).isoformat()
    if t0 >= end:
        return None
    return t0, end


def _image(year: int) -> ee.Image:
    bands = []
    for month in (4, 5, 6, 7):
        for name, cid, band, scale, period in SPECS:
            window = _window(year, month, period)
            if window is None:
                continue
            t0, end = window

            def prep(img: ee.Image, band=band, scale=scale) -> ee.Image:
                raw = img.select(band)
                return raw.multiply(scale).updateMask(raw.gte(0).And(raw.lt(32760)))

            x = ee.ImageCollection(cid).filterDate(t0, end).map(prep).mean()
            bands.append(x.rename(f"{name}_m{month:02d}"))
    if not bands:
        raise RuntimeError(f"no collection-6 bands for {year}")
    return ee.Image.cat(bands)


def export_one(state: str, sf: str, year: int) -> str:
    dest = OUT / f"modis_c6nrt_{sf}_{year}_0801.csv"
    if dest.exists() and dest.stat().st_size > 500:
        return f"skip {dest.name}"
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": CUTOFF, "state_alpha": state}))
    table = _image(year).reduceRegions(
        collection=feats, reducer=ee.Reducer.mean(), scale=500, crs="EPSG:5070", tileScale=4
    )
    df = fc_to_df(table, {"state_alpha": state, "year": year, "cutoff": CUTOFF, "product": "MODIS/006 non-gap-filled"})
    if df.empty or "gpp_nrt_m07" not in df.columns:
        raise RuntimeError(f"empty or incomplete {dest.name}")
    df.to_csv(dest, index=False)
    return f"ok {dest.name} rows={len(df)} cols={df.shape[1]}"


def main() -> int:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    ee.Initialize(project=PROJECT)
    jobs = [(st, sf, year) for st, sf in STATES.items() for year in YEARS]
    log(f"c6 nrt jobs={len(jobs)} workers=1")
    failures = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        futs = {pool.submit(export_one, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            st, _sf, year = futs[fut]
            t0 = time.time()
            try:
                log(f"[{i}/{len(jobs)}] {fut.result()}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{st}-{year}: {exc}")
                log(f"[{i}/{len(jobs)}] FAIL {st} {year}: {exc}")
            del t0
    (OUT / "c6_failures.txt").write_text("\n".join(failures), encoding="utf-8")
    log(f"c6 done failures={len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
