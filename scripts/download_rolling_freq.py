"""August MODIS weighted by the five CDL years before the target year.

The target year is excluded. Corrected QC matches scripts/download_qc_cross.py.
This script does not overwrite gee_qc_cross, gee_mask, or any frozen cube.
"""
from __future__ import annotations

import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_gee_mvp import PHASE1, PROJECT, counties, fc_to_df, log  # noqa: E402
from scripts.download_qc_cross import (  # noqa: E402
    CUTOFF,
    MONTHS,
    SPECS,
    YEARS,
    _area_fraction,
    _good_qc,
    _reduce,
    _window,
)

OUT = ROOT / "data_raw" / "gee_roll"
OUT.mkdir(parents=True, exist_ok=True)


def _rolling(year: int) -> ee.Image:
    imgs = [_area_fraction(y).rename("corn") for y in range(year - 5, year)]
    return ee.ImageCollection.fromImages(imgs).mean().rename("freq")


def _image(year: int, freq: ee.Image) -> ee.Image:
    bands = []
    for month in MONTHS:
        for name, cid, band, scale, qc, period in SPECS:
            window = _window(year, month, period)
            if window is None:
                continue
            t0, end = window

            def prep(img, band=band, scale=scale, qc=qc):
                raw = img.select(band)
                x = raw.multiply(scale).updateMask(raw.gte(0).And(raw.lt(32760)))
                x = x.updateMask(_good_qc(img, qc))
                return x.updateMask(freq)

            x = ee.ImageCollection(cid).filterDate(t0, end).map(prep).mean()
            stem = f"{name}_roll_m{month:02d}"
            bands.append(x.multiply(freq).rename(stem + "_vw"))
            bands.append(freq.updateMask(x.mask()).rename(stem + "_w"))
    return ee.Image.cat(bands)


def export_one(state: str, sf: str, year: int) -> str:
    dest = OUT / f"modis_roll_{sf}_{year}_0801.csv"
    if dest.exists() and dest.stat().st_size > 500:
        return f"skip {dest.name}"
    freq = _rolling(year)
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": CUTOFF, "state_alpha": state}))
    df = _reduce(feats, _image(year, freq))
    if df.empty:
        raise RuntimeError(f"empty {dest.name}")
    df["state_alpha"] = state
    df["year"] = year
    df["cutoff"] = CUTOFF
    df.to_csv(dest, index=False)
    return f"ok {dest.name} rows={len(df)} cols={df.shape[1]}"


def main() -> int:
    ee.Initialize(project=PROJECT)
    jobs = [(st, sf, year) for st, sf in PHASE1.items() for year in YEARS]
    log(f"rolling jobs={len(jobs)} workers=2")
    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(export_one, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            st, _sf, year = futs[fut]
            try:
                log(f"[{i}/{len(jobs)}] {fut.result()}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{st}-{year}: {exc}")
                log(f"[{i}/{len(jobs)}] FAIL {st} {year}: {exc}")
                traceback.print_exc()
    (OUT / "failures.txt").write_text("\n".join(failures), encoding="utf-8")
    log(f"rolling done failures={len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
