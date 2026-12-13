"""Download non-gap-filled MOD16A2 / MOD17A2H for the 8/1 L2 test.

These products are still 8-day composites with processing lag, but they are
not year-end gap-filled. Official GF CSVs are left untouched.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from download_gee_mvp import PHASE1, PROJECT, YEARS, _safe, counties, fc_to_df, log
from src.config import ensure_dirs

CUTOFF = "08-01"


def _mask_fill(img: ee.Image, bands: list[str]) -> ee.Image:
    out = []
    for band in bands:
        x = img.select(band)
        out.append(x.updateMask(x.gte(0).And(x.lt(32760))))
    return ee.Image.cat(out).copyProperties(img, ["system:time_start"])


def nrt_collection(name: str, year: int) -> str:
    # v061 non-GF starts 2021-01-01; earlier years only exist in Collection 6.
    if name == "gpp":
        return "MODIS/061/MOD17A2H" if year >= 2021 else "MODIS/006/MOD17A2H"
    return "MODIS/061/MOD16A2" if year >= 2021 else "MODIS/006/MOD16A2"


def pull_nrt(name: str, collection_id: str, band_map: dict, state: str, sf: str, year: int, out: Path) -> None:
    dest = out / f"nrt_modis_{name}_{sf}_{year}_{CUTOFF.replace('-', '')}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return
    start = ee.Date.fromYMD(year, 4, 1)
    end = ee.Date.parse("yyyy-MM-dd", f"{year}-{CUTOFF}")
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": CUTOFF, "product": f"{name}_nrt"}))
    raw_names = list(band_map.keys())
    src = (
        ee.ImageCollection(collection_id)
        .filterDate(start, end)
        .filterBounds(feats)
        .map(lambda img: _mask_fill(img, raw_names))
    )
    month = 4
    frames = []
    while month <= 8:
        t0 = f"{year}-{month:02d}-01"
        t1 = f"{year}-{month + 1:02d}-01" if month < 12 else f"{year + 1}-01-01"
        if t1 > f"{year}-{CUTOFF}":
            t1 = f"{year}-{CUTOFF}"
        if t0 >= t1:
            break
        try:
            img = src.filterDate(t0, t1).select(raw_names).mean()
            renamed = [img.select(raw).multiply(scale).rename(out_name) for raw, (out_name, scale) in band_map.items()]
            stacked = ee.Image.cat(renamed)
            table = stacked.reduceRegions(collection=feats, reducer=ee.Reducer.mean(), scale=500, tileScale=4)
            frames.append(fc_to_df(table, {"feature_date": t0, "dekad_end": t1, "product": f"{name}_nrt", "state_alpha": state}))
        except Exception as exc:
            log(f"skip {name} {state} {year} {t0}: {exc}")
        month += 1
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if name == "gpp" and not df.empty and "gpp" not in df.columns and "mean" in df.columns:
        df = df.rename(columns={"mean": "gpp"})
    if name == "et" and not df.empty and {"et", "pet"}.issubset(df.columns):
        df["et_pet"] = df["et"] / df["pet"].clip(lower=1e-3)
    df.to_csv(dest, index=False)
    value_col = "gpp" if name == "gpp" else "et"
    n_ok = int(df[value_col].notna().sum()) if value_col in df.columns else 0
    log(f"NRT {name} {state} {year} n={len(df)} filled={n_ok}")


def main() -> int:
    ee.Initialize(project=PROJECT)
    out = ensure_dirs()["gee_raw"]
    jobs = [(st, sf, y) for st, sf in PHASE1.items() for y in YEARS]
    log(f"NRT jobs={len(jobs)*2} (GPP+ET, cutoff {CUTOFF})")
    failures = []
    for i, (st, sf, y) in enumerate(jobs, 1):
        log(f"[{i}/{len(jobs)}] NRT {st} {y}")
        _safe(
            f"NRT-GPP {st} {y}",
            lambda st=st, sf=sf, y=y: pull_nrt("gpp", nrt_collection("gpp", y), {"Gpp": ("gpp", 0.0001)}, st, sf, y, out),
        )
        _safe(
            f"NRT-ET {st} {y}",
            lambda st=st, sf=sf, y=y: pull_nrt("et", nrt_collection("et", y), {"ET": ("et", 0.1), "PET": ("pet", 0.1)}, st, sf, y, out),
        )
        gpp = out / f"nrt_modis_gpp_{sf}_{y}_0801.csv"
        et = out / f"nrt_modis_et_{sf}_{y}_0801.csv"
        if not gpp.exists() or gpp.stat().st_size < 200:
            failures.append(f"gpp-{st}-{y}")
        if not et.exists() or et.stat().st_size < 200:
            failures.append(f"et-{st}-{y}")
        time.sleep(1)
    log(f"NRT done. missing={failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
