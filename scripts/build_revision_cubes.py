"""Build the analysis cubes used in the 2026-09-28 revision from raw GEE CSVs.

orig         original exports, four development cutoffs (reproduces county_year_cutoff_real)
fix          orig with GPP read from the "mean" column where the single-band export named it so
             (60 of 156 original GPP files; without this all 08-01 GPP and Iowa 07-01/07-15 GPP are empty)
fixstrict    fix with the last pre-cutoff MODIS window replaced by the strict export
             (composites kept only if time_start + period - 1 < cutoff)
strict       fixstrict with SOLUS soil means taken under the previous-year CDL corn mask
confirm      strict for 2017-2022 plus 2023-2025 exports built with the same code;
             labels: CropNet/NASS for 2017-2022 (as in development), Quick Stats bulk for 2023-2025
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.data.ingest_gee as ingest  # noqa: E402
from src.config import ensure_dirs, load_config  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

RAW = ROOT / "data_raw" / "gee"
STRICT = ROOT / "data_raw" / "gee_strict_final"
NEW = ROOT / "data_raw" / "gee_newyears"
STAGE = ROOT / "data_processed" / "revision_src"
DEV_CUTOFFS = ["06-15", "07-01", "07-15", "08-01"]
PRODUCTS = ["lai", "gpp", "et"]


def _read(folder: Path, pattern: str) -> pd.DataFrame:
    files = sorted(folder.glob(pattern))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_csv(p, dtype={"county_fips": str, "cutoff": str}, low_memory=False) for p in files]
    out = pd.concat(frames, ignore_index=True)
    out["county_fips"] = out["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    return out


def _dev_cutoff(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["cutoff"].astype(str).isin(DEV_CUTOFFS)].copy()


def _modis(folder: Path, name: str, dev_only: bool = True, fix_gpp: bool = True) -> pd.DataFrame:
    df = _read(folder, f"modis_{name}_*.csv")
    if df.empty:
        return df
    if name == "gpp" and "mean" in df.columns:
        if "gpp" not in df.columns:
            df = df.rename(columns={"mean": "gpp"})
        elif fix_gpp:
            df["gpp"] = df["gpp"].fillna(df["mean"])
    return _dev_cutoff(df) if dev_only else df


def _replace_final(orig: pd.DataFrame, strict: pd.DataFrame) -> pd.DataFrame:
    final_date = orig["year"].astype(int).astype(str) + "-" + orig["cutoff"].astype(str)
    keep = orig[orig["dekad_end"].astype(str).ne(final_date)]
    strict = strict[[c for c in orig.columns if c in strict.columns]]
    return pd.concat([keep, strict], ignore_index=True)


def stage(kind: str) -> Path:
    folder = STAGE / kind
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.csv"):
        old.unlink()
    era5 = _dev_cutoff(_read(RAW, "era5_daily_*.csv"))
    cdl = _read(RAW, "cdl_area_*.csv")
    aef = _read(RAW, "aef_tminus1_*.csv")
    soil = _read(RAW, "solus_*.csv")
    modis = {n: _modis(RAW, n, fix_gpp=kind != "orig") for n in PRODUCTS}
    if kind in {"fixstrict", "strict", "confirm"}:
        for n in PRODUCTS:
            modis[n] = _replace_final(modis[n], _modis(STRICT, n))
    if kind in {"strict", "confirm"}:
        prev = _read(STRICT, "solus_prev_*.csv")
        soil = prev[prev["year"].astype(int) <= 2022].copy()
    if kind == "confirm":
        era5 = pd.concat([era5, _read(NEW, "era5_daily_*.csv")], ignore_index=True)
        cdl = pd.concat([cdl, _read(NEW, "cdl_area_*.csv")], ignore_index=True)
        prev = _read(STRICT, "solus_prev_*.csv")
        soil = pd.concat([soil, prev[prev["year"].astype(int) >= 2023]], ignore_index=True)
        for n in PRODUCTS:
            modis[n] = pd.concat([modis[n], _modis(NEW, n, dev_only=False)], ignore_index=True)
    era5.to_csv(folder / "era5_daily_all.csv", index=False)
    cdl.to_csv(folder / "cdl_area_all.csv", index=False)
    soil.to_csv(folder / "solus_all.csv", index=False)
    if not aef.empty and kind != "confirm":
        aef.to_csv(folder / "aef_tminus1_all.csv", index=False)
    for n in PRODUCTS:
        modis[n].to_csv(folder / f"modis_{n}_all.csv", index=False)
    return folder


def confirm_labels() -> pd.DataFrame:
    dev = pd.read_csv(ROOT / "data_raw" / "nass" / "county_year_label.csv", dtype={"county_fips": str})
    qs = pd.read_csv(ROOT / "data_raw" / "nass_qs" / "county_year_label_qs.csv", dtype={"county_fips": str})
    qs = qs[qs["year"].between(2023, 2025)]
    cols = ["county_fips", "year", "state_alpha", "yield_kg_ha", "harvested_ha"]
    dev = dev[cols].assign(label_source="CropNet/NASS (development snapshot)")
    qs = qs[cols].assign(label_source="NASS Quick Stats bulk qs.crops_20260926")
    return pd.concat([dev, qs], ignore_index=True)


def build(kind: str) -> Path:
    cfg = load_config("phase1_real")
    folder = stage(kind)
    if kind == "confirm":
        labels = confirm_labels()
        ingest.load_labels = lambda _cfg=None: labels
        cfg.splits.train_years = [2017, 2018, 2019, 2020, 2021]
        cfg.splits.val_years = [2022]
        cfg.splits.test_years = [2023, 2024, 2025]
    return ingest.ingest_gee_exports(cfg, folder=folder, tag=f"rev_{kind}")


def compare_orig() -> dict:
    new = load_cube("rev_orig")
    old = load_cube("real")
    old = old[old["cutoff"].astype(str).isin(DEV_CUTOFFS)]
    keys = ["county_fips", "year", "cutoff"]
    m = old.merge(new, on=keys, suffixes=("_old", "_new"))
    feats = [c[:-4] for c in m.columns if c.endswith("_old") and c[:-4] + "_new" in m.columns]
    diffs = {}
    for f in feats:
        a, b = m[f + "_old"], m[f + "_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            d = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float)))) if len(m) else 0.0
            if d > 1e-6:
                diffs[f] = d
    rec = {"n_old": int(len(old)), "n_new": int(len(new)), "n_matched": int(len(m)), "max_abs_diff_nonzero": diffs}
    print(json.dumps(rec, indent=1))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", nargs="+", choices=["orig", "fix", "fixstrict", "strict", "confirm", "compare"])
    args = ap.parse_args()
    ensure_dirs()
    for kind in args.kinds:
        if kind == "compare":
            rec = compare_orig()
            out = ROOT / "results" / "review_rev"
            out.mkdir(parents=True, exist_ok=True)
            (out / "cube_reproduction_check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            continue
        path = build(kind)
        print(f"built {kind}: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
