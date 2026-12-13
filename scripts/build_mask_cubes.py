"""Replace August MODIS stage values in a copy of the frozen cube.

The source cube is not modified. Month-to-GDD assignment uses the same
month-median rule as src.data.ingest_gee._map_modis_or_s2.

Mask cubes clear August stage values for counties present in the new export,
then fill only the bins the month-median rule assigns. A bin the new series
does not cover stays missing. It is not left as the unmasked county mean.

The non-gap-filled cube replaces August GPP only. ET and PET stay on the
gap-filled product. Collection 6 supplies 2017-2020 and collection 061
supplies 2021-2025.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.data.ingest_gee import _map_modis_or_s2, _read_glob  # noqa: E402

MASK = ROOT / "data_raw" / "gee_mask"
CUBE = ROOT / "data_processed" / "cube"
MONTHS = (4, 5, 6, 7)
VALUE_NAMES = ("gpp", "fpar", "lai", "et", "pet", "gpp_nrt", "et_nrt", "pet_nrt")


def _era5() -> pd.DataFrame:
    frames = []
    for folder in (ROOT / "data_raw" / "gee", ROOT / "data_raw" / "gee_newyears"):
        part = _read_glob(folder, "era5_daily_*_0801.csv")
        if not part.empty:
            frames.append(part)
    if not frames:
        raise FileNotFoundError("no August ERA5 files")
    out = pd.concat(frames, ignore_index=True)
    out["cutoff"] = out["cutoff"].astype(str)
    return out[out["cutoff"].eq("08-01")].copy()


def _from_files(files: list[Path], mode: str) -> pd.DataFrame:
    if not files:
        return pd.DataFrame()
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
        for name in VALUE_NAMES:
            if mode == "weighted":
                vw, w = f"{name}_m{month:02d}_vw", f"{name}_m{month:02d}_w"
                if vw not in raw.columns:
                    continue
                keep[name] = raw[vw] / raw[w].where(raw[w] > 0)
            else:
                col = f"{name}_m{month:02d}"
                if col not in raw.columns:
                    continue
                keep[name] = raw[col]
        rows.append(pd.DataFrame(keep))
    return pd.concat(rows, ignore_index=True)


def _long(mode: str) -> pd.DataFrame:
    files = sorted(MASK.glob(f"modis_{mode}_*_0801.csv"))
    if not files:
        raise FileNotFoundError(mode)
    return _from_files(files, mode)


def _nrt_long() -> pd.DataFrame:
    county = _long("county")
    if "gpp_nrt" not in county.columns:
        raise FileNotFoundError("county export has no gpp_nrt")
    v061 = county.loc[county["gpp_nrt"].notna(), ["county_fips", "year", "cutoff", "feature_date", "gpp_nrt"]].rename(
        columns={"gpp_nrt": "gpp"}
    )
    c6 = _from_files(sorted(MASK.glob("modis_c6nrt_*_0801.csv")), "county")
    frames = []
    if not c6.empty and "gpp_nrt" in c6.columns:
        frames.append(c6.loc[c6["gpp_nrt"].notna(), ["county_fips", "year", "cutoff", "feature_date", "gpp_nrt"]].rename(
            columns={"gpp_nrt": "gpp"}
        ))
    frames.append(v061)
    long = pd.concat(frames, ignore_index=True)
    long = long.drop_duplicates(["county_fips", "year", "feature_date"], keep="last")
    return long


def _apply(base: pd.DataFrame, mapped: pd.DataFrame, columns: list[str], tag: str, clear_august: bool) -> Path:
    out = base.copy().reset_index(drop=True)
    out["county_fips"] = out["county_fips"].astype(str).str.zfill(5)
    out["cutoff"] = out["cutoff"].astype(str)
    out["year"] = out["year"].astype(int)
    mapped = mapped.copy()
    mapped["county_fips"] = mapped["county_fips"].astype(str).str.zfill(5)
    mapped["cutoff"] = mapped["cutoff"].astype(str)
    mapped["year"] = mapped["year"].astype(int)
    mapped["gdd_bin"] = mapped["gdd_bin"].astype(int)
    before = out["gpp_t3"].copy() if "gpp_t3" in out.columns else None
    keys = mapped[["county_fips", "year", "cutoff"]].drop_duplicates()
    n_replaced = 0
    for col in columns:
        if col not in mapped.columns:
            continue
        stage_cols = [f"{col}_t{i}" for i in range(8) if f"{col}_t{i}" in out.columns]
        if clear_august and stage_cols:
            hit = out.merge(keys.assign(_hit=1), on=["county_fips", "year", "cutoff"], how="left")
            mark = hit["_hit"].eq(1).to_numpy() & out["cutoff"].eq("08-01").to_numpy()
            out.loc[mark, stage_cols] = np.nan
        wide = mapped.pivot_table(
            index=["county_fips", "year", "cutoff"],
            columns="gdd_bin",
            values=col,
            aggfunc="mean",
            dropna=False,
        ).reset_index()
        wide["cutoff"] = wide["cutoff"].astype(str)
        wide["year"] = wide["year"].astype(int)
        rename = {}
        for bin_id in list(wide.columns):
            if bin_id in {"county_fips", "year", "cutoff"}:
                continue
            rename[bin_id] = f"{col}_t{int(bin_id)}"
        wide = wide.rename(columns=rename)
        merged = out[["county_fips", "year", "cutoff"]].merge(wide, on=["county_fips", "year", "cutoff"], how="left")
        for stage in stage_cols:
            if stage not in merged.columns:
                continue
            src = merged[stage]
            mask = out["cutoff"].eq("08-01") & src.notna()
            n_replaced += int(mask.sum())
            out.loc[mask.to_numpy(), stage] = src.loc[mask].to_numpy()
    if {"et", "pet"} & set(columns):
        august = out["cutoff"].eq("08-01").to_numpy()
        for i in range(8):
            et, pet = f"et_t{i}", f"pet_t{i}"
            if et in out.columns and pet in out.columns:
                out.loc[august, f"et_pet_t{i}"] = (out.loc[august, et] / out.loc[august, pet].clip(lower=1e-3)).to_numpy()
    july = out["cutoff"].eq("07-01")
    if before is not None and july.any():
        delta = (out.loc[july, "gpp_t3"] - before.loc[july]).abs().fillna(0)
        if float(delta.max()) > 1e-8:
            raise SystemExit(f"{tag} changed July GPP")
    dest = CUBE / f"county_year_cutoff_{tag}.parquet"
    out.to_parquet(dest, index=False)
    august_test = out["cutoff"].eq("08-01") & out["year"].between(2023, 2025)
    finite = float(out.loc[august_test, "gpp_t3"].notna().mean()) if "gpp_t3" in out.columns else float("nan")
    changed = None
    if before is not None:
        both = august_test & before.notna() & out["gpp_t3"].notna()
        if both.any():
            changed = float((out.loc[both, "gpp_t3"] - before.loc[both]).abs().mean())
    years = sorted(int(y) for y in mapped["year"].unique())
    print(f"wrote {dest.name} replaced_cells={n_replaced} aug2023_25_gpp_t3_finite={finite:.3f} mean_abs_change={changed} years={years}", flush=True)
    (CUBE / f"{tag}_coverage.json").write_text(
        json.dumps({"tag": tag, "years": years, "replaced_cells": n_replaced, "aug_test_gpp_t3_finite": finite, "mean_abs_gpp_t3_change": changed}),
        encoding="utf-8",
    )
    return dest


def main() -> int:
    cfg = load_config("phase1_real")
    era5 = _era5()
    base = load_cube("rev_confirm")
    for mode, columns, tag, clear in (
        ("weighted", ["gpp", "fpar", "lai", "et", "pet"], "mask_weighted", True),
        ("pure50", ["gpp", "fpar", "lai", "et", "pet"], "mask_pure50", True),
    ):
        mapped = _map_modis_or_s2(_long(mode), era5, cfg, columns)
        _apply(base, mapped, columns, tag, clear)
    nrt = _nrt_long()
    mapped = _map_modis_or_s2(nrt, era5, cfg, ["gpp"])
    _apply(base, mapped, ["gpp"], "nrt_gpp_swap", False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
