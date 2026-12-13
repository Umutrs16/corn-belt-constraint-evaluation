"""GEE exports for the 2026-09-28 revision (strict L1 window, t-1 CDL soil mask, new years).

Subcommands
  audit         composite calendars + per-year asset evidence for MCD15A3H / MOD17A2HGF / MOD16A2GF
  strict_final  re-export only the last pre-cutoff MODIS window, keeping composites whose
                coverage ends before the cutoff (time_start + period - 1 < cutoff)
  solus_prev    SOLUS soil means under the previous-year CDL corn mask (no same-year CDL)
  newyears      2023-2024 CDL / ERA5 / MODIS (strict windows) for the frozen confirmatory test

The original getInfo exporter (scripts/download_gee_mvp.py) is reused for county geometry,
ERA5 and CDL so that feature definitions stay identical.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_gee_mvp import (  # noqa: E402
    CORN,
    PHASE1,
    PROJECT,
    counties,
    fc_to_df,
    log,
    pull_cdl,
    pull_era5,
)

PRODUCTS = {
    "lai": ("MODIS/061/MCD15A3H", {"Lai": ("lai", 0.1), "Fpar": ("fpar", 0.01)}, 4),
    "gpp": ("MODIS/061/MOD17A2HGF", {"Gpp": ("gpp", 0.0001)}, 8),
    "et": ("MODIS/061/MOD16A2GF", {"ET": ("et", 0.1), "PET": ("pet", 0.1)}, 8),
}
DEV_YEARS = list(range(2017, 2023))
NEW_YEARS = [2023, 2024, 2025]
DEV_CUTOFFS = ["06-15", "07-01", "07-15", "08-01"]
NEW_CUTOFFS = ["07-01", "08-01"]
STRICT_DIR = ROOT / "data_raw" / "gee_strict_final"
NEW_DIR = ROOT / "data_raw" / "gee_newyears"
AUDIT_DIR = ROOT / "results" / "review_rev"


def windows(year: int, cutoff: str) -> list[tuple[str, str]]:
    out = []
    month = 4
    cutoff_month = int(cutoff.split("-")[0])
    while month <= cutoff_month:
        t0 = f"{year}-{month:02d}-01"
        t1 = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"
        if t1 > f"{year}-{cutoff}":
            t1 = f"{year}-{cutoff}"
        if t0 >= t1:
            break
        out.append((t0, t1))
        month += 1
    return out


def strict_end(t1: str, year: int, cutoff: str, period: int) -> str:
    """Exclusive upper bound on time_start so that the composite ends before the cutoff."""
    c = date.fromisoformat(f"{year}-{cutoff}")
    bound = c - timedelta(days=period - 1)
    return min(date.fromisoformat(t1), bound).isoformat()


def modis_window_table(name: str, state: str, sf: str, year: int, cutoff: str, t0: str, t1: str, strict: bool) -> pd.DataFrame:
    cid, band_map, period = PRODUCTS[name]
    feats = counties(sf).map(lambda f: f.set({"year": year, "cutoff": cutoff}))
    end = strict_end(t1, year, cutoff, period) if strict else t1
    src = ee.ImageCollection(cid).filterDate(t0, end).filterBounds(feats)
    img = src.select(list(band_map.keys())).mean()
    renamed = [img.select(raw).multiply(scale).rename(out_name) for raw, (out_name, scale) in band_map.items()]
    table = ee.Image.cat(renamed).reduceRegions(collection=feats, reducer=ee.Reducer.mean(), scale=500, tileScale=4)
    df = fc_to_df(table, {"feature_date": t0, "dekad_end": t1, "product": name, "state_alpha": state})
    if name == "gpp" and "gpp" not in df.columns and "mean" in df.columns:
        df = df.rename(columns={"mean": "gpp"})
    if name == "et" and {"et", "pet"}.issubset(df.columns):
        df["et_pet"] = df["et"] / df["pet"].clip(lower=1e-3)
    df["strict_time_start_end"] = end
    return df


def _retry(fn, label: str, retries: int = 5):
    delay = 6
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            log(f"WARN {label} try {attempt}/{retries}: {str(exc)[:160]}")
            if attempt == retries:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 90)


def job_strict_final(name: str, state: str, sf: str, year: int, cutoff: str) -> str:
    dest = STRICT_DIR / f"modis_{name}_{sf}_{year}_{cutoff.replace('-', '')}_final.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return f"skip {dest.name}"
    t0, t1 = windows(year, cutoff)[-1]
    df = _retry(lambda: modis_window_table(name, state, sf, year, cutoff, t0, t1, strict=True), dest.name)
    df.to_csv(dest, index=False)
    return f"ok {dest.name} n={len(df)}"


def job_modis_all(name: str, state: str, sf: str, year: int, cutoff: str, out: Path) -> str:
    dest = out / f"modis_{name}_{sf}_{year}_{cutoff.replace('-', '')}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return f"skip {dest.name}"
    frames = []
    for t0, t1 in windows(year, cutoff):
        frames.append(_retry(lambda t0=t0, t1=t1: modis_window_table(name, state, sf, year, cutoff, t0, t1, strict=True), f"{dest.name} {t0}"))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(dest, index=False)
    return f"ok {dest.name} n={len(df)}"


def job_solus_prev(state: str, sf: str, year: int, out: Path) -> str:
    dest = out / f"solus_prev_{sf}_{year}.csv"
    if dest.exists() and dest.stat().st_size > 200:
        return f"skip {dest.name}"

    def run():
        cdl = ee.ImageCollection("USDA/NASS/CDL").filter(ee.Filter.calendarRange(year - 1, year - 1, "year")).first()
        corn = cdl.select("cropland").eq(CORN)
        soil = (
            ee.Image("USDA/SOLUS100/V0/soc").select("r_5_cm_p").rename("soc_5")
            .addBands(ee.Image("USDA/SOLUS100/V0/ph1to1h2o").select("r_15_cm_p").rename("ph_15"))
            .addBands(ee.Image("USDA/SOLUS100/V0/claytotal").select("r_15_cm_p").rename("clay_15"))
            .addBands(ee.Image("USDA/SOLUS100/V0/sandtotal").select("r_15_cm_p").rename("sand_15"))
            .addBands(ee.Image("USDA/SOLUS100/V0/dbovendry").select("r_15_cm_p").rename("bd_15"))
            .updateMask(corn)
        )
        table = soil.reduceRegions(collection=counties(sf).map(lambda f: f.set("year", year)), reducer=ee.Reducer.mean(), scale=100, tileScale=2)
        df = fc_to_df(table, {"state_alpha": state, "mask_cdl_year": year - 1})
        keep = [c for c in ["county_fips", "year", "state_alpha", "mask_cdl_year", "soc_5", "ph_15", "clay_15", "sand_15", "bd_15"] if c in df.columns]
        return df[keep]

    df = _retry(run, dest.name)
    df.to_csv(dest, index=False)
    return f"ok {dest.name} n={len(df)}"


def run_pool(jobs: list, workers: int) -> list[str]:
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, *args): args for fn, *args in [(j[0], *j[1:]) for j in jobs]}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                msg = fut.result()
            except Exception as exc:  # noqa: BLE001
                msg = f"FAIL {futs[fut]}: {str(exc)[:200]}"
            results.append(msg)
            if i % 10 == 0 or msg.startswith("FAIL"):
                log(f"[{i}/{len(jobs)}] {msg}")
    return results


def cmd_audit() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cal_rows, ev_rows = [], []
    for name, (cid, _, period) in PRODUCTS.items():
        for year in DEV_YEARS + NEW_YEARS:
            col = ee.ImageCollection(cid).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            info = ee.Dictionary({
                "n_year": col.size(),
                "idx": col.aggregate_array("system:index"),
                "t": col.aggregate_array("system:time_start"),
            }).getInfo()
            dates = [datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).date().isoformat() for t in info["t"]]
            season = [d for d in dates if f"{year}-04-01" <= d < f"{year}-09-01"]
            iowa = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("STUSPS", "IA")).geometry()
            band = list(PRODUCTS[name][1].keys())[0]
            july = col.filterDate(f"{year}-07-01", f"{year}-08-01").select(band).mean()
            stat = july.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), iowa, 5000, maxPixels=1e9).getInfo()
            ev_rows.append({
                "product": name, "collection": cid, "year": year, "n_images_year": info["n_year"],
                "first_date": min(dates) if dates else "", "last_date": max(dates) if dates else "",
                "n_images_apr_aug": len(season), "first_index": info["idx"][0] if info["idx"] else "",
                "last_index": info["idx"][-1] if info["idx"] else "",
                f"iowa_july_mean_raw_{band}": stat.get(f"{band}_mean"), "iowa_july_valid_pixels_5km": stat.get(f"{band}_count"),
            })
            for d in season:
                s = date.fromisoformat(d)
                cal_rows.append({"product": name, "year": year, "time_start": d, "period_days": period,
                                 "coverage_end": (s + timedelta(days=period - 1)).isoformat()})
            log(f"audit {name} {year}: n={info['n_year']} season={len(season)}")
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(AUDIT_DIR / "gee_composite_calendar.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(AUDIT_DIR / "gee_asset_evidence.csv", index=False)

    rows = []
    for name, (_, _, period) in PRODUCTS.items():
        for year in DEV_YEARS + NEW_YEARS:
            sub = cal[(cal["product"] == name) & (cal["year"] == year)]
            for cutoff in DEV_CUTOFFS:
                t0, t1 = windows(year, cutoff)[-1]
                inc = sub[(sub["time_start"] >= t0) & (sub["time_start"] < t1)]
                c = date.fromisoformat(f"{year}-{cutoff}")
                over = [(date.fromisoformat(e) - c).days + 1 for e in inc["coverage_end"] if date.fromisoformat(e) >= c]
                rows.append({
                    "product": name, "year": year, "cutoff": cutoff, "final_window": f"{t0}..{t1}",
                    "n_composites_original": int(len(inc)), "n_straddling": int(len(over)),
                    "days_after_cutoff_max": int(max(over)) if over else 0,
                    "straddle_share_of_window_composites": round(len(over) / max(len(inc), 1), 3),
                    "post_cutoff_day_share_of_window": round(sum(over) / max(len(inc) * period, 1), 3),
                    "n_composites_strict": int(len(inc) - len(over)),
                })
    pd.DataFrame(rows).to_csv(AUDIT_DIR / "l1_straddle_audit.csv", index=False)
    log("audit written")


def cmd_strict_final(workers: int) -> None:
    STRICT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(job_strict_final, name, st, sf, y, c) for name in PRODUCTS for st, sf in PHASE1.items() for y in DEV_YEARS for c in DEV_CUTOFFS]
    res = run_pool(jobs, workers)
    (STRICT_DIR / "_strict_final_log.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"strict_final done fails={sum(r.startswith('FAIL') for r in res)}")


def cmd_solus_prev(workers: int) -> None:
    STRICT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(job_solus_prev, st, sf, y, STRICT_DIR) for st, sf in PHASE1.items() for y in DEV_YEARS + NEW_YEARS]
    res = run_pool(jobs, workers)
    (STRICT_DIR / "_solus_prev_log.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"solus_prev done fails={sum(r.startswith('FAIL') for r in res)}")


def cmd_newyears(workers: int) -> None:
    NEW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for st, sf in PHASE1.items():
        for y in NEW_YEARS:
            jobs.append((lambda st=st, sf=sf, y=y: (_retry(lambda: pull_cdl(st, sf, y, NEW_DIR), f"cdl {st} {y}"), f"ok cdl {st} {y}")[1],))
            for c in NEW_CUTOFFS:
                jobs.append((lambda st=st, sf=sf, y=y, c=c: (_retry(lambda: pull_era5(st, sf, y, c, NEW_DIR), f"era5 {st} {y} {c}"), f"ok era5 {st} {y} {c}")[1],))
                for name in PRODUCTS:
                    jobs.append((job_modis_all, name, st, sf, y, c, NEW_DIR))
    res = run_pool(jobs, workers)
    (NEW_DIR / "_newyears_log.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"newyears done fails={sum(r.startswith('FAIL') for r in res)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "strict_final", "solus_prev", "newyears"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    ee.Initialize(project=PROJECT)
    if args.cmd == "audit":
        cmd_audit()
    elif args.cmd == "strict_final":
        cmd_strict_final(args.workers)
    elif args.cmd == "solus_prev":
        cmd_solus_prev(args.workers)
    else:
        cmd_newyears(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
