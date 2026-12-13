"""Audit of the GPP export column-name defect (`mean` vs `gpp`) in the original cube."""
import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw" / "gee"
CUBE = ROOT / "data_processed" / "cube"
OUT = ROOT / "results" / "review_rev"
PATTERN = re.compile(r"^modis_gpp_(17|18|19|27|31|46)_(201[7-9]|202[0-2])_(\d{4})\.csv$")
KEY = ["county_fips", "feature_date", "dekad_end"]


def raw_files():
    rows = []
    for path in sorted(RAW.glob("modis_gpp_*.csv")):
        m = PATTERN.match(path.name)
        if not m:
            continue
        header = path.open(encoding="utf-8").readline().strip().split(",")
        column = "gpp" if "gpp" in header else "mean" if "mean" in header else "none"
        rows.append({
            "file": path.name, "statefp": m.group(1), "year": int(m.group(2)), "cutoff": m.group(3),
            "value_column": column,
            "mtime": dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        })
    return pd.DataFrame(rows)


def paired_values(files):
    frames = {"mean": [], "gpp": []}
    for rec in files.itertuples():
        df = pd.read_csv(RAW / rec.file, usecols=KEY + [rec.value_column])
        frames[rec.value_column].append(df.rename(columns={rec.value_column: "value"}))
    a = pd.concat(frames["mean"]).drop_duplicates(KEY)
    b = pd.concat(frames["gpp"]).drop_duplicates(KEY)
    both = a.merge(b, on=KEY, suffixes=("_mean", "_gpp")).dropna()
    diff = (both["value_mean"] - both["value_gpp"]).abs()
    return {"n_pairs": int(len(both)), "max_abs_diff": float(diff.max()) if len(both) else None}


def cube_coverage(tag):
    d = pd.read_parquet(CUBE / f"county_year_cutoff_{tag}.parquet")
    gpp = d[[f"gpp_t{i}" for i in range(8)]].fillna(0)
    missing = ~(gpp != 0).any(axis=1)
    iowa = d["county_fips"].astype(str).str.zfill(5).str[:2] == "19"
    out = []
    for cutoff in ["06-15", "07-01", "07-15", "08-01"]:
        sel = d["cutoff"] == cutoff
        out.append({
            "cube": tag, "cutoff": cutoff, "n": int(sel.sum()),
            "n_gpp_missing": int((missing & sel).sum()),
            "n_iowa": int((iowa & sel).sum()), "n_iowa_gpp_missing": int((missing & sel & iowa).sum()),
        })
    return out


def main():
    files = raw_files()
    files.to_csv(OUT / "gpp_export_files.csv", index=False)
    coverage = pd.DataFrame([r for tag in ["real", "rev_orig", "rev_strict"] for r in cube_coverage(tag)])
    coverage.to_csv(OUT / "gpp_coverage_audit.csv", index=False)
    summary = {
        "n_files": int(len(files)),
        "by_column": {
            col: {
                "n": int(len(g)), "first_mtime": g["mtime"].min(), "last_mtime": g["mtime"].max(),
                "cutoffs": g["cutoff"].value_counts().sort_index().to_dict(),
            }
            for col, g in files.groupby("value_column")
        },
        "paired_mean_vs_gpp": paired_values(files),
        "defect_code": "src/data/ingest_gee.py: rename mean->gpp only if 'gpp' not in concatenated columns",
        "fix_code": "scripts/build_revision_cubes.py: gpp = gpp.fillna(mean) when both columns exist",
        "missing_by_cube": coverage.groupby("cube")[["n", "n_gpp_missing"]].sum().to_dict(orient="index"),
    }
    (OUT / "gpp_column_audit.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
