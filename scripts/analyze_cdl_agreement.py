"""County agreement between the 2012-2016 corn-frequency mask and same-year CDL.

Same-year purity is the 30 m corn area divided by the county area. The
frequency layer is the 2012-2016 mean used by the earlier mask. A pixel that
was corn in half of those years is not corn in every later year.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "round3"


def _cdl() -> pd.DataFrame:
    files = list((ROOT / "data_raw" / "gee").glob("cdl_area_*.csv"))
    files += list((ROOT / "data_raw" / "gee_newyears").glob("cdl_area_*.csv"))
    frames = [pd.read_csv(p, dtype={"county_fips": str}) for p in files]
    df = pd.concat(frames, ignore_index=True)
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)
    df["year"] = df["year"].astype(int)
    return df[["county_fips", "year", "state_alpha", "purity"]].drop_duplicates(["county_fips", "year"])


def main() -> int:
    freq = pd.concat(
        [pd.read_csv(p, dtype={"county_fips": str}) for p in (ROOT / "data_raw" / "gee_mask").glob("corn_freq_*.csv")],
        ignore_index=True,
    )
    freq["county_fips"] = freq["county_fips"].astype(str).str.zfill(5)
    freq = freq[freq["state_alpha"].isin(["IA", "IL", "IN", "MN", "NE", "SD"])]
    freq = freq[["county_fips", "freq_mean", "frac_ge_50"]].drop_duplicates("county_fips")
    cdl = _cdl()
    cdl = cdl[cdl["state_alpha"].isin(["IA", "IL", "IN", "MN", "NE", "SD"]) & cdl["year"].between(2017, 2025)]
    m = cdl.merge(freq, on="county_fips", how="inner")
    rows = []
    for year, part in m.groupby("year"):
        rows.append({
            "year": int(year),
            "n": int(len(part)),
            "corr_purity_freq": float(part["purity"].corr(part["freq_mean"])),
            "mae": float(np.mean(np.abs(part["purity"] - part["freq_mean"]))),
            "freq_ge_050_but_purity_lt_050": float(((part["freq_mean"] >= 0.5) & (part["purity"] < 0.5)).mean()),
            "purity_mean": float(part["purity"].mean()),
            "freq_mean": float(part["freq_mean"].mean()),
        })
    # Adjacent-year purity change, the rotation signal at county scale.
    wide = cdl.pivot_table(index="county_fips", columns="year", values="purity")
    flips = []
    for a, b in zip(range(2017, 2025), range(2018, 2026)):
        if a in wide.columns and b in wide.columns:
            both = wide[[a, b]].dropna()
            flips.append({
                "from_year": a,
                "to_year": b,
                "n": int(len(both)),
                "corr": float(both[a].corr(both[b])),
                "share_cross_050": float((((both[a] >= 0.5) & (both[b] < 0.5)) | ((both[a] < 0.5) & (both[b] >= 0.5))).mean()),
            })
    pd.DataFrame(rows).to_csv(OUT / "cdl_frequency_agreement.csv", index=False)
    pd.DataFrame(flips).to_csv(OUT / "cdl_year_to_year.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(flips).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
