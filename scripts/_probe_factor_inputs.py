"""Inspect whether a fair factorial and an APAR arm can be built from the stored cubes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.cube import load_cube  # noqa: E402

for tag in ("rev_strict", "rev_confirm"):
    df = load_cube(tag)
    print("TAG", tag, "rows", len(df), "cols", len(df.columns))
    print("years", sorted(df["year"].unique())[:12], "...", sorted(df["year"].unique())[-3:])
    print("cutoffs", sorted(df["cutoff"].astype(str).unique()))
    for name in ("fpar", "srad", "gpp", "purity", "completeness", "gqs", "cdl_area_ha", "harvested_ha"):
        cols = [c for c in df.columns if c == name or c.startswith(name + "_t")]
        if not cols:
            print(f"  {name}: MISSING")
            continue
        if name in ("fpar", "srad", "gpp"):
            arr = df[cols].to_numpy(dtype=float)
            print(
                f"  {name}: n={len(cols)} finite={np.isfinite(arr).mean():.3f} "
                f"min={np.nanmin(arr):.4g} med={np.nanmedian(arr):.4g} max={np.nanmax(arr):.4g} "
                f"std={np.nanstd(arr):.4g}"
            )
        else:
            s = pd.to_numeric(df[name], errors="coerce")
            print(
                f"  {name}: finite={s.notna().mean():.3f} min={s.min():.4g} med={s.median():.4g} "
                f"max={s.max():.4g}"
            )
    sub = df[df["cutoff"].astype(str).eq("08-01")]
    print("  aug1 rows", len(sub), "purity describe")
    if "purity" in sub.columns:
        print(sub["purity"].describe().to_string())
