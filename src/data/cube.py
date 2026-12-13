from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, ensure_dirs
from src.data.gdd import gdd_bin_labels
from src.data.governance import (
    area_agreement,
    build_lineage,
    data_dictionary,
    governance_quality_score,
    leakage_audit,
    write_lineage,
)
from src.data.splits import add_split_flags


DYNAMIC_FEATURES = [
    "ndvi_median",
    "evi_median",
    "ndre_median",
    "gndvi_median",
    "lswi_median",
    "nirv_median",
    "s2_coverage",
    "lai",
    "fpar",
    "gpp",
    "et",
    "pet",
    "et_pet",
    "gdd",
    "precip",
    "tmean",
    "tmax",
    "vpd",
    "srad",
    "sm_0_7",
    "sm_0_28",
    "heatwave_days",
    "dry_days",
]

STATIC_FEATURES = ["soc_5", "ph_15", "clay_15", "sand_15", "bd_15"]
QUALITY_FEATURES = ["purity", "completeness", "area_agreement", "gqs"]


def _gdd_index(cfg: Config) -> list[str]:
    return gdd_bin_labels(cfg.gdd.bins)


def long_to_tensor_frame(long_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Pivot county-year-gdd_bin rows into one row per county-year-cutoff."""
    bins = list(range(len(cfg.gdd.bins) - 1))
    keys = ["county_fips", "year", "cutoff"]
    pieces = [long_df[keys].drop_duplicates()]
    for feat in DYNAMIC_FEATURES:
        if feat not in long_df.columns:
            continue
        wide = long_df.pivot_table(index=keys, columns="gdd_bin", values=feat, aggfunc="mean")
        wide = wide.reindex(columns=bins)
        wide.columns = [f"{feat}_t{int(c)}" for c in wide.columns]
        pieces.append(wide.reset_index())
    out = pieces[0]
    for part in pieces[1:]:
        out = out.merge(part, on=keys, how="left")
    static_cols = [c for c in STATIC_FEATURES + ["lat", "lon", "state_alpha"] if c in long_df.columns]
    aef_cols = [c for c in long_df.columns if c.startswith("aef_") and c != "aef_year"]
    extra = long_df[keys + static_cols + aef_cols + [c for c in QUALITY_FEATURES + ["yield_kg_ha", "harvested_ha", "cdl_area_ha", "aef_year"] if c in long_df.columns]]
    extra = extra.drop_duplicates(keys)
    out = out.merge(extra, on=keys, how="left")
    return out


def attach_governance(samples: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = samples.copy()
    if "area_agreement" not in out.columns:
        out["area_agreement"] = area_agreement(out["cdl_area_ha"], out["harvested_ha"])
    out["purity"] = out["purity"].clip(0, 1)
    out["completeness"] = out["completeness"].clip(0, 1)
    out["gqs"] = governance_quality_score(
        out["purity"],
        out["completeness"],
        out["area_agreement"],
        alpha=float(cfg.governance.alpha),
        beta=float(cfg.governance.beta),
        gamma=float(cfg.governance.gamma),
    )
    return out


def build_processed_cube(long_df: pd.DataFrame, cfg: Config, tag: str = "real") -> Path:
    paths = ensure_dirs()
    audited = leakage_audit(long_df, cfg.study.primary_cutoff)
    if audited["leakage_flag"].any() or audited.get("aef_leakage_flag", pd.Series(False)).any():
        leak_path = paths["meta"] / f"leakage_flags_{tag}.csv"
        audited.loc[audited["leakage_flag"] | audited.get("aef_leakage_flag", False)].to_csv(leak_path, index=False)
    samples = long_to_tensor_frame(long_df, cfg)
    samples = attach_governance(samples, cfg)
    samples = add_split_flags(samples, cfg)
    out = paths["cube"] / f"county_year_cutoff_{tag}.parquet"
    csv_out = paths["cube"] / f"county_year_cutoff_{tag}.csv"
    samples.to_csv(csv_out, index=False)
    try:
        samples.to_parquet(out, index=False)
    except Exception:
        out = csv_out
    data_dictionary().to_csv(paths["meta"] / "data_dictionary.csv", index=False)
    write_lineage(
        paths["meta"] / f"lineage_{tag}.json",
        build_lineage(
            cfg.to_dict(),
            script_hash="src.data.cube",
            extra={"n_samples": int(len(samples)), "tag": tag, "gdd_bins": _gdd_index(cfg)},
        ),
    )
    return out


def load_cube(tag: str = "real") -> pd.DataFrame:
    paths = ensure_dirs()
    parquet = paths["cube"] / f"county_year_cutoff_{tag}.parquet"
    csv = paths["cube"] / f"county_year_cutoff_{tag}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv, dtype={"county_fips": str})
    raise FileNotFoundError(f"No processed cube for tag={tag}")


def feature_columns(samples: pd.DataFrame, cfg: Config) -> dict[str, list[str]]:
    n_bins = len(cfg.gdd.bins) - 1
    temporal = []
    for feat in DYNAMIC_FEATURES:
        cols = [f"{feat}_t{i}" for i in range(n_bins) if f"{feat}_t{i}" in samples.columns]
        if len(cols) == n_bins:
            temporal.append(feat)
    static = [c for c in STATIC_FEATURES if c in samples.columns]
    aef = [c for c in samples.columns if c.startswith("aef_") and c != "aef_year"]
    return {"temporal_names": temporal, "static": static, "aef": aef}


def stack_temporal(samples: pd.DataFrame, temporal_names: list[str], n_bins: int) -> np.ndarray:
    arrays = []
    for feat in temporal_names:
        cols = [f"{feat}_t{i}" for i in range(n_bins)]
        arrays.append(samples[cols].to_numpy(dtype=np.float32))
    # [N, F, T] -> [N, T, F]
    stacked = np.stack(arrays, axis=1)
    return np.transpose(stacked, (0, 2, 1))
