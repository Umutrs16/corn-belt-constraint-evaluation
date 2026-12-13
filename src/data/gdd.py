from __future__ import annotations

import numpy as np
import pandas as pd


def truncated_temperature(tmin_c: np.ndarray, tmax_c: np.ndarray, tbase: float, tupper: float) -> np.ndarray:
    tmin = np.clip(np.asarray(tmin_c, dtype=float), tbase, tupper)
    tmax = np.clip(np.asarray(tmax_c, dtype=float), tbase, tupper)
    return (tmin + tmax) / 2.0


def growing_degree_days(
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    tbase: float = 10.0,
    tupper: float = 30.0,
) -> np.ndarray:
    """Corn GDD with 10/30 C truncation. Daily values, never negative."""
    tavg = truncated_temperature(tmin_c, tmax_c, tbase, tupper)
    return np.maximum(tavg - tbase, 0.0)


def assign_gdd_bin(cum_gdd: np.ndarray, edges: list[int] | np.ndarray) -> np.ndarray:
    edges = np.asarray(edges, dtype=float)
    # right=False keeps the last edge as a closed bin via clip
    idx = np.digitize(cum_gdd, edges[1:-1], right=False)
    return np.clip(idx, 0, len(edges) - 2)


def gdd_bin_labels(edges: list[int] | np.ndarray) -> list[str]:
    edges = list(edges)
    return [f"{int(a)}-{int(b)}" for a, b in zip(edges[:-1], edges[1:])]


def temperature_suitability(tmean_c: np.ndarray, t_opt: float = 28.0, t_min: float = 10.0, t_max: float = 38.0) -> np.ndarray:
    """Simple triangular temperature response used by the physics head."""
    t = np.asarray(tmean_c, dtype=float)
    left = (t - t_min) / max(t_opt - t_min, 1e-6)
    right = (t_max - t) / max(t_max - t_opt, 1e-6)
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def map_dekads_to_gdd_bins(
    daily: pd.DataFrame,
    feature_rows: pd.DataFrame,
    date_col: str,
    value_cols: list[str],
    edges: list[int],
    tbase: float = 10.0,
    tupper: float = 30.0,
) -> pd.DataFrame:
    """Aggregate irregular observations onto GDD bins using daily ERA5 GDD."""
    daily = daily.copy()
    daily[date_col] = pd.to_datetime(daily[date_col])
    daily["gdd"] = growing_degree_days(daily["tmin_c"].to_numpy(), daily["tmax_c"].to_numpy(), tbase, tupper)
    daily = daily.sort_values(["county_fips", "year", date_col])
    daily["cum_gdd"] = daily.groupby(["county_fips", "year"])["gdd"].cumsum()
    daily["gdd_bin"] = assign_gdd_bin(daily["cum_gdd"].to_numpy(), edges)

    feat = feature_rows.copy()
    feat[date_col] = pd.to_datetime(feat[date_col])
    lookup = daily[["county_fips", "year", date_col, "gdd_bin"]]
    feat = feat.merge(lookup, on=["county_fips", "year", date_col], how="left")
    grouped = (
        feat.dropna(subset=["gdd_bin"])
        .groupby(["county_fips", "year", "gdd_bin"], as_index=False)[value_cols]
        .mean()
    )
    grouped["gdd_bin"] = grouped["gdd_bin"].astype(int)
    return grouped
