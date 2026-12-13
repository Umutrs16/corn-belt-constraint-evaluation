from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.data.gdd import gdd_bin_labels, temperature_suitability
from src.data.governance import area_agreement, governance_quality_score
from src.data.splits import add_split_flags


STATE_CENTROIDS = {
    "IA": (42.0, -93.5),
    "IL": (40.0, -89.2),
    "IN": (40.0, -86.3),
    "MN": (46.0, -94.3),
    "NE": (41.5, -99.8),
    "SD": (44.5, -100.2),
    "ND": (47.4, -100.5),
    "MO": (38.4, -92.5),
    "KS": (38.5, -98.4),
    "WI": (44.5, -89.9),
    "OH": (40.3, -82.8),
    "MI": (43.7, -84.5),
}


def _make_counties(states: list[str], n_per_state: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    fips_serial = 1
    for state in states:
        lat0, lon0 = STATE_CENTROIDS[state]
        grid = int(np.ceil(np.sqrt(n_per_state)))
        k = 0
        for i in range(grid):
            for j in range(grid):
                if k >= n_per_state:
                    break
                rows.append(
                    {
                        "county_fips": f"{fips_serial:05d}",
                        "state_alpha": state,
                        "lat": lat0 + 0.35 * (i - grid / 2) + rng.normal(0, 0.03),
                        "lon": lon0 + 0.40 * (j - grid / 2) + rng.normal(0, 0.03),
                    }
                )
                fips_serial += 1
                k += 1
    return pd.DataFrame(rows)


def generate_synthetic_cube(cfg: Config) -> pd.DataFrame:
    """Physics-consistent synthetic county-year cube for pipeline testing.

    Yield is generated from GPP × temperature suitability × water satisfaction
    plus a spatial residual. This lets the PINN recover a known direction
    without claiming these numbers are real NASS/GEE observations.
    """
    rng = np.random.default_rng(int(cfg.demo.seed))
    states = list(cfg.study.phase1_states)
    years = list(cfg.study.years)
    cutoffs = list(cfg.study.cutoffs)
    n_bins = len(cfg.gdd.bins) - 1
    counties = _make_counties(states, int(cfg.demo.n_counties_per_state), rng)

    year_climate = {y: rng.normal(0.0, 0.35) for y in years}
    drought_years = {2021, 2023}
    rows = []
    for _, county in counties.iterrows():
        soil = {
            "soc_5": rng.normal(1.8, 0.4),
            "ph_15": rng.normal(6.4, 0.4),
            "clay_15": rng.normal(28.0, 6.0),
            "sand_15": rng.normal(35.0, 8.0),
            "bd_15": rng.normal(1.35, 0.08),
        }
        aef = rng.normal(0.0, 0.15, size=64)
        spatial = 0.15 * (county["lat"] - 42.0) - 0.05 * (county["lon"] + 93.0)
        for year in years:
            climate = year_climate[year] - (0.55 if year in drought_years else 0.0)
            harvested_ha = float(np.clip(rng.lognormal(8.6, 0.35), 800, 180000))
            cdl_area_ha = harvested_ha * float(np.clip(rng.lognormal(0.0, 0.18), 0.45, 1.8))
            purity = float(np.clip(rng.beta(6, 2), 0.2, 0.99))
            completeness_base = float(np.clip(rng.beta(7, 2), 0.25, 0.99))
            stage_gpp = []
            stage_ws = []
            stage_t = []
            for b in range(n_bins):
                phenology = 0.45 + 0.55 * np.sin(np.pi * (b + 0.5) / n_bins)
                tmean = 14 + 16 * phenology + climate * 2.2 + rng.normal(0, 0.8)
                tmax = tmean + 6 + rng.normal(0, 0.5)
                ws = np.clip(0.78 + 0.08 * climate - 0.25 * max(0, tmean - 30) / 6 + rng.normal(0, 0.05), 0.25, 0.98)
                gpp = np.clip(0.04 + 0.16 * phenology * ws * temperature_suitability([tmean])[0] + rng.normal(0, 0.008), 0.01, 0.28)
                stage_gpp.append(gpp)
                stage_ws.append(ws)
                stage_t.append(tmean)
            ky = np.array([0.05, 0.08, 0.12, 0.20, 0.28, 0.22, 0.12, 0.08][:n_bins], dtype=float)
            # Keep yields inside a realistic US county range (~4–14 t/ha) with real variation.
            y_pot = 2500 + 14000 * np.sum(np.array(stage_gpp) * temperature_suitability(stage_t))
            y_phys = y_pot * (1.0 - np.sum(ky * (1.0 - np.array(stage_ws))))
            y_true = y_phys + 220 * spatial + 80 * soil["soc_5"] + rng.normal(0, 280)
            y_true = float(np.clip(y_true, 3500, 14500))

            for cutoff in cutoffs:
                cutoff_frac = {"07-01": 0.45, "07-15": 0.60, "08-01": 0.75, "08-15": 0.88, "09-01": 1.0}[cutoff]
                visible = int(np.ceil(n_bins * cutoff_frac))
                completeness = completeness_base * cutoff_frac
                for b in range(n_bins):
                    observed = b < visible
                    gpp = stage_gpp[b] if observed else np.nan
                    ws = stage_ws[b] if observed else np.nan
                    tmean = stage_t[b] if observed else np.nan
                    ndvi = np.clip(0.25 + 3.2 * (gpp if observed else 0.05) + rng.normal(0, 0.03), 0.05, 0.92)
                    rows.append(
                        {
                            "county_fips": county["county_fips"],
                            "state_alpha": county["state_alpha"],
                            "lat": county["lat"],
                            "lon": county["lon"],
                            "year": year,
                            "cutoff": cutoff,
                            "gdd_bin": b,
                            "gdd_bin_label": gdd_bin_labels(cfg.gdd.bins)[b],
                            "ndvi_median": ndvi if observed else np.nan,
                            "evi_median": np.clip(0.7 * ndvi, 0, 0.8) if observed else np.nan,
                            "ndre_median": np.clip(0.85 * ndvi, 0, 0.7) if observed else np.nan,
                            "gndvi_median": np.clip(0.9 * ndvi, 0, 0.85) if observed else np.nan,
                            "lswi_median": np.clip(ws * 0.45 - 0.05, -0.2, 0.5) if observed else np.nan,
                            "nirv_median": np.clip(ndvi * 0.35, 0, 0.4) if observed else np.nan,
                            "s2_coverage": (0.4 + 0.5 * completeness) if observed else 0.0,
                            "lai": np.clip(ndvi * 6.5, 0.2, 6.5) if observed else np.nan,
                            "fpar": np.clip(ndvi * 0.95, 0.1, 0.95) if observed else np.nan,
                            "gpp": gpp,
                            "et": (ws * 18.0) if observed else np.nan,
                            "pet": 18.0 if observed else np.nan,
                            "et_pet": ws,
                            "gdd": 220.0 if observed else 0.0,
                            "precip": (55 + 40 * ws) if observed else np.nan,
                            "tmean": tmean,
                            "tmax": (tmean + 6) if observed else np.nan,
                            "vpd": (1.1 + 0.8 * (1 - ws)) if observed else np.nan,
                            "srad": 18.0 if observed else np.nan,
                            "sm_0_7": (0.18 + 0.12 * ws) if observed else np.nan,
                            "sm_0_28": (0.20 + 0.10 * ws) if observed else np.nan,
                            "heatwave_days": max(0.0, tmean - 30) * 1.4 if observed else 0.0,
                            "dry_days": (8 * (1 - ws)) if observed else 0.0,
                            "soc_5": soil["soc_5"],
                            "ph_15": soil["ph_15"],
                            "clay_15": soil["clay_15"],
                            "sand_15": soil["sand_15"],
                            "bd_15": soil["bd_15"],
                            "yield_kg_ha": y_true,
                            "harvested_ha": harvested_ha,
                            "cdl_area_ha": cdl_area_ha,
                            "purity": purity,
                            "completeness": completeness,
                            "aef_year": year - 1,
                            **{f"aef_{i:02d}": float(aef[i] + 0.02 * rng.normal()) for i in range(64)},
                        }
                    )
    long_df = pd.DataFrame(rows)
    long_df["area_agreement"] = area_agreement(long_df["cdl_area_ha"], long_df["harvested_ha"])
    long_df["gqs"] = governance_quality_score(
        long_df["purity"], long_df["completeness"], long_df["area_agreement"]
    )
    return add_split_flags(long_df, cfg)
