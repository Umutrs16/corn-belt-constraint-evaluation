"""Paired intervals for the pre-specified factorial. Run only after training finishes.

Point estimates average per-seed RMSE values first. Each interval is a separate
2,000-draw bootstrap with seed 42. County resampling draws a multi-year county
as a whole. Spatial blocks are 30 k-means clusters of county centroids.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_review_revision import boot_diff, se_matrix  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

OUT = ROOT / "results" / "factor_tw"
N_BOOT = 2000


def _order_and_blocks(part: pd.DataFrame, cube: pd.DataFrame):
    work = part.copy()
    work["key"] = work["county_fips"].astype(str) + "_" + work["year"].astype(str)
    order = pd.Index(sorted(work["key"].unique()))
    renamed = work.drop(columns="county_fips").rename(columns={"key": "county_fips"})
    fips = np.array([k.split("_")[0] for k in order])
    one = cube.drop_duplicates("county_fips").set_index("county_fips")
    uniq = pd.Index(sorted(set(fips)))
    coords = one.reindex(uniq)[["lat", "lon"]].to_numpy(float)
    if np.isnan(coords).any():
        raise SystemExit("missing county coordinates")
    lab = KMeans(n_clusters=30, n_init=10, random_state=0).fit_predict(coords)
    bmap = dict(zip(uniq, lab))
    spatial = np.array([bmap[f] for f in fips])
    multi = work.groupby("county_fips")["year"].nunique().max() > 1
    county_blocks = fips if multi else None
    return renamed, order, county_blocks, spatial


def _cells(part: pd.DataFrame, carbon: str):
    out = {}
    for bits in ("00", "10", "01", "11"):
        name = f"fx_{carbon}_{bits}"
        out[bits] = part[part["model"].eq(name)]
    return out


def contrasts(pred: pd.DataFrame, protocol: str, cube: pd.DataFrame) -> pd.DataFrame:
    rows = []
    test = pred[(pred["protocol"].eq(protocol)) & (pred["split"].eq("test"))].copy()
    for cutoff in sorted(test["cutoff"].unique()):
        for carbon in ("gpp", "apar"):
            part = test[(test["cutoff"].eq(cutoff)) & (test["carbon"].eq(carbon))]
            renamed, order, county_blocks, spatial = _order_and_blocks(part, cube)
            se = {bits: se_matrix(renamed, f"fx_{carbon}_{bits}", order) for bits in ("00", "10", "01", "11")}
            pairs = {
                "T_on_minus_off": (se["10"], se["00"]),
                "W_on_minus_off": (se["01"], se["00"]),
                "both_minus_none": (se["11"], se["00"]),
                "both_minus_T": (se["11"], se["10"]),
                "both_minus_W": (se["11"], se["01"]),
            }
            for name, (a, b) in pairs.items():
                for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                    r = boot_diff(a, b, blocks, n_boot=N_BOOT, seed=42)
                    rows.append({
                        "protocol": protocol, "cutoff": cutoff, "carbon": carbon,
                        "contrast": name, "scheme": scheme, **r,
                    })
            # Interaction on the same draws: I = E11 - E10 - E01 + E00.
            for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                rows.append({
                    "protocol": protocol, "cutoff": cutoff, "carbon": carbon,
                    "contrast": "interaction_TW", "scheme": scheme,
                    **_interaction(se, blocks),
                })
    return pd.DataFrame(rows)


def _interaction(se: dict, blocks) -> dict:
    rng = np.random.default_rng(42)
    n = se["00"].shape[0]

    def stat(idx):
        e = {k: float(np.sqrt(se[k][idx].mean(axis=0)).mean()) for k in se}
        return e["11"] - e["10"] - e["01"] + e["00"]

    if blocks is None:
        draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        nb = n
    else:
        blocks = np.asarray(blocks)
        ub = np.unique(blocks)
        members = {k: np.where(blocks == k)[0] for k in ub}
        draws = [np.concatenate([members[k] for k in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(N_BOOT)]
        nb = len(ub)
    diffs = np.array([stat(i) for i in draws])
    point = stat(np.arange(n))
    return {
        "diff": point, "ci025": float(np.quantile(diffs, 0.025)), "ci975": float(np.quantile(diffs, 0.975)),
        "share_boot_lt0": float(np.mean(diffs < 0)), "n": int(n), "n_blocks": int(nb),
    }


def proxy_gap(pred: pd.DataFrame, protocol: str, cube: pd.DataFrame) -> pd.DataFrame:
    """GPP increment minus APAR increment, for temperature and for moisture."""
    rows = []
    test = pred[(pred["protocol"].eq(protocol)) & (pred["split"].eq("test"))].copy()
    for cutoff in sorted(test["cutoff"].unique()):
        part = test[test["cutoff"].eq(cutoff)]
        renamed, order, county_blocks, spatial = _order_and_blocks(part, cube)
        se = {}
        for carbon in ("gpp", "apar"):
            for bits in ("00", "10", "01", "11"):
                se[(carbon, bits)] = se_matrix(renamed, f"fx_{carbon}_{bits}", order)
        specs = {
            "T_increment_GPP_minus_APAR": (("gpp", "10"), ("gpp", "00"), ("apar", "10"), ("apar", "00")),
            "W_increment_GPP_minus_APAR": (("gpp", "01"), ("gpp", "00"), ("apar", "01"), ("apar", "00")),
            "both_increment_GPP_minus_APAR": (("gpp", "11"), ("gpp", "00"), ("apar", "11"), ("apar", "00")),
        }
        for name, keys in specs.items():
            for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                rows.append({
                    "protocol": protocol, "cutoff": cutoff, "contrast": name, "scheme": scheme,
                    **_four(se, keys, blocks),
                })
    return pd.DataFrame(rows)


def _four(se, keys, blocks) -> dict:
    rng = np.random.default_rng(42)
    mats = [se[k] for k in keys]
    n = mats[0].shape[0]

    def stat(idx):
        e = [float(np.sqrt(m[idx].mean(axis=0)).mean()) for m in mats]
        return (e[0] - e[1]) - (e[2] - e[3])

    if blocks is None:
        draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        nb = n
    else:
        blocks = np.asarray(blocks)
        ub = np.unique(blocks)
        members = {k: np.where(blocks == k)[0] for k in ub}
        draws = [np.concatenate([members[k] for k in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(N_BOOT)]
        nb = len(ub)
    diffs = np.array([stat(i) for i in draws])
    return {
        "diff": stat(np.arange(n)), "ci025": float(np.quantile(diffs, 0.025)),
        "ci975": float(np.quantile(diffs, 0.975)), "share_boot_lt0": float(np.mean(diffs < 0)),
        "n": int(n), "n_blocks": int(nb),
    }


def main() -> int:
    frames = []
    for name in ("dev2022", "ext_frozen"):
        path = OUT / "preds" / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        df = pd.read_csv(path, dtype={"county_fips": str})
        df["protocol"] = name
        frames.append(df)
    pred = pd.concat(frames, ignore_index=True)
    dev_cube = load_cube("rev_strict")
    ext_cube = load_cube("rev_confirm")
    tabs = [
        contrasts(pred, "dev2022", dev_cube),
        contrasts(pred, "ext_frozen", ext_cube),
        proxy_gap(pred, "dev2022", dev_cube),
        proxy_gap(pred, "ext_frozen", ext_cube),
    ]
    out = pd.concat(tabs, ignore_index=True)
    out.to_csv(OUT / "factorial_contrasts.csv", index=False)
    show = out[out["scheme"].eq("spatial")][
        ["protocol", "cutoff", "carbon", "contrast", "diff", "ci025", "ci975", "share_boot_lt0"]
    ]
    print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
