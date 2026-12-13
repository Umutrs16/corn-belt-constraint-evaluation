"""Score the corrected QC x mask factorial.

Does not overwrite factor_tw predictions. The unmasked August GPP factorial
is the reference (scheme A). Positive differences mean the named extraction
has the larger RMSE, or the larger (worse) increment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_factor_tw import _order_and_blocks  # noqa: E402
from scripts.analyze_review_revision import se_matrix  # noqa: E402
from scripts.analyze_round3_models import _factor_file, _rmse_table  # noqa: E402
from scripts.analyze_round3_stats import _draws, _pack, _rmse  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

OUT = ROOT / "results" / "round3"
PRED = OUT / "preds"
SRC = ROOT / "data_raw" / "gee_qc_cross"
TAGS = ("qc_county", "qc_weight_noqc", "qc_weight", "qc_sameyear", "qc_samepure")


def retention() -> pd.DataFrame:
    files = sorted(SRC.glob("modis_cross_*_0801.csv"))
    raw = pd.concat(
        [pd.read_csv(p, usecols=lambda c: c.endswith("_w") or c in {"year", "STATEFP"}) for p in files],
        ignore_index=True,
    )
    rows = []
    for var in ("gpp", "fpar", "et"):
        for month in (4, 5, 6, 7):
            a = raw[f"{var}_weight_qc_m{month:02d}_w"]
            b = raw[f"{var}_weight_noqc_m{month:02d}_w"]
            ok = b.gt(0) & a.notna() & b.notna()
            ratio = a[ok] / b[ok]
            rows.append({
                "variable": var,
                "month": month,
                "n_counties": int(ok.sum()),
                "median_county_ratio": float(ratio.median()),
                "sum_ratio": float(a[ok].sum() / b[ok].sum()),
            })
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "qc_weight_retention.csv", index=False)
    print(tab.round(3).to_string(index=False))
    return tab


def _august_gpp(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"county_fips": str})
    df = df[df["split"].eq("test") & df["carbon"].eq("gpp")].copy()
    if "cutoff" in df.columns:
        df = df[df["cutoff"].astype(str).eq("08-01")]
    return df


def _se(df: pd.DataFrame, order: pd.Index) -> dict:
    renamed = df.copy()
    renamed["key"] = renamed["county_fips"].astype(str).str.zfill(5) + "_" + renamed["year"].astype(int).astype(str)
    renamed = renamed.drop(columns="county_fips").rename(columns={"key": "county_fips"})
    return {bits: se_matrix(renamed, f"fx_gpp_{bits}", order) for bits in ("00", "10", "01", "11")}


def _gap(se_new: dict, se_base: dict, blocks, label: str) -> list[dict]:
    rng = np.random.default_rng(42)
    n = se_new["00"].shape[0]
    draws, nb = _draws(n, blocks, rng)

    def stats(idx):
        e_n = {k: _rmse(se_new[k], idx) for k in ("00", "10", "01", "11")}
        e_b = {k: _rmse(se_base[k], idx) for k in ("00", "10", "01", "11")}
        return {
            "simple_T_gap": (e_n["10"] - e_n["00"]) - (e_b["10"] - e_b["00"]),
            "simple_W_gap": (e_n["01"] - e_n["00"]) - (e_b["01"] - e_b["00"]),
            "neither_gap": e_n["00"] - e_b["00"],
        }

    point = stats(np.arange(n))
    boot = [stats(i) for i in draws]
    rows = []
    for name in ("simple_T_gap", "simple_W_gap", "neither_gap"):
        diffs = np.array([b[name] for b in boot])
        rows.append({"pair": label, "contrast": name, **_pack(point[name], diffs, n, nb)})
    return rows


def main() -> int:
    retention()
    cube = load_cube("rev_confirm")
    frames = []
    rmses = []
    for tag in TAGS:
        path = PRED / f"{tag}.csv"
        tab = _rmse_table(path, ("model",))
        tab["file"] = tag
        rmses.append(tab)
        frames.append(_factor_file(path, cube, "gpp"))
    rmse = pd.concat(rmses, ignore_index=True)
    effects = pd.concat(frames, ignore_index=True)
    rmse.to_csv(OUT / "qc_cross_rmse.csv", index=False)
    effects.to_csv(OUT / "qc_cross_effects.csv", index=False)
    keep = effects[
        effects["contrast"].isin(["simple_T", "simple_W", "marginal_T", "marginal_W", "interaction", "rmse_00", "rmse_10", "rmse_01", "rmse_11"])
        & effects["scheme"].eq("spatial")
    ]
    print(keep[["file", "contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))

    base = _august_gpp(ROOT / "results" / "factor_tw" / "preds" / "ext_frozen.csv")
    loaded = {tag: _august_gpp(PRED / f"{tag}.csv") for tag in TAGS}
    # Common county-year order from the unmasked test.
    renamed, order, county_blocks, spatial = _order_and_blocks(base, cube)
    se_base = _se(base, order)
    gaps = []
    pairs = (
        ("qc_county_minus_unmasked", "qc_county"),
        ("weight_noqc_minus_unmasked", "qc_weight_noqc"),
        ("weight_qc_minus_county_qc", "qc_weight"),
        ("weight_qc_minus_weight_noqc", "qc_weight"),
        ("sameyear_minus_weight_qc", "qc_sameyear"),
        ("samepure_minus_county_qc", "qc_samepure"),
    )
    cache = {"unmasked": se_base}
    cache.update({tag: _se(loaded[tag], order) for tag in TAGS})
    # The second member of a pair is not always the unmasked cube.
    right = {
        "qc_county_minus_unmasked": "unmasked",
        "weight_noqc_minus_unmasked": "unmasked",
        "weight_qc_minus_county_qc": "qc_county",
        "weight_qc_minus_weight_noqc": "qc_weight_noqc",
        "sameyear_minus_weight_qc": "qc_weight",
        "samepure_minus_county_qc": "qc_county",
    }
    for label, left in pairs:
        for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
            for row in _gap(cache[left], cache[right[label]], blocks, label):
                row["scheme"] = scheme
                gaps.append(row)
    gap = pd.DataFrame(gaps)
    gap.to_csv(OUT / "qc_cross_gaps.csv", index=False)
    print(gap[gap["scheme"].eq("spatial")][["pair", "contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))
    print(rmse.round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
