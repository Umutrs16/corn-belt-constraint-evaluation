"""Score the rolling five-year corn-area weight against the fixed 2012-2016 weight.

Writes results/round3/qc_roll_*.csv only. Positive gaps mean the rolling
extraction has the larger (worse) increment or RMSE. Does not overwrite
qc_cross tables or factor_tw predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_factor_tw import _order_and_blocks  # noqa: E402
from scripts.analyze_qc_cross import _august_gpp, _gap, _se  # noqa: E402
from scripts.analyze_round3_models import _factor_file, _rmse_table  # noqa: E402
from src.data.cube import load_cube  # noqa: E402

OUT = ROOT / "results" / "round3"
PRED = OUT / "preds"


def main() -> int:
    path = PRED / "qc_roll.csv"
    if not path.exists():
        raise SystemExit("missing results/round3/preds/qc_roll.csv")
    cube = load_cube("rev_confirm")
    effects = _factor_file(path, cube, "gpp")
    effects.to_csv(OUT / "qc_roll_effects.csv", index=False)
    rmse = _rmse_table(path, ("model",))
    rmse["file"] = "qc_roll"
    rmse.to_csv(OUT / "qc_roll_rmse.csv", index=False)
    keep = effects[
        effects["contrast"].isin(
            ["simple_T", "simple_W", "marginal_T", "marginal_W", "interaction", "rmse_00", "rmse_10", "rmse_01", "rmse_11"]
        )
        & effects["scheme"].eq("spatial")
    ]
    print(keep[["contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))
    print(rmse.round(1).to_string(index=False))

    base = _august_gpp(ROOT / "results" / "factor_tw" / "preds" / "ext_frozen.csv")
    roll = _august_gpp(path)
    fixed = _august_gpp(PRED / "qc_weight.csv")
    _, order, county_blocks, spatial = _order_and_blocks(base, cube)
    cache = {
        "roll": _se(roll, order),
        "qc_weight": _se(fixed, order),
        "unmasked": _se(base, order),
    }
    gaps = []
    for label, right in (("roll_minus_weight_qc", "qc_weight"), ("roll_minus_unmasked", "unmasked")):
        for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
            for row in _gap(cache["roll"], cache[right], blocks, label):
                row["scheme"] = scheme
                gaps.append(row)
    gap = pd.DataFrame(gaps)
    gap.to_csv(OUT / "qc_roll_gaps.csv", index=False)
    print(gap[gap["scheme"].eq("spatial")][["pair", "contrast", "diff", "ci025", "ci975"]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
