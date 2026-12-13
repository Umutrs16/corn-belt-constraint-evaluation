"""GPP factorial on the corrected QC cross. Writes results/round3/preds only."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.revlib import base_cfg, make_datasets  # noqa: E402
from scripts.run_factor_tw import _install_variants, _observed_apar  # noqa: E402
from scripts.run_round3_models import PRED, _aug, _run_cells  # noqa: E402

TAGS = ("qc_county", "qc_weight_noqc", "qc_weight", "qc_sameyear", "qc_samepure")


def main() -> int:
    _install_variants()
    cfg = base_cfg()
    for tag in TAGS:
        cube = _aug(tag)
        year = cube["year"].astype(int)
        cube["temporal_split"] = "other"
        cube.loc[year.between(2017, 2021), "temporal_split"] = "train"
        cube.loc[year.eq(2022), "temporal_split"] = "val"
        cube.loc[year.isin([2023, 2024, 2025]), "temporal_split"] = "test"
        tr, va, te = make_datasets(cube, cfg, "08-01")
        for ds in (tr, va, te):
            _observed_apar(ds)
        print(f"== {tag} train={len(tr.samples)} test={len(te.samples)} ==", flush=True)
        _run_cells(cfg, tr, va, te, PRED / f"{tag}.csv", tag, ("gpp",), [42, 43, 44])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
