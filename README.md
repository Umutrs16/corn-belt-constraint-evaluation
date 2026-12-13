# Corn Belt maize yield: temperature and moisture constraints

Code and county-level tables for the manuscript *When do biophysical constraints help? The conditional value of temperature and moisture responses in satellite-based maize yield estimation*.

The archive is the public record of the data processing and the statistical contrasts. It does not contain the manuscript, figure layout scripts, or Word and PDF builders.

## What is included

- `src/` trains the shared-equation yield model and the baselines. The loss is `src/models/losses.py`.
- `scripts/` exports Google Earth Engine tables, builds the county cubes, fits the models, and computes the paired intervals.
- `configs/` holds the training settings used for the real-data runs.
- `results/` holds county-level predictions and the contrast tables (CSV and JSON) for the frozen test, the factorial, the ten-seed check, the quality-control cross, the trend comparison, and the Ohio evaluation.
- `data/cube/` holds the county-year model cubes used by those fits (Parquet).

## What is not included

- Model checkpoints.
- Earth Engine credentials. Download scripts call Earth Engine and name the project used for the original export. Use your own Earth Engine project.
- Raw MODIS granules. The saved image-count table does not include 2019, 2022, or 2023, and individual image identifiers were not kept.
- The USDA Quick Stats bulk file. Yield labels in the cubes come from CropNet and from NASS Quick Stats.
- Manuscript files and scripts that only draw or typeset the paper.

## Reported contrasts

The prediction files under `results/round3/preds/` and `results/review_rev/preds/` are enough to recompute the published RMSE differences. `scripts/analyze_seed_stability.py`, `scripts/analyze_round3_stats.py`, `scripts/analyze_qc_cross.py`, and `scripts/run_trend_groups.py` are the scoring entry points. Training entry points are `scripts/run_factor_tw.py`, `scripts/run_round3_models.py`, `scripts/run_qc_factor.py`, and `scripts/run_round2_models.py`.

## License

Code is released under the MIT license (`LICENSE`). The county tables in `results/` and `data/cube/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
