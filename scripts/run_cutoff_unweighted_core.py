"""Retrain the four early-window cutoffs with the official unweighted Core.

Uses the current on-disk cube (cutoff-scan snapshot). Does not ingest GEE.
Does not overwrite the old weighted cutoff tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_remaining_experiments import _fit_eval, _mean_metrics
from src.config import ensure_dirs, load_config
from src.data.cube import load_cube
from src.data.graph import ensure_graph_from_samples
from src.evaluate import regression_metrics


def main() -> None:
    cfg = load_config("phase1_real")
    cfg.loss.gqs_mode = "none"
    paths = ensure_dirs()
    samples = load_cube("real")
    graph = ensure_graph_from_samples(samples, cfg)
    seeds = list(cfg.train.seeds)
    frames = []
    for cutoff in ["06-15", "07-01", "07-15", "08-01"]:
        part = samples[samples["cutoff"].astype(str).eq(cutoff)]
        print(f"=== unweighted Core cutoff {cutoff} n_counties={part['county_fips'].nunique()} ===", flush=True)
        pred, _, _ = _fit_eval(
            cfg,
            samples,
            graph,
            tag=f"cutuw_{cutoff.replace('-', '')}",
            ablation="core_unweighted",
            cutoff=cutoff,
            seeds=seeds,
        )
        pred["experiment"] = "cutoff_unweighted_core"
        pred["gqs_strategy"] = "unweighted"
        frames.append(pred)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(paths["preds"] / "cutoff_unweighted_core_preds.csv", index=False)

    test = out[out["split"].eq("test")].copy()
    sets = [set(part["county_fips"]) for _, part in test.groupby("cutoff")]
    common = set.intersection(*sets) if sets else set()
    rows = []
    for cutoff, part in test.groupby("cutoff"):
        sub = part[part["county_fips"].isin(common)]
        rec = {"cutoff": cutoff, "n": int(sub["county_fips"].nunique()), "config": "unweighted_core"}
        rec.update(_mean_metrics(sub.assign(model="core_unweighted")).iloc[0].to_dict())
        rec["n"] = int(sub["county_fips"].nunique())
        rows.append(rec)
    fair = pd.DataFrame(rows).sort_values("cutoff")
    fair.to_csv(paths["tables"] / "cutoff_unweighted_common.csv", index=False)
    print(fair.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
