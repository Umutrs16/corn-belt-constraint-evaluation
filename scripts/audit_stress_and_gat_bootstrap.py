"""Post-hoc diagnostics: cumulative water-stress multiplier and GAT-only bootstrap.

No retraining. Uses official unweighted Core checkpoints and existing predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_final_master import _fips, bootstrap_mean_of_seeds, mean_of_seed_rmse
from src.config import ensure_dirs, load_config
from src.data.cube import load_cube
from src.data.dataset import CountyYearDataset
from src.data.splits import add_split_flags
from src.evaluate import regression_metrics
from src.models.physics import PhysicsHeadV1


def _summarize(sw: np.ndarray, y_phys: np.ndarray, seed: int, split: str) -> dict:
    return {
        "seed": seed,
        "split": split,
        "n": int(len(sw)),
        "sw_min": float(np.min(sw)),
        "sw_p01": float(np.quantile(sw, 0.01)),
        "sw_p05": float(np.quantile(sw, 0.05)),
        "sw_p50": float(np.quantile(sw, 0.50)),
        "sw_p95": float(np.quantile(sw, 0.95)),
        "sw_max": float(np.max(sw)),
        "frac_sw_lt0": float(np.mean(sw < 0)),
        "frac_yphys_lt0": float(np.mean(y_phys < 0)),
        "yphys_min": float(np.min(y_phys)),
        "yphys_p50": float(np.median(y_phys)),
        "ky_sum": None,
    }


def diagnose_stress() -> pd.DataFrame:
    cfg = load_config("default")
    paths = ensure_dirs()
    samples = add_split_flags(load_cube("real"), cfg)
    samples = samples[samples["cutoff"].astype(str).eq("08-01")].copy()
    rows = []
    ky_rows = []
    for seed in (42, 43, 44):
        ckpt_path = paths["results"] / f"model_gqs_unweighted_no_graph_seed{seed}.pt"
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = blob["state_dict"]
        phys = PhysicsHeadV1(n_stages=8)
        phys.load_state_dict(
            {k.replace("physics.", ""): v for k, v in state.items() if k.startswith("physics.")},
            strict=True,
        )
        phys.eval()
        ky = phys.ky.detach().cpu().numpy()
        ky_rows.append({"seed": seed, **{f"ky_s{i}": float(ky[i]) for i in range(8)}, "ky_sum": float(ky.sum())})
        ds = CountyYearDataset(samples, cfg, split="all", cutoff="08-01", fit_scaler=True)
        et = torch.from_numpy(ds.et_pet)
        gpp = torch.from_numpy(ds.gpp)
        tmean = torch.from_numpy(ds.tmean)
        mask = torch.from_numpy(ds.stage_mask)
        with torch.no_grad():
            out = phys(gpp, et, tmean, mask)
        sw = (1.0 - out["stress"]).cpu().numpy()
        y_phys = out["y_phys"].cpu().numpy()
        years = ds.samples["year"].astype(int).to_numpy()
        split_map = {
            "train": np.isin(years, [2017, 2018, 2019, 2020]),
            "val": years == 2021,
            "test": years == 2022,
            "all": np.ones(len(sw), dtype=bool),
        }
        for split, sel in split_map.items():
            rec = _summarize(sw[sel], y_phys[sel], seed, split)
            rec["ky_sum"] = float(ky.sum())
            rows.append(rec)
    ky_df = pd.DataFrame(ky_rows)
    ky_df.to_csv(paths["tables"] / "physics_ky_core.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(paths["tables"] / "physics_stress_audit.csv", index=False)
    return out


def gat_margin_bootstrap() -> dict:
    paths = ensure_dirs()
    dl = _fips(pd.read_csv(paths["preds"] / "dl_preds_real.csv", dtype={"county_fips": str}))
    weighted = dl[(dl["model"].eq("no_graph")) & (dl["split"].eq("test"))].copy()
    graph = dl[(dl["model"].eq("full")) & (dl["split"].eq("test"))].copy()
    rec = bootstrap_mean_of_seeds(weighted, graph)
    rec.update({"model_a": "Core+GQS-weight", "model_b": "Graph Extension"})
    rec["point_delta_main_protocol"] = mean_of_seed_rmse(weighted) - mean_of_seed_rmse(graph)
    rec["interpretation"] = (
        "Delta = RMSE(weighted Core) - RMSE(Graph). Negative means Graph worse. "
        "This isolates GAT given the same linear GQS weighting."
    )
    existing = pd.read_csv(paths["tables"] / "bootstrap_core.csv")
    if "model_a" in existing.columns:
        keep = ~(existing["model_a"].eq("Core+GQS-weight") & existing["model_b"].eq("Graph Extension"))
        existing = existing.loc[keep]
    existing = pd.concat([existing, pd.DataFrame([rec])], ignore_index=True)
    existing.to_csv(paths["tables"] / "bootstrap_core.csv", index=False)
    pd.DataFrame([rec]).to_csv(paths["tables"] / "bootstrap_gat_margin.csv", index=False)
    return rec


def main() -> None:
    stress = diagnose_stress()
    print(stress.to_string(index=False))
    rec = gat_margin_bootstrap()
    print("GAT margin bootstrap:", rec)


if __name__ == "__main__":
    main()
