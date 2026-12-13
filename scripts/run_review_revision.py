"""Revision experiments (2026-09-28). All outputs go to results/review_rev/.

  python scripts/run_review_revision.py main --cube rev_strict
  python scripts/run_review_revision.py main --cube rev_orig
  python scripts/run_review_revision.py physics | loso | conformal | rolling | aef
  python scripts/run_review_revision.py confirm        (frozen protocol, 2023-2025, run once)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.revlib import (  # noqa: E402
    CUTOFFS,
    OUT,
    PRED_DIR,
    SEEDS,
    STATES,
    TAB_DIR,
    base_cfg,
    per_seed_metrics,
    run_block,
)
from src.data.cube import load_cube  # noqa: E402
from src.data.splits import add_split_flags  # noqa: E402
from src.models.baselines import _flat_matrix, historical_mean  # noqa: E402

XGB_FIXED = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)


def _split(samples: pd.DataFrame, train, val, test, col="temporal_split") -> pd.DataFrame:
    s = samples.copy()
    y = s["year"].astype(int)
    s[col] = "other"
    s.loc[y.isin(train), col] = "train"
    s.loc[y.isin(val), col] = "val"
    s.loc[y.isin(test), col] = "test"
    return s


def _xgb(params: dict, seed: int) -> XGBRegressor:
    return XGBRegressor(**params, random_state=seed, n_jobs=-1, tree_method="hist")


def xgb_search(tr: pd.DataFrame, va: pd.DataFrame, cfg, n_iter: int = 40, seed: int = 2026) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    xtr, ytr, _ = _flat_matrix(tr, cfg)
    xva, yva, _ = _flat_matrix(va, cfg)
    rows = []
    for i in range(n_iter):
        p = {
            "n_estimators": int(rng.integers(200, 1501)),
            "max_depth": int(rng.integers(3, 11)),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.5, 1.0)),
            "min_child_weight": float(rng.uniform(1, 10)),
            "reg_lambda": float(np.exp(rng.uniform(np.log(0.1), np.log(10)))),
        }
        m = _xgb(p, 42).fit(xtr, ytr)
        rmse = float(np.sqrt(np.mean((m.predict(xva) - yva) ** 2)))
        rows.append({**p, "val_rmse": rmse, "iter": i})
    grid = pd.DataFrame(rows).sort_values("val_rmse")
    best = {k: grid.iloc[0][k] for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_lambda"]}
    best["n_estimators"] = int(best["n_estimators"])
    best["max_depth"] = int(best["max_depth"])
    return best, grid


def baselines(samples: pd.DataFrame, cfg, cutoff: str, tag: str, tune: bool, split_col="temporal_split") -> pd.DataFrame:
    data = samples[samples["cutoff"].astype(str).eq(cutoff)]
    tr = data[data[split_col].eq("train")]
    va = data[data[split_col].eq("val")]
    te = data[data[split_col].eq("test")]
    keep = ["county_fips", "year", "cutoff", "state_alpha"]
    frames = []
    for split, part in (("val", va), ("test", te)):
        f = part[keep].copy()
        f["y_true"] = part["yield_kg_ha"].to_numpy()
        f["y_pred"] = historical_mean(tr, part)
        f["model"], f["seed"], f["split"], f["tag"] = "historical_mean", 0, split, tag
        frames.append(f)
    xtr, ytr, _ = _flat_matrix(tr, cfg)
    configs = [("xgb_fixed", XGB_FIXED)]
    if tune:
        best, grid = xgb_search(tr, va, cfg)
        grid.to_csv(TAB_DIR / f"xgb_search_{tag}_{cutoff.replace('-', '')}.csv", index=False)
        configs.append(("xgb_tuned", best))
    for name, params in configs:
        for seed in SEEDS:
            m = _xgb(params, seed).fit(xtr, ytr)
            for split, part in (("val", va), ("test", te)):
                x, y, _ = _flat_matrix(part, cfg)
                f = part[keep].copy()
                f["y_true"], f["y_pred"] = y, m.predict(x)
                f["model"], f["seed"], f["split"], f["tag"] = name, seed, split, tag
                frames.append(f)
    return pd.concat(frames, ignore_index=True)


def cmd_main(cube: str) -> None:
    cfg = base_cfg()
    samples = load_cube(cube)
    frames, base = [], []
    for cutoff in CUTOFFS:
        frames.append(run_block(samples, cfg, cutoff, ["core", "temporal"], tag=f"{cube}_{cutoff.replace('-', '')}"))
        base.append(baselines(samples, cfg, cutoff, tag=f"{cube}_{cutoff.replace('-', '')}", tune=cutoff in {"08-01", "07-01"}))
    dl = pd.concat(frames, ignore_index=True)
    bl = pd.concat(base, ignore_index=True)
    dl.to_csv(PRED_DIR / f"main_{cube}.csv", index=False)
    bl.to_csv(PRED_DIR / f"baselines_{cube}.csv", index=False)
    both = pd.concat([dl, bl], ignore_index=True)
    tab = per_seed_metrics(both[both["split"].eq("test")], ["cutoff", "model"])
    tab.to_csv(TAB_DIR / f"main_{cube}_metrics.csv", index=False)
    print(tab[["cutoff", "model", "n", "r2", "rmse", "rmse_sd", "rmse_seeds"]].to_string(index=False), flush=True)


def cmd_physics(cube: str) -> None:
    cfg = base_cfg()
    samples = load_cube(cube)
    variants = ["phys_gpp", "phys_gpp_ft", "matched_linear", "phys_nomono", "phys_nolphys"]
    pred = run_block(samples, cfg, "08-01", variants, tag=f"{cube}_phys")
    pred.to_csv(PRED_DIR / f"physics_{cube}.csv", index=False)
    tab = per_seed_metrics(pred[pred["split"].eq("test")], ["model"])
    tab.to_csv(TAB_DIR / f"physics_{cube}_metrics.csv", index=False)
    print(tab[["model", "n", "r2", "rmse", "rmse_sd", "rmse_seeds"]].to_string(index=False), flush=True)


def cmd_loso(cube: str) -> None:
    cfg = base_cfg()
    samples = load_cube(cube)
    frames, base = [], []
    for st in STATES:
        tagged = add_split_flags(samples, cfg, loso_state=st)
        p = run_block(tagged, cfg, "08-01", ["core", "temporal", "phys_gpp_ft", "matched_linear"], tag=f"{cube}_loso_{st}", split_col="loso_split")
        p["loso_state"] = st
        frames.append(p)
        tagged["temporal_split"] = tagged["loso_split"]
        b = baselines(tagged, cfg, "08-01", tag=f"{cube}_loso_{st}", tune=False)
        b["loso_state"] = st
        base.append(b[b["model"].eq("xgb_fixed")])
        pd.concat(frames, ignore_index=True).to_csv(PRED_DIR / f"loso_{cube}.csv", index=False)
    out = pd.concat(frames + base, ignore_index=True)
    out.to_csv(PRED_DIR / f"loso_{cube}.csv", index=False)
    tab = per_seed_metrics(out[out["split"].eq("test")], ["loso_state", "model"])
    tab.to_csv(TAB_DIR / f"loso_{cube}_metrics.csv", index=False)
    print(tab[["loso_state", "model", "n", "rmse", "rmse_sd", "rmse_seeds"]].to_string(index=False), flush=True)


def cmd_conformal(cube: str) -> None:
    cfg = base_cfg()
    samples = load_cube(cube)
    v = samples[(samples["cutoff"].astype(str).eq("08-01")) & (samples["temporal_split"].eq("val"))]
    rng = np.random.default_rng(2026)
    a_set = set()
    for _, part in v.groupby("state_alpha"):
        fips = sorted(part["county_fips"].unique())
        pick = rng.permutation(len(fips))[: len(fips) // 2]
        a_set.update(fips[i] for i in pick)
    pred = run_block(samples, cfg, "08-01", ["core"], tag=f"{cube}_confsplit", es_fips=a_set)
    pred["cal_half"] = np.where(pred["county_fips"].isin(a_set), "A_early_stop", "B_calibration")
    pred.loc[pred["split"].eq("test"), "cal_half"] = "test"
    pred.to_csv(PRED_DIR / f"conformal_split_{cube}.csv", index=False)
    (TAB_DIR / f"conformal_split_{cube}_sets.json").write_text(json.dumps({"A_early_stop": sorted(a_set)}), encoding="utf-8")
    print(per_seed_metrics(pred[pred["split"].eq("test")], ["model"]).to_string(index=False), flush=True)


def cmd_rolling(cube: str) -> None:
    cfg = base_cfg()
    samples = load_cube(cube)
    frames, base = [], []
    for test_year in (2020, 2021):
        s = _split(samples, list(range(2017, test_year - 1)), [test_year - 1], [test_year])
        for cutoff in ("07-01", "08-01"):
            tag = f"{cube}_roll{test_year}_{cutoff.replace('-', '')}"
            p = run_block(s, cfg, cutoff, ["core", "temporal"], tag=tag)
            p["test_year"] = test_year
            frames.append(p)
            b = baselines(s, cfg, cutoff, tag=tag, tune=False)
            b["test_year"] = test_year
            base.append(b)
    out = pd.concat(frames + base, ignore_index=True)
    out.to_csv(PRED_DIR / f"rolling_{cube}.csv", index=False)
    tab = per_seed_metrics(out[out["split"].eq("test")], ["test_year", "cutoff", "model"])
    tab.to_csv(TAB_DIR / f"rolling_{cube}_metrics.csv", index=False)
    print(tab[["test_year", "cutoff", "model", "n", "rmse", "rmse_sd"]].to_string(index=False), flush=True)


def cmd_aef(cube: str) -> None:
    cfg = base_cfg()
    samples = load_cube(cube)
    s = samples[samples["year"].astype(int) >= 2018]
    s = _split(s, [2018, 2019, 2020], [2021], [2022])
    pred = run_block(s, cfg, "08-01", ["core", "core_aef"], tag=f"{cube}_aef2018")
    pred.to_csv(PRED_DIR / f"aef_{cube}.csv", index=False)
    tab = per_seed_metrics(pred[pred["split"].eq("test")], ["model"])
    tab.to_csv(TAB_DIR / f"aef_{cube}_metrics.csv", index=False)
    print(tab[["model", "n", "r2", "rmse", "rmse_sd"]].to_string(index=False), flush=True)


def _sha(paths: list[Path]) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def cmd_freeze() -> None:
    proto = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cube": "rev_confirm (strict L1 window; SOLUS under t-1 CDL; same exporter code for 2023-2025)",
        "train_years": [2017, 2018, 2019, 2020, 2021], "early_stop_year": 2022, "test_years": [2023, 2024, 2025],
        "cutoffs": ["08-01 (primary)", "07-01 (secondary)"], "seeds": SEEDS,
        "models": {"Core": "core (Temporal Transformer + V1 physics path + heteroscedastic head, no GQS/GAT/AEF)",
                   "Temporal": "same encoder, direct head",
                   "matched_linear": "same encoder, unconstrained 10-parameter GPP/ET-PET dual head (no f_T, additive stress)",
                   "historical_mean": "county mean 2017-2021",
                   "xgb_fixed": XGB_FIXED, "xgb_tuned": "40-config random search on 2022, seed 2026"},
        "primary_metric": "mean-of-per-seed RMSE (kg/ha), per test year and pooled",
        "primary_comparisons": ["Core vs Temporal", "Core vs matched_linear", "Core vs historical_mean", "Core vs xgb_tuned"],
        "inference": "paired bootstrap over counties (2000 draws, seed 42) and k-means spatial blocks (30), per-seed RMSE averaged in every draw",
        "labels": "CropNet/NASS for 2017-2022 (development snapshot); NASS Quick Stats bulk qs.crops_20260926 for 2023-2025",
        "rule": "run once after this file is written; no model, feature or hyper-parameter change afterwards",
        "code_sha256": _sha([ROOT / "scripts" / "revlib.py", ROOT / "scripts" / "run_review_revision.py",
                             ROOT / "src" / "models" / "agrigov_pinn.py", ROOT / "src" / "models" / "physics.py",
                             ROOT / "src" / "models" / "losses.py", ROOT / "src" / "data" / "dataset.py",
                             ROOT / "configs" / "phase1_real.yaml", ROOT / "configs" / "default.yaml"]),
    }
    (OUT / "confirmatory_protocol.json").write_text(json.dumps(proto, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(proto, indent=1, ensure_ascii=False))


def cmd_confirm() -> None:
    proto_path = OUT / "confirmatory_protocol.json"
    if not proto_path.exists():
        raise SystemExit("freeze the protocol first")
    done = PRED_DIR / "confirm_rev_confirm.csv"
    if done.exists():
        raise SystemExit("confirmatory evaluation already run; refusing to rerun")
    cfg = base_cfg()
    samples = load_cube("rev_confirm")
    samples = _split(samples, [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
    frames = []
    t0 = time.time()
    for cutoff in ("08-01", "07-01"):
        tag = f"confirm_{cutoff.replace('-', '')}"
        frames.append(run_block(samples, cfg, cutoff, ["core", "temporal", "matched_linear"], tag=tag))
        frames.append(baselines(samples, cfg, cutoff, tag=tag, tune=True))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(done, index=False)
    test = out[out["split"].eq("test")]
    tab = pd.concat([
        per_seed_metrics(test, ["cutoff", "year", "model"]),
        per_seed_metrics(test.assign(year="2023-2025"), ["cutoff", "year", "model"]),
    ], ignore_index=True)
    tab.to_csv(TAB_DIR / "confirm_metrics.csv", index=False)
    rec = json.loads(proto_path.read_text(encoding="utf-8"))
    rec["executed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    rec["runtime_s"] = round(time.time() - t0, 1)
    proto_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(tab[["cutoff", "year", "model", "n", "r2", "rmse", "rmse_sd"]].to_string(index=False), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["main", "physics", "loso", "conformal", "rolling", "aef", "freeze", "confirm"])
    ap.add_argument("--cube", default="rev_strict")
    args = ap.parse_args()
    t = time.time()
    {"main": lambda: cmd_main(args.cube), "physics": lambda: cmd_physics(args.cube), "loso": lambda: cmd_loso(args.cube),
     "conformal": lambda: cmd_conformal(args.cube), "rolling": lambda: cmd_rolling(args.cube), "aef": lambda: cmd_aef(args.cube),
     "freeze": cmd_freeze, "confirm": cmd_confirm}[args.cmd]()
    print(f"elapsed {time.time() - t:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
