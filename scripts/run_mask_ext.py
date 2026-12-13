"""Maize-mask, non-gap-filled GPP, and Ohio extensions.

The protocol file is written before any test metric. Frozen predictions and
the factorial archive are read, not overwritten. The archived non-gap-filled
cube is not used: its GPP scale does not match the frozen cube.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_review_revision import boot_diff, se_matrix  # noqa: E402
from scripts.revlib import SEEDS, _forward, base_cfg, build_variant, make_datasets, make_loss, per_seed_metrics, predict  # noqa: E402
from scripts.run_factor_tw import CELLS, FactorHead, _install_variants  # noqa: E402
from scripts.run_review_revision import _split  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.evaluate import regression_metrics  # noqa: E402
from src.train import device, set_seed  # noqa: E402

OUT = ROOT / "results" / "mask_ext"
for folder in (OUT, OUT / "preds", OUT / "logs", OUT / "ckpt"):
    folder.mkdir(parents=True, exist_ok=True)
SIX = ["IA", "IL", "IN", "MN", "NE", "SD"]
FACTOR_PRED = ROOT / "results" / "factor_tw" / "preds" / "ext_frozen.csv"


def _loss_for(cfg, variant: str):
    return make_loss(cfg, variant)


def fit_variant(cfg, tr, va, factory, seed: int, tag: str, loss_fn, enable_mono: bool):
    set_seed(seed)
    dev = device()
    model = factory().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, int(cfg.train.max_epochs) + 1):
        model.train()
        losses = []
        for year in tr.grouped_years():
            batch = tr.make_year_batch(year, dev)
            out = _forward(model, batch, enable_mono=enable_mono)
            ls = loss_fn(out, batch.y, torch.ones_like(batch.gqs), epoch=epoch)
            opt.zero_grad(set_to_none=True)
            ls["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
            opt.step()
            losses.append(float(ls["loss"].detach().cpu()))
        vp = predict(model, va)
        vm = regression_metrics(vp["y_true"], vp["y_pred"])
        hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_rmse": vm["rmse"]})
        if vm["rmse"] < best:
            best, bad = vm["rmse"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg.train.patience):
                break
    model.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(OUT / "logs" / f"train_{tag}_seed{seed}.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "seed": seed, "tag": tag}, OUT / "ckpt" / f"{tag}_seed{seed}.pt")
    return model, pd.DataFrame(hist)


def _done(name: str) -> bool:
    path = OUT / "preds" / name
    return path.exists() and path.stat().st_size > 1000


def _aligned(pred: pd.DataFrame, model: str, order: pd.Index) -> np.ndarray:
    work = pred.copy()
    work["county_fips"] = work["county_fips"].astype(str).str.zfill(5)
    work["key"] = work["county_fips"] + "_" + work["year"].astype(str)
    renamed = work.drop(columns="county_fips").rename(columns={"key": "county_fips"})
    return se_matrix(renamed, model, order)


def _blocks(order: pd.Index, cube: pd.DataFrame):
    fips = np.array([k.split("_")[0] for k in order])
    codes, _ = pd.factorize(fips)
    one = cube.copy()
    one["county_fips"] = one["county_fips"].astype(str).str.zfill(5)
    one = one.drop_duplicates("county_fips").set_index("county_fips")
    uniq = pd.Index(sorted(set(fips)))
    coords = one.reindex(uniq)[["lat", "lon"]].to_numpy(float)
    spatial = None
    if len(uniq) >= 40 and not np.isnan(coords).any():
        lab = KMeans(n_clusters=30, n_init=10, random_state=0).fit_predict(coords)
        bmap = dict(zip(uniq, lab))
        spatial = np.array([bmap[f] for f in fips])
    return codes, spatial


def _boot_pair(pred, a, b, order, blocks, label: str) -> dict:
    rec = boot_diff(_aligned(pred, a, order), _aligned(pred, b, order), blocks=blocks)
    rec["contrast"] = label
    return rec


def run_factorial(cfg, tag: str) -> None:
    name = f"{tag}.csv"
    if _done(name):
        print(f"skip {name}", flush=True)
        return
    _install_variants()
    samples = _split(load_cube(tag), [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
    tr, va, te = make_datasets(samples, cfg, "08-01")
    frames = []
    for bits, (use_t, use_w) in CELLS.items():
        variant = f"fx_gpp_{bits}"
        for seed in SEEDS:
            t0 = time.time()

            def factory(ds=tr, use_t=use_t, use_w=use_w):
                import scripts.revlib as revlib

                model = revlib.build_variant(cfg, ds, variant)
                return model

            model, hist = fit_variant(cfg, tr, va, factory, seed, f"{tag}_{variant}", _loss_for(cfg, "phys_nomono"), False)
            pred = predict(model, te)
            pred["model"] = variant
            pred["carbon"] = "gpp"
            pred["temperature"] = int(bits[0])
            pred["moisture"] = int(bits[1])
            pred["seed"] = seed
            pred["split"] = "test"
            pred["cutoff"] = "08-01"
            pred["protocol"] = tag
            pred["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
            frames.append(pred)
            print(f"[{tag}] {variant} seed={seed} val={hist['val_rmse'].min():.0f} {time.time()-t0:.0f}s", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(OUT / "preds" / name, index=False)


def run_ohio(cfg) -> None:
    if _done("ohio_external.csv"):
        print("skip ohio", flush=True)
        return
    cube = load_cube("ohio_ext")
    cube = cube[cube["cutoff"].astype(str).eq("08-01")].copy()
    cube["county_fips"] = cube["county_fips"].astype(str).str.zfill(5)
    year = cube["year"].astype(int)
    cube["temporal_split"] = "other"
    cube.loc[cube["state_alpha"].isin(SIX) & year.between(2017, 2021), "temporal_split"] = "train"
    cube.loc[cube["state_alpha"].isin(SIX) & year.eq(2022), "temporal_split"] = "val"
    cube.loc[cube["state_alpha"].eq("OH") & year.isin([2023, 2024, 2025]), "temporal_split"] = "test"
    tr, va, te = make_datasets(cube, cfg, "08-01")
    if set(te.samples["state_alpha"]) != {"OH"}:
        raise SystemExit("Ohio test split is not Ohio-only")
    frames = []
    for variant in ("core", "matched_linear", "temporal"):
        for seed in SEEDS:
            t0 = time.time()
            model, hist = fit_variant(
                cfg, tr, va,
                lambda ds=tr, variant=variant: build_variant(cfg, ds, variant),
                seed, f"ohio_{variant}", _loss_for(cfg, variant), True,
            )
            pred = predict(model, te)
            pred["model"] = variant
            pred["seed"] = seed
            pred["split"] = "test"
            pred["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
            n_param = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
            pred["n_param"] = n_param
            frames.append(pred)
            print(f"[ohio] {variant} seed={seed} val={hist['val_rmse'].min():.0f} n={len(pred)} {time.time()-t0:.0f}s", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(OUT / "preds" / "ohio_external.csv", index=False)


def _shrinkage(test: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(ROOT / "results" / "round2" / "external_state_labels.csv", dtype={"county_fips": str})
    labels["county_fips"] = labels["county_fips"].astype(str).str.zfill(5)
    labels = labels[labels["state_alpha"].eq("OH") & labels["yield_kg_ha"].notna() & labels["year"].between(2000, 2025)]
    rows = []
    for year, part in test.groupby("year"):
        hist = labels[labels["year"].between(2000, int(year) - 1)]
        demeaned_x, demeaned_y = [], []
        for _, cp in hist.groupby("county_fips"):
            if len(cp) < 5:
                continue
            demeaned_x.append(cp["year"].to_numpy(float) - cp["year"].mean())
            demeaned_y.append(cp["yield_kg_ha"].to_numpy(float) - cp["yield_kg_ha"].mean())
        x = np.concatenate(demeaned_x)
        y = np.concatenate(demeaned_y)
        b_state = float(np.dot(x, y) / np.dot(x, x))
        for rec in part.itertuples(index=False):
            cp = hist[hist["county_fips"].eq(rec.county_fips)]
            if len(cp) >= 8:
                design = np.column_stack([np.ones(len(cp)), cp["year"].to_numpy(float)])
                coef, *_ = np.linalg.lstsq(design, cp["yield_kg_ha"].to_numpy(float), rcond=None)
                b_c = float(coef[1])
            else:
                b_c = np.nan
            if np.isfinite(b_c):
                w = 8.0 / (8.0 + len(cp))
                b = (1.0 - w) * b_c + w * b_state
            else:
                b = b_state
            pred = float(cp["yield_kg_ha"].mean() + b * (int(year) - cp["year"].mean())) if len(cp) >= 5 else np.nan
            rows.append({"county_fips": rec.county_fips, "year": int(year), "y_pred": pred, "y_true": rec.y_true})
    return pd.DataFrame(rows)


def _order(pred: pd.DataFrame) -> pd.Index:
    fips = pred["county_fips"].astype(str).str.zfill(5)
    return pd.Index(sorted(set(fips + "_" + pred["year"].astype(str))))


def summarize() -> None:
    rows = []
    metrics = []
    base = None
    if FACTOR_PRED.exists():
        base = pd.read_csv(FACTOR_PRED, dtype={"county_fips": str})
        base = base[(base["split"].eq("test")) & (base["cutoff"].astype(str).eq("08-01")) & (base["carbon"].eq("gpp"))].copy()
    for tag in ("mask_weighted", "mask_pure50", "nrt_gpp_swap"):
        path = OUT / "preds" / f"{tag}.csv"
        if not path.exists():
            continue
        pred = pd.read_csv(path, dtype={"county_fips": str})
        tab = per_seed_metrics(pred, ["model"])
        tab["cube"] = tag
        metrics.append(tab)
        order = _order(pred)
        cube = load_cube(tag if tag != "nrt_gpp_swap" else "nrt_gpp_swap")
        county_blocks, spatial = _blocks(order, cube)
        for a, b, label in (
            ("fx_gpp_10", "fx_gpp_00", "temperature_minus_neither"),
            ("fx_gpp_01", "fx_gpp_00", "moisture_minus_neither"),
            ("fx_gpp_11", "fx_gpp_00", "both_minus_neither"),
            ("fx_gpp_11", "fx_gpp_10", "both_minus_temperature"),
        ):
            for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                if blocks is None:
                    continue
                rec = _boot_pair(pred, a, b, order, blocks, label)
                rec["cube"] = tag
                rec["scheme"] = scheme
                rows.append(rec)
        if base is not None:
            both_order = order.intersection(_order(base))
            for contrast, left, right in (
                ("mask_minus_base_temperature", "fx_gpp_10", "fx_gpp_00"),
                ("mask_minus_base_moisture", "fx_gpp_01", "fx_gpp_00"),
            ):
                for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                    if blocks is None:
                        continue
                    # Recompute blocks on the shared order.
                    shared_blocks = blocks[np.isin(order, both_order)] if scheme == "county" else None
                    if scheme == "spatial":
                        _, shared_spatial = _blocks(both_order, cube)
                        shared_blocks = shared_spatial
                    else:
                        codes, _ = _blocks(both_order, cube)
                        shared_blocks = codes
                    se_l = _aligned(pred, left, both_order)
                    se_r = _aligned(pred, right, both_order)
                    se_bl = _aligned(base, left, both_order)
                    se_br = _aligned(base, right, both_order)

                    def stat(idx, se_l=se_l, se_r=se_r, se_bl=se_bl, se_br=se_br):
                        inc = lambda s: float(np.sqrt(s[idx].mean(axis=0)).mean())
                        return (inc(se_l) - inc(se_r)) - (inc(se_bl) - inc(se_br))

                    rng = np.random.default_rng(42)
                    n = len(both_order)
                    ub = np.unique(shared_blocks)
                    members = {k: np.where(shared_blocks == k)[0] for k in ub}
                    draws = [np.concatenate([members[k] for k in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(2000)]
                    diffs = np.array([stat(i) for i in draws])
                    rows.append({
                        "diff": stat(np.arange(n)),
                        "ci025": float(np.quantile(diffs, 0.025)),
                        "ci975": float(np.quantile(diffs, 0.975)),
                        "n": int(n),
                        "n_blocks": int(len(ub)),
                        "contrast": contrast,
                        "cube": tag,
                        "scheme": scheme,
                    })
    ohio_path = OUT / "preds" / "ohio_external.csv"
    if ohio_path.exists():
        pred = pd.read_csv(ohio_path, dtype={"county_fips": str})
        tab = per_seed_metrics(pred, ["model"])
        tab["cube"] = "ohio_ext"
        metrics.append(tab)
        order = _order(pred)
        cube = load_cube("ohio_ext")
        county_blocks, spatial = _blocks(order, cube)
        for a, b, label in (
            ("core", "matched_linear", "core_minus_matched"),
            ("core", "temporal", "core_minus_temporal"),
        ):
            for scheme, blocks in (("county", county_blocks), ("spatial", spatial)):
                if blocks is None:
                    continue
                rec = _boot_pair(pred, a, b, order, blocks, label)
                rec["cube"] = "ohio_ext"
                rec["scheme"] = scheme
                rows.append(rec)
        one = pred[(pred["model"].eq("core")) & (pred["seed"].eq(42))][["county_fips", "year", "y_true"]]
        shrink = _shrinkage(one)
        shrink = shrink[shrink["y_pred"].notna()]
        shrink_rmse = float(np.sqrt(np.mean((shrink["y_pred"] - shrink["y_true"]) ** 2)))
        (OUT / "ohio_shrinkage.json").write_text(
            json.dumps({"n": int(len(shrink)), "rmse": shrink_rmse}, indent=2), encoding="utf-8"
        )
        print(f"ohio shrinkage n={len(shrink)} rmse={shrink_rmse:.1f}", flush=True)
    if metrics:
        pd.concat(metrics, ignore_index=True).to_csv(OUT / "metrics.csv", index=False)
    if rows:
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / "contrasts.csv", index=False)
        cols = [c for c in ["cube", "contrast", "scheme", "diff", "ci025", "ci975", "n"] if c in tab.columns]
        print(tab[cols].to_string(index=False), flush=True)


def main() -> int:
    cfg = base_cfg()
    existing = OUT / "protocol.json"
    locked_at = datetime.now().astimezone().isoformat(timespec="seconds")
    if existing.exists():
        locked_at = json.loads(existing.read_text(encoding="utf-8")).get("locked_at", locked_at)
    protocol = {
        "name": "mask_nrt_ohio_extension",
        "locked_at": locked_at,
        "replaces_frozen_results": False,
        "mask": "weighted = 2012-2016 CDL corn frequency times good-QC pixels; pure50 = mean inside frequency >= 0.5 and good QC. August stages replaced. July untouched.",
        "nrt": "August GPP only, county mean, no QC, no mask. Collection 6 for 2017-2020 and collection 061 for 2021-2025. ET and PET stay gap-filled.",
        "ohio": "train six states 2017-2021, early-stop 2022, test Ohio 2023-2025. County-mean MODIS, no maize mask. Harvested area >= 500 ha. gqs set to 1 and not used.",
        "factorial_formula": "same shared equation as results/factor_tw, GPP cells only, August, lambda_mono 0",
        "seeds": SEEDS,
        "archived_nrt_cube": "not used; GPP scale does not match the frozen cube",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    cubes = {p.stem.replace("county_year_cutoff_", "") for p in (ROOT / "data_processed" / "cube").glob("county_year_cutoff_*.parquet")}
    t0 = time.time()
    for tag in ("mask_weighted", "mask_pure50", "nrt_gpp_swap"):
        if tag not in cubes:
            print(f"waiting for cube {tag}", flush=True)
            continue
        if tag == "nrt_gpp_swap":
            cov = json.loads((ROOT / "data_processed" / "cube" / "nrt_gpp_swap_coverage.json").read_text(encoding="utf-8"))
            missing = [y for y in range(2017, 2026) if y not in cov["years"]]
            if missing:
                print(f"skip nrt, years missing {missing}", flush=True)
                continue
        run_factorial(cfg, tag)
    if "ohio_ext" in cubes:
        run_ohio(cfg)
    else:
        print("waiting for ohio cube", flush=True)
    summarize()
    protocol["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    protocol["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"elapsed {protocol['runtime_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
