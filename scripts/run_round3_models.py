"""Round-3 extension models. Writes only results/round3.

Does not call revlib.fit, does not overwrite results/factor_tw or
results/review_rev, and does not add a new network. The shared factorial head
is the one already used for the temperature-by-moisture table.

Experiments, each skipped when its prediction file already has that seed:
  stability   August factorial, seeds 42-51, both carbon proxies
  ohio        four GPP cells, Ohio 2023-2025
  c61         GF and non-GF GPP, train 2021-2022, val 2023, test 2024-2025
  residual    trend plus XGBoost and trend plus the four GPP cells
  light       scale match, common observed stages, encoder without GPP, fixed slope
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.revlib import _forward, base_cfg, make_datasets, make_loss, predict  # noqa: E402
from scripts.run_factor_tw import CELLS, _install_variants, _observed_apar, _variant  # noqa: E402
from scripts.run_review_revision import _xgb  # noqa: E402
from src.data.cube import load_cube  # noqa: E402
from src.evaluate import regression_metrics  # noqa: E402
from src.models.baselines import _flat_matrix  # noqa: E402
from src.train import device, set_seed  # noqa: E402

OUT = ROOT / "results" / "round3"
PRED = OUT / "preds"
for _d in (OUT, PRED, OUT / "logs", OUT / "ckpt"):
    _d.mkdir(parents=True, exist_ok=True)

XGB_FIXED = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
LABELS = ROOT / "data_raw" / "nass_qs" / "county_year_label_qs.csv"
SIX = ["IA", "IL", "IN", "MN", "NE", "SD"]


def _fit(cfg, tr, va, variant: str, seed: int, tag: str, *, b_init: float | None = None, raw_a_init: float | None = None, freeze_a: bool = False):
    import scripts.revlib as revlib

    set_seed(seed)
    dev = device()
    model = revlib.build_variant(cfg, tr, variant).to(dev)
    if b_init is not None or raw_a_init is not None:
        with torch.no_grad():
            if b_init is not None:
                model.physics.b.fill_(b_init)
            if raw_a_init is not None:
                model.physics.raw_a.fill_(raw_a_init)
    if freeze_a:
        model.physics.raw_a.requires_grad_(False)
    loss_fn = make_loss(cfg, variant)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    best, best_state, bad, hist = float("inf"), None, 0, []
    for epoch in range(1, int(cfg.train.max_epochs) + 1):
        model.train()
        losses = []
        for year in tr.grouped_years():
            b = tr.make_year_batch(year, dev)
            out = _forward(model, b, enable_mono=False)
            ls = loss_fn(out, b.y, torch.ones_like(b.gqs), epoch=epoch)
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
    pd.DataFrame(hist).to_csv(OUT / "logs" / f"{tag}_{variant}_seed{seed}.csv", index=False)
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed, "tag": tag}, OUT / "ckpt" / f"{tag}_{variant}_seed{seed}.pt")
    return model, pd.DataFrame(hist)


def _append(path: Path, frame: pd.DataFrame) -> None:
    if path.exists() and path.stat().st_size > 0:
        frame = pd.concat([pd.read_csv(path, dtype={"county_fips": str}), frame], ignore_index=True)
    frame.to_csv(path, index=False)


def _have(path: Path, variant: str, seed: int) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    got = pd.read_csv(path, usecols=["model", "seed"])
    return bool(((got["model"] == variant) & (got["seed"] == seed)).any())


def _run_cells(cfg, tr, va, te, path: Path, tag: str, carbons, seeds, restore: pd.DataFrame | None = None, **fit_kw) -> None:
    for carbon in carbons:
        for bits in CELLS:
            variant = _variant(carbon, bits)
            for seed in seeds:
                if _have(path, variant, seed):
                    print(f"skip {tag} {variant} {seed}", flush=True)
                    continue
                t0 = time.time()
                model, hist = _fit(cfg, tr, va, variant, seed, tag, **fit_kw)
                pred = predict(model, te)
                if restore is not None:
                    pred["county_fips"] = pred["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
                    pred["year"] = pred["year"].astype(int)
                    add = restore.copy()
                    add["county_fips"] = add["county_fips"].astype(str).str.zfill(5)
                    add["year"] = add["year"].astype(int)
                    pred = pred.merge(add, on=["county_fips", "year"], how="left")
                    if pred["pred_shrink"].isna().any():
                        raise RuntimeError(f"{tag} trend merge missed {int(pred['pred_shrink'].isna().sum())} rows")
                    pred["y_pred"] = pred["y_pred"] + pred["pred_shrink"]
                    pred["y_true"] = pred["y_true"] + pred["pred_shrink"]
                pred["model"] = variant
                pred["carbon"] = carbon
                pred["seed"] = seed
                pred["split"] = "test"
                pred["best_epoch"] = int(hist["val_rmse"].idxmin() + 1)
                _append(path, pred)
                err = pred["y_true"] - pred["y_pred"]
                print(
                    f"[{tag}] {variant} seed={seed} val={hist['val_rmse'].min():.0f} "
                    f"test={float(np.sqrt(np.mean(err ** 2))):.0f} {time.time()-t0:.0f}s",
                    flush=True,
                )


def _aug(tag: str) -> pd.DataFrame:
    cube = load_cube(tag)
    cube = cube[cube["cutoff"].astype(str).eq("08-01")].copy()
    cube["county_fips"] = cube["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    return cube


def _prepare(tr, va, te, mode: str, scale: float | None = None):
    for ds in (tr, va, te):
        _observed_apar(ds)
    if mode == "scale":
        g = float(tr.gpp.sum(axis=1).mean())
        light = float((tr.fpar * tr.srad).sum(axis=1).mean())
        scale = g / light
        for ds in (tr, va, te):
            ds.srad = ds.srad * np.float32(scale)
        print(f"train-only light scale={scale:.4f}", flush=True)
        (OUT / "light_scale.json").write_text(
            '{"scale": %s, "train_mean_gpp_sum": %s, "train_mean_light_sum": %s}\n' % (scale, g, light),
            encoding="utf-8",
        )
    if mode == "common":
        for ds in (tr, va, te):
            _common_stages(ds)
    return scale


def _common_stages(ds) -> None:
    n = ds.n_bins
    def col(name):
        return np.column_stack([pd.to_numeric(ds.samples[f"{name}_t{i}"], errors="coerce").to_numpy() for i in range(n)])
    common = np.isfinite(col("gpp")) & np.isfinite(col("fpar")) & np.isfinite(col("srad"))
    ds.gpp = np.where(common, np.clip(col("gpp"), 0, None), 0).astype(np.float32) * 1000.0
    ds.fpar = np.where(common, np.clip(col("fpar"), 0, 1), 0).astype(np.float32)
    ds.srad = np.where(common, np.clip(col("srad"), 0, None), 0).astype(np.float32)


def _trend_map(rows: pd.DataFrame) -> pd.DataFrame:
    labels = pd.read_csv(LABELS, dtype={"county_fips": str})
    labels["county_fips"] = labels["county_fips"].astype(str).str.zfill(5)
    labels = labels[labels["year"].between(2000, 2025) & labels["yield_kg_ha"].notna()]
    by_county = {k: v.sort_values("year") for k, v in labels.groupby("county_fips")}
    by_state = {k: v for k, v in labels.groupby("state_alpha")}
    slope_cache = {}
    out = []
    for rec in rows.itertuples(index=False):
        year = int(rec.year)
        cp = by_county.get(rec.county_fips)
        cp = cp[cp["year"] < year] if cp is not None else cp
        sp = by_state[rec.state_alpha]
        sp = sp[sp["year"] < year]
        key = (rec.state_alpha, year)
        if key not in slope_cache:
            xs, ys = [], []
            for _, one in sp.groupby("county_fips"):
                if len(one) < 5:
                    continue
                xs.append(one["year"].to_numpy(float) - one["year"].mean())
                ys.append(one["yield_kg_ha"].to_numpy(float) - one["yield_kg_ha"].mean())
            if xs:
                x = np.concatenate(xs)
                y = np.concatenate(ys)
                slope_cache[key] = float(np.dot(x, y) / np.dot(x, x))
            else:
                slope_cache[key] = np.nan
        b_state = slope_cache[key]
        n = 0 if cp is None else len(cp)
        b_c = np.nan
        if n >= 8:
            x = np.column_stack([np.ones(n), cp["year"].to_numpy(float)])
            coef, *_ = np.linalg.lstsq(x, cp["yield_kg_ha"].to_numpy(float), rcond=None)
            b_c = float(coef[1])
        if n >= 8 and np.isfinite(b_state):
            w = 8.0 / (8.0 + n)
            b = (1.0 - w) * b_c + w * b_state
            pred = float(cp["yield_kg_ha"].mean() + b * (year - cp["year"].mean()))
        elif n >= 5 and np.isfinite(b_state):
            pred = float(cp["yield_kg_ha"].mean() + b_state * (year - cp["year"].mean()))
        else:
            pred = np.nan
        out.append({"county_fips": rec.county_fips, "year": year, "pred_shrink": pred})
    return pd.DataFrame(out)


def stability(cfg) -> None:
    cube = _aug("rev_confirm")
    y = cube["year"].astype(int)
    cube["temporal_split"] = "other"
    cube.loc[y.between(2017, 2021), "temporal_split"] = "train"
    cube.loc[y.eq(2022), "temporal_split"] = "val"
    cube.loc[y.isin([2023, 2024, 2025]), "temporal_split"] = "test"
    tr, va, te = make_datasets(cube, cfg, "08-01")
    for ds in (tr, va, te):
        _observed_apar(ds)
    _run_cells(cfg, tr, va, te, PRED / "stability10_aug.csv", "stability10", ("gpp", "apar"), list(range(42, 52)))


def ohio(cfg) -> None:
    cube = _aug("ohio_ext")
    year = cube["year"].astype(int)
    cube["temporal_split"] = "other"
    cube.loc[cube["state_alpha"].isin(SIX) & year.between(2017, 2021), "temporal_split"] = "train"
    cube.loc[cube["state_alpha"].isin(SIX) & year.eq(2022), "temporal_split"] = "val"
    cube.loc[cube["state_alpha"].eq("OH") & year.isin([2023, 2024, 2025]), "temporal_split"] = "test"
    tr, va, te = make_datasets(cube, cfg, "08-01")
    if set(te.samples["state_alpha"]) != {"OH"}:
        raise SystemExit("Ohio test split is not Ohio-only")
    for ds in (tr, va, te):
        _observed_apar(ds)
    _run_cells(cfg, tr, va, te, PRED / "ohio_gpp_factor.csv", "ohio_gpp", ("gpp",), [42, 43, 44])


def c61(cfg) -> None:
    for tag, cube_name in (("c61_gf", "rev_confirm"), ("c61_nrt", "nrt_gpp_swap")):
        cube = _aug(cube_name)
        y = cube["year"].astype(int)
        cube = cube[y.between(2021, 2025)].copy()
        y = cube["year"].astype(int)
        cube["temporal_split"] = "other"
        cube.loc[y.isin([2021, 2022]), "temporal_split"] = "train"
        cube.loc[y.eq(2023), "temporal_split"] = "val"
        cube.loc[y.isin([2024, 2025]), "temporal_split"] = "test"
        tr, va, te = make_datasets(cube, cfg, "08-01")
        for ds in (tr, va, te):
            _observed_apar(ds)
        _run_cells(cfg, tr, va, te, PRED / f"{tag}.csv", tag, ("gpp",), [42, 43, 44])


def residual(cfg) -> None:
    cube = _aug("rev_confirm")
    y = cube["year"].astype(int)
    cube["temporal_split"] = "other"
    cube.loc[y.between(2017, 2021), "temporal_split"] = "train"
    cube.loc[y.eq(2022), "temporal_split"] = "val"
    cube.loc[y.isin([2023, 2024, 2025]), "temporal_split"] = "test"
    cube = cube[cube["temporal_split"].ne("other")].copy()
    keys = cube[["county_fips", "year", "state_alpha"]].drop_duplicates()
    trend = _trend_map(keys)
    trend.to_csv(OUT / "trend_all_splits.csv", index=False)
    cube = cube.merge(trend, on=["county_fips", "year"], how="left")
    before = len(cube)
    cube = cube[np.isfinite(cube["pred_shrink"])].copy()
    print(f"residual rows kept {len(cube)} of {before}", flush=True)
    cube["yield_kg_ha_obs"] = cube["yield_kg_ha"]
    cube["anomaly"] = cube["yield_kg_ha"] - cube["pred_shrink"]
    # The network target is the anomaly. The stored yield is restored after prediction.
    cube["yield_kg_ha"] = cube["anomaly"]
    tr, va, te = make_datasets(cube, cfg, "08-01")
    for ds in (tr, va, te):
        _observed_apar(ds)
    path = PRED / "trend_residual.csv"
    # raw_a starts at -5 so the carbon term starts near zero. The label is an
    # anomaly, not a yield, so the yield-head start at raw_a=1 would open near
    # several thousand kg/ha.
    _run_cells(
        cfg, tr, va, te, path, "residual_gpp", ("gpp",), [42, 43, 44],
        restore=trend, b_init=0.0, raw_a_init=-5.0,
    )
    # XGBoost on the same anomaly labels and the same rows.
    xgb_rows = []
    xtr, _, _ = _flat_matrix(tr.samples, cfg)
    ytr = tr.samples["yield_kg_ha"].to_numpy(float)
    for seed in (42, 43, 44):
        if _have(path, "trend_xgb", seed):
            continue
        model = _xgb(XGB_FIXED, seed).fit(xtr, ytr)
        part = te.samples.copy()
        xte, _, _ = _flat_matrix(part, cfg)
        part = part[["county_fips", "year", "cutoff", "state_alpha", "pred_shrink", "yield_kg_ha_obs"]].copy()
        part["y_pred"] = model.predict(xte) + part["pred_shrink"].to_numpy(float)
        part["y_true"] = part["yield_kg_ha_obs"]
        part["model"] = "trend_xgb"
        part["carbon"] = "none"
        part["seed"] = seed
        part["split"] = "test"
        xgb_rows.append(part)
        err = part["y_true"] - part["y_pred"]
        print(f"[residual] xgb seed={seed} test={float(np.sqrt(np.mean(err ** 2))):.0f}", flush=True)
    if xgb_rows:
        _append(path, pd.concat(xgb_rows, ignore_index=True))


def light(cfg) -> None:
    cube = _aug("rev_confirm")
    y = cube["year"].astype(int)
    cube["temporal_split"] = "other"
    cube.loc[y.between(2017, 2021), "temporal_split"] = "train"
    cube.loc[y.eq(2022), "temporal_split"] = "val"
    cube.loc[y.isin([2023, 2024, 2025]), "temporal_split"] = "test"
    # Scale-matched light proxy.
    tr, va, te = make_datasets(cube, cfg, "08-01")
    _prepare(tr, va, te, "scale")
    _run_cells(cfg, tr, va, te, PRED / "light_scale.csv", "light_scale", ("apar",), [42, 43, 44])
    # Stages where GPP and FPAR x shortwave are both observed.
    tr, va, te = make_datasets(cube, cfg, "08-01")
    _prepare(tr, va, te, "common")
    _run_cells(cfg, tr, va, te, PRED / "light_common.csv", "light_common", ("gpp", "apar"), [42, 43, 44])
    # Encoder does not receive GPP. The light branch is unchanged.
    dropped = cube.copy()
    for i in range(8):
        dropped[f"gpp_t{i}"] = np.nan
    tr, va, te = make_datasets(dropped, cfg, "08-01")
    _prepare(tr, va, te, "none")
    _run_cells(cfg, tr, va, te, PRED / "light_encoder_drop.csv", "light_drop", ("apar",), [42, 43, 44])
    # Fixed initial carbon slope, GPP branch.
    tr, va, te = make_datasets(cube, cfg, "08-01")
    for ds in (tr, va, te):
        _observed_apar(ds)
    _run_cells(cfg, tr, va, te, PRED / "gpp_fixed_slope.csv", "gpp_fixed_a", ("gpp",), [42, 43, 44], freeze_a=True)


def main() -> int:
    _install_variants()
    cfg = base_cfg()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {
        "stability": stability,
        "ohio": ohio,
        "c61": c61,
        "residual": residual,
        "light": light,
    }
    order = list(steps) if which == "all" else [which]
    for name in order:
        print(f"== {name} ==", flush=True)
        steps[name](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
