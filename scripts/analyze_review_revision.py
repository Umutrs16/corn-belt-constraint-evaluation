"""Tables and diagnostics for the 2026-09-28 revision (reads results/review_rev/preds, ckpt).

  python scripts/analyze_review_revision.py            (all tables; writes tables/*.csv and summary.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.revlib import (  # noqa: E402
    CKPT_DIR,
    CUTOFFS,
    OUT,
    PRED_DIR,
    SEEDS,
    STATES,
    TAB_DIR,
    _forward,
    base_cfg,
    build_variant,
    make_datasets,
    make_loss,
    per_seed_metrics,
    predict,
)
from src.data.cube import load_cube  # noqa: E402
from src.evaluate import regression_metrics  # noqa: E402
from src.train import device  # noqa: E402

PRIMARY = "rev_strict"
Z90 = float(norm.ppf(0.95))
N_BOOT = 2000


def _read(name: str) -> pd.DataFrame:
    p = PRED_DIR / name
    return pd.read_csv(p, dtype={"county_fips": str, "cutoff": str}) if p.exists() else pd.DataFrame()


def _test(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["split"].eq("test")].copy()


def all_preds(cube: str) -> pd.DataFrame:
    return pd.concat([_read(f"main_{cube}.csv"), _read(f"baselines_{cube}.csv")], ignore_index=True)


# ---------------------------------------------------------------- bootstrap (mean of per-seed RMSE)
def se_matrix(test: pd.DataFrame, model: str, order: pd.Index) -> np.ndarray:
    part = test[test["model"].eq(model)]
    cols = []
    for _, sp in part.groupby("seed"):
        s = sp.set_index("county_fips").reindex(order)
        cols.append(((s["y_true"] - s["y_pred"]) ** 2).to_numpy(float))
    return np.column_stack(cols)


def boot_diff(se_a: np.ndarray, se_b: np.ndarray, blocks: np.ndarray | None = None, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = se_a.shape[0]

    def stat(idx):
        return float(np.sqrt(se_a[idx].mean(axis=0)).mean() - np.sqrt(se_b[idx].mean(axis=0)).mean())

    if blocks is None:
        draws = [rng.integers(0, n, n) for _ in range(n_boot)]
        nb = n
    else:
        ub = np.unique(blocks)
        members = {k: np.where(blocks == k)[0] for k in ub}
        draws = [np.concatenate([members[k] for k in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(n_boot)]
        nb = len(ub)
    diffs = np.array([stat(i) for i in draws])
    return {"diff": stat(np.arange(n)), "ci025": float(np.quantile(diffs, 0.025)), "ci975": float(np.quantile(diffs, 0.975)),
            "share_boot_lt0": float(np.mean(diffs < 0)), "n": int(n), "n_blocks": int(nb)}


def spatial_blocks(fips: pd.Index, k: int = 30) -> np.ndarray:
    cube = load_cube(PRIMARY)
    ll = cube.drop_duplicates("county_fips").set_index("county_fips").reindex(fips)[["lat", "lon"]].to_numpy(float)
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(ll)


# ---------------------------------------------------------------- tables
def t_boundary() -> pd.DataFrame:
    rows = []
    for cube, label in [("rev_orig", "原始立方体（GPP 列缺陷，跨界合成期）"), ("rev_fix", "修复 GPP 读取"),
                        ("rev_fixstrict", "+ 严格合成期窗口（L1）"), ("rev_strict", "+ 土壤采用 t−1 CDL 掩膜")]:
        df = all_preds(cube)
        if df.empty:
            continue
        m = per_seed_metrics(_test(df), ["cutoff", "model"])
        m["cube"], m["label"] = cube, label
        rows.append(m)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(TAB_DIR / "T_boundary_effect.csv", index=False)
    return out


def t_main() -> pd.DataFrame:
    m = per_seed_metrics(_test(all_preds(PRIMARY)), ["cutoff", "model"])
    m.to_csv(TAB_DIR / "T_main_strict.csv", index=False)
    return m


def t_boot(cutoff: str = "08-01") -> pd.DataFrame:
    test = _test(all_preds(PRIMARY))
    test = test[test["cutoff"].eq(cutoff)]
    order = pd.Index(sorted(test["county_fips"].unique()))
    blocks = spatial_blocks(order)
    states = test.drop_duplicates("county_fips").set_index("county_fips").reindex(order)["state_alpha"].to_numpy()
    core = se_matrix(test, "core", order)
    rows = []
    for other in ["temporal", "historical_mean", "xgb_fixed", "xgb_tuned"]:
        if not test["model"].eq(other).any():
            continue
        ob = se_matrix(test, other, order)
        for scheme, bl in (("县级配对", None), ("空间块（k-means 30 块）", blocks), ("州聚类（6 块）", states)):
            r = boot_diff(core, ob, bl)
            rows.append({"cutoff": cutoff, "comparison": f"core - {other}", "scheme": scheme, **r})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / f"T_boot_{cutoff.replace('-', '')}.csv", index=False)
    return out


def t_cutoff_pairs() -> pd.DataFrame:
    test = _test(all_preds(PRIMARY))
    core = test[test["model"].eq("core")]
    order = pd.Index(sorted(core["county_fips"].unique()))
    blocks = spatial_blocks(order)
    se = {c: se_matrix(core[core["cutoff"].eq(c)], "core", order) for c in CUTOFFS}
    rows = []
    for a, b in [("07-01", "08-01"), ("07-15", "07-01"), ("07-15", "08-01"), ("06-15", "07-01")]:
        for scheme, bl in (("县级配对", None), ("空间块", blocks)):
            rows.append({"pair": f"{a} - {b}", "scheme": scheme, **boot_diff(se[a], se[b], bl)})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "T_cutoff_pairs.csv", index=False)
    return out


def t_state(cutoff: str = "08-01") -> pd.DataFrame:
    test = _test(all_preds(PRIMARY))
    test = test[test["cutoff"].eq(cutoff) & test["model"].isin(["core", "temporal", "xgb_tuned", "historical_mean"])]
    m = per_seed_metrics(test, ["state_alpha", "model"])
    m.to_csv(TAB_DIR / "T_state.csv", index=False)
    return m


def cube_2022(cutoff="08-01") -> pd.DataFrame:
    c = load_cube(PRIMARY)
    c = c[(c["year"].astype(int).eq(2022)) & (c["cutoff"].astype(str).eq(cutoff))].copy()
    hw = [f"heatwave_days_t{t}" for t in range(8)]
    ep = [f"et_pet_t{t}" for t in range(8)]
    c["heat_days"] = c[hw].sum(axis=1, min_count=1)
    c["etpet_mean"] = c[ep].mean(axis=1)
    return c[["county_fips", "state_alpha", "gqs", "purity", "completeness", "area_agreement", "heat_days", "etpet_mean", "lat", "lon"]]


def t_extreme_gqs() -> dict:
    test = _test(all_preds(PRIMARY))
    core = test[(test["cutoff"].eq("08-01")) & test["model"].eq("core")].merge(cube_2022(), on=["county_fips", "state_alpha"], how="left")
    q75, q25 = float(core.drop_duplicates("county_fips")["heat_days"].quantile(0.75)), float(core.drop_duplicates("county_fips")["etpet_mean"].quantile(0.25))
    subsets = {"全部 2022 县": core, f"高温：≥Q75={q75:.1f} d": core[core["heat_days"] >= q75], "非高温": core[core["heat_days"] < q75],
               f"低水分：ET/PET≤Q25={q25:.3f}": core[core["etpet_mean"] <= q25], "其他县": core[core["etpet_mean"] > q25]}
    rows = []
    for name, part in subsets.items():
        m = per_seed_metrics(part.assign(g=name), ["g"]).iloc[0].to_dict()
        rows.append({"subset": name, **{k: m[k] for k in ["n", "r2", "rmse", "rmse_sd", "mae"]}})
    ext = pd.DataFrame(rows)
    ext.to_csv(TAB_DIR / "T_extreme.csv", index=False)
    one = core.drop_duplicates("county_fips")
    qs = one["gqs"].quantile([0.25, 0.5, 0.75]).to_list()
    core["gqs_q"] = pd.qcut(core["gqs"], 4, labels=["Q1（低）", "Q2", "Q3", "Q4（高）"])
    g = per_seed_metrics(core, ["gqs_q"])
    g["gqs_mean"] = core.groupby("gqs_q", observed=True)["gqs"].mean().to_numpy()
    g.to_csv(TAB_DIR / "T_gqs_quartile.csv", index=False)
    ens = core.groupby("county_fips").agg(y=("y_true", "mean"), p=("y_pred", "mean"), lv=("log_var", "mean"), gqs=("gqs", "first"))
    rec = {"q75_heat": q75, "q25_etpet": q25, "gqs_mean": float(one["gqs"].mean()), "gqs_q": qs,
           "gqs_abs_err_r": float(np.corrcoef(ens["gqs"], (ens["y"] - ens["p"]).abs())[0, 1]),
           "gqs_sigma_r": float(np.corrcoef(ens["gqs"], np.exp(0.5 * ens["lv"]))[0, 1]),
           "area_gap_gt20_share": float((one["area_agreement"] < np.exp(-abs(np.log(1.2)))).mean())}
    return {"extreme": ext, "gqs": g, "rec": rec}


# ---------------------------------------------------------------- checkpoints
def _load_model(cfg, ds, tag: str, variant: str, seed: int):
    ck = torch.load(CKPT_DIR / f"{tag}_{variant}_seed{seed}.pt", map_location="cpu", weights_only=False)
    model = build_variant(cfg, ds, variant)
    model.load_state_dict(ck["state_dict"])
    return model.to(device()).eval()


def t_direction(delta: float = 0.1) -> pd.DataFrame:
    cfg = base_cfg()
    samples = load_cube(PRIMARY)
    tr, va, te = make_datasets(samples, cfg, "08-01")
    rows, stress_rows = [], []
    for variant, modes in (("core", ["phys", "dyn", "both"]), ("temporal", ["dyn"])):
        for seed in SEEDS:
            model = _load_model(cfg, tr, f"{PRIMARY}_0801", variant, seed)
            base = predict(model, te)
            for mode in modes:
                pert = predict(model, te, perturb=mode, delta=delta)
                d = pert["y_pred"].to_numpy() - base["y_pred"].to_numpy()
                for st, idx in [("全部", slice(None))] + [(s, base["state_alpha"].eq(s).to_numpy()) for s in STATES]:
                    dd = d[idx]
                    rows.append({"model": variant, "perturb": mode, "seed": seed, "state": st, "n": int(len(dd)),
                                 "mean_dy": float(dd.mean()), "median_dy": float(np.median(dd)), "share_neg": float((dd < 0).mean())})
            if variant == "core":
                for split, ds in (("train", tr), ("val", va), ("test", te)):
                    p = predict(model, ds)
                    mult = 1.0 - p["stress"].to_numpy()
                    stress_rows.append({"seed": seed, "split": split, "n": len(p), "ky_sum": float(model.physics.ky.sum()),
                                        "ky": json.dumps([round(float(v), 3) for v in model.physics.ky.detach().cpu()]),
                                        "a": float(model.physics.a), "b": float(model.physics.b.detach().cpu()),
                                        "mult_min": float(mult.min()), "mult_share_neg": float((mult < 0).mean()),
                                        "yphys_min": float(p["y_phys"].min()), "yphys_share_neg": float((p["y_phys"] < 0).mean()),
                                        "yhat_share_neg": float((p["y_pred"] < 0).mean())})
    out = pd.DataFrame(rows)
    agg = out.groupby(["model", "perturb", "state"], as_index=False).agg(n=("n", "first"), mean_dy=("mean_dy", "mean"),
                                                                           mean_dy_sd=("mean_dy", "std"), share_neg=("share_neg", "mean"))
    agg.to_csv(TAB_DIR / "T_direction.csv", index=False)
    pd.DataFrame(stress_rows).to_csv(TAB_DIR / "T_physics_bounds.csv", index=False)
    return agg


def t_loso_bounds() -> pd.DataFrame:
    cfg = base_cfg()
    samples = load_cube(PRIMARY)
    from src.data.splits import add_split_flags
    rows = []
    for st in STATES:
        tagged = add_split_flags(samples, cfg, loso_state=st)
        tr, va, te = make_datasets(tagged, cfg, "08-01", split_col="loso_split")
        for seed in SEEDS:
            path = CKPT_DIR / f"{PRIMARY}_loso_{st}_core_seed{seed}.pt"
            if not path.exists():
                continue
            model = _load_model(cfg, tr, f"{PRIMARY}_loso_{st}", "core", seed)
            p = predict(model, te)
            mult = 1.0 - p["stress"].to_numpy()
            rows.append({"loso_state": st, "seed": seed, "n": len(p), "mult_min": float(mult.min()), "mult_share_neg": float((mult < 0).mean()),
                         "yphys_share_neg": float((p["y_phys"] < 0).mean()), "ky_sum": float(model.physics.ky.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "T_loso_bounds.csv", index=False)
    return out


def t_loss_terms() -> pd.DataFrame:
    cfg = base_cfg()
    samples = load_cube(PRIMARY)
    tr, _, _ = make_datasets(samples, cfg, "08-01")
    rows = []
    for seed in SEEDS:
        model = _load_model(cfg, tr, f"{PRIMARY}_0801", "core", seed)
        model.train()
        loss_fn = make_loss(cfg, "core")
        lam = loss_fn.lambdas(epoch=10_000)
        enc = [p for n, p in model.named_parameters() if not n.startswith("physics.") and p.requires_grad]
        phys = [p for n, p in model.named_parameters() if n.startswith("physics.")]
        acc = {}
        n_tot = 0
        for year in tr.grouped_years():
            b = tr.make_year_batch(year, device())
            out = _forward(model, b, enable_mono=True)
            ls = loss_fn(out, b.y, torch.ones_like(b.gqs), epoch=10_000)
            y_hat, y = out["y_hat"], b.y
            terms = {"L_data": None, "L_phys": lam["phys"], "L_mono": lam["mono"], "L_range": lam["range"], "L_res": lam["res"], "L_unc": lam["unc"]}
            raw = {
                "L_data": _huber(y_hat - y, 400.0),
                "L_phys": torch.nn.functional.smooth_l1_loss(out["y_phys"], y),
                "L_mono": _mono(y_hat, out.get("et_pet")),
                "L_range": out.get("range_penalty", y_hat.new_zeros(())),
                "L_res": (out["delta_y"] ** 2).mean() / y.var().clamp_min(1.0),
                "L_unc": (0.5 * torch.exp(-out["log_var"]) * ((y_hat - y) / y.std().clamp_min(1.0)) ** 2 + 0.5 * out["log_var"]).mean(),
            }
            nb = len(y)
            n_tot += nb
            for k, v in raw.items():
                w = 1.0 if terms[k] is None else float(terms[k])
                wt = w * v
                g_enc = _gnorm(wt, enc)
                g_phys = _gnorm(wt, phys)
                a = acc.setdefault(k, {"weight": w, "value": 0.0, "weighted": 0.0, "grad_encoder": 0.0, "grad_physics": 0.0})
                a["value"] += float(v.detach()) * nb
                a["weighted"] += float(wt.detach()) * nb
                a["grad_encoder"] += g_enc * nb
                a["grad_physics"] += g_phys * nb
            _ = ls
        for k, a in acc.items():
            rows.append({"seed": seed, "term": k, "weight": a["weight"], **{m: a[m] / n_tot for m in ["value", "weighted", "grad_encoder", "grad_physics"]}})
    out = pd.DataFrame(rows).groupby("term", as_index=False, sort=False).mean(numeric_only=True).drop(columns="seed")
    out.to_csv(TAB_DIR / "T_loss_terms.csv", index=False)
    return out


def _huber(r, d):
    return torch.where(r.abs() <= d, 0.5 * r**2, d * (r.abs() - 0.5 * d)).mean()


def _mono(y_hat, et_pet):
    if et_pet is None or not et_pet.requires_grad:
        return y_hat.new_zeros(())
    g = torch.autograd.grad(y_hat.sum(), et_pet, create_graph=True, retain_graph=True, allow_unused=True)[0]
    return y_hat.new_zeros(()) if g is None else torch.relu(-g.mean(dim=1)).mean()


def _gnorm(term, params) -> float:
    if not term.requires_grad:
        return 0.0
    gs = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((g.detach() ** 2).sum() for g in gs if g is not None) + 0.0)) if any(g is not None for g in gs) else 0.0


# ---------------------------------------------------------------- uncertainty
def _interval(y, p, half):
    lo, hi = p - half, p + half
    cover = float(np.mean((y >= lo) & (y <= hi)))
    width = float(np.mean(hi - lo))
    a = 0.10
    iscore = float(np.mean((hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)))
    return cover, width, iscore


def t_conformal() -> dict:
    pred = _read(f"conformal_split_{PRIMARY}.csv")
    samples = load_cube(PRIMARY)
    ytr = samples[(samples["cutoff"].astype(str).eq("08-01")) & samples["temporal_split"].eq("train")]["yield_kg_ha"]
    y_std = float(ytr.std())
    rows, state_rows = [], []
    for seed, sp in pred.groupby("seed"):
        cal = sp[sp["cal_half"].eq("B_calibration")]
        te = sp[sp["cal_half"].eq("test")]
        sig_c = np.exp(0.5 * cal["log_var"].to_numpy()) * y_std
        scores = np.abs(cal["y_true"].to_numpy() - cal["y_pred"].to_numpy()) / sig_c
        n = len(scores)
        q = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher"))
        y, p = te["y_true"].to_numpy(), te["y_pred"].to_numpy()
        sig = np.exp(0.5 * te["log_var"].to_numpy()) * y_std
        for name, half in (("原始高斯 90% 区间（±1.645σ）", Z90 * sig), ("分割共形（±qσ，修正后）", q * sig), ("原实现（±1.645·q·σ，已废弃）", Z90 * q * sig)):
            c, w, s = _interval(y, p, half)
            rows.append({"seed": seed, "method": name, "q": q, "n_cal": n, "n_test": len(y), "coverage": c, "mean_width": w, "interval_score": s})
            for st in STATES:
                m = te["state_alpha"].eq(st).to_numpy()
                cs, ws, ss = _interval(y[m], p[m], half[m])
                state_rows.append({"seed": seed, "method": name, "state": st, "n": int(m.sum()), "coverage": cs, "mean_width": ws, "interval_score": ss})
    agg = pd.DataFrame(rows).groupby("method", as_index=False, sort=False).agg(
        q=("q", "mean"), n_cal=("n_cal", "first"), n_test=("n_test", "first"), coverage=("coverage", "mean"),
        coverage_sd=("coverage", "std"), mean_width=("mean_width", "mean"), interval_score=("interval_score", "mean"))
    st = pd.DataFrame(state_rows).groupby(["method", "state"], as_index=False, sort=False).agg(
        n=("n", "first"), coverage=("coverage", "mean"), mean_width=("mean_width", "mean"), interval_score=("interval_score", "mean"))
    agg.to_csv(TAB_DIR / "T_conformal.csv", index=False)
    st.to_csv(TAB_DIR / "T_conformal_state.csv", index=False)
    acc = per_seed_metrics(_test(pred), ["model"])
    return {"agg": agg, "state": st, "y_std_train": y_std, "point": acc}


# ---------------------------------------------------------------- other experiment summaries
def t_simple(name: str, group: list[str]) -> pd.DataFrame:
    df = _read(name)
    if df.empty:
        return df
    m = per_seed_metrics(_test(df), group)
    m.to_csv(TAB_DIR / f"T_{name.replace('.csv', '')}.csv", index=False)
    return m


def t_loso() -> dict:
    df = _read(f"loso_{PRIMARY}.csv")
    if df.empty:
        return {}
    test = _test(df)
    m = per_seed_metrics(test, ["loso_state", "model"])
    rows = []
    for st in STATES:
        t = test[test["loso_state"].eq(st)]
        order = pd.Index(sorted(t["county_fips"].astype(str).unique()))
        t = t.assign(key=t["county_fips"] + "_" + t["year"].astype(str))
        order = pd.Index(sorted(t["key"].unique()))
        tt = t.drop(columns="county_fips").rename(columns={"key": "county_fips"})
        core, temp = se_matrix(tt, "core", order), se_matrix(tt, "temporal", order)
        counties = tt.drop_duplicates("county_fips").set_index("county_fips").reindex(order).index.str.slice(0, 5).to_numpy()
        r = boot_diff(core, temp, blocks=counties)
        rows.append({"loso_state": st, **r})
    diff = pd.DataFrame(rows)
    m.to_csv(TAB_DIR / "T_loso.csv", index=False)
    diff.to_csv(TAB_DIR / "T_loso_diff.csv", index=False)
    fold = []
    samples = load_cube(PRIMARY)
    from src.data.splits import add_split_flags
    cfg = base_cfg()
    for st in STATES:
        s = add_split_flags(samples, cfg, loso_state=st)
        s = s[s["cutoff"].astype(str).eq("08-01")]
        fold.append({"loso_state": st,
                     "train": f"{'/'.join(x for x in STATES if x != st)}；2017–2020、2022；n={int(s['loso_split'].eq('train').sum())}",
                     "val": f"同上五州；2021；n={int(s['loso_split'].eq('val').sum())}",
                     "test": f"{st}；2017–2022；n={int(s['loso_split'].eq('test').sum())}"})
    pd.DataFrame(fold).to_csv(TAB_DIR / "T_loso_folds.csv", index=False)
    return {"metrics": m, "diff": diff, "folds": pd.DataFrame(fold)}


def t_irrigation() -> pd.DataFrame:
    irr = pd.read_csv(ROOT / "data_raw" / "nass_qs" / "census_irrigated_share.csv", dtype={"county_fips": str})
    irr = irr[irr["year"].eq(2017)][["county_fips", "irrigated_share"]]
    out = []
    df = _read(f"loso_{PRIMARY}.csv")
    if not df.empty:
        test = _test(df)
        test = test[test["model"].isin(["core", "temporal"])].merge(irr, on="county_fips", how="left")
        test["irr_group"] = pd.cut(test["irrigated_share"].fillna(0), [-0.01, 0.10, 0.50, 1.01], labels=["<10%", "10–50%", "≥50%"])
        m = per_seed_metrics(test, ["loso_state", "irr_group", "model"])
        m["setting"] = "LOSO"
        out.append(m)
    main = _test(all_preds(PRIMARY))
    main = main[main["cutoff"].eq("08-01") & main["model"].isin(["core", "temporal"])].merge(irr, on="county_fips", how="left")
    main["irr_group"] = pd.cut(main["irrigated_share"].fillna(0), [-0.01, 0.10, 0.50, 1.01], labels=["<10%", "10–50%", "≥50%"])
    m2 = per_seed_metrics(main, ["irr_group", "model"])
    m2["setting"] = "2022 时间外推"
    out.append(m2)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(TAB_DIR / "T_irrigation.csv", index=False)
    return res


def _county_blocks(fips: np.ndarray, k: int = 30) -> dict:
    cube = load_cube("rev_confirm")
    one = cube.drop_duplicates("county_fips").set_index("county_fips")
    uniq = pd.Index(sorted(set(fips)))
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(one.reindex(uniq)[["lat", "lon"]].to_numpy(float))
    return dict(zip(uniq, lab))


def t_confirm() -> pd.DataFrame:
    df = _read("confirm_rev_confirm.csv")
    test = _test(df)
    test = test.assign(key=test["county_fips"] + "_" + test["year"].astype(str))
    rows = []
    for cutoff in ("08-01", "07-01"):
        tc = test[test["cutoff"].eq(cutoff)]
        for years in ([2023], [2024], [2025], [2023, 2024, 2025]):
            part = tc[tc["year"].astype(int).isin(years)]
            order = pd.Index(sorted(part["key"].unique()))
            p2 = part.drop(columns="county_fips").rename(columns={"key": "county_fips"})
            fips = np.array([k[:5] for k in order])
            bmap = _county_blocks(fips)
            spatial = np.array([bmap[f] for f in fips])
            core = se_matrix(p2, "core", order)
            for other in ["temporal", "matched_linear", "historical_mean", "xgb_fixed", "xgb_tuned"]:
                ob = se_matrix(p2, other, order)
                schemes = [("县级配对", None if len(years) == 1 else fips), ("空间块（k-means 30 块）", spatial)]
                for scheme, bl in schemes:
                    r = boot_diff(core, ob, bl)
                    rows.append({"cutoff": cutoff, "years": "–".join(map(str, [years[0], years[-1]])) if len(years) > 1 else str(years[0]),
                                 "comparison": f"core - {other}", "scheme": scheme, **r})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "T_confirm_boot.csv", index=False)
    m = per_seed_metrics(test, ["cutoff", "year", "model"])
    pooled = per_seed_metrics(test.assign(year="2023–2025"), ["cutoff", "year", "model"])
    pd.concat([m, pooled], ignore_index=True).to_csv(TAB_DIR / "T_confirm_metrics.csv", index=False)
    return out


def t_physics_boot() -> pd.DataFrame:
    main = _test(_read(f"main_{PRIMARY}.csv"))
    main = main[main["cutoff"].eq("08-01")]
    phys = _test(_read(f"physics_{PRIMARY}.csv"))
    both = pd.concat([main[main["model"].isin(["core", "temporal"])], phys], ignore_index=True)
    order = pd.Index(sorted(both["county_fips"].unique()))
    blocks = spatial_blocks(order)
    core = se_matrix(both, "core", order)
    rows = []
    for other in ["matched_linear", "phys_gpp", "phys_gpp_ft", "phys_nolphys", "temporal"]:
        ob = se_matrix(both, other, order)
        for scheme, bl in (("县级配对", None), ("空间块（k-means 30 块）", blocks)):
            rows.append({"comparison": f"core - {other}", "scheme": scheme, **boot_diff(core, ob, bl)})
    for a, b in [("matched_linear", "temporal"), ("phys_gpp_ft", "phys_gpp"), ("matched_linear", "phys_gpp"), ("matched_linear", "phys_gpp_ft")]:
        sa, sb = se_matrix(both, a, order), se_matrix(both, b, order)
        for scheme, bl in (("县级配对", None), ("空间块（k-means 30 块）", blocks)):
            rows.append({"comparison": f"{a} - {b}", "scheme": scheme, **boot_diff(sa, sb, bl)})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "T_physics_boot.csv", index=False)
    return out


def t_confirm_bounds() -> pd.DataFrame:
    from scripts.run_review_revision import _split
    cfg = base_cfg()
    samples = _split(load_cube("rev_confirm"), [2017, 2018, 2019, 2020, 2021], [2022], [2023, 2024, 2025])
    rows = []
    for cutoff in ("08-01", "07-01"):
        tr, va, te = make_datasets(samples, cfg, cutoff)
        for seed in SEEDS:
            model = _load_model(cfg, tr, f"confirm_{cutoff.replace('-', '')}", "core", seed)
            for split, ds in (("train", tr), ("val", va), ("test", te)):
                p = predict(model, ds)
                mult = 1.0 - p["stress"].to_numpy()
                rows.append({"cutoff": cutoff, "seed": seed, "split": split, "n": len(p), "ky_sum": float(model.physics.ky.sum().detach()),
                             "a": float(model.physics.a.detach()), "b": float(model.physics.b.detach()),
                             "mult_min": float(mult.min()), "mult_share_neg": float((mult < 0).mean()),
                             "yphys_mean": float(p["y_phys"].mean()), "yphys_share_neg": float((p["y_phys"] < 0).mean()),
                             "corr_yphys_y": float(np.corrcoef(p["y_phys"], p["y_true"])[0, 1]), "delta_mean": float(p["delta_y"].mean())})
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "T_confirm_bounds.csv", index=False)
    return out


def main() -> int:
    summary = {}
    steps = sys.argv[1:] or ["boundary", "main", "boot", "pairs", "state", "extreme", "direction", "loss", "conformal", "loso", "loso_bounds",
                             "irrigation", "others", "confirm", "physboot", "confirm_bounds"]
    if "confirm" in steps and (PRED_DIR / "confirm_rev_confirm.csv").exists():
        print(t_confirm().round(1).to_string(index=False))
    if "physboot" in steps:
        print(t_physics_boot().round(1).to_string(index=False))
    if "confirm_bounds" in steps:
        print(t_confirm_bounds().round(3).to_string(index=False))
    if "boundary" in steps:
        print(t_boundary().pivot_table(index=["cutoff", "model"], columns="cube", values="rmse").round(0).to_string())
    if "main" in steps:
        print(t_main()[["cutoff", "model", "n", "r2", "rmse", "rmse_sd", "mae", "mape"]].round(3).to_string(index=False))
    if "boot" in steps:
        print(t_boot().round(1).to_string(index=False))
    if "pairs" in steps:
        print(t_cutoff_pairs().round(1).to_string(index=False))
    if "state" in steps:
        print(t_state().round(3).to_string(index=False))
    if "extreme" in steps:
        r = t_extreme_gqs()
        print(r["extreme"].round(3).to_string(index=False)); print(r["gqs"].round(3).to_string(index=False)); print(r["rec"])
        summary["extreme_gqs"] = r["rec"]
    if "direction" in steps:
        print(t_direction().round(2).to_string(index=False))
    if "loss" in steps:
        print(t_loss_terms().to_string(index=False))
    if "conformal" in steps and (PRED_DIR / f"conformal_split_{PRIMARY}.csv").exists():
        r = t_conformal()
        print(r["agg"].round(3).to_string(index=False)); print(r["state"].round(3).to_string(index=False)); print(r["point"].round(3).to_string(index=False))
        summary["conformal_y_std_train"] = r["y_std_train"]
    if "loso" in steps:
        r = t_loso()
        if r:
            print(r["metrics"].round(1).to_string(index=False)); print(r["diff"].round(1).to_string(index=False)); print(r["folds"].to_string(index=False))
    if "loso_bounds" in steps:
        print(t_loso_bounds().round(3).to_string(index=False))
    if "irrigation" in steps:
        print(t_irrigation().round(1).to_string(index=False))
    if "others" in steps:
        for name, group in ((f"physics_{PRIMARY}.csv", ["model"]), (f"rolling_{PRIMARY}.csv", ["test_year", "cutoff", "model"]), (f"aef_{PRIMARY}.csv", ["model"])):
            m = t_simple(name, group)
            if not m.empty:
                print(name); print(m[[*group, "n", "r2", "rmse", "rmse_sd", "rmse_seeds"]].round(3).to_string(index=False))
    old = json.loads((OUT / "summary.json").read_text(encoding="utf-8")) if (OUT / "summary.json").exists() else {}
    old.update(summary)
    (OUT / "summary.json").write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
