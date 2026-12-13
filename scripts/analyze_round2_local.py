"""Long yield trend and state phenology summaries. No model is retrained.

Trend fits use only years from 2000 through the year before the target year.
Phenology classes were fixed before the model errors were joined:
  pre-silk  silking < 25 percent
  mid-silk  25 to 75 percent
  post-silk silking > 75 percent
The class is the latest state report whose week ends on or before the cutoff.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "round2"
OUT.mkdir(parents=True, exist_ok=True)
LABELS = ROOT / "data_raw" / "nass_qs" / "county_year_label_qs.csv"
PREDS = ROOT / "results" / "review_rev" / "preds" / "confirm_rev_confirm.csv"
PROGRESS = OUT / "crop_progress_state.csv"


def _ols(year: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.column_stack([np.ones(len(year)), year.astype(float)])
    coef, *_ = np.linalg.lstsq(x, y.astype(float), rcond=None)
    return float(coef[0]), float(coef[1])


def trend_table() -> pd.DataFrame:
    labels = pd.read_csv(LABELS, dtype={"county_fips": str})
    labels["county_fips"] = labels["county_fips"].astype(str).str.zfill(5)
    labels = labels[labels["year"].between(2000, 2025) & labels["yield_kg_ha"].notna()].copy()
    preds = pd.read_csv(PREDS, dtype={"county_fips": str})
    preds["county_fips"] = preds["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    test = preds[(preds["cutoff"].astype(str) == "08-01") & (preds["split"] == "test") & (preds["model"] == "core") & (preds["seed"] == 42)]
    test = test[["county_fips", "year", "state_alpha", "y_true"]].drop_duplicates()
    rows = []
    for year, part in test.groupby("year"):
        hist = labels[labels["year"].between(2000, int(year) - 1)]
        state_slope = {}
        for state, sp in hist.groupby("state_alpha"):
            demeaned_x, demeaned_y = [], []
            for _, cp in sp.groupby("county_fips"):
                if len(cp) < 5:
                    continue
                demeaned_x.append(cp["year"].to_numpy(float) - cp["year"].mean())
                demeaned_y.append(cp["yield_kg_ha"].to_numpy(float) - cp["yield_kg_ha"].mean())
            if not demeaned_x:
                continue
            x = np.concatenate(demeaned_x)
            y = np.concatenate(demeaned_y)
            state_slope[state] = float(np.dot(x, y) / np.dot(x, x))
        for rec in part.itertuples(index=False):
            cp = hist[hist["county_fips"].eq(rec.county_fips)]
            sp = hist[hist["state_alpha"].eq(rec.state_alpha)]
            b_state = state_slope.get(rec.state_alpha, np.nan)
            if len(cp) >= 8:
                a_c, b_c = _ols(cp["year"].to_numpy(), cp["yield_kg_ha"].to_numpy())
                pred_county = a_c + b_c * int(year)
            else:
                b_c = np.nan
                pred_county = np.nan
            if len(cp) >= 5 and np.isfinite(b_state):
                pred_state = float(cp["yield_kg_ha"].mean() + b_state * (int(year) - cp["year"].mean()))
            else:
                pred_state = np.nan
            if np.isfinite(b_c) and np.isfinite(b_state):
                w = 8.0 / (8.0 + len(cp))
                b = (1.0 - w) * b_c + w * b_state
                pred_shrink = float(cp["yield_kg_ha"].mean() + b * (int(year) - cp["year"].mean()))
            else:
                pred_shrink = pred_state
            rows.append({
                "county_fips": rec.county_fips,
                "year": int(year),
                "state_alpha": rec.state_alpha,
                "y_true": rec.y_true,
                "pred_county": pred_county,
                "pred_state": pred_state,
                "pred_shrink": pred_shrink,
                "n_hist": int(len(cp)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "trend_predictions.csv", index=False)
    summary = []
    for name in ("pred_county", "pred_state", "pred_shrink"):
        ok = out[name].notna()
        err = out.loc[ok, "y_true"] - out.loc[ok, name]
        summary.append({
            "model": name,
            "n": int(ok.sum()),
            "rmse": float(np.sqrt(np.mean(err.to_numpy() ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(-err)),
        })
    # historical-mean reference on the same rows: 2017-2021 county mean, else state mean of those years
    hist_ref = labels[labels["year"].between(2017, 2021)]
    county_mu = hist_ref.groupby("county_fips")["yield_kg_ha"].mean()
    state_mu = hist_ref.groupby("state_alpha")["yield_kg_ha"].mean()
    ref = out["county_fips"].map(county_mu)
    ref = ref.fillna(out["state_alpha"].map(state_mu))
    err = out["y_true"] - ref
    summary.append({
        "model": "hist_2017_2021",
        "n": int(ref.notna().sum()),
        "rmse": float(np.sqrt(np.mean(err.to_numpy() ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(-err)),
    })
    tab = pd.DataFrame(summary)
    tab.to_csv(OUT / "trend_metrics.csv", index=False)
    print(tab.to_string(index=False), flush=True)
    preds = pd.read_csv(PREDS, dtype={"county_fips": str})
    preds["county_fips"] = preds["county_fips"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    aug = preds[(preds["cutoff"].astype(str) == "08-01") & (preds["split"] == "test")]
    ref = out.set_index(["county_fips", "year"])["pred_shrink"]
    skill_rows = []
    for model, mp in aug.groupby("model"):
        mses, bases = [], []
        for _, sp in mp.groupby("seed"):
            key = list(zip(sp["county_fips"], sp["year"].astype(int)))
            base = ref.reindex(key).to_numpy(float)
            ok = np.isfinite(base)
            yt = sp["y_true"].to_numpy(float)[ok]
            yp = sp["y_pred"].to_numpy(float)[ok]
            mses.append(float(np.mean((yt - yp) ** 2)))
            bases.append(float(np.mean((yt - base[ok]) ** 2)))
        skill_rows.append({
            "model": model,
            "mse": float(np.mean(mses)),
            "baseline_mse": float(np.mean(bases)),
            "skill_vs_shrink": 1.0 - float(np.mean(mses)) / float(np.mean(bases)),
        })
    skill = pd.DataFrame(skill_rows).sort_values("skill_vs_shrink", ascending=False)
    skill.to_csv(OUT / "skill_vs_shrinkage.csv", index=False)
    print(skill.to_string(index=False), flush=True)
    return out


def _class(pct: float) -> str:
    if pct < 25:
        return "pre"
    if pct <= 75:
        return "mid"
    return "post"


def phenology() -> None:
    if not PROGRESS.exists():
        print("progress file missing", flush=True)
        return
    prog = pd.read_csv(PROGRESS)
    silk = prog[prog["SHORT_DESC"].eq("CORN - PROGRESS, MEASURED IN PCT SILKING")].copy()
    silk["week_ending"] = pd.to_datetime(silk["week_ending"])
    preds = pd.read_csv(PREDS, dtype={"county_fips": str})
    preds = preds[preds["split"].eq("test") & preds["model"].isin(["core", "matched_linear"])]
    rows = []
    for cutoff, month_day in (("07-01", (7, 1)), ("08-01", (8, 1))):
        part = preds[preds["cutoff"].astype(str).eq(cutoff)]
        for (state, year), sp in silk.groupby(["STATE_ALPHA", "year"]):
            limit = pd.Timestamp(year=int(year), month=month_day[0], day=month_day[1])
            earlier = sp[sp["week_ending"].notna() & (sp["week_ending"] <= limit)]
            if earlier.empty:
                continue
            latest = earlier.sort_values("week_ending").iloc[-1]
            rows.append({
                "state_alpha": state,
                "year": int(year),
                "cutoff": cutoff,
                "week_ending": str(latest["week_ending"].date()),
                "silking_pct": float(latest["value_num"]),
                "stage_class": _class(float(latest["value_num"])),
            })
    stage = pd.DataFrame(rows)
    stage.to_csv(OUT / "silking_at_cutoff.csv", index=False)
    frames = []
    for cutoff in ("07-01", "08-01"):
        part = preds[preds["cutoff"].astype(str).eq(cutoff)].merge(
            stage[stage["cutoff"].eq(cutoff)].drop(columns=["cutoff"]),
            on=["state_alpha", "year"],
            how="left",
        )
        frames.append(part)
    merged = pd.concat(frames, ignore_index=True)
    summary = []
    for (cutoff, klass), part in merged.dropna(subset=["stage_class"]).groupby(["cutoff", "stage_class"]):
        for model, mp in part.groupby("model"):
            # mean of per-seed RMSE
            rmses = []
            for _, sp in mp.groupby("seed"):
                rmses.append(float(np.sqrt(np.mean((sp["y_true"] - sp["y_pred"]) ** 2))))
            summary.append({
                "cutoff": cutoff,
                "stage_class": klass,
                "model": model,
                "n_rows": int(mp[mp["seed"].eq(mp["seed"].min())].shape[0]),
                "n_states": int(mp["state_alpha"].nunique()),
                "rmse": float(np.mean(rmses)),
            })
    tab = pd.DataFrame(summary)
    tab.to_csv(OUT / "phenology_rmse.csv", index=False)
    print(stage.groupby(["cutoff", "stage_class"]).size().to_string(), flush=True)
    print(tab.to_string(index=False), flush=True)


def main() -> int:
    trend_table()
    phenology()
    note = {
        "trend_years": "2000 through the year before the target year",
        "shrinkage": "b = (1-w) county slope + w state slope, w = 8/(8+n)",
        "phenology_classes": {"pre": "<25", "mid": "25 to 75", "post": ">75"},
        "phenology_rule": "latest week ending on or before the cutoff",
    }
    (OUT / "local_rules.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
