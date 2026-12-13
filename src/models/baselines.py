from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from src.config import Config
from src.data.cube import feature_columns
from src.data.splits import filter_cutoff


def _flat_matrix(samples: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cols = feature_columns(samples, cfg)
    n_bins = len(cfg.gdd.bins) - 1
    names: list[str] = []
    blocks = []
    for feat in cols["temporal_names"]:
        feat_cols = [f"{feat}_t{i}" for i in range(n_bins)]
        names.extend(feat_cols)
        blocks.append(samples[feat_cols].to_numpy(dtype=float))
    if cols["static"]:
        names.extend(cols["static"])
        blocks.append(samples[cols["static"]].to_numpy(dtype=float))
    x = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(samples), 1))
    x = np.nan_to_num(x, nan=0.0)
    y = samples["yield_kg_ha"].to_numpy(dtype=float)
    return x, y, names


def historical_mean(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    county_mean = train.groupby("county_fips")["yield_kg_ha"].mean()
    global_mean = float(train["yield_kg_ha"].mean())
    return test["county_fips"].map(county_mean).fillna(global_mean).to_numpy()


def linear_trend(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    preds = []
    global_model = LinearRegression().fit(train[["year"]].to_numpy(), train["yield_kg_ha"].to_numpy())
    for _, row in test.iterrows():
        hist = train[train["county_fips"] == row["county_fips"]]
        if len(hist) >= 3:
            model = LinearRegression().fit(hist[["year"]].to_numpy(), hist["yield_kg_ha"].to_numpy())
            preds.append(float(model.predict(np.array([[row["year"]]], dtype=float))[0]))
        else:
            preds.append(float(global_model.predict(np.array([[row["year"]]], dtype=float))[0]))
    return np.asarray(preds)


def _fit_tree(name: str, seed: int):
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        )
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        )
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=400,
            max_depth=-1,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
    except Exception:  # noqa: BLE001
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)


def run_ml_baselines(samples: pd.DataFrame, cfg: Config, cutoff: str | None = None) -> pd.DataFrame:
    data = filter_cutoff(samples, cutoff or cfg.study.primary_cutoff)
    train = data[data["temporal_split"] == "train"]
    val = data[data["temporal_split"] == "val"]
    test = data[data["temporal_split"] == "test"]
    x_train, y_train, _ = _flat_matrix(train, cfg)
    x_test, y_test, _ = _flat_matrix(test, cfg)
    rows = []
    pred_hist = historical_mean(train, test)
    pred_trend = linear_trend(train, test)
    rows.append(_pack("historical_mean", test, pred_hist, y_test, "test"))
    rows.append(_pack("linear_trend", test, pred_trend, y_test, "test"))
    for name in ["random_forest", "xgboost", "lightgbm"]:
        model = _fit_tree(name, int(cfg.project.seed))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        rows.append(_pack(name, test, pred, y_test, "test"))
        if len(val):
            x_val, y_val, _ = _flat_matrix(val, cfg)
            val_pred = model.predict(x_val)
            rows.append(_pack(name, val, val_pred, y_val, "val"))
    return pd.concat(rows, ignore_index=True)


def _pack(model: str, frame: pd.DataFrame, pred: np.ndarray, y: np.ndarray, split: str) -> pd.DataFrame:
    out = frame[["county_fips", "year", "state_alpha", "cutoff", "gqs"]].copy()
    out["model"] = model
    out["y_true"] = y
    out["y_pred"] = pred
    out["split"] = split
    return out
