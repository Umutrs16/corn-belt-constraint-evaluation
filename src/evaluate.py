from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {k: float("nan") for k in ["n", "r2", "rmse", "mae", "nrmse", "mape"]}
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    nrmse = rmse / float(y_true.mean()) if y_true.mean() else float("nan")
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None)))) * 100.0
    return {"n": int(len(y_true)), "r2": float(r2), "rmse": rmse, "mae": mae, "nrmse": nrmse, "mape": mape}


def metrics_by_group(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, part in frame.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec.update(regression_metrics(part["y_true"], part["y_pred"]))
        rows.append(rec)
    return pd.DataFrame(rows)


def paired_bootstrap_rmse(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rmse_a = np.sqrt(np.mean((y_true[idx] - pred_a[idx]) ** 2))
        rmse_b = np.sqrt(np.mean((y_true[idx] - pred_b[idx]) ** 2))
        diffs.append(rmse_a - rmse_b)
    diffs = np.asarray(diffs)
    return {
        "rmse_diff_mean": float(diffs.mean()),
        "rmse_diff_ci025": float(np.quantile(diffs, 0.025)),
        "rmse_diff_ci975": float(np.quantile(diffs, 0.975)),
        "p_rmse_a_better": float(np.mean(diffs < 0)),
    }


def interval_coverage(y_true: np.ndarray, y_pred: np.ndarray, log_var: np.ndarray, level: float = 0.90) -> dict[str, float]:
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + level / 2.0))
    sigma = np.exp(0.5 * np.asarray(log_var, dtype=float))
    lo = y_pred - z * sigma
    hi = y_pred + z * sigma
    cover = np.mean((y_true >= lo) & (y_true <= hi))
    width = np.mean(hi - lo)
    err = np.abs(y_true - y_pred)
    corr = float(np.corrcoef(err, sigma)[0, 1]) if len(err) > 3 else float("nan")
    return {"coverage": float(cover), "mean_width": float(width), "err_sigma_corr": corr}


def conformal_calibrate(
    y_val: np.ndarray,
    pred_val: np.ndarray,
    log_var_val: np.ndarray,
    y_std: float,
    alpha: float = 0.10,
) -> float:
    """Split-conformal scale q for residual / sigma scores."""
    sigma = np.exp(0.5 * np.asarray(log_var_val, dtype=float)) * max(float(y_std), 1.0)
    scores = np.abs(np.asarray(y_val, dtype=float) - np.asarray(pred_val, dtype=float)) / np.clip(sigma, 1e-6, None)
    n = len(scores)
    if n == 0:
        return 1.0
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level))


def interval_metrics(y_true, y_pred, log_var, y_std: float, level: float = 0.90, q: float = 1.0) -> dict[str, float]:
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + level / 2.0))
    sigma = np.exp(0.5 * np.asarray(log_var, dtype=float)) * max(float(y_std), 1.0)
    half = z * q * sigma
    lo = np.asarray(y_pred, dtype=float) - half
    hi = np.asarray(y_pred, dtype=float) + half
    y = np.asarray(y_true, dtype=float)
    cover = float(np.mean((y >= lo) & (y <= hi)))
    width = float(np.mean(hi - lo))
    alpha = 1.0 - level
    interval_score = float(np.mean((hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)))
    return {
        "coverage": cover,
        "mean_width": width,
        "coverage_gap": cover - level,
        "interval_score": interval_score,
        "q": float(q),
        "n": int(len(y)),
    }


def physics_consistency(y_base: np.ndarray, y_plus: np.ndarray) -> float:
    """Share of samples where increasing ET/PET does not decrease predicted yield."""
    return float(np.mean(y_plus >= y_base - 1e-6))
