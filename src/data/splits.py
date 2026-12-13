from __future__ import annotations

import pandas as pd

from src.config import Config


def add_split_flags(frame: pd.DataFrame, cfg: Config, loso_state: str | None = None) -> pd.DataFrame:
    out = frame.copy()
    train_years = set(int(y) for y in cfg.splits.train_years)
    val_years = set(int(y) for y in cfg.splits.val_years)
    test_years = set(int(y) for y in cfg.splits.test_years)

    year = out["year"].astype(int)
    out["temporal_split"] = "other"
    out.loc[year.isin(train_years), "temporal_split"] = "train"
    out.loc[year.isin(val_years), "temporal_split"] = "val"
    out.loc[year.isin(test_years), "temporal_split"] = "test"

    if loso_state:
        state_col = "state_alpha" if "state_alpha" in out.columns else None
        if state_col:
            out["loso_split"] = "train"
            out.loc[out[state_col].astype(str) == loso_state, "loso_split"] = "test"
            out.loc[
                (out[state_col].astype(str) != loso_state) & year.isin(val_years),
                "loso_split",
            ] = "val"
    return out


def temporal_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "train": frame["temporal_split"].eq("train"),
        "val": frame["temporal_split"].eq("val"),
        "test": frame["temporal_split"].eq("test"),
    }


def filter_cutoff(frame: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    if "cutoff" not in frame.columns:
        return frame
    return frame[frame["cutoff"].astype(str) == cutoff].copy()
