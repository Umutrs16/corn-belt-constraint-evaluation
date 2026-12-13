from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import Config
from src.data.cube import feature_columns, stack_temporal
from src.data.graph import year_subgraph
from src.data.splits import filter_cutoff


@dataclass
class Batch:
    dynamic: torch.Tensor
    static: torch.Tensor
    aef: torch.Tensor
    gqs: torch.Tensor
    y: torch.Tensor
    et_pet: torch.Tensor
    gpp: torch.Tensor
    tmean: torch.Tensor
    fpar: torch.Tensor
    srad: torch.Tensor
    gdd: torch.Tensor
    stage_mask: torch.Tensor
    adj: torch.Tensor | None
    fips: list[str]
    year: int
    meta: pd.DataFrame


def _phys_channel(samples: pd.DataFrame, name: str, n_bins: int, fill: float) -> np.ndarray:
    cols = [f"{name}_t{i}" for i in range(n_bins)]
    if not all(c in samples.columns for c in cols):
        return np.full((len(samples), n_bins), fill, dtype=np.float32)
    return np.nan_to_num(stack_temporal(samples, [name], n_bins)[:, :, 0], nan=fill).astype(np.float32)


def _fill(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(arr)
    filled = arr.copy()
    filled[~mask] = 0.0
    return filled.astype(np.float32), mask.astype(np.float32)


class CountyYearDataset(Dataset):
    def __init__(
        self,
        samples: pd.DataFrame,
        cfg: Config,
        split: str = "train",
        cutoff: str | None = None,
        graph: dict | None = None,
        scaler: dict | None = None,
        fit_scaler: bool = False,
    ) -> None:
        samples = filter_cutoff(samples, cutoff or cfg.study.primary_cutoff)
        if "temporal_split" in samples.columns and split in {"train", "val", "test"}:
            samples = samples[samples["temporal_split"] == split].copy()
        samples = samples.reset_index(drop=True)
        self.cfg = cfg
        self.samples = samples
        self.graph = graph
        cols = feature_columns(samples, cfg)
        self.temporal_names = cols["temporal_names"]
        self.static_names = cols["static"]
        self.aef_names = cols["aef"]
        self.n_bins = len(cfg.gdd.bins) - 1
        dynamic = stack_temporal(samples, self.temporal_names, self.n_bins)
        static = samples[self.static_names].to_numpy(dtype=np.float32) if self.static_names else np.zeros((len(samples), 1), np.float32)
        aef = samples[self.aef_names].to_numpy(dtype=np.float32) if self.aef_names else np.zeros((len(samples), 1), np.float32)
        dynamic, self.stage_mask = _fill(dynamic)
        static, _ = _fill(static)
        aef, _ = _fill(aef)

        if scaler is None:
            scaler = {}
        if fit_scaler:
            scaler["dynamic_mean"] = dynamic.mean(axis=(0, 1), keepdims=True)
            scaler["dynamic_std"] = dynamic.std(axis=(0, 1), keepdims=True) + 1e-6
            scaler["static_mean"] = static.mean(axis=0, keepdims=True)
            scaler["static_std"] = static.std(axis=0, keepdims=True) + 1e-6
            scaler["aef_mean"] = aef.mean(axis=0, keepdims=True)
            scaler["aef_std"] = aef.std(axis=0, keepdims=True) + 1e-6
            scaler["y_mean"] = float(samples["yield_kg_ha"].mean())
            scaler["y_std"] = float(samples["yield_kg_ha"].std() + 1e-6)
        self.scaler = scaler
        self.dynamic = (dynamic - scaler["dynamic_mean"]) / scaler["dynamic_std"]
        self.static = (static - scaler["static_mean"]) / scaler["static_std"]
        self.aef = (aef - scaler["aef_mean"]) / scaler["aef_std"]
        self.y = samples["yield_kg_ha"].to_numpy(dtype=np.float32)
        self.gqs = samples["gqs"].to_numpy(dtype=np.float32)
        # physics channels stay in native units / [0, 1]
        self.et_pet = _phys_channel(samples, "et_pet", self.n_bins, 0.6)
        self.gpp = _phys_channel(samples, "gpp", self.n_bins, 0.0) * 1000.0
        self.tmean = _phys_channel(samples, "tmean", self.n_bins, 20.0)
        self.fpar = _phys_channel(samples, "fpar", self.n_bins, 0.35)
        self.srad = _phys_channel(samples, "srad", self.n_bins, 18.0)
        self.gdd = _phys_channel(samples, "gdd", self.n_bins, 180.0)
        self.years = samples["year"].to_numpy(dtype=int)
        self.fips = samples["county_fips"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.samples)

    def grouped_years(self) -> list[int]:
        return sorted(set(int(y) for y in self.years))

    def year_indices(self, year: int) -> np.ndarray:
        return np.where(self.years == year)[0]

    def make_year_batch(self, year: int, device: torch.device | None = None) -> Batch:
        idx = self.year_indices(year)
        fips = [self.fips[i] for i in idx]
        adj = None
        if self.graph is not None:
            adj_np = year_subgraph(fips, self.graph).astype(np.float32)
            adj = torch.from_numpy(adj_np)
        batch = Batch(
            dynamic=torch.from_numpy(self.dynamic[idx]),
            static=torch.from_numpy(self.static[idx]),
            aef=torch.from_numpy(self.aef[idx]),
            gqs=torch.from_numpy(self.gqs[idx]),
            y=torch.from_numpy(self.y[idx]),
            et_pet=torch.from_numpy(self.et_pet[idx].astype(np.float32)),
            gpp=torch.from_numpy(self.gpp[idx].astype(np.float32)),
            tmean=torch.from_numpy(self.tmean[idx].astype(np.float32)),
            fpar=torch.from_numpy(self.fpar[idx].astype(np.float32)),
            srad=torch.from_numpy(self.srad[idx].astype(np.float32)),
            gdd=torch.from_numpy(self.gdd[idx].astype(np.float32)),
            stage_mask=torch.from_numpy(self.stage_mask[idx]),
            adj=adj,
            fips=fips,
            year=year,
            meta=self.samples.iloc[idx].reset_index(drop=True),
        )
        if device is not None:
            batch = move_batch(batch, device)
        return batch


def move_batch(batch: Batch, device: torch.device) -> Batch:
    tensors = {}
    for key, value in batch.__dict__.items():
        if torch.is_tensor(value):
            tensors[key] = value.to(device)
        else:
            tensors[key] = value
    return Batch(**tensors)
