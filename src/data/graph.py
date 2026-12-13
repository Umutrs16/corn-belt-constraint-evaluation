from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, ensure_dirs


def knn_adjacency(coords: np.ndarray, k: int = 6) -> np.ndarray:
    """Symmetric kNN adjacency with self-loops. coords: [N, 2]."""
    n = len(coords)
    adj = np.eye(n, dtype=bool)
    if n <= 1:
        return adj
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    k = min(k, n - 1)
    nn = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
    for i, js in enumerate(nn):
        adj[i, js] = True
        adj[js, i] = True
    return adj


def build_county_graph(counties: pd.DataFrame, k: int = 6) -> dict:
    counties = counties.drop_duplicates("county_fips").reset_index(drop=True)
    coords = counties[["lat", "lon"]].to_numpy(dtype=float)
    adj = knn_adjacency(coords, k=k)
    fips = counties["county_fips"].astype(str).tolist()
    index = {f: i for i, f in enumerate(fips)}
    return {
        "fips": fips,
        "index": index,
        "adj": adj,
        "coords": coords,
    }


def save_graph(graph: dict, path: Path | None = None) -> Path:
    paths = ensure_dirs()
    path = path or (paths["graph"] / "county_knn.json")
    payload = {
        "fips": graph["fips"],
        "adj": graph["adj"].astype(int).tolist(),
        "coords": np.asarray(graph["coords"]).tolist(),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def load_graph(path: Path | None = None) -> dict:
    paths = ensure_dirs()
    path = path or (paths["graph"] / "county_knn.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    fips = payload["fips"]
    return {
        "fips": fips,
        "index": {f: i for i, f in enumerate(fips)},
        "adj": np.asarray(payload["adj"], dtype=bool),
        "coords": np.asarray(payload["coords"], dtype=float),
    }


def year_subgraph(sample_fips: list[str], graph: dict) -> np.ndarray:
    """Adjacency for the counties present in one year batch, in sample order."""
    idx = [graph["index"][f] for f in sample_fips]
    full = graph["adj"]
    return full[np.ix_(idx, idx)]


def ensure_graph_from_samples(samples: pd.DataFrame, cfg: Config | None = None, k: int = 6) -> dict:
    del cfg
    counties = samples[["county_fips", "lat", "lon"]].drop_duplicates("county_fips")
    graph = build_county_graph(counties, k=k)
    save_graph(graph)
    return graph
