from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _deep_update(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overlay.items():
        if key == "_base":
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config(dict):
    """Nested dict with attribute access."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[item] = value
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict[str, Any]:
        def _walk(obj: Any) -> Any:
            if isinstance(obj, Config):
                return {k: _walk(v) for k, v in obj.items()}
            if isinstance(obj, dict):
                return {k: _walk(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_walk(x) for x in obj]
            return obj

        return _walk(self)


def load_config(name: str | Path = "default") -> Config:
    cfg_dir = project_root() / "configs"
    path = Path(name)
    if not path.suffix:
        path = cfg_dir / f"{name}.yaml"
    if not path.exists():
        path = cfg_dir / Path(name).name
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "_base" in raw:
        base = load_config(raw["_base"]).to_dict()
        raw = _deep_update(base, raw)
    cfg = Config(raw)
    # Only a project-local .env may override the competition GEE project.
    # A leftover machine-wide GEE_PROJECT must not silently replace it.
    local_env = project_root() / ".env"
    if local_env.exists():
        for line in local_env.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEE_PROJECT=") and line.split("=", 1)[1].strip():
                cfg.project.gee_project = line.split("=", 1)[1].strip().strip('"').strip("'")
            if line.startswith("GEE_DRIVE_FOLDER=") and line.split("=", 1)[1].strip():
                cfg.project.drive_folder = line.split("=", 1)[1].strip().strip('"').strip("'")
    return cfg


def ensure_dirs() -> dict[str, Path]:
    root = project_root()
    mapping = {
        "root": root,
        "raw": root / "data_raw",
        "nass": root / "data_raw" / "nass",
        "gee_raw": root / "data_raw" / "gee",
        "tiger": root / "data_raw" / "tiger",
        "processed": root / "data_processed",
        "cube": root / "data_processed" / "cube",
        "graph": root / "data_processed" / "graph",
        "meta": root / "data_processed" / "metadata",
        "figures": root / "figures",
        "results": root / "results",
        "tables": root / "results" / "tables",
        "metrics": root / "results" / "metrics",
        "preds": root / "results" / "predictions",
        "logs": root / "logs",
        "paper": root / "paper",
    }
    for path in mapping.values():
        path.mkdir(parents=True, exist_ok=True)
    return mapping
