"""Check local environment for NASS key and Earth Engine project access."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.nass import _get_key


def main() -> int:
    cfg = load_config("default")
    print("project root:", ROOT)
    print("GEE project:", cfg.project.gee_project)
    key = _get_key()
    print("NASS_API_KEY:", "set" if key else "MISSING — apply at https://quickstats.nass.usda.gov/api")
    try:
        import ee

        ee.Initialize(project=cfg.project.gee_project)
        n = ee.FeatureCollection("TIGER/2018/Counties").filter(ee.Filter.eq("STATEFP", "19")).size().getInfo()
        print(f"Earth Engine OK. Iowa counties: {n}")
    except Exception as exc:  # noqa: BLE001
        print("Earth Engine not initialized:", exc)
        print("Run: earthengine authenticate")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
