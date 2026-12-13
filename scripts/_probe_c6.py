"""Check whether collection-6 non-gap-filled MOD17/MOD16 still serve 2017-2020."""
import ee

from scripts.download_gee_mvp import PROJECT

ee.Initialize(project=PROJECT)
for cid in (
    "MODIS/006/MOD17A2H",
    "MODIS/006/MOD16A2",
    "MODIS/061/MOD17A2H",
    "MODIS/061/MOD16A2",
):
    try:
        col = ee.ImageCollection(cid).filterDate("2018-07-01", "2018-07-20")
        n = col.size().getInfo()
        first = col.first()
        bands = first.bandNames().getInfo() if n else []
        print(cid, "n", n, "bands", bands[:8])
    except Exception as exc:
        print(cid, "ERR", type(exc).__name__, str(exc)[:240])
