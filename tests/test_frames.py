"""Sentinel-2 time-lapse frames for the dashboard (tools/make_frames.py)."""

import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from agents import detector as D
from tools import make_frames as MF


def _scene(path, value, holes=None):
    b = np.full((3, 60, 60), int(value * D.SCALE), np.int16)
    if holes is not None:
        b[:, holes] = D.NODATA
    prof = dict(driver="GTiff", width=60, height=60, count=3, dtype="int16", crs="EPSG:32629",
                transform=from_origin(720000, 3780000, 10, 10), nodata=D.NODATA)
    with rasterio.open(path, "w", **prof) as d:
        d.write(b)
        d.descriptions = ("B02", "B03", "B04")


def test_frames_fill_cloud_gaps_and_skip_when_fresh(tmp_path):
    cloud = np.zeros((60, 60), bool)
    cloud[:30] = True                                         # top half masked on the 2nd date
    _scene(tmp_path / "a.tif", 0.05)
    _scene(tmp_path / "b.tif", 0.15, cloud)
    pd.DataFrame({"date": ["2024-04-01", "2024-05-01"], "path": [str(tmp_path / "a.tif"), str(tmp_path / "b.tif")],
                  "status": ["ok", "ok"]}).to_csv(tmp_path / "index.csv", index=False)
    cfg = {"storage": {"index": str(tmp_path / "index.csv")}, "dashboard": {"frames_dir": str(tmp_path / "fr")}}

    m = MF.build(cfg)
    assert [f["date"] for f in m["frames"]] == ["2024-04-01", "2024-05-01"]
    assert m["frames"][0]["filled_pct"] == 0 and 40 < m["frames"][1]["filled_pct"] < 60
    assert MF.is_fresh(cfg)
    (s, w), (n, e) = m["bounds"]
    assert 34 < s < n < 34.2 and -6.7 < w < e < -6.5                       # EPSG:3857 frame placed in lat/lon
    from PIL import Image

    px = np.asarray(Image.open(tmp_path / "fr" / "S2_2024-05-01.webp").convert("RGBA")).astype(int)
    h = px.shape[0]
    top, bottom = px[h // 5, px.shape[1] // 2], px[4 * h // 5, px.shape[1] // 2]
    assert top[3] == 255 and bottom[3] == 255
    assert bottom[0] > top[0] + 40                           # new (brighter) date below, older date kept above

    stamp = (tmp_path / "fr" / "frames.json").stat().st_mtime_ns
    MF.build(cfg)                                            # up to date -> nothing rewritten
    assert (tmp_path / "fr" / "frames.json").stat().st_mtime_ns == stamp
    assert json.loads((tmp_path / "fr" / "frames.json").read_text())["res"] == MF.RES_M
