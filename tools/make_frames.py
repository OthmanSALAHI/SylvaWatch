"""Sentinel-2 time-lapse frames for the dashboard (one image per collected date).

    python tools/make_frames.py            # -> data/dashboard/frames/*.webp + frames.json (skipped if up to date)
    python tools/make_frames.py --force    # rebuild every frame

Each frame is the true-colour image of one date, reprojected to Web Mercator (EPSG:3857) so it sits exactly
on the web map, at ~30 m. Only the zone imaged on most dates is shown (the collector keeps the tiles around the
forest; early dates covered more). Clouds were already masked by the collector; a masked pixel keeps the value
of the latest earlier clear image, so every frame is complete (the share filled this way is stored per frame).
The same fixed stretch is used for every date, so colour changes are real changes.
The dashboard starts this in the background when the frames are missing or older than the image index.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents import detector as D  # noqa: E402
from agents.common import get_logger, load_config, project_path  # noqa: E402

log = get_logger("frames")
BANDS = ("B04", "B03", "B02")
RES_M = 30.0                      # output pixel size in the source grid (m)
STRETCH = 0.22                    # reflectance shown as full brightness (fixed for all dates)
GAMMA = 1.25


def frames_dir(cfg: dict) -> Path:
    return project_path(cfg.get("dashboard", {}).get("frames_dir", "data/dashboard/frames"))


def scenes(cfg: dict) -> list[tuple[str, Path]]:
    """(date, path) of every usable collected image, oldest first."""
    p = project_path(cfg["storage"]["index"])
    if not p.exists():
        return []
    idx = pd.read_csv(p)
    ok = idx[idx["status"] == "ok"].sort_values("date")
    return [(str(d), project_path(f)) for d, f in zip(ok["date"], ok["path"]) if project_path(f).exists()]


def is_fresh(cfg: dict, res: float = RES_M) -> bool:
    """True if frames.json lists exactly the current images and every frame file exists."""
    meta = frames_dir(cfg) / "frames.json"
    if not meta.exists():
        return False
    m = json.loads(meta.read_text())
    return (m.get("res") == res and [f["date"] for f in m.get("frames", [])] == [d for d, _ in scenes(cfg)]
            and all((frames_dir(cfg) / f["file"]).exists() for f in m["frames"]))


def to_rgba(rgb: np.ndarray) -> np.ndarray:
    """Reflectance (H, W, 3, NaN = never seen) -> RGBA uint8 with the fixed stretch."""
    seen = np.isfinite(rgb).all(-1)
    x = np.clip(np.nan_to_num(rgb) / STRETCH, 0, 1) ** (1 / GAMMA)
    out = np.zeros(rgb.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.round(x * 255)
    out[..., 3] = np.where(seen, 255, 0)
    return out


def build(cfg: dict | None = None, res: float = RES_M, force: bool = False) -> dict:
    from PIL import Image

    cfg = cfg or load_config()
    out = frames_dir(cfg)
    if not force and is_fresh(cfg, res):
        log.info("frames up to date (%s)", out)
        return json.loads((out / "frames.json").read_text())
    sc = scenes(cfg)
    if not sc:
        raise FileNotFoundError("no collected image in the index")
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(sc[0][1]) as s:
        crs, bounds, f = s.crs, s.bounds, res / s.res[0]
        shape = (round(s.height / f), round(s.width / f))
    src_tr = from_bounds(*bounds, shape[1], shape[0])
    dst_tr, dw, dh = calculate_default_transform(crs, "EPSG:3857", shape[1], shape[0], *bounds)
    w, s_, e, n = transform_bounds("EPSG:3857", "EPSG:4326", *array_bounds(dh, dw, dst_tr))
    def read(path: Path, bands=BANDS) -> np.ndarray:
        with rasterio.open(path) as s:
            names = list(s.descriptions)
            src = np.stack([D.to_float(s.read(names.index(b) + 1, out_shape=shape, resampling=Resampling.average))
                            for b in bands])
        dst = np.full((len(bands), dh, dw), np.nan, np.float32)
        reproject(src, dst, src_transform=src_tr, src_crs=crs, dst_transform=dst_tr, dst_crs="EPSG:3857",
                  resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
        return np.moveaxis(dst, 0, -1)

    count = np.zeros((dh, dw), np.int16)                       # pass 1: how often each pixel is imaged
    for _, path in sc:
        count += np.isfinite(read(path, ("B04",))[..., 0])
    zone = count >= max(1, len(sc) // 2)
    log.info("zone imaged on >= half of the %d dates: %.0f %% of the box", len(sc), 100 * zone.mean())
    filled = np.full((dh, dw, 3), np.nan, np.float32)
    frames = []
    for date, path in sc:
        new = read(path)
        ok = np.isfinite(new).all(-1) & zone
        filled[ok] = new[ok]
        seen = np.isfinite(filled).all(-1)
        name = f"S2_{date}.webp"
        Image.fromarray(to_rgba(filled), "RGBA").save(out / name, "WEBP", quality=82, method=4)
        fill_pct = 100 * float((seen & ~ok).sum()) / max(1, int(seen.sum()))
        frames.append({"date": date, "file": name, "filled_pct": round(fill_pct, 1)})
        log.info("frame %s  (%.1f %% filled from earlier images)", date, fill_pct)
    meta = {"res": res, "crs": "EPSG:3857", "bounds": [[s_, w], [n, e]], "frames": frames}
    (out / "frames.json").write_text(json.dumps(meta, indent=1))
    log.info("%d frames -> %s", len(frames), out)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="rebuild every frame")
    ap.add_argument("--res", type=float, default=RES_M, help="pixel size in metres (default 30)")
    a = ap.parse_args(argv)
    build(res=a.res, force=a.force)


if __name__ == "__main__":
    main()
