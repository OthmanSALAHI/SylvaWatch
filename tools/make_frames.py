"""Sentinel-2 time-lapse for the dashboard: one set of map tiles per collected date, at full 10 m resolution.

    python tools/make_frames.py              # -> data/dashboard/frames/tiles/<date>/<z>/<x>/<y>.webp + frames.json
    python tools/make_frames.py --force      # rebuild every date
    python tools/make_frames.py --limit 2    # only the first 2 dates (to test speed and size)

Each date is the true-colour image (B04, B03, B02) reprojected to Web Mercator at zoom 14 (~8 m pixels at
34° N, i.e. the native 10 m detail) and cut into 256 px tiles for zooms 10-14, like a web basemap, so only
the visible part is loaded. Only the zone imaged on at least half of the dates is shown (the collector keeps
the tiles around the forest; the early dates covered more). Clouds were already masked by the collector: a
masked pixel keeps the value of the latest earlier clear image, so every date is complete (the share filled
this way is stored per date). The same fixed stretch is used for every date, so colour changes are real.
The dashboard starts this in the background when the tiles are missing or older than the image index.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents import detector as D  # noqa: E402
from agents.common import get_logger, load_config, project_path  # noqa: E402

log = get_logger("frames")
BANDS = ("B04", "B03", "B02")
VERSION = 2                       # 1 = one 30 m image per date, 2 = 10 m tiles
TILE = 256
ZMIN, ZMAX = 10, 14               # zoom 14 = 9.6 m at the equator, ~8 m here: the native Sentinel-2 detail
HALF = math.pi * 6378137.0        # half the Web Mercator world width (m)
STRETCH = 0.22                    # reflectance shown as full brightness (fixed for all dates)
GAMMA = 1.25
QUALITY = 78                      # WebP quality of the tiles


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


def is_fresh(cfg: dict, *_: object) -> bool:
    """True if frames.json lists exactly the current images and every date's tiles are complete."""
    out = frames_dir(cfg)
    meta = out / "frames.json"
    if not meta.exists():
        return False
    m = json.loads(meta.read_text())
    return (m.get("version") == VERSION and [f["date"] for f in m.get("frames", [])] == [d for d, _ in scenes(cfg)]
            and all((out / "tiles" / f["date"] / "done").exists() for f in m["frames"]))


def building(cfg: dict) -> bool:
    """True while another build is running (lock file younger than 2 hours)."""
    import time

    lock = frames_dir(cfg) / "building.lock"
    return lock.exists() and time.time() - lock.stat().st_mtime < 7200


def zres(z: int) -> float:
    return 2 * HALF / (TILE * 2 ** z)


def mercator_grid(src_crs, src_bounds) -> tuple[int, int, int, int, Affine]:
    """Zoom-14 tile grid covering the image: first tile column/row, width, height (px) and transform."""
    xmin, ymin, xmax, ymax = transform_bounds(src_crs, "EPSG:3857", *src_bounds)
    t = TILE * zres(ZMAX)
    tx0, tx1 = math.floor((xmin + HALF) / t), math.floor((xmax + HALF) / t)
    ty0, ty1 = math.floor((HALF - ymax) / t), math.floor((HALF - ymin) / t)
    w, h = (tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE
    return tx0, ty0, w, h, Affine(zres(ZMAX), 0, -HALF + tx0 * t, 0, -zres(ZMAX), HALF - ty0 * t)


def stretch8(a: np.ndarray) -> np.ndarray:
    """Stored int16 reflectance -> uint8 with the fixed stretch (no data -> 0)."""
    x = np.clip(a.astype(np.float32) / (D.SCALE * STRETCH), 0, 1)
    np.power(x, 1 / GAMMA, out=x)
    out = (x * 255 + .5).astype(np.uint8)
    out[a == D.NODATA] = 0
    return out


def write_tiles(img, x0: int, y0: int, z: int, folder: Path) -> int:
    """Cut an RGBA PIL image whose top-left is global pixel (x0, y0) at zoom z into 256 px WebP tiles."""
    from PIL import Image

    w, h = img.size
    n = 0
    alpha = np.asarray(img.getchannel("A"))
    for ty in range(y0 // TILE, (y0 + h - 1) // TILE + 1):
        for tx in range(x0 // TILE, (x0 + w - 1) // TILE + 1):
            gx, gy = tx * TILE, ty * TILE                          # tile corner in global pixels
            l, t = max(gx, x0) - x0, max(gy, y0) - y0              # overlap in image pixels
            r, b = min(gx + TILE, x0 + w) - x0, min(gy + TILE, y0 + h) - y0
            if r <= l or b <= t or not alpha[t:b, l:r].any():
                continue
            tile = Image.new("RGBA", (TILE, TILE))
            tile.paste(img.crop((l, t, r, b)), (l + x0 - gx, t + y0 - gy))
            p = folder / str(z) / str(tx) / f"{ty}.webp"
            p.parent.mkdir(parents=True, exist_ok=True)
            tile.save(p, "WEBP", quality=QUALITY, method=4)
            n += 1
    return n


def build(cfg: dict | None = None, force: bool = False, limit: int | None = None) -> dict:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    cfg = cfg or load_config()
    out = frames_dir(cfg)
    if not force and limit is None and is_fresh(cfg):
        log.info("time-lapse tiles up to date (%s)", out)
        return json.loads((out / "frames.json").read_text())
    sc = scenes(cfg)[:limit] if limit else scenes(cfg)
    if not sc:
        raise FileNotFoundError("no collected image in the index")
    out.mkdir(parents=True, exist_ok=True)
    if building(cfg):
        raise RuntimeError("another time-lapse build is running (building.lock)")
    lock = out / "building.lock"
    lock.write_text(str(Path.cwd()))
    try:
        return _build(cfg, out, sc, limit)
    finally:
        lock.unlink(missing_ok=True)


def _build(cfg: dict, out: Path, sc: list[tuple[str, Path]], limit: int | None) -> dict:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with rasterio.open(sc[0][1]) as s:
        crs, bounds, res = s.crs, s.bounds, s.res[0]
    tx0, ty0, w, h, tr = mercator_grid(crs, bounds)
    log.info("zoom-%d grid: %d x %d px (%d x %d tiles)", ZMAX, w, h, w // TILE, h // TILE)

    # pass 1: zone imaged on at least half of the dates (validity read at 30 m is enough)
    f = 3
    count = np.zeros((h, w), np.uint8)
    for _, path in sc:
        with rasterio.open(path) as s:
            names = list(s.descriptions)
            v = (s.read(names.index("B04") + 1, out_shape=(round(s.height / f), round(s.width / f)))
                 != D.NODATA).astype(np.uint8)
            vt = s.transform * Affine.scale(s.width / v.shape[1], s.height / v.shape[0])
            dst = np.zeros((h, w), np.uint8)
            reproject(v, dst, src_transform=vt, src_crs=s.crs, dst_transform=tr, dst_crs="EPSG:3857",
                      resampling=Resampling.nearest)
        count += dst
    zone = count >= max(1, len(sc) // 2)
    del count
    log.info("zone imaged on >= half of the %d dates: %.0f %% of the grid", len(sc), 100 * zone.mean())

    # pass 2: one full-resolution date at a time, gaps filled from the previous clear image
    filled = np.zeros((h, w, 4), np.uint8)                     # RGBA, A = 255 once a pixel has been seen
    frames = []
    for date, path in sc:
        layer = np.zeros((h, w), np.uint8)
        new = np.zeros((h, w, 3), np.uint8)
        with rasterio.open(path) as s:
            names = list(s.descriptions)
            for k, b in enumerate(BANDS):
                a = s.read(names.index(b) + 1)
                reproject(stretch8(a), layer, src_transform=s.transform, src_crs=s.crs, dst_transform=tr,
                          dst_crs="EPSG:3857", resampling=Resampling.nearest)
                new[..., k] = layer
                if k == 0:
                    valid = np.zeros((h, w), np.uint8)
                    reproject((a != D.NODATA).astype(np.uint8), valid, src_transform=s.transform, src_crs=s.crs,
                              dst_transform=tr, dst_crs="EPSG:3857", resampling=Resampling.nearest)
                del a
        ok = (valid == 1) & zone
        filled[ok, :3] = new[ok]
        filled[ok, 3] = 255
        del new, valid
        seen = filled[..., 3] == 255
        fill_pct = 100 * float((seen & ~ok).sum()) / max(1, int(seen.sum()))

        folder = out / "tiles" / date
        shutil.rmtree(folder, ignore_errors=True)
        img = Image.fromarray(filled, "RGBA")
        n, x0, y0 = 0, tx0 * TILE, ty0 * TILE
        for z in range(ZMAX, ZMIN - 1, -1):
            n += write_tiles(img, x0, y0, z, folder)
            if z > ZMIN:                                       # next zoom out: half size (premultiplied box filter)
                img = img.resize((img.width // 2, img.height // 2), Image.BOX)
                x0, y0 = x0 // 2, y0 // 2
        (folder / "done").write_text(date)
        frames.append({"date": date, "filled_pct": round(fill_pct, 1), "tiles": n})
        log.info("date %s: %d tiles, %.1f %% filled from earlier images", date, n, fill_pct)
    del filled, zone

    (lon0, lat0, lon1, lat1) = transform_bounds("EPSG:3857", "EPSG:4326", tr.c, tr.f - h * zres(ZMAX), tr.c + w * zres(ZMAX), tr.f)
    meta = {"version": VERSION, "minzoom": ZMIN, "maxzoom": ZMAX, "src_res_m": res,
            "bounds": [[lat0, lon0], [lat1, lon1]], "frames": frames}
    if limit is None:
        (out / "frames.json").write_text(json.dumps(meta, indent=1))
        for old in out.glob("S2_*.webp"):                      # version-1 images (30 m) are no longer used
            old.unlink()
        keep = {f["date"] for f in frames}
        for d in (out / "tiles").iterdir():
            if d.is_dir() and d.name not in keep:
                shutil.rmtree(d, ignore_errors=True)
    log.info("%d dates -> %s", len(frames), out)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="rebuild every date")
    ap.add_argument("--limit", type=int, help="only the first N dates (frames.json is not written)")
    a = ap.parse_args(argv)
    build(force=a.force, limit=a.limit)


if __name__ == "__main__":
    main()
