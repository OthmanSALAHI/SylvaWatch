"""Collecteur-Imagerie agent — Sentinel-2 L2A collection for the Maamora AOI.

Pipeline for one period (``collect(start, end, max_cloud)``):

1. **Search** the CDSE STAC API (``sentinel-2-l2a``) over the AOI bounding box,
   with a tile-level ``eo:cloud_cover`` filter.
2. **Select** products: one acquisition date can need several MGRS tiles
   (29SPT, 29SPU, 29SQT, 29SQU, 30STC, 30STD). Duplicates (re-processed products)
   are removed, then tiles are chosen greedily until the AOI is covered.
3. **Read only the AOI window** of each band file directly on the CDSE S3 object
   storage (GDAL ``/vsis3/`` + HTTP range requests): no full-tile download.
   20 m bands (B11, B12, SCL) and tiles from UTM zone 30 are warped on the fly
   to the common 10 m grid in EPSG:32629.
4. **Harmonise** radiometry (processing baseline >= 04.00 adds BOA_ADD_OFFSET = -1000)
   so that all years are comparable; values are stored as reflectance x 10000 (int16).
5. **Mask** clouds/shadows from SCL (classes 0, 1, 3, 8, 9, 10 -> no-data).
6. **Write** one Cloud-Optimized GeoTIFF per date in ``data/raw/`` (bands B02, B03,
   B04, B08, B11, B12, SCL; nodata = -32768) and cut it into 256x256 tiles in
   ``data/tiles/<date>/r###_c###.vrt|.tif`` (same grid for every date; VRT tiles by
   default = small files that read their pixels from the COG, to save disk space).
7. **Index** the result in ``data/index.csv`` so that a date is never downloaded twice.

CLI::

    python -m agents.collector --start 2024-04-01 --end 2024-06-30 --max-cloud 20
    python -m agents.collector --start 2024-05-01 --end 2024-05-31 --max-dates 1
    python -m agents.collector --start 2024-04-01 --end 2024-06-30 --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from agents.common import (
    folder_size_gb,
    free_space_gb,
    get_logger,
    load_config,
    project_path,
    require_env,
)

log = get_logger("collector")

NODATA = -32768                     # nodata value of the stored int16 rasters
CLOUD_CLASSES = (3, 8, 9, 10)       # SCL classes counted as cloud/shadow in statistics
INDEX_COLUMNS = [
    "date", "product_id", "tiles", "cloud_pct", "aoi_cloud_pct", "valid_pct",
    "path", "tiles_dir", "n_tiles", "status", "processed_at",
]
EST_GB_PER_DATE = 0.35              # rough upper bound (full AOI, COG + VRT tiles)


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass
class S2Item:
    """Minimal description of one Sentinel-2 L2A product (one MGRS tile, one date)."""

    id: str
    date: str                       # acquisition date, YYYY-MM-DD (UTC)
    tile: str                       # MGRS tile, e.g. "29SQT"
    epsg: int                       # native CRS of the tile (32629 or 32630)
    cloud: float                    # tile-level cloud cover (%)
    baseline: float                 # processing baseline, e.g. 5.10
    geometry: object                # shapely geometry (WGS84 footprint)
    assets: dict = field(default_factory=dict)   # asset key -> s3:// href


@dataclass
class Grid:
    """Target raster grid (common to every date)."""

    crs: str
    transform: object               # affine.Affine
    width: int
    height: int

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)


# --------------------------------------------------------------------------
# Pure functions (tested offline)
# --------------------------------------------------------------------------
def build_cloud_mask(scl: np.ndarray, mask_classes: Iterable[int] = (0, 1, 3, 8, 9, 10)) -> np.ndarray:
    """Return a boolean array, True where the pixel is **invalid** (no-data, cloud, shadow...).

    SCL classes: 0 no data, 1 saturated/defective, 2 dark area/topographic shadow,
    3 cloud shadow, 4 vegetation, 5 not vegetated, 6 water, 7 unclassified,
    8 cloud medium prob., 9 cloud high prob., 10 thin cirrus, 11 snow.
    """
    return np.isin(scl, np.asarray(list(mask_classes), dtype=scl.dtype))


def valid_percentage(invalid: np.ndarray) -> float:
    """Percentage of valid pixels (``invalid`` is the mask from :func:`build_cloud_mask`)."""
    if invalid.size == 0:
        return 0.0
    return float(100.0 * (1.0 - invalid.mean()))


def boa_offset(baseline: float) -> int:
    """Additive offset (DN) for a processing baseline.

    Since baseline 04.00 (25 Jan 2022) L2A products store DN = 10000*reflectance + 1000.
    """
    return -1000 if baseline >= 4.0 else 0


def harmonize(dn: np.ndarray, baseline: float) -> np.ndarray:
    """Convert raw L2A DN (uint16) to reflectance x 10000 (int16) for any baseline.

    DN = 0 (no data) becomes :data:`NODATA`.
    """
    out = dn.astype(np.int32) + boa_offset(baseline)
    out = np.clip(out, -32767, 32767).astype(np.int16)
    out[dn == 0] = NODATA
    return out


def parse_baseline(item_id: str, props: dict | None = None) -> float:
    """Processing baseline from STAC properties or from the product id (``_N0510_``)."""
    if props and props.get("processing:version"):
        return float(props["processing:version"])
    for part in item_id.split("_"):
        if len(part) == 5 and part[0] == "N" and part[1:].isdigit():
            return int(part[1:]) / 100.0
    return 0.0


def dedupe_items(items: list[S2Item]) -> list[S2Item]:
    """Keep one product per (date, MGRS tile): highest baseline, then latest id."""
    best: dict[tuple[str, str], S2Item] = {}
    for it in items:
        key = (it.date, it.tile)
        cur = best.get(key)
        if cur is None or (it.baseline, it.id) > (cur.baseline, cur.id):
            best[key] = it
    return sorted(best.values(), key=lambda i: (i.date, i.tile))


def group_by_date(items: list[S2Item]) -> dict[str, list[S2Item]]:
    """Group items by acquisition date (sorted)."""
    groups: dict[str, list[S2Item]] = {}
    for it in items:
        groups.setdefault(it.date, []).append(it)
    return dict(sorted(groups.items()))


def select_per_month(plan: list[tuple], k: int) -> list[tuple]:
    """Keep at most ``k`` dates per calendar month (dates already done count towards ``k``).

    ``plan`` items are ``(date, items, coverage, status)``. Among the ``todo`` dates of a
    month, the best ones are kept: highest AOI coverage first, then lowest mean cloud.
    Used to spread a few good images over a seasonal window (for composites).
    """
    by_month: dict[str, list[tuple]] = {}
    for p in plan:
        by_month.setdefault(p[0][:7], []).append(p)
    out = []
    for month, ps in sorted(by_month.items()):
        n_done = sum(1 for p in ps if p[3] == "done")
        todo = [p for p in ps if p[3] == "todo"]
        todo.sort(key=lambda p: (-round(p[2], 2), float(np.mean([i.cloud for i in p[1]])) if p[1] else 100))
        out += todo[: max(0, k - n_done)]
    return sorted(out, key=lambda p: p[0])


def select_items_for_aoi(items: list[S2Item], aoi, target_epsg: int = 32629,
                         min_gain: float = 0.01) -> tuple[list[S2Item], float]:
    """Greedy choice of the tiles needed to cover the AOI for one date.

    Tiles in the target CRS and with fewer clouds are preferred (no reprojection,
    better quality). A tile is added only if it covers at least ``min_gain`` of the
    AOI area that is not covered yet. Returns (selected items, AOI coverage 0..1).
    """
    order = sorted(items, key=lambda i: (i.epsg != target_epsg, i.cloud, i.tile))
    covered = None
    selected: list[S2Item] = []
    for it in order:
        part = it.geometry.intersection(aoi)
        if part.is_empty:
            continue
        new = part if covered is None else part.difference(covered)
        if new.area / aoi.area < min_gain:
            continue
        selected.append(it)
        covered = part if covered is None else covered.union(part)
    coverage = 0.0 if covered is None else covered.area / aoi.area
    return selected, coverage


def make_grid(aoi_wgs84, crs: str = "EPSG:32629", res: float = 10.0) -> Grid:
    """Target grid: AOI bounds projected to ``crs`` and snapped to multiples of ``res``.

    Sentinel-2 tile origins are multiples of 60 m, so 10 m bands of tiles in the
    same UTM zone fall exactly on this grid (no resampling).
    """
    from affine import Affine
    from rasterio.warp import transform_bounds

    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *aoi_wgs84.bounds, densify_pts=21)
    left = math.floor(left / res) * res
    bottom = math.floor(bottom / res) * res
    right = math.ceil(right / res) * res
    top = math.ceil(top / res) * res
    width = int(round((right - left) / res))
    height = int(round((top - bottom) / res))
    return Grid(crs=crs, transform=Affine(res, 0, left, 0, -res, top), width=width, height=height)


def iter_tile_windows(width: int, height: int, size: int = 256) -> Iterator[tuple[int, int, object]]:
    """Yield (row, col, Window) covering a ``width`` x ``height`` raster with ``size`` tiles.

    Edge windows are smaller than ``size``; :func:`cut_tiles` pads them with nodata so
    that every tile file is exactly ``size`` x ``size`` and the grid is the same for all dates.
    """
    from rasterio.windows import Window

    for r, y in enumerate(range(0, height, size)):
        for c, x in enumerate(range(0, width, size)):
            yield r, c, Window(x, y, min(size, width - x), min(size, height - y))


def _vrt_tile_xml(src, src_rel: str, win, size: int, nodata: int) -> str:
    """GDAL VRT document for one tile: a ``size`` x ``size`` window of the source COG."""
    from rasterio.windows import transform as window_transform

    t = window_transform(win, src.transform)
    gt = f"{t.c!r}, {t.a!r}, {t.b!r}, {t.f!r}, {t.d!r}, {t.e!r}"
    dtype = {"int16": "Int16", "uint16": "UInt16", "uint8": "Byte", "float32": "Float32"}[src.dtypes[0]]
    rect = (f'<SrcRect xOff="{int(win.col_off)}" yOff="{int(win.row_off)}" '
            f'xSize="{int(win.width)}" ySize="{int(win.height)}" />'
            f'<DstRect xOff="0" yOff="0" xSize="{int(win.width)}" ySize="{int(win.height)}" />')
    bands = []
    for i, desc in enumerate(src.descriptions, start=1):
        bands.append(
            f'  <VRTRasterBand dataType="{dtype}" band="{i}">\n'
            f"    <NoDataValue>{nodata}</NoDataValue>\n"
            f"    <Description>{desc or ''}</Description>\n"
            f"    <SimpleSource>\n"
            f'      <SourceFilename relativeToVRT="1">{src_rel}</SourceFilename>\n'
            f"      <SourceBand>{i}</SourceBand>\n      {rect}\n"
            f"    </SimpleSource>\n  </VRTRasterBand>"
        )
    return (f'<VRTDataset rasterXSize="{size}" rasterYSize="{size}">\n'
            f'  <SRS dataAxisToSRSAxisMapping="1,2">{src.crs.to_wkt()}</SRS>\n'
            f"  <GeoTransform>{gt}</GeoTransform>\n" + "\n".join(bands) + "\n</VRTDataset>\n")


def cut_tiles(cog_path: str | Path, out_dir: str | Path, size: int = 256,
              keep: dict | None = None, min_valid_frac: float = 0.05,
              nodata: int = NODATA, fmt: str = "gtiff") -> list[Path]:
    """Cut a multi-band raster into ``size`` x ``size`` tiles.

    ``fmt="gtiff"`` writes real GeoTIFF tiles (pixels copied, ``.tif``).
    ``fmt="vrt"`` writes GDAL VRT tiles (``.vrt``, a few KB each): each one is a
    georeferenced ``size`` x ``size`` raster that reads its pixels from the COG, so the
    tiles take almost no disk space (the COG must be kept).
    ``keep`` (optional) maps (row, col) -> bool to write only some tiles (e.g. forest).
    Tiles with less than ``min_valid_frac`` valid pixels (first band != nodata) are skipped.
    Edge tiles are padded with nodata. Returns the list of written tile paths.
    """
    import os

    import rasterio
    from rasterio.windows import transform as window_transform

    if fmt not in ("gtiff", "vrt"):
        raise ValueError(f"unknown tile format {fmt!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    src_rel = Path(os.path.relpath(Path(cog_path).resolve(), out_dir.resolve())).as_posix()
    with rasterio.open(cog_path) as src:
        for r, c, win in iter_tile_windows(src.width, src.height, size):
            if keep is not None and not keep.get((r, c), False):
                continue
            first = src.read(1, window=win)
            if (first != nodata).sum() / (size * size) < min_valid_frac:
                continue
            if fmt == "vrt":
                path = out_dir / f"r{r:03d}_c{c:03d}.vrt"
                path.write_text(_vrt_tile_xml(src, src_rel, win, size, nodata), encoding="utf-8")
                written.append(path)
                continue
            data = src.read(window=win)
            if data.shape[1:] != (size, size):           # pad edge tiles
                full = np.full((src.count, size, size), nodata, dtype=data.dtype)
                full[:, : data.shape[1], : data.shape[2]] = data
                data = full
            profile = src.profile.copy()
            profile.update(driver="GTiff", width=size, height=size, nodata=nodata,
                           transform=window_transform(win, src.transform),
                           compress="deflate", predictor=2, tiled=False)
            for k in ("blockxsize", "blockysize", "interleave"):
                profile.pop(k, None)
            path = out_dir / f"r{r:03d}_c{c:03d}.tif"
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(data)
                dst.descriptions = src.descriptions
            written.append(path)
    return written


# ---------------------------- index ---------------------------------------
def load_index(path: str | Path) -> pd.DataFrame:
    """Read ``data/index.csv`` (empty DataFrame with the right columns if missing)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=INDEX_COLUMNS)
    str_cols = ["date", "product_id", "tiles", "path", "tiles_dir", "status", "processed_at"]
    df = pd.read_csv(path, dtype={c: str for c in str_cols})
    for col in INDEX_COLUMNS:
        if col not in df.columns:
            df[col] = None
    for col in str_cols:                       # empty cells -> "" (not NaN)
        df[col] = df[col].fillna("").astype(str)
    return df[INDEX_COLUMNS]


def deduplicate_index(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per date (the most recently processed one), sorted by date."""
    if df.empty:
        return df
    df = df.sort_values(["date", "processed_at"], na_position="first")
    return df.drop_duplicates(subset="date", keep="last").reset_index(drop=True)


def upsert_index_row(df: pd.DataFrame, row: dict) -> pd.DataFrame:
    """Add (or replace) the row of one date and return the deduplicated index."""
    row = {k: row.get(k) for k in INDEX_COLUMNS}
    new = pd.DataFrame([row], columns=INDEX_COLUMNS)
    df = new if df.empty else pd.concat([df, new], ignore_index=True)
    return deduplicate_index(df)


def save_index(df: pd.DataFrame, path: str | Path) -> None:
    """Write the index atomically (temp file + replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    deduplicate_index(df).to_csv(tmp, index=False)
    tmp.replace(path)


def done_dates(df: pd.DataFrame, root: Path | None = None) -> set[str]:
    """Dates that must not be downloaded again.

    A date is done if it was processed successfully and its file still exists,
    or if it was already downloaded and rejected (too few valid pixels).
    """
    done = set()
    for _, r in df.iterrows():
        if r["status"] == "ok":
            p = Path(str(r["path"]))
            if root is not None and not p.is_absolute():
                p = root / p
            if p.exists():
                done.add(r["date"])
        elif str(r["status"]).startswith("skipped"):
            done.add(r["date"])
    return done


# --------------------------------------------------------------------------
# STAC search
# --------------------------------------------------------------------------
def load_aoi(path: str | Path):
    """Read the AOI GeoJSON and return the union of its geometries (WGS84 shapely)."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    return unary_union([shape(f["geometry"]) for f in feats])


def item_from_stac(item, asset_keys: Iterable[str]) -> S2Item:
    """Convert a ``pystac.Item`` into an :class:`S2Item` (only the assets we need)."""
    from shapely.geometry import shape

    props = item.properties
    tile = str(props.get("grid:code", "")).replace("MGRS-", "") or item.id.split("_")[5][1:]
    assets = {}
    epsg = None
    for key in asset_keys:
        a = item.assets[key]
        assets[key] = a.href
        code = a.extra_fields.get("proj:code") or ""
        if epsg is None and code.startswith("EPSG:"):
            epsg = int(code.split(":")[1])
    if epsg is None:                              # fallback from the MGRS zone number
        epsg = 32600 + int(tile[:2])
    return S2Item(
        id=item.id,
        date=item.datetime.astimezone(timezone.utc).strftime("%Y-%m-%d"),
        tile=tile,
        epsg=epsg,
        cloud=float(props.get("eo:cloud_cover", 100.0)),
        baseline=parse_baseline(item.id, props),
        geometry=shape(item.geometry),
        assets=assets,
    )


def search_items(aoi, start: str, end: str, max_cloud: float, cfg: dict) -> list[S2Item]:
    """Search CDSE STAC for Sentinel-2 L2A products over the AOI and period."""
    from pystac_client import Client

    s2 = cfg["sentinel2"]
    asset_keys = list(s2["bands"].values()) + [s2["scl_asset"]]
    client = Client.open(s2["stac_url"])
    kwargs = dict(
        collections=[s2["collection"]],
        bbox=list(aoi.bounds),
        datetime=f"{start}T00:00:00Z/{end}T23:59:59Z",
        limit=100,
    )
    try:  # server-side cloud filter (CQL2); fall back to client-side filtering
        search = client.search(
            **kwargs,
            filter={"op": "<=", "args": [{"property": "eo:cloud_cover"}, max_cloud]},
            filter_lang="cql2-json",
        )
        raw = list(search.items())
    except Exception as exc:  # noqa: BLE001
        log.warning("CQL2 filter refused (%s); filtering on the client side", exc)
        raw = list(client.search(**kwargs).items())
    items = []
    for it in raw:
        if float(it.properties.get("eo:cloud_cover", 100)) > max_cloud:
            continue
        if not all(k in it.assets for k in asset_keys):
            log.warning("skip %s: missing assets", it.id)
            continue
        if not it.geometry or not load_shape(it.geometry).intersects(aoi):
            continue
        items.append(item_from_stac(it, asset_keys))
    log.info("STAC: %d products found (<= %s%% cloud), %d after filters", len(raw), max_cloud, len(items))
    return items


def load_shape(geom: dict):
    from shapely.geometry import shape

    return shape(geom)


# --------------------------------------------------------------------------
# Reading from CDSE S3 (windowed) and mosaicking
# --------------------------------------------------------------------------
def s3_to_vsi(href: str) -> str:
    """``s3://eodata/...`` -> ``/vsis3/eodata/...`` (GDAL virtual file system)."""
    if href.startswith("s3://"):
        return "/vsis3/" + href[len("s3://"):]
    return href


def cdse_rasterio_env(cfg: dict):
    """``rasterio.Env`` configured for CDSE S3 (credentials read from ``.env``)."""
    import rasterio
    from rasterio.session import AWSSession

    creds = require_env("CDSE_S3_ACCESS_KEY", "CDSE_S3_SECRET_KEY")
    session = AWSSession(
        aws_access_key_id=creds["CDSE_S3_ACCESS_KEY"],
        aws_secret_access_key=creds["CDSE_S3_SECRET_KEY"],
        endpoint_url=cfg["sentinel2"]["s3_endpoint"],
        region_name="default",
    )
    return rasterio.Env(
        session=session,
        AWS_VIRTUAL_HOSTING="FALSE",            # path-style URLs: https://endpoint/eodata/...
        AWS_HTTPS="YES",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2",
        GDAL_HTTP_MAX_RETRY="5",
        GDAL_HTTP_RETRY_DELAY="3",
        GDAL_NUM_THREADS="ALL_CPUS",
        VSI_CACHE="TRUE",
    )


def _target_window(item: S2Item, grid: Grid):
    """Window of the target grid covered by the item footprint (None if outside)."""
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    b = transform_bounds("EPSG:4326", grid.crs, *item.geometry.bounds, densify_pts=21)
    win = from_bounds(*b, transform=grid.transform).round_offsets().round_lengths()
    full = Window(0, 0, grid.width, grid.height)
    try:
        win = win.intersection(full)
    except Exception:  # noqa: BLE001  (no overlap)
        return None
    return win if win.width > 0 and win.height > 0 else None


def _read_warped(href: str, grid: Grid, window, resampling) -> np.ndarray:
    """Read one band file into ``window`` of the target grid (windowed range reads)."""
    import rasterio
    from rasterio.vrt import WarpedVRT

    with rasterio.open(s3_to_vsi(href)) as src:
        with WarpedVRT(src, crs=grid.crs, transform=grid.transform, width=grid.width,
                       height=grid.height, resampling=resampling, src_nodata=0, nodata=0) as vrt:
            return vrt.read(1, window=window)


def read_date_mosaic(items: list[S2Item], grid: Grid, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Read and mosaic all bands of one date on the target grid.

    Returns ``(bands, scl)``: ``bands`` is int16 (n_bands, H, W) in reflectance x 10000
    (nodata = :data:`NODATA`, not yet cloud-masked) and ``scl`` is uint8 (H, W).
    The first item (best tile) wins where tiles overlap.
    """
    from rasterio.enums import Resampling

    s2 = cfg["sentinel2"]
    band_keys = list(s2["bands"].values())
    bands = np.full((len(band_keys), grid.height, grid.width), NODATA, dtype=np.int16)
    scl = np.zeros((grid.height, grid.width), dtype=np.uint8)
    filled = np.zeros((grid.height, grid.width), dtype=bool)

    for it in items:
        win = _target_window(it, grid)
        if win is None:
            continue
        rs = slice(win.row_off, win.row_off + win.height)
        cs = slice(win.col_off, win.col_off + win.width)
        t0 = time.time()
        scl_i = _read_warped(it.assets[s2["scl_asset"]], grid, win, Resampling.nearest).astype(np.uint8)
        take = (~filled[rs, cs]) & (scl_i != 0)
        if not take.any():
            log.info("  %s: nothing new in the AOI, skipped", it.tile)
            continue
        scl[rs, cs][take] = scl_i[take]
        for b, key in enumerate(band_keys):
            res = Resampling.nearest if key.endswith("_10m") and it.epsg == 32629 else Resampling.bilinear
            dn = _read_warped(it.assets[key], grid, win, res)
            bands[b, rs, cs][take] = harmonize(dn, it.baseline)[take]
        filled[rs, cs] |= take
        log.info("  %s (baseline %.2f, %d%% of window new): %.0f s",
                 it.tile, it.baseline, 100 * take.mean(), time.time() - t0)
    return bands, scl


def write_cog(path: str | Path, bands: np.ndarray, scl: np.ndarray, grid: Grid,
              descriptions: list[str], compress: str = "ZSTD", overviews: bool = False,
              max_z_error: float = 0) -> None:
    """Write reflectance bands (int16, n x H x W) + SCL as a Cloud-Optimized GeoTIFF.

    SCL is stored as the last band (int16) so that the mask can be recomputed later.
    Bands are written one by one to avoid an extra copy of the whole array in memory.

    Default = lossless ZSTD + horizontal predictor, no overviews (~310 MB for the full
    AOI vs ~460 MB with DEFLATE + overviews). ``max_z_error > 0`` switches to
    near-lossless LERC_ZSTD (error <= max_z_error, in reflectance x 10000 units).
    """
    import rasterio
    import rasterio.shutil

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.tif")
    profile = dict(driver="GTiff", width=grid.width, height=grid.height, count=bands.shape[0] + 1,
                   dtype="int16", crs=grid.crs, transform=grid.transform, nodata=NODATA,
                   tiled=True, blockxsize=512, blockysize=512, compress="zstd",
                   predictor=2, BIGTIFF="IF_SAFER")
    with rasterio.open(tmp, "w", **profile) as dst:
        for i in range(bands.shape[0]):
            dst.write(bands[i], i + 1)
        dst.write(scl.astype(np.int16), bands.shape[0] + 1)
        dst.descriptions = tuple(descriptions)
    if max_z_error and max_z_error > 0:
        opts = dict(COMPRESS="LERC_ZSTD", MAX_Z_ERROR=str(max_z_error))
    elif compress.upper() == "ZSTD":
        opts = dict(COMPRESS="ZSTD", LEVEL="9", PREDICTOR="2")
    else:
        opts = dict(COMPRESS=compress.upper(), PREDICTOR="2")
    if not overviews:
        opts["OVERVIEWS"] = "NONE"
    rasterio.shutil.copy(tmp, path, driver="COG", BLOCKSIZE="512", OVERVIEW_RESAMPLING="NEAREST",
                         NUM_THREADS="ALL_CPUS", BIGTIFF="IF_SAFER", **opts)
    tmp.unlink()


def domain_mask(grid: Grid, forest_path: str | Path, buffer_m: float) -> np.ndarray | None:
    """Forest polygons + ``buffer_m`` rasterised on the grid (True = keep). None if missing."""
    import geopandas as gpd
    from rasterio.features import rasterize

    forest_path = Path(forest_path)
    if not forest_path.exists():
        return None
    gdf = gpd.read_file(forest_path).to_crs(grid.crs)
    return rasterize(((g, 1) for g in gdf.geometry.buffer(buffer_m)), out_shape=(grid.height, grid.width),
                     transform=grid.transform, fill=0, dtype="uint8").astype(bool)


def forest_tile_mask(grid: Grid, forest_path: str | Path, buffer_m: float, size: int) -> dict | None:
    """(row, col) -> True for the tiles that touch the buffered forest polygons."""
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.prepared import prep

    forest_path = Path(forest_path)
    if not forest_path.exists():
        log.warning("forest mask %s not found: all tiles are kept", forest_path)
        return None
    gdf = gpd.read_file(forest_path).to_crs(grid.crs)
    forest = prep(gdf.geometry.buffer(buffer_m).union_all())
    res = grid.transform.a
    left, _, _, top = grid.bounds
    keep = {}
    for r, c, win in iter_tile_windows(grid.width, grid.height, size):
        x0 = left + win.col_off * res
        y1 = top - win.row_off * res
        keep[(r, c)] = forest.intersects(box(x0, y1 - size * res, x0 + size * res, y1))
    return keep


# --------------------------------------------------------------------------
# Main function
# --------------------------------------------------------------------------
def collect(start: str, end: str, max_cloud: float | None = None,
            config_path: str | Path | None = None, max_dates: int | None = None,
            dry_run: bool = False, force: bool = False, per_month: int | None = None) -> pd.DataFrame:
    """Collect Sentinel-2 L2A images for the AOI between ``start`` and ``end``.

    Parameters
    ----------
    start, end : str     Period (YYYY-MM-DD, inclusive).
    max_cloud : float    Max tile-level cloud cover (%); default from config.
    config_path : path   Alternative ``config.yaml``.
    max_dates : int      Process at most this many new dates (for small tests).
    dry_run : bool       Only search and print the plan (no credentials, no download).
    force : bool         Re-process dates already in the index.
    per_month : int      Keep only the best N dates per month (coverage, then cloud).

    Returns
    -------
    DataFrame with one row per date processed in this run (same columns as the index).
    """
    cfg = load_config(config_path)
    s2, st = cfg["sentinel2"], cfg["storage"]
    max_cloud = s2["max_cloud"] if max_cloud is None else max_cloud

    aoi = load_aoi(project_path(cfg["aoi"]["path"]))
    grid = make_grid(aoi, cfg["grid"]["crs"], cfg["grid"]["resolution"])
    log.info("AOI grid %s: %d x %d px (%.0f km2)", grid.crs, grid.width, grid.height,
             grid.width * grid.height * cfg["grid"]["resolution"] ** 2 / 1e6)

    items = dedupe_items(search_items(aoi, start, end, max_cloud, cfg))
    index_path = project_path(st["index"])
    index = load_index(index_path)
    skip = set() if force else done_dates(index, project_path("."))

    plan = []
    for date, its in group_by_date(items).items():
        selected, cov = select_items_for_aoi(its, aoi, int(cfg["grid"]["crs"].split(":")[1]))
        status = "done" if date in skip else ("low_coverage" if cov < s2["min_aoi_coverage"] else "todo")
        plan.append((date, selected, cov, status))
        log.info("%s  coverage %3.0f%%  tiles %-30s  %s", date, 100 * cov,
                 ",".join(f"{i.tile}({i.cloud:.0f}%)" for i in selected), status)
    todo = select_per_month(plan, per_month) if per_month else [p for p in plan if p[3] == "todo"]
    if max_dates is not None:
        todo = todo[:max_dates]
    log.info("%d date(s) to process", len(todo))
    if dry_run or not todo:
        return pd.DataFrame(columns=INDEX_COLUMNS)

    keep = None
    if cfg["tiles"]["only_forest"]:
        keep = forest_tile_mask(grid, project_path(cfg["aoi"]["forest_mask"]),
                                cfg["aoi"]["forest_buffer_m"], cfg["tiles"]["size"])
    store = None                     # pixels kept on disk (forest domain); the rest -> nodata
    if st.get("keep_buffer_m") is not None:
        store = domain_mask(grid, project_path(cfg["aoi"]["forest_mask"]), st["keep_buffer_m"])
        if store is not None:
            log.info("storing only the forest domain (+%s m): %.0f %% of the AOI",
                     st["keep_buffer_m"], 100 * store.mean())
    data_dir = project_path(st["raw_dir"]).parent
    band_names = list(s2["bands"].keys())
    rows = []
    with cdse_rasterio_env(cfg):
        for date, selected, cov, _ in todo:
            # --- disk checks before each download ---
            free = free_space_gb(data_dir)
            used = folder_size_gb(data_dir)
            if free < st["min_free_gb"] + EST_GB_PER_DATE:
                log.error("Only %.1f GB free on the disk: stopping (min_free_gb=%s)", free, st["min_free_gb"])
                break
            if used + EST_GB_PER_DATE > st["max_data_gb"]:
                log.error("data/ already uses %.2f GB (max_data_gb=%s): stopping", used, st["max_data_gb"])
                break

            log.info("=== %s: reading %d tile(s) ===", date, len(selected))
            t0 = time.time()
            bands, scl = read_date_mosaic(selected, grid, cfg)
            invalid = build_cloud_mask(scl, s2["mask_scl_classes"])
            if store is not None:
                scl[~store] = 0
                invalid |= ~store
            bands[:, invalid] = NODATA
            covered = scl != 0
            aoi_cloud = float(100 * np.isin(scl[covered], CLOUD_CLASSES).mean()) if covered.any() else 100.0
            # valid % is measured inside the stored domain (or the whole AOI)
            valid = valid_percentage(invalid[store]) if store is not None else valid_percentage(invalid)
            row = dict(date=date, product_id=";".join(i.id for i in selected),
                       tiles=";".join(i.tile for i in selected),
                       cloud_pct=round(float(np.mean([i.cloud for i in selected])), 2),
                       aoi_cloud_pct=round(aoi_cloud, 2), valid_pct=round(valid, 2),
                       processed_at=datetime.now().isoformat(timespec="seconds"))
            if valid < s2["min_valid_pct"]:
                log.warning("%s: only %.1f%% valid pixels -> not stored", date, valid)
                row.update(status="skipped_low_valid", path="", tiles_dir="", n_tiles=0)
            else:
                cog = project_path(st["raw_dir"]) / f"S2L2A_{date}.tif"
                write_cog(cog, bands, scl, grid, band_names + ["SCL"],
                          compress=st.get("cog_compress", "ZSTD"),
                          overviews=st.get("cog_overviews", False),
                          max_z_error=st.get("cog_max_z_error", 0))
                tdir = project_path(st["tiles_dir"]) / date
                tiles = cut_tiles(cog, tdir, cfg["tiles"]["size"], keep, cfg["tiles"]["min_valid_frac"],
                                  fmt=cfg["tiles"].get("format", "vrt"))
                row.update(status="ok", path=cog.relative_to(project_path(".")).as_posix(),
                           tiles_dir=tdir.relative_to(project_path(".")).as_posix(), n_tiles=len(tiles))
                log.info("%s: valid %.1f%%, AOI cloud %.1f%%, %d tiles, COG %.0f MB, %.0f s",
                         date, valid, aoi_cloud, len(tiles), cog.stat().st_size / 1e6, time.time() - t0)
            index = upsert_index_row(index, row)
            save_index(index, index_path)
            rows.append(row)
            del bands, scl
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Collecteur-Imagerie: Sentinel-2 L2A for the AOI")
    p.add_argument("--start", required=True, help="start date YYYY-MM-DD")
    p.add_argument("--end", required=True, help="end date YYYY-MM-DD (inclusive)")
    p.add_argument("--max-cloud", type=float, default=None, help="max tile cloud cover %%")
    p.add_argument("--max-dates", type=int, default=None, help="process at most N new dates")
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--dry-run", action="store_true", help="search only, no download")
    p.add_argument("--force", action="store_true", help="re-process dates already indexed")
    p.add_argument("--per-month", type=int, default=None, help="keep the best N dates per month")
    a = p.parse_args(argv)
    df = collect(a.start, a.end, a.max_cloud, a.config, a.max_dates, a.dry_run, a.force, a.per_month)
    if not df.empty:
        print(df[["date", "tiles", "cloud_pct", "valid_pct", "n_tiles", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
