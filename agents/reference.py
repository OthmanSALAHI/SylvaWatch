"""Reference data (Phase 3): ground truth used to evaluate and later train the detector.

All layers end on the **project grid** (same CRS, transform and shape as the
Sentinel-2 COGs written by the collector: EPSG:32629, 10 m, AOI bounds).

Steps (``python -m agents.reference --steps ...``):

``hansen``      Hansen Global Forest Change (version from ``config.yaml``, v1.13 = 2000-2025):
                treecover2000, lossyear, datamask of granule 40N_010W, read **only the AOI
                window** over HTTP, saved as native crops (EPSG:4326, ~30 m) and reprojected
                to the grid (bilinear for treecover2000, nearest for lossyear/datamask).
``worldcover``  ESA WorldCover 2021 v200 (10 m), the two 3x3 degree tiles that cover the AOI,
                windowed reads of the public COGs, mosaicked on the grid (nearest).
``mask``        Forest mask candidates (Hansen >= 25 %, Hansen >= 30 %, WorldCover tree cover,
                OSM forest domain) and the final ``data/reference/forest_mask.tif``
                (pixels lost before the start of the window are removed).
``labels``      ``data/labels/loss_<year>.tif``: 1 where Hansen lossyear == year, 0 elsewhere,
                255 where Hansen has no data / water.
``dist``        OPERA DIST-ANN-HLS (annual summary of DIST-ALERT, NASA LP DAAC, needs a free
                Earthdata token in ``.env``): confirmed vegetation disturbance, first detection
                date and maximum anomaly, per year, mosaicked on the grid.
``points``      150 stratified points for manual labelling (75 inside Hansen loss, 75 outside,
                inside the forest mask) -> ``data/labels/manual_points.geojson``.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agents.collector import Grid, load_aoi, make_grid
from agents.common import get_logger, load_config, load_env, project_path

log = get_logger("reference")

DIST_EPOCH = date(2020, 12, 31)          # OPERA DIST dates = days since 2020-12-31
DIST_CONFIRMED_CURRENT = (3, 6, 7, 8)    # DIST-ANN VEG-DIST-STATUS: confirmed in that year
UINT8_NODATA = 255


# --------------------------------------------------------------------------
# Grid and raster helpers
# --------------------------------------------------------------------------
def project_grid(cfg: dict) -> Grid:
    """The common 10 m grid (identical to the collector's)."""
    aoi = load_aoi(project_path(cfg["aoi"]["path"]))
    return make_grid(aoi, cfg["grid"]["crs"], cfg["grid"]["resolution"])


def write_grid_raster(path: str | Path, data: np.ndarray, grid: Grid, nodata=None,
                      descriptions: list[str] | None = None) -> Path:
    """Write a 2-D or 3-D array on the project grid as a compressed GeoTIFF."""
    import rasterio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = data[None] if data.ndim == 2 else data
    profile = dict(driver="GTiff", width=grid.width, height=grid.height, count=arr.shape[0],
                   dtype=arr.dtype.name, crs=grid.crs, transform=grid.transform, nodata=nodata,
                   tiled=True, blockxsize=512, blockysize=512, compress="zstd",
                   predictor=2 if arr.dtype.kind in "iu" and arr.dtype.itemsize > 1 else 1)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        if descriptions:
            dst.descriptions = tuple(descriptions)
    return path


def read_grid_raster(path: str | Path, band: int = 1) -> np.ndarray:
    """Read one band of a raster that is on the project grid."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read(band)


def warp_to_grid(src_path: str, grid: Grid, resampling: str = "nearest",
                 src_nodata=None, dst_nodata=0, dtype=None) -> np.ndarray:
    """Read any raster (local path or GDAL ``/vsicurl/`` URL) warped onto the project grid.

    Only the source blocks that overlap the grid are read (windowed HTTP range requests).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    with rasterio.open(src_path) as src:
        kw = dict(crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
                  resampling=Resampling[resampling], nodata=dst_nodata)
        if src_nodata is not None:
            kw["src_nodata"] = src_nodata
        if dtype is not None:
            kw["dtype"] = dtype
        with WarpedVRT(src, **kw) as vrt:
            return vrt.read(1)


def http_env(**extra):
    """GDAL options for fast windowed reads over HTTP(S)."""
    import rasterio

    return rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5",
                        GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE",
                        GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                        **extra)


# --------------------------------------------------------------------------
# Pure functions (tested offline)
# --------------------------------------------------------------------------
def hansen_forest(treecover: np.ndarray, lossyear: np.ndarray, threshold: float,
                  first_year: int = 2021) -> np.ndarray:
    """Hansen forest at the start of the window.

    Forest = treecover2000 >= ``threshold`` (%) and **not** lost before ``first_year``
    (lossyear values 1..(first_year-2001), i.e. 2001..first_year-1).
    """
    lost_before = (lossyear >= 1) & (lossyear <= first_year - 2001)
    return (treecover >= threshold) & ~lost_before


def worldcover_forest(wc: np.ndarray, tree_class: int = 10) -> np.ndarray:
    """ESA WorldCover tree cover (class 10)."""
    return wc == tree_class


def combine_forest(sources: dict[str, np.ndarray], use: list[str], domain: np.ndarray | None,
                   lossyear: np.ndarray, first_year: int = 2021,
                   regrown: np.ndarray | None = None) -> np.ndarray:
    """Final forest mask (bool) = (OR of the ``use`` sources) AND domain, minus early loss.

    ``sources`` maps a name (e.g. ``hansen``, ``worldcover_tree``, ``worldcover_shrub``,
    ``s2_dry_ndvi``) to a bool array. ``domain`` (OSM forest + buffer) limits the mask to the
    forest estate, so orchards and hedges in the farmland are not counted as forest.
    Pixels lost before ``first_year`` (Hansen lossyear) are removed, except where ``regrown``
    is True (stand cut before the window but green again at its start, e.g. eucalyptus coppice).
    """
    missing = [u for u in use if u not in sources]
    if missing:
        raise KeyError(f"unknown forest-mask sources: {missing}")
    m = np.zeros(lossyear.shape, bool)
    for u in use:
        m |= sources[u]
    if domain is not None:
        m &= domain
    lost_before = (lossyear >= 1) & (lossyear <= first_year - 2001)
    if regrown is not None:
        lost_before &= ~regrown
    return m & ~lost_before


def dry_tree(ndvi: np.ndarray, threshold: float) -> np.ndarray:
    """Tree test on a dry-season (July–September) NDVI composite: grass and crops are dry then,
    trees stay green. NaN (no observation) -> False."""
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(ndvi, nan=-1.0) >= threshold


def loss_label(lossyear: np.ndarray, datamask: np.ndarray, year: int) -> np.ndarray:
    """Annual loss label: 1 = Hansen loss in ``year``, 0 = no loss that year, 255 = no data/water.

    Hansen lossyear: 0 = no loss, k = loss in 2000 + k. datamask: 1 = land, 0 = no data, 2 = water.
    """
    out = (lossyear == year - 2000).astype(np.uint8)
    out[datamask != 1] = UINT8_NODATA
    return out


def dist_date_to_date(days: int) -> date:
    """OPERA DIST day number (days since 2020-12-31) -> calendar date."""
    return DIST_EPOCH + timedelta(days=int(days))


def date_to_dist_days(d: date | str) -> int:
    """Calendar date -> OPERA DIST day number."""
    if isinstance(d, str):
        d = date.fromisoformat(d)
    return (d - DIST_EPOCH).days


def combine_dist(statuses: list[np.ndarray], dates: list[np.ndarray],
                 anoms: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mosaic overlapping DIST-ANN tiles already warped to the grid.

    Returns ``confirmed`` (uint8 0/1, 255 = no data in every tile), ``first_date`` (int16,
    earliest first-detection day among tiles where confirmed, 0 = none) and ``anom_max``
    (uint8, max anomaly where confirmed, 0 elsewhere).
    Warped no-data must be 255 for status/anomaly and -1 for dates.
    """
    shape = statuses[0].shape
    confirmed = np.zeros(shape, bool)
    seen = np.zeros(shape, bool)
    first = np.full(shape, np.iinfo(np.int16).max, np.int32)
    anom = np.zeros(shape, np.uint8)
    for st, dt, an in zip(statuses, dates, anoms):
        valid = st != UINT8_NODATA
        seen |= valid
        c = valid & np.isin(st, DIST_CONFIRMED_CURRENT) & (dt > 0)
        confirmed |= c
        first = np.where(c & (dt < first), dt, first)
        anom = np.where(c & (an != UINT8_NODATA) & (an > anom), an, anom)
    out_conf = confirmed.astype(np.uint8)
    out_conf[~seen] = UINT8_NODATA
    out_first = np.where(confirmed, first, 0).astype(np.int16)
    return out_conf, out_first, anom


def sample_points(loss_any: np.ndarray, loss_year: np.ndarray, forest: np.ndarray,
                  n_loss: int, n_noloss: int, years: list[int], seed: int = 42,
                  min_dist_px: int = 20) -> list[dict]:
    """Stratified random sample of pixel positions for manual labelling.

    ``n_loss`` points inside Hansen loss (spread evenly over ``years``) and ``n_noloss``
    points in forest without loss (each given a random year from ``years``).
    Points are at least ``min_dist_px`` pixels apart. Returns dicts with row, col,
    year and stratum ("hansen_loss" / "no_loss").
    """
    rng = np.random.default_rng(seed)
    taken: list[tuple[int, int]] = []

    def far_enough(r, c):
        return all((r - r0) ** 2 + (c - c0) ** 2 >= min_dist_px ** 2 for r0, c0 in taken)

    def draw(cands_r, cands_c, k):
        out = []
        order = rng.permutation(len(cands_r))
        for i in order:
            r, c = int(cands_r[i]), int(cands_c[i])
            if far_enough(r, c):
                taken.append((r, c))
                out.append((r, c))
                if len(out) == k:
                    break
        return out

    points = []
    per_year = [n_loss // len(years) + (1 if i < n_loss % len(years) else 0) for i in range(len(years))]
    for y, k in zip(years, per_year):
        rr, cc = np.nonzero(loss_any & forest & (loss_year == y))
        for r, c in draw(rr, cc, k):
            points.append(dict(row=r, col=c, year=y, stratum="hansen_loss"))
    rr, cc = np.nonzero(forest & ~loss_any)
    for r, c in draw(rr, cc, n_noloss):
        points.append(dict(row=r, col=c, year=int(rng.choice(years)), stratum="no_loss"))
    return points


# --------------------------------------------------------------------------
# Download steps
# --------------------------------------------------------------------------
def _ref(cfg: dict) -> dict:
    return cfg["reference"]


def hansen_url(cfg: dict, layer: str) -> str:
    h = _ref(cfg)["hansen"]
    return f"{h['base_url']}/{h['version']}/Hansen_{h['version']}_{layer}_{h['granule']}.tif"


def download_hansen(cfg: dict) -> dict[str, Path]:
    """Crop the Hansen layers to the AOI (native grid) and reproject them to the project grid."""
    import rasterio
    from rasterio.windows import from_bounds

    h = _ref(cfg)["hansen"]
    out_dir = project_path(h["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    aoi = load_aoi(project_path(cfg["aoi"]["path"]))
    w, s, e, n = aoi.bounds
    m = 0.05                                            # margin: the UTM grid corners stick out of the lon/lat box
    grid = project_grid(cfg)
    outputs = {}
    with http_env():
        for layer in h["layers"]:
            url = "/vsicurl/" + hansen_url(cfg, layer)
            native = out_dir / f"{layer}_aoi_4326.tif"
            with rasterio.open(url) as src:
                win = from_bounds(w - m, s - m, e + m, n + m, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win)
                prof = dict(driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
                            dtype=arr.dtype.name, crs=src.crs, nodata=None, compress="zstd",
                            transform=src.window_transform(win), tiled=True)
            with rasterio.open(native, "w", **prof) as dst:
                dst.write(arr, 1)
            resampling = "bilinear" if layer == "treecover2000" else "nearest"
            # 255 never occurs in these layers; 0 is a real value (no loss / no data in datamask)
            dst_nodata = UINT8_NODATA
            gridded = warp_to_grid(str(native), grid, resampling, dst_nodata=dst_nodata)
            outputs[layer] = write_grid_raster(out_dir / f"{layer}_10m.tif", gridded, grid,
                                               nodata=dst_nodata, descriptions=[layer])
            log.info("Hansen %s: native %s px -> grid %s (%s)", layer, arr.shape, gridded.shape, resampling)
    return outputs


def download_worldcover(cfg: dict) -> Path:
    """Mosaic the ESA WorldCover 2021 tiles covering the AOI onto the project grid."""
    wcfg = _ref(cfg)["worldcover"]
    grid = project_grid(cfg)
    mosaic = np.zeros((grid.height, grid.width), np.uint8)
    with http_env():
        for tile in wcfg["tiles"]:
            url = "/vsicurl/" + wcfg["url_template"].format(tile=tile)
            arr = warp_to_grid(url, grid, "nearest", src_nodata=0, dst_nodata=0)
            mosaic = np.where(mosaic == 0, arr, mosaic)
            log.info("WorldCover %s: %.1f %% of the grid filled", tile, 100 * (arr > 0).mean())
    return write_grid_raster(project_path(wcfg["path"]), mosaic, grid, nodata=0,
                             descriptions=["worldcover_2021_class"])


def osm_domain(cfg: dict, grid: Grid, buffer_m: float) -> np.ndarray:
    """OSM forest polygons buffered by ``buffer_m``, rasterised on the grid (bool)."""
    import geopandas as gpd
    from rasterio.features import rasterize

    gdf = gpd.read_file(project_path(cfg["aoi"]["forest_mask"])).to_crs(grid.crs)
    geoms = gdf.geometry.buffer(buffer_m) if buffer_m else gdf.geometry
    return rasterize(((g, 1) for g in geoms), out_shape=(grid.height, grid.width),
                     transform=grid.transform, fill=0, dtype="uint8").astype(bool)


def forest_sources(cfg: dict, grid: Grid) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """All candidate forest layers on the grid: (sources, OSM domain, Hansen lossyear)."""
    fm = _ref(cfg)["forest_mask"]
    hdir = project_path(_ref(cfg)["hansen"]["dir"])
    tc = read_grid_raster(hdir / "treecover2000_10m.tif")
    ly = read_grid_raster(hdir / "lossyear_10m.tif")
    wc = read_grid_raster(project_path(_ref(cfg)["worldcover"]["path"]))
    tc = np.where(tc == UINT8_NODATA, 0, tc)
    srcs = {f"hansen_tc{t}": tc >= t for t in fm["compare_thresholds"]}
    srcs["hansen"] = tc >= fm["hansen_threshold"]
    srcs["worldcover_tree"] = worldcover_forest(wc, _ref(cfg)["worldcover"]["tree_class"])
    srcs["worldcover_shrub"] = wc == 20
    dry = project_path(fm.get("s2_dry_ndvi_path", "")) if fm.get("s2_dry_ndvi_path") else None
    if dry is not None and dry.exists():
        srcs["s2_dry_ndvi"] = read_grid_raster(dry).astype(bool)
    dom = osm_domain(cfg, grid, fm["domain_buffer_m"])
    return srcs, dom, ly


def build_forest_mask(cfg: dict) -> Path:
    """Write the forest-mask candidates and the final mask chosen in config.yaml."""
    fm = _ref(cfg)["forest_mask"]
    grid = project_grid(cfg)
    first_year = int(str(cfg["dates"]["start"])[:4])
    srcs, dom, ly = forest_sources(cfg, grid)
    names = [n for n in srcs if n != "hansen"] + [f"osm_domain_{fm['domain_buffer_m']}m"]
    stack = np.stack([srcs[n] for n in names[:-1]] + [dom]).astype(np.uint8)
    write_grid_raster(project_path(fm["candidates_path"]), stack, grid, descriptions=names)
    regrown = srcs.get(fm["regrown_source"]) if fm.get("regrown_source") else None
    final = combine_forest(srcs, fm["sources"], dom, ly, first_year, regrown)
    px_ha = (cfg["grid"]["resolution"] ** 2) / 1e4
    loss_win = (ly >= first_year - 2000) & (ly <= 25)
    for n in names[:-1]:
        log.info("%-18s %8.0f ha (in domain %8.0f ha), holds %5.1f %% of Hansen loss in the window",
                 n, srcs[n].sum() * px_ha, (srcs[n] & dom).sum() * px_ha,
                 100 * (srcs[n] & dom & loss_win).sum() / max((dom & loss_win).sum(), 1))
    log.info("final forest mask %s: %.0f ha, holds %.1f %% of Hansen loss %d-2025 in the domain",
             "+".join(fm["sources"]), final.sum() * px_ha,
             100 * (final & loss_win).sum() / max((dom & loss_win).sum(), 1), first_year)
    return write_grid_raster(project_path(fm["path"]), final.astype(np.uint8), grid,
                             descriptions=["forest"])


def build_s2_dry_tree(cfg: dict) -> Path | None:
    """Sentinel-2 dry-season tree layer from the dry composite of the first year (Phase 4)."""
    from agents import detector as D

    fm = _ref(cfg)["forest_mask"]
    year = int(str(cfg["dates"]["start"])[:4])
    ndvi = D.read_composite_index(cfg, year, "dry", "NDVI")
    if ndvi is None:
        log.warning("s2dry: no dry composite for %d (run python -m agents.detector --composites)", year)
        return None
    tree = dry_tree(ndvi, fm["s2_dry_ndvi_threshold"])
    out = write_grid_raster(project_path(fm["s2_dry_ndvi_path"]), tree.astype(np.uint8), project_grid(cfg),
                            descriptions=[f"dry_ndvi_ge_{fm['s2_dry_ndvi_threshold']}"])
    log.info("s2dry: dry-season NDVI %d >= %.2f: %.0f ha", year, fm["s2_dry_ndvi_threshold"], tree.sum() / 100)
    return out


def build_loss_labels(cfg: dict) -> list[Path]:
    """One ``loss_<year>.tif`` per year of the window covered by Hansen."""
    hdir = project_path(_ref(cfg)["hansen"]["dir"])
    grid = project_grid(cfg)
    ly = read_grid_raster(hdir / "lossyear_10m.tif")
    dm = read_grid_raster(hdir / "datamask_10m.tif")
    out = []
    px_ha = (cfg["grid"]["resolution"] ** 2) / 1e4
    for y in cfg["labels"]["years"]:
        lab = loss_label(ly, dm, y)
        out.append(write_grid_raster(project_path(cfg["labels"]["dir"]) / f"loss_{y}.tif", lab, grid,
                                     nodata=UINT8_NODATA, descriptions=[f"hansen_loss_{y}"]))
        log.info("loss_%d: %.0f ha of Hansen loss in the AOI", y, (lab == 1).sum() * px_ha)
    return out


# ---------------------------- OPERA DIST ----------------------------------
def cmr_dist_granules(cfg: dict) -> list[dict]:
    """Search NASA CMR (public, no login) for DIST-ANN granules over the AOI.

    Returns the latest production of each (tile, year) with the URLs of the needed layers.
    """
    import requests

    d = _ref(cfg)["dist"]
    aoi = load_aoi(project_path(cfg["aoi"]["path"]))
    params = {"short_name": d["short_name"], "bounding_box": ",".join(f"{v:.4f}" for v in aoi.bounds),
              "page_size": 200}
    r = requests.get("https://cmr.earthdata.nasa.gov/search/granules.umm_json", params=params, timeout=60)
    r.raise_for_status()
    best: dict[tuple[str, int], dict] = {}
    for it in r.json()["items"]:
        name = it["umm"]["GranuleUR"]                       # ..._T29SQT_2024_20250110T..._30_v1
        parts = name.split("_")
        tile, year, prod = parts[3][1:], int(parts[4]), parts[5]
        if year not in d["years"]:
            continue
        urls = {}
        for u in it["umm"].get("RelatedUrls", []):
            href = u.get("URL", "")
            if u.get("Type") == "GET DATA" and href.startswith("https://") and href.endswith(".tif"):
                layer = href.rsplit(f"{name}_", 1)[-1][:-4]
                if layer in d["layers"]:
                    urls[layer] = href
        key = (tile, year)
        if len(urls) == len(d["layers"]) and (key not in best or prod > best[key]["prod"]):
            best[key] = dict(tile=tile, year=year, prod=prod, name=name, urls=urls)
    return sorted(best.values(), key=lambda g: (g["year"], g["tile"]))


def download_dist(cfg: dict) -> list[Path]:
    """Download DIST-ANN layers (Earthdata token) and mosaic them per year on the grid."""
    import os

    import requests

    d = _ref(cfg)["dist"]
    load_env()
    token = os.environ.get("EARTHDATA_TOKEN", "").strip()
    if not token:
        raise RuntimeError("EARTHDATA_TOKEN missing in .env (see README: NASA Earthdata Login).")
    raw_dir = project_path(d["dir"]) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    grid = project_grid(cfg)
    granules = cmr_dist_granules(cfg)
    log.info("CMR: %d DIST-ANN granules (tile x year) over the AOI", len(granules))
    sess = requests.Session()
    sess.headers["Authorization"] = f"Bearer {token}"
    outputs = []
    for year in d["years"]:
        sts, dts, ans = [], [], []
        for g in [g for g in granules if g["year"] == year]:
            local = {}
            for layer, url in g["urls"].items():
                p = raw_dir / url.rsplit("/", 1)[-1]
                if not p.exists():
                    with sess.get(url, timeout=300, stream=True) as r:   # redirect drops the header
                        r.raise_for_status()
                        tmp = p.with_suffix(".part")
                        with open(tmp, "wb") as f:
                            for chunk in r.iter_content(1 << 20):
                                f.write(chunk)
                        tmp.replace(p)
                local[layer] = str(p)
            sts.append(warp_to_grid(local["VEG-DIST-STATUS"], grid, "nearest", src_nodata=255, dst_nodata=255))
            dts.append(warp_to_grid(local["VEG-DIST-DATE"], grid, "nearest", src_nodata=-1, dst_nodata=-1))
            ans.append(warp_to_grid(local["VEG-ANOM-MAX"], grid, "nearest", src_nodata=255, dst_nodata=255))
        if not sts:
            log.warning("no DIST-ANN granule for %d", year)
            continue
        conf, first, anom = combine_dist(sts, dts, ans)
        stack = np.stack([conf.astype(np.int16), first, anom.astype(np.int16)])
        outputs.append(write_grid_raster(project_path(d["dir"]) / f"dist_ann_{year}_10m.tif", stack, grid,
                                         nodata=-1, descriptions=["confirmed", "first_date_days_since_2020-12-31",
                                                                  "veg_anom_max"]))
        log.info("DIST-ANN %d: %d tiles, %.0f ha confirmed disturbance", year, len(sts),
                 (conf == 1).sum() * cfg["grid"]["resolution"] ** 2 / 1e4)
    return outputs


# ---------------------------- manual points -------------------------------
def build_manual_points(cfg: dict, overwrite: bool = False) -> Path:
    """Sample the points to label by hand and save them as GeoJSON (EPSG:4326)."""
    import geopandas as gpd
    from shapely.geometry import Point

    lab = cfg["labels"]
    out = project_path(lab["manual_points"])
    if out.exists() and not overwrite:
        log.warning("%s exists (labels may be in it): not overwritten (use --overwrite-points)", out)
        return out
    grid = project_grid(cfg)
    ly = read_grid_raster(project_path(_ref(cfg)["hansen"]["dir"]) / "lossyear_10m.tif")
    forest = read_grid_raster(project_path(_ref(cfg)["forest_mask"]["path"])).astype(bool)
    years = lab["point_years"]
    loss_year = np.where(ly > 0, ly.astype(np.int16) + 2000, 0)
    loss_any = np.isin(loss_year, years)
    pts = sample_points(loss_any, loss_year, forest, lab["n_loss"], lab["n_noloss"], years, lab["seed"])
    t = grid.transform
    rows = []
    for i, p in enumerate(pts):
        x, y = t * (p["col"] + 0.5, p["row"] + 0.5)
        rows.append(dict(id=i, stratum=p["stratum"], year=p["year"], row=p["row"], col=p["col"],
                         label="", cause="", comment="", geometry=Point(x, y)))
    gdf = gpd.GeoDataFrame(rows, crs=grid.crs).to_crs("EPSG:4326")
    gdf = gdf.sample(frac=1, random_state=lab["seed"]).reset_index(drop=True)   # blind order
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out, driver="GeoJSON")
    log.info("%d points (%d loss, %d no loss) -> %s", len(gdf), (gdf.stratum == "hansen_loss").sum(),
             (gdf.stratum == "no_loss").sum(), out)
    return out


STEPS = ("hansen", "worldcover", "s2dry", "mask", "labels", "dist", "points")


def build_reference(steps: list[str] | None = None, config_path: str | Path | None = None,
                    overwrite_points: bool = False) -> None:
    """Run the requested reference steps in order (all by default)."""
    cfg = load_config(config_path)
    steps = list(steps or STEPS)
    if "hansen" in steps:
        download_hansen(cfg)
    if "worldcover" in steps:
        download_worldcover(cfg)
    if "s2dry" in steps:
        build_s2_dry_tree(cfg)
    if "mask" in steps:
        build_forest_mask(cfg)
    if "labels" in steps:
        build_loss_labels(cfg)
    if "dist" in steps:
        download_dist(cfg)
    if "points" in steps:
        build_manual_points(cfg, overwrite_points)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Reference data (Hansen, WorldCover, DIST, labels)")
    p.add_argument("--steps", default=",".join(STEPS), help=f"comma list among {','.join(STEPS)}")
    p.add_argument("--config", default=None)
    p.add_argument("--overwrite-points", action="store_true")
    a = p.parse_args(argv)
    build_reference([s.strip() for s in a.steps.split(",") if s.strip()], a.config, a.overwrite_points)


if __name__ == "__main__":
    main()
