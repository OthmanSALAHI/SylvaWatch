"""Détecteur-Changement agent — explainable baseline (Phase 4).

Input (shared storage)
    ``data/index.csv`` + ``data/raw/S2L2A_<date>.tif`` (collector), ``data/reference/forest_mask.tif``.
Output (shared storage)
    - ``data/composites/<year>/composite_<window>.tif``: seasonal median composite, bands
      B02 B03 B04 B08 B11 B12 (reflectance x 10000), NDVI NBR NDMI (x 10000), NOBS (valid images)
    - ``data/detections/scores/<method>_<window>_<year>.tif``: per-pixel change score
      (``diff``: dNDVI x 10000; ``zscore``: combined z x 1000), used by the evaluator
    - ``data/detections/detections.gpkg``: layer ``detections`` (composite methods) and layer
      ``early`` (single-image early-detection mode), polygons in EPSG:32629 with
      id, year, method, window, area_ha, mean_dNDVI, mean_dNBR, lon, lat, status...

Methods (always the **same season** in different years, never consecutive images):
    ``diff``   dNDVI = NDVI(N-1) - NDVI(N) > threshold, inside the forest mask.
    ``zscore`` z = (x_N - mean(x_baseline)) / max(std(x_baseline), min_std) for NDVI and NBR,
               baseline = all previous years of the window; flag when z < -threshold
               (``combine: both`` = both indices must be anomalous).
Clean-up: morphological opening (3x3), removal of patches < 0.5 ha (50 px), polygons.

Early-detection mode (``early_detect``): every new single image of the season is compared to
the same-season baseline (mean of the previous years' composites). A pixel becomes a
*candidate* on its first flag and is *confirmed* if flagged again on a later image within
``confirm_days`` (30). First and confirmation dates are recorded.

CLI::

    python -m agents.detector --composites --years 2021 2022 2023 2024 2025
    python -m agents.detector --year 2024 --method diff
    python -m agents.detector --year 2024 --method zscore --window dry
    python -m agents.detector --early --start 2024-04-01 --end 2024-06-30
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np

from agents.collector import NODATA, Grid, domain_mask, load_index
from agents.common import get_logger, load_config, project_path

log = get_logger("detector")

REFL_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
INDICES = ("NDVI", "NBR", "NDMI")
COMPOSITE_BANDS = list(REFL_BANDS) + list(INDICES) + ["NOBS"]
SCALE = 10000.0                     # reflectance and indices are stored x 10000
Z_SCALE = 1000.0                    # z-scores stored x 1000 in score rasters
METHODS = ("diff", "zscore", "multi", "rf", "embed")
# score raster scale per method (int16 storage): dNDVI, z, normalised drops, probability, cosine distance
SCORE_SCALE = {"diff": SCALE, "zscore": Z_SCALE, "multi": Z_SCALE, "rf": SCALE, "embed": SCALE}
EPOCH = date(2020, 12, 31)          # day numbers (same epoch as OPERA DIST)


# --------------------------------------------------------------------------
# Spectral indices and composites (pure, tested)
# --------------------------------------------------------------------------
def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b) as float32; NaN where an input is NaN or a + b == 0."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / (a + b)
    out[~np.isfinite(out)] = np.nan
    return out


def compute_indices(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """NDVI (B08, B04), NBR (B08, B12) and NDMI (B08, B11) from reflectance arrays (NaN = no data)."""
    return {
        "NDVI": normalized_difference(b["B08"], b["B04"]),
        "NBR": normalized_difference(b["B08"], b["B12"]),
        "NDMI": normalized_difference(b["B08"], b["B11"]),
    }


def to_float(arr: np.ndarray, scale: float = SCALE) -> np.ndarray:
    """Stored int16 (nodata = NODATA) -> float32 / scale with NaN."""
    out = arr.astype(np.float32) / scale
    out[arr == NODATA] = np.nan
    return out


def to_int16(arr: np.ndarray, scale: float = SCALE) -> np.ndarray:
    """float (NaN = no data) -> int16 x scale with NODATA."""
    out = np.where(np.isnan(arr), NODATA, np.clip(np.round(arr * scale), -32767, 32767))
    return out.astype(np.int16)


def median_composite(stack: np.ndarray, min_obs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel median of valid observations.

    ``stack``: (n_images, ...) int16 with NODATA. Returns (median as int16 with NODATA where
    fewer than ``min_obs`` valid images, number of valid images as uint8).
    """
    f = stack.astype(np.float32)
    f[stack == NODATA] = np.nan
    nobs = np.sum(~np.isnan(f), axis=0)
    # fast NaN-median: sort puts NaN last, then average the two middle valid values
    s = np.sort(f, axis=0)
    n = np.maximum(nobs, 1)
    lo = np.take_along_axis(s, ((n - 1) // 2)[None], axis=0)[0]
    hi = np.take_along_axis(s, (n // 2)[None], axis=0)[0]
    med = (lo + hi) / 2
    med[nobs < max(min_obs, 1)] = np.nan
    nobs = nobs.astype(np.uint8)
    out = np.where(np.isnan(med), NODATA, np.round(med)).astype(np.int16)
    return out, nobs


# --------------------------------------------------------------------------
# Change scores (pure, tested)
# --------------------------------------------------------------------------
def diff_score(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Index drop prev - cur (positive = loss of vegetation); NaN if either is missing."""
    return (prev - cur).astype(np.float32)


def zscore(baseline: np.ndarray, cur: np.ndarray, min_years: int = 2, min_std: float = 0.03) -> np.ndarray:
    """z = (cur - mean) / max(std, min_std) against a (k, H, W) baseline of previous years.

    The sample std (ddof=1) is floored by ``min_std`` so that a very stable baseline (or a
    baseline of only 2 years) does not produce huge z values. NaN where fewer than
    ``min_years`` valid baseline years or ``cur`` is missing.
    """
    import warnings

    n = np.sum(~np.isnan(baseline), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(baseline, axis=0)
        std = np.nanstd(baseline, axis=0, ddof=1) if baseline.shape[0] > 1 else np.zeros_like(mean)
    std = np.where(np.isnan(std), 0, std)
    z = (cur - mean) / np.maximum(std, min_std)
    z[(n < min_years) | np.isnan(cur)] = np.nan
    return z.astype(np.float32)


def combine_z(zs: list[np.ndarray], mode: str = "both") -> np.ndarray:
    """Combine the z-scores of several indices into one (more negative = stronger loss).

    ``both``: max of the z (all indices must be below -t to be flagged);
    ``either``: min of the z; ``mean``: mean of the z.
    """
    import warnings

    s = np.stack(zs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if mode == "both":
            out = np.max(s, axis=0)              # NaN propagates: all indices needed
        elif mode == "either":
            out = np.nanmin(s, axis=0)
        elif mode == "mean":
            out = np.nanmean(s, axis=0)
        else:
            raise ValueError(f"unknown combine mode {mode!r}")
    return out.astype(np.float32)


def clean_mask(mask: np.ndarray, opening_radius: int = 1, min_pixels: int = 50) -> np.ndarray:
    """Morphological opening (square of side 2r+1) then removal of 8-connected patches < min_pixels."""
    from scipy import ndimage

    m = mask.astype(bool)
    if opening_radius > 0:
        st = np.ones((2 * opening_radius + 1,) * 2, bool)
        m = ndimage.binary_opening(m, structure=st)
    lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[lab]


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected labels of a bool mask."""
    from scipy import ndimage

    return ndimage.label(mask, structure=np.ones((3, 3), bool))


def component_means(values: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """NaN-aware mean of ``values`` for labels 1..n (array of length n)."""
    v = values.ravel()
    lab = labels.ravel()
    ok = (lab > 0) & np.isfinite(v)
    s = np.bincount(lab[ok], weights=v[ok], minlength=n + 1)
    c = np.bincount(lab[ok], minlength=n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = s / c
    return m[1:]


def polygonize(mask: np.ndarray, transform, crs: str, stats: dict[str, np.ndarray] | None = None,
               res: float = 10.0):
    """Polygons of the 8-connected components of ``mask`` with area and mean statistics.

    Returns a GeoDataFrame (CRS ``crs``) with ``area_ha``, ``n_px``, one ``mean_<name>`` column per
    entry of ``stats`` and ``lon``/``lat`` of the centroid (EPSG:4326).
    """
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    labels, n = label_components(mask)
    if n == 0:
        cols = ["area_ha", "n_px"] + [f"mean_{k}" for k in (stats or {})] + ["lon", "lat"]
        return gpd.GeoDataFrame({c: [] for c in cols}, geometry=[], crs=crs)
    geoms: dict[int, list] = {}
    for geom, val in shapes(labels.astype(np.int32), mask=labels > 0, connectivity=8, transform=transform):
        geoms.setdefault(int(val), []).append(shape(geom))
    ids = np.arange(1, n + 1)
    n_px = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    data = {"comp": ids, "n_px": n_px, "area_ha": n_px * res * res / 1e4}
    for k, arr in (stats or {}).items():
        data[f"mean_{k}"] = component_means(arr, labels, n)
    gdf = gpd.GeoDataFrame(data, geometry=[unary_union(geoms[i]) for i in ids], crs=crs)
    cent = gdf.geometry.centroid.to_crs("EPSG:4326")
    gdf["lon"], gdf["lat"] = cent.x.round(6), cent.y.round(6)
    return gdf


def update_alert_state(first: np.ndarray, confirmed: np.ndarray, flags: np.ndarray, day: int,
                       confirm_days: int = 30) -> None:
    """Early-detection state machine (in place), one call per new image (``day`` increasing).

    ``first``: day of the first flag of the current candidate (0 = none);
    ``confirmed``: day of confirmation (0 = not confirmed).
    - a pending candidate (first > 0, not confirmed) older than ``confirm_days`` expires;
    - a pending candidate flagged again within ``confirm_days`` is confirmed (``confirmed = day``);
    - a pixel without candidate that is flagged starts a new candidate (``first = day``).
    Confirmed pixels keep their dates.
    """
    pending = (first > 0) & (confirmed == 0)
    expired = pending & (day - first > confirm_days)
    first[expired] = 0
    pending &= ~expired
    conf_now = pending & flags & (day > first)
    confirmed[conf_now] = day
    new = flags & (first == 0)
    first[new] = day


def day_number(d: str | date) -> int:
    """Date -> days since 2020-12-31 (same convention as OPERA DIST)."""
    if isinstance(d, str):
        d = date.fromisoformat(d)
    return (d - EPOCH).days


def from_day_number(n: int) -> date:
    from datetime import timedelta

    return EPOCH + timedelta(days=int(n))


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------
def composite_path(cfg: dict, year: int, window: str) -> Path:
    return project_path(cfg["composites"]["dir"]) / str(year) / f"composite_{window}.tif"


def window_dates(cfg: dict, year: int, window: str) -> list[tuple[str, Path]]:
    """(date, COG path) of the collected images of ``year`` inside the seasonal ``window``."""
    w0, w1 = cfg["composites"]["windows"][window]
    idx = load_index(project_path(cfg["storage"]["index"]))
    ok = idx[(idx["status"] == "ok") & (idx["date"] >= f"{year}-{w0}") & (idx["date"] <= f"{year}-{w1}")]
    return [(d, project_path(p)) for d, p in zip(ok["date"], ok["path"])]


def read_band(path: Path, name: str, window=None) -> np.ndarray:
    """Read one named band (by description) of a raster."""
    import rasterio

    with rasterio.open(path) as src:
        return src.read(list(src.descriptions).index(name) + 1, window=window)


def read_composite_index(cfg: dict, year: int, window: str, name: str) -> np.ndarray | None:
    """Index of a composite as float (NaN = no data), or None if the composite is missing."""
    p = composite_path(cfg, year, window)
    if not p.exists():
        return None
    return to_float(read_band(p, name))


def grid_from_raster(path: Path) -> Grid:
    import rasterio

    with rasterio.open(path) as s:
        return Grid(crs=s.crs.to_string(), transform=s.transform, width=s.width, height=s.height)


def is_new_drop(gdf, cfg: dict) -> np.ndarray:
    """True for polygons with a real drop since year N-1 (mean dNDVI or dNBR >= ``new_drop_min``).

    The random forest (trained on Hansen loss of N-1 or N) also flags land that was already bare in the N-1
    composite; those polygons are not new events: they keep their row but get no cause and no alert.
    Missing statistics count as a drop.
    """
    g = cfg["detection"].get("new_drop_min")
    if g is None or not len(gdf):
        return np.ones(len(gdf), bool)
    cols = [c for c in ("mean_dNDVI", "mean_dNBR") if c in gdf]
    if not cols:
        return np.ones(len(gdf), bool)
    v = np.column_stack([gdf[c].astype(float).to_numpy() for c in cols])
    return np.isnan(v).all(1) | (np.nan_to_num(v, nan=-np.inf) >= g).any(1)


def forest_mask(cfg: dict) -> np.ndarray:
    import rasterio

    with rasterio.open(project_path(cfg["reference"]["forest_mask"]["path"])) as s:
        return s.read(1).astype(bool)


def write_raster(path: Path, arr: np.ndarray, grid: Grid, nodata, names: list[str]) -> Path:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    a = arr[None] if arr.ndim == 2 else arr
    with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height, count=a.shape[0],
                       dtype=a.dtype.name, crs=grid.crs, transform=grid.transform, nodata=nodata,
                       tiled=True, blockxsize=512, blockysize=512, compress="zstd", predictor=2) as dst:
        dst.write(a)
        dst.descriptions = tuple(names)
    return path


# --------------------------------------------------------------------------
# Composites
# --------------------------------------------------------------------------
def build_composite(year: int, window: str, config_path=None, cfg: dict | None = None,
                    block_rows: int = 256) -> Path | None:
    """Median composite of all collected images of ``year`` in the seasonal ``window``.

    Processed by blocks of rows to keep memory low. Indices are computed from the median
    reflectances. Returns the composite path (None if no image).
    """
    import rasterio
    from rasterio.windows import Window

    cfg = cfg or load_config(config_path)
    dates = window_dates(cfg, year, window)
    if not dates:
        log.warning("composite %s %d: no image in the index", window, year)
        return None
    grid = grid_from_raster(dates[0][1])
    out = composite_path(cfg, year, window)
    out.parent.mkdir(parents=True, exist_ok=True)
    min_obs = cfg["composites"]["min_obs"]
    srcs = [rasterio.open(p) for _, p in dates]
    try:
        band_idx = [[list(s.descriptions).index(b) + 1 for b in REFL_BANDS] for s in srcs]
        st = cfg["storage"]
        dom = domain_mask(grid, project_path(cfg["aoi"]["forest_mask"]), st.get("keep_buffer_m", 1000))
        zerr = st.get("cog_max_z_error", 0)
        comp = dict(compress="LERC_ZSTD", max_z_error=zerr) if zerr else dict(compress="zstd", predictor=2)
        prof = dict(driver="GTiff", width=grid.width, height=grid.height, count=len(COMPOSITE_BANDS),
                    dtype="int16", crs=grid.crs, transform=grid.transform, nodata=NODATA, tiled=True,
                    blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", **comp)
        with rasterio.open(out, "w", **prof) as dst:
            for r0 in range(0, grid.height, block_rows):
                h = min(block_rows, grid.height - r0)
                win = Window(0, r0, grid.width, h)
                stack = np.stack([s.read(bi, window=win) for s, bi in zip(srcs, band_idx)])  # (n, 6, h, w)
                if dom is not None:                       # pixels far from the forest are not stored
                    stack[:, :, ~dom[r0:r0 + h]] = NODATA
                med, nobs = median_composite(stack, min_obs)
                refl = {b: to_float(med[i]) for i, b in enumerate(REFL_BANDS)}
                idx = compute_indices(refl)
                for i in range(len(REFL_BANDS)):
                    dst.write(med[i], i + 1, window=win)
                for j, name in enumerate(INDICES):
                    dst.write(to_int16(idx[name]), len(REFL_BANDS) + j + 1, window=win)
                dst.write(nobs.min(axis=0).astype(np.int16), len(COMPOSITE_BANDS), window=win)
            dst.descriptions = tuple(COMPOSITE_BANDS)
            dst.update_tags(year=str(year), window=window, dates=",".join(d for d, _ in dates))
    finally:
        for s in srcs:
            s.close()
    log.info("composite %s %d: %d images (%s) -> %s", window, year, len(dates),
             ", ".join(d for d, _ in dates), out)
    return out


# --------------------------------------------------------------------------
# Composite-based detection
# --------------------------------------------------------------------------
def change_score(cfg: dict, year: int, method: str, window: str,
                 forest: np.ndarray | None = None) -> tuple[np.ndarray | None, dict]:
    """Per-pixel score where **larger = stronger loss**.

    diff: dNDVI; zscore: -z; multi: k-th largest drought-corrected normalised drop (agents.improved);
    rf: P(loss) of the random forest (agents.rf); embed: cosine distance of pretrained embeddings
    (agents.embedding). Also returns the dNDVI / dNBR arrays (year-1 -> year) used for polygon statistics.
    """
    prev = {k: read_composite_index(cfg, year - 1, window, k) for k in ("NDVI", "NBR")}
    cur = {k: read_composite_index(cfg, year, window, k) for k in ("NDVI", "NBR")}
    extra = {}
    if prev["NDVI"] is not None and cur["NDVI"] is not None:
        extra = {"dNDVI": diff_score(prev["NDVI"], cur["NDVI"]), "dNBR": diff_score(prev["NBR"], cur["NBR"])}
    if method == "diff":
        if not extra:
            return None, extra
        name = cfg["detection"]["diff"]["index"]
        return (extra["dNDVI"] if name == "NDVI" else extra["dNBR"]), extra
    if method == "zscore":
        zc = cfg["detection"]["zscore"]
        base_years = [y for y in cfg["composites"]["years"] if y < year and composite_path(cfg, y, window).exists()]
        if len(base_years) < zc["min_baseline_years"] or cur["NDVI"] is None:
            return None, extra
        zs = []
        for name in zc["indices"]:
            base = np.stack([read_composite_index(cfg, y, window, name) for y in base_years])
            zs.append(zscore(base, read_composite_index(cfg, year, window, name),
                             zc["min_baseline_years"], zc["min_std"]))
            del base
        z = combine_z(zs, zc["combine"])
        extra["z"] = z
        return -z, extra
    if method in ("multi", "rf", "embed"):
        if not extra:
            return None, extra
        forest = forest if forest is not None else forest_mask(cfg)
        if method == "multi":
            from agents.improved import multi_change_score

            return multi_change_score(cfg, year, window, forest), extra
        if method == "rf":
            from agents.rf import rf_change_score

            return rf_change_score(cfg, year, window, forest), extra
        from agents.embedding import embed_change_score

        return embed_change_score(cfg, year, window, forest), extra
    raise ValueError(f"unknown method {method!r}")


def score_path(cfg: dict, method: str, window: str, year: int) -> Path:
    return project_path(cfg["detection"]["dir"]) / "scores" / f"{method}_{window}_{year}.tif"


def flags_from_score(score: np.ndarray, threshold: float, forest: np.ndarray, cfg: dict) -> np.ndarray:
    """Threshold + forest mask + clean-up (opening, min area)."""
    det = cfg["detection"]
    min_px = int(round(det["min_area_ha"] * 1e4 / cfg["grid"]["resolution"] ** 2))
    flag = (score > threshold) & forest & np.isfinite(score)
    return clean_mask(flag, det["opening_radius_px"], min_px)


def save_detections(gdf, cfg: dict, layer: str, key_cols: dict) -> Path:
    """Replace the rows of ``layer`` that match ``key_cols`` by ``gdf`` in the GeoPackage."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    path = project_path(cfg["detection"]["gpkg"])
    path.parent.mkdir(parents=True, exist_ok=True)
    old = None
    if path.exists() and layer in [l[0] for l in pyogrio.list_layers(path)]:
        old = gpd.read_file(path, layer=layer)
        same = np.ones(len(old), bool)                       # rows of the same run (all keys equal)
        for k, v in key_cols.items():
            same &= old[k].astype(str).values == str(v)
        old = old[~same]
    out = gdf if old is None or old.empty else pd.concat([old, gdf.to_crs(old.crs)], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=gdf.crs)
    out.to_file(path, layer=layer, driver="GPKG")
    return path


def detect(year: int, method: str = "diff", window: str | None = None, threshold: float | None = None,
           config_path=None, cfg: dict | None = None, save: bool = True):
    """Detect forest loss for ``year`` (same-season composites) and store the polygons.

    Returns the GeoDataFrame of detections (status = "candidate").
    """
    cfg = cfg or load_config(config_path)
    window = window or cfg["composites"]["default_window"]
    det = cfg["detection"]
    thr = threshold if threshold is not None else det[method]["threshold"]
    forest = forest_mask(cfg)
    score, extra = change_score(cfg, year, method, window, forest)
    if score is None:
        raise RuntimeError(f"{method} {window} {year}: composites missing (need year {year - 1}"
                           f"{' and enough baseline years' if method == 'zscore' else ''})")
    cpath = composite_path(cfg, year, window)
    grid = grid_from_raster(cpath)
    scale = SCORE_SCALE[method]
    if save:
        write_raster(score_path(cfg, method, window, year), to_int16(score, scale), grid, NODATA,
                     [f"{method}_score_x{int(scale)}"])
    flags = flags_from_score(score, thr, forest, cfg)
    stats = {k: v for k, v in extra.items() if k in ("dNDVI", "dNBR", "z")}
    stats["score"] = score                     # mean detector score per polygon (alert confidence)
    gdf = polygonize(flags, grid.transform, grid.crs, stats, cfg["grid"]["resolution"])
    gdf.insert(0, "id", [f"{method[0].upper()}{window[0].upper()}{year}-{i + 1:05d}" for i in range(len(gdf))])
    gdf["year"], gdf["method"], gdf["window"] = year, method, window
    gdf["threshold"] = float(thr)
    gdf["status"] = "candidate"
    gdf = gdf.drop(columns=["comp"], errors="ignore")
    for c in ("mean_dNDVI", "mean_dNBR", "mean_z", "mean_score", "area_ha"):
        if c in gdf:
            gdf[c] = gdf[c].astype(float).round(4)
    if save:
        save_detections(gdf, cfg, "detections", {"year": year, "method": method, "window": window})
    log.info("%s %s %d (thr %.2f): %d polygons, %.0f ha", method, window, year, thr, len(gdf),
             gdf["area_ha"].sum() if len(gdf) else 0)
    return gdf


# --------------------------------------------------------------------------
# Early-detection mode (single images)
# --------------------------------------------------------------------------
def image_ndvi(path: Path) -> np.ndarray:
    """NDVI of a single collected image (cloud-masked by the collector)."""
    return normalized_difference(to_float(read_band(path, "B08")), to_float(read_band(path, "B04")))


def early_detect(start: str, end: str, config_path=None, cfg: dict | None = None,
                 threshold: float | None = None, confirm_days: int | None = None, save: bool = True):
    """Run the early-detection mode on every collected image between ``start`` and ``end``.

    Each image is compared with the mean NDVI of the composites of the previous years for the
    **same seasonal window** as the image date (``early.window``: one window name, or ``all`` =
    every configured window, each image using the window that contains its date). Candidates are
    confirmed when flagged again within ``confirm_days``. Returns the GeoDataFrame of alerts
    (layer ``early``, one run per period + confirm_days).
    """
    cfg = cfg or load_config(config_path)
    ec = cfg["detection"]["early"]
    window = ec["window"]
    wins = cfg["composites"]["windows"]
    names = list(wins) if window == "all" else [window]
    thr = ec["threshold"] if threshold is None else threshold
    cdays = ec["confirm_days"] if confirm_days is None else confirm_days

    def win_of(d: str) -> str | None:
        return next((w for w in names if wins[w][0] <= d[5:] <= wins[w][1]), None)

    idx = load_index(project_path(cfg["storage"]["index"]))
    ok = idx[(idx["status"] == "ok") & (idx["date"] >= start) & (idx["date"] <= end)]
    ok = ok[[win_of(d) is not None for d in ok["date"]]].sort_values("date")
    if ok.empty:
        raise RuntimeError(f"no image between {start} and {end} in the {window} window(s)")
    forest = forest_mask(cfg)
    min_px = int(round(cfg["detection"]["min_area_ha"] * 1e4 / cfg["grid"]["resolution"] ** 2))
    first = np.zeros(forest.shape, np.int32)
    confirmed = np.zeros(forest.shape, np.int32)
    last_drop = np.full(forest.shape, np.nan, np.float32)
    baselines: dict[tuple[int, str], np.ndarray] = {}
    grid = None
    used = []
    for d, p in zip(ok["date"], ok["path"]):
        year, w = int(d[:4]), win_of(d)
        if (year, w) not in baselines:
            yrs = [y for y in cfg["composites"]["years"] if y < year and composite_path(cfg, y, w).exists()]
            if len(yrs) < ec["min_baseline_years"]:
                log.warning("%s: no %s baseline before %d, skipped", d, w, year)
                continue
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                baselines[(year, w)] = np.nanmean(np.stack([read_composite_index(cfg, y, w, "NDVI") for y in yrs]), 0)
        path = project_path(p)
        grid = grid or grid_from_raster(path)
        drop = baselines[(year, w)] - image_ndvi(path)
        flags = clean_mask((drop > thr) & forest & np.isfinite(drop), cfg["detection"]["opening_radius_px"], min_px)
        update_alert_state(first, confirmed, flags, day_number(d), cdays)
        last_drop = np.where(flags, drop, last_drop)
        used.append(d)
        log.info("early %s: %.0f ha flagged, %.0f ha confirmed so far", d, flags.sum() / 100, (confirmed > 0).sum() / 100)
    if grid is None:
        raise RuntimeError("no image could be processed (baseline composites missing?)")
    alert = first > 0
    gdf = polygonize(alert, grid.transform, grid.crs, {"dNDVI": last_drop}, cfg["grid"]["resolution"])
    labels, n = label_components(alert)
    if n:
        f = np.where(alert, first, np.iinfo(np.int32).max)
        from scipy import ndimage

        fmin = ndimage.minimum(f, labels, np.arange(1, n + 1))
        cmask = np.where(confirmed > 0, confirmed, np.iinfo(np.int32).max)
        cmin = ndimage.minimum(cmask, labels, np.arange(1, n + 1))
        cfrac = component_means((confirmed > 0).astype(np.float32), labels, n)
        gdf["first_date"] = [from_day_number(v).isoformat() for v in fmin]
        gdf["confirmed_date"] = [from_day_number(v).isoformat() if v < np.iinfo(np.int32).max else "" for v in cmin]
        gdf["confirmed_frac"] = np.round(cfrac, 3)
        gdf["status"] = np.where(cfrac >= 0.5, "confirmed", "candidate")
    gdf.insert(0, "id", [f"EA{start[:4]}-{i + 1:05d}" for i in range(len(gdf))])
    gdf["year"] = int(start[:4])
    gdf["method"], gdf["window"], gdf["threshold"] = "early", window, float(thr)
    gdf["period"] = f"{start}/{end}"
    gdf["confirm_days"] = int(cdays)
    gdf["images"] = ",".join(used)
    gdf = gdf.drop(columns=["comp"], errors="ignore")
    if save and len(gdf):
        save_detections(gdf, cfg, "early", {"period": f"{start}/{end}", "confirm_days": int(cdays)})
    log.info("early %s..%s (%d images %s): %d alerts, %d confirmed", start, end, len(used), used, len(gdf),
             int((gdf["status"] == "confirmed").sum()) if len(gdf) else 0)
    return gdf


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Détecteur-Changement (baseline)")
    p.add_argument("--year", type=int, help="target year N (compared with N-1 / previous years)")
    p.add_argument("--method", choices=list(METHODS), default="diff")
    p.add_argument("--window", default=None, help="seasonal window (default from config)")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--composites", action="store_true", help="build the seasonal composites")
    p.add_argument("--years", type=int, nargs="*", default=None, help="years for --composites")
    p.add_argument("--early", action="store_true", help="early-detection mode on single images")
    p.add_argument("--start"), p.add_argument("--end")
    p.add_argument("--confirm-days", type=int, default=None, help="early mode: confirmation delay (days)")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.composites:
        for y in a.years or cfg["composites"]["years"]:
            for w in ([a.window] if a.window else cfg["composites"]["windows"]):
                build_composite(y, w, cfg=cfg)
    elif a.early:
        if not (a.start and a.end):
            p.error("--early needs --start and --end")
        early_detect(a.start, a.end, cfg=cfg, threshold=a.threshold, confirm_days=a.confirm_days)
    else:
        if a.year is None:
            p.error("--year is required")
        detect(a.year, a.method, a.window, a.threshold, cfg=cfg)


if __name__ == "__main__":
    main()
