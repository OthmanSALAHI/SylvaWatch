"""Per-polygon features for the cause classifier (Phase 6).

For every detection polygon (``data/detections/detections.gpkg``, layer ``detections``) of a year N and
window w, computed on the project grid with zonal statistics (one rasterisation, ``np.bincount``):

Spectral (composites N-1 = before, N = after, same window)
    dNDVI, dNBR, dNDMI (before - after); post-event NDVI, NBR, NDBI, BSI (bare-soil index).
    NDBI = (B11 - B08) / (B11 + B08); BSI = ((B11 + B04) - (B08 + B02)) / ((B11 + B04) + (B08 + B02)).
Shape
    area_ha, compactness = 4 pi A / P^2 (1 = disc), rectangularity = A / area of the minimum rotated
    rectangle (1 = rectangle), elongation = long / short side of that rectangle.
Context
    plantation_frac (approximate plantation mask), dist_built_m (OSM buildings / built land use or
    WorldCover built-up), dist_crop_m (OSM farm land use or WorldCover cropland), dist_road_m (OSM roads),
    wc_crop_frac / wc_built_frac inside the polygon, burnt_effis (EFFIS burnt area within ``fire_radius_m``
    and the event window +- ``fire_days``), effis_overlap (share of the polygon inside it), admin names.
Trajectory 3-12 months after the event
    ndvi_dry_after (dry composite of N, ~3 months after a spring detection), ndvi_next (same window, N+1,
    ~12 months), regrowth = share of the NDVI drop recovered at N+1, seasonal_amp = spring - dry NDVI of
    the first year after the event (large for crops), bare_after (NDVI stays low and BSI high).
Missing later composites give NaN (the rules then rely on the other evidence and lower the confidence).

Output: ``data/detections/features.csv`` (CSV: pyarrow, needed for Parquet, is not installed).

CLI::

    python -m agents.features --year 2024
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from agents import detector as D
from agents.common import get_logger, load_config, project_path

log = get_logger("features")


# ----------------------------------------------------------------- pure helpers
def zonal_mean(values: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """NaN-aware mean of ``values`` per label 1..n."""
    return D.component_means(values, labels, n)


def zonal_min(values: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    from scipy import ndimage

    v = np.where(np.isfinite(values), values, np.inf)
    out = np.asarray(ndimage.minimum(v, labels, np.arange(1, n + 1)), float)
    out[~np.isfinite(out)] = np.nan
    return out


def shape_metrics(geom) -> dict[str, float]:
    """Compactness, rectangularity and elongation of a polygon (projected CRS, metres)."""
    a, p = geom.area, geom.length
    rect = geom.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    s1 = np.hypot(xs[1] - xs[0], ys[1] - ys[0])
    s2 = np.hypot(xs[2] - xs[1], ys[2] - ys[1])
    long_, short = max(s1, s2), max(min(s1, s2), 1e-6)
    return {"compactness": 4 * np.pi * a / p ** 2 if p else 0.0,
            "rectangularity": a / rect.area if rect.area else 0.0,
            "elongation": long_ / short}


def ndbi(b: dict) -> np.ndarray:
    return D.normalized_difference(b["B11"], b["B08"])


def bsi(b: dict) -> np.ndarray:
    num = (b["B11"] + b["B04"]) - (b["B08"] + b["B02"])
    den = (b["B11"] + b["B04"]) + (b["B08"] + b["B02"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (num / den).astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def regrowth_share(before: np.ndarray, after: np.ndarray, later: np.ndarray) -> np.ndarray:
    """Share of the NDVI drop recovered later: (later - after) / (before - after); NaN if no drop."""
    drop = before - after
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (later - after) / drop
    r[~(drop > 0.02)] = np.nan
    return r


def event_window(cfg: dict, year: int, window: str) -> tuple[date, date]:
    """Period in which a loss detected by the (year-1 -> year) comparison of ``window`` happened:
    from the end of the year-1 window to the last image of the year composite."""
    w = cfg["composites"]["windows"][window]
    start = date.fromisoformat(f"{year - 1}-{w[1]}")
    end = date.fromisoformat(f"{year}-{w[1]}")
    p = D.composite_path(cfg, year, window)
    if p.exists():
        import rasterio

        with rasterio.open(p) as s:
            dates = s.tags().get("dates", "")
        if dates:
            end = date.fromisoformat(max(dates.split(",")))
    return start, end


# ------------------------------------------------------------------ data access
def read_bands(cfg: dict, year: int, window: str) -> dict[str, np.ndarray] | None:
    p = D.composite_path(cfg, year, window)
    if not p.exists():
        return None
    out = {b: D.to_float(D.read_band(p, b)) for b in D.REFL_BANDS}
    for i in D.INDICES:
        out[i] = D.to_float(D.read_band(p, i))
    return out


def built_patches(built: np.ndarray, uc: dict) -> np.ndarray:
    """WorldCover built-up pixels that form real settlements: a 3x3 opening removes roads and tracks
    1-2 pixels wide (WorldCover maps many forest roads as built-up), then patches < ``built_min_ha``."""
    from scipy import ndimage

    m = ndimage.binary_opening(built, structure=np.ones((3, 3), bool))
    lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
    if n == 0:
        return m
    size = np.bincount(lab.ravel())
    keep = size >= uc.get("built_min_ha", 1.0) * 100
    keep[0] = False
    return keep[lab]


def distance_raster(mask: np.ndarray, res: float) -> np.ndarray:
    """Distance (m) of every pixel to the nearest True pixel of ``mask`` (inf if none)."""
    from scipy import ndimage

    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return (ndimage.distance_transform_edt(~mask) * res).astype(np.float32)


def vector_distance(gdf, path: Path, exclude_landuse: list[str] | None = None) -> np.ndarray:
    """Distance (m) from each polygon to the nearest feature of a vector file (inf if missing/empty).

    ``exclude_landuse``: features whose ``landuse`` is in this list are ignored (e.g. military areas)."""
    import geopandas as gpd

    if not path.exists():
        return np.full(len(gdf), np.inf)
    other = gpd.read_file(path)
    if exclude_landuse and "landuse" in other.columns:
        other = other[~other["landuse"].isin(exclude_landuse)]
    if other.empty:
        return np.full(len(gdf), np.inf)
    other = other.to_crs(gdf.crs)[["geometry"]]
    j = gpd.sjoin_nearest(gdf[["geometry"]].reset_index(names="_i"), other, distance_col="_d", how="left")
    return j.groupby("_i")["_d"].min().reindex(range(len(gdf))).to_numpy(float)


def fire_evidence(gdf, cfg: dict, start: date, end: date, overlap: bool = False) -> np.ndarray:
    """1 if an EFFIS burnt area within ``fire_radius_m`` started within the event window +- fire_days.

    With ``overlap=True``: the share (0..1) of each polygon inside such a burnt area instead.
    """
    import geopandas as gpd
    import pandas as pd

    fc = cfg["cause"]["fire"]
    p = project_path(cfg["context"]["dir"]) / "effis_burnt.gpkg"
    out = np.zeros(len(gdf), float if overlap else np.uint8)
    if not p.exists():
        return out
    eff = gpd.read_file(p)
    if eff.empty:
        return out
    col = next((c for c in eff.columns if c.lower() in ("firedate", "initialdate", "date")), None)
    if col is not None:
        d = pd.to_datetime(eff[col], errors="coerce").dt.date
        lo, hi = start - timedelta(days=fc["fire_days"]), end + timedelta(days=fc["fire_days"])
        eff = eff[(d >= lo) & (d <= hi)]
    if eff.empty:
        return out
    eff = eff.to_crs(gdf.crs)
    if overlap:
        burnt = eff.geometry.union_all()
        geoms = gdf.geometry.reset_index(drop=True)
        return np.array([g.intersection(burnt).area / g.area if g.area > 0 else 0.0 for g in geoms])
    buf = gdf.geometry.buffer(fc["fire_radius_m"])
    hit = gpd.sjoin(gpd.GeoDataFrame(geometry=buf, crs=gdf.crs).reset_index(names="_i"), eff[["geometry"]],
                    predicate="intersects")
    out[np.unique(hit["_i"].to_numpy())] = 1
    return out


def admin_names(gdf, cfg: dict) -> tuple[list[str], list[str]]:
    import geopandas as gpd

    p = project_path(cfg["context"]["dir"]) / "admin.gpkg"
    res = []
    for lyr in ("adm2", "adm1"):
        try:
            adm = gpd.read_file(p, layer=lyr).to_crs(gdf.crs)
        except Exception:  # noqa: BLE001 - admin layer optional
            res.append([""] * len(gdf))
            continue
        pts = gpd.GeoDataFrame(geometry=gdf.geometry.representative_point(), crs=gdf.crs).reset_index(names="_i")
        j = gpd.sjoin(pts, adm[["name", "geometry"]], predicate="within", how="left").drop_duplicates("_i")
        res.append(j.set_index("_i")["name"].reindex(range(len(gdf))).fillna("").tolist())
    return res[0], res[1]


# ---------------------------------------------------------------------- main
def polygon_features(gdf, cfg: dict, year: int, window: str):
    """DataFrame of features (one row per polygon of ``gdf``, same order)."""
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize

    grid = D.grid_from_raster(project_path(cfg["reference"]["forest_mask"]["path"]))
    res = cfg["grid"]["resolution"]
    n = len(gdf)
    gdf = gdf.to_crs(grid.crs).reset_index(drop=True)
    lab = rasterize(((g, i + 1) for i, g in enumerate(gdf.geometry)), out_shape=(grid.height, grid.width),
                    transform=grid.transform, dtype="int32")
    f = pd.DataFrame({"id": gdf["id"].to_numpy(), "year": year, "window": window})
    pre, post = read_bands(cfg, year - 1, window), read_bands(cfg, year, window)
    if pre is None or post is None:
        raise RuntimeError(f"composites {window} {year - 1}/{year} missing")
    for i in D.INDICES:
        f[f"d{i}"] = zonal_mean(pre[i] - post[i], lab, n)
    f["ndvi_before"] = zonal_mean(pre["NDVI"], lab, n)
    f["ndvi_after"] = zonal_mean(post["NDVI"], lab, n)
    f["nbr_after"] = zonal_mean(post["NBR"], lab, n)
    f["ndbi_after"] = zonal_mean(ndbi(post), lab, n)
    f["bsi_after"] = zonal_mean(bsi(post), lab, n)
    ndvi_before, ndvi_after = pre["NDVI"], post["NDVI"]
    del pre, post
    # trajectory after the event (same window, one year later ~ 12 months)
    nxt = read_bands(cfg, year + 1, window)
    f["ndvi_next"] = zonal_mean(nxt["NDVI"], lab, n) if nxt else np.nan
    f["bsi_next"] = zonal_mean(bsi(nxt), lab, n) if nxt else np.nan
    f["regrowth"] = zonal_mean(regrowth_share(ndvi_before, ndvi_after, nxt["NDVI"]), lab, n) if nxt else np.nan
    del nxt
    # first dry season after the event, and the crop-like seasonal amplitude (spring - dry NDVI):
    # spring detection -> dry of N, amplitude = spring N - dry N; dry detection -> year N+1 for both.
    windows = cfg["composites"]["windows"]
    if "dry" in windows and "spring" in windows:
        y2 = year if window == "spring" else year + 1
        d_b, s_b = read_bands(cfg, y2, "dry"), read_bands(cfg, y2, "spring")
    else:
        d_b = s_b = None
    f["ndvi_dry_after"] = zonal_mean(d_b["NDVI"], lab, n) if d_b else np.nan
    # canopy type before the event: dry-season NDVI of the year before (dense evergreen plantations
    # stay green in summer, the open cork-oak woodland much less)
    db = read_bands(cfg, year - 1, "dry") if "dry" in windows else None
    f["ndvi_dry_before"] = zonal_mean(db["NDVI"], lab, n) if db else np.nan
    del db
    f["seasonal_amp"] = (zonal_mean(s_b["NDVI"], lab, n) - f["ndvi_dry_after"]) if (d_b and s_b) else np.nan
    del d_b, s_b
    # shape
    sh = pd.DataFrame([shape_metrics(g) for g in gdf.geometry])
    f["area_ha"] = gdf["area_ha"].to_numpy() if "area_ha" in gdf else gdf.geometry.area / 1e4
    f = pd.concat([f, sh], axis=1)
    # context rasters
    ctx = project_path(cfg["context"]["dir"])
    pl = ctx / "plantation_approx.tif"
    if pl.exists():
        # share of the 2001-2020 clear-cuts in a ring around the polygon (the forest mask excludes those
        # pixels themselves, so the polygon is never inside them): managed, regularly cut landscape
        ring_m = cfg["cause"].get("plantation_ring_m", 250)
        ring = gdf.geometry.buffer(ring_m).difference(gdf.geometry)
        rl = rasterize(((g, i + 1) for i, g in enumerate(ring) if not g.is_empty), out_shape=lab.shape,
                       transform=grid.transform, dtype="int32")
        with rasterio.open(pl) as s:
            f["plantation_frac"] = zonal_mean(s.read(1).astype(np.float32), rl, n)
        del rl
    else:
        f["plantation_frac"] = np.nan
    cc = cfg["cause"]
    wcp = project_path(cfg["reference"]["worldcover"]["path"])
    if wcp.exists():
        with rasterio.open(wcp) as s:
            wc = s.read(1)
        f["wc_crop_frac"] = zonal_mean((wc == 40).astype(np.float32), lab, n)
        f["wc_built_frac"] = zonal_mean((wc == 50).astype(np.float32), lab, n)
        d_crop_r = zonal_min(distance_raster(wc == 40, res), lab, n)
        d_built_r = zonal_min(distance_raster(built_patches(wc == 50, cfg["cause"]["urban"]), res), lab, n)
        del wc
    else:                                   # no WorldCover: fractions unknown, distances from OSM only
        f["wc_crop_frac"] = f["wc_built_frac"] = np.nan
        d_crop_r = d_built_r = np.full(len(f), np.inf)
    f["dist_crop_m"] = np.fmin(d_crop_r, vector_distance(gdf, ctx / "osm_landuse_farm.gpkg"))
    f["dist_built_m"] = np.fmin(d_built_r, vector_distance(gdf, ctx / "osm_built.gpkg",
                                                           exclude_landuse=cfg["cause"]["urban"].get("exclude_landuse", [])))
    f["dist_road_m"] = vector_distance(gdf, ctx / "osm_roads.gpkg")
    for c in ("dist_crop_m", "dist_built_m", "dist_road_m"):
        f[c] = f[c].clip(upper=cc["max_distance_m"])
    start, end = event_window(cfg, year, window)
    f["event_start"], f["event_end"] = start.isoformat(), end.isoformat()
    f["burnt_effis"] = fire_evidence(gdf, cfg, start, end)
    f["effis_overlap"] = fire_evidence(gdf, cfg, start, end, overlap=True).round(3)
    f["province"], f["region"] = admin_names(gdf, cfg)
    num = f.select_dtypes("number").columns
    f[num] = f[num].astype(float).round(4)
    return f


def build_features(year: int, window: str | None = None, method: str | None = None, cfg: dict | None = None,
                   config_path=None):
    """Features of the stored detections of ``year`` (optionally one method) -> features.csv (upsert)."""
    import geopandas as gpd
    import pandas as pd

    cfg = cfg or load_config(config_path)
    window = window or cfg["composites"]["default_window"]
    method = method or cfg["cause"]["detector_method"]
    det = gpd.read_file(project_path(cfg["detection"]["gpkg"]), layer="detections")
    sel = det[(det["year"] == year) & (det["window"] == window) & (det["method"] == method)]
    sel = sel[D.is_new_drop(sel, cfg)]                     # land already bare in N-1: no cause
    if sel.empty:
        raise RuntimeError(f"no {method} {window} detections for {year}")
    f = polygon_features(sel, cfg, year, window)
    f.insert(3, "method", method)
    out = project_path(cfg["cause"]["features"])
    if out.exists():
        old = pd.read_csv(out)
        same = (old["year"] == year) & (old["window"] == window) & (old["method"] == method)
        old = old[~old["id"].isin(f["id"]) & ~same]          # replace the whole year / window / method block
        f = pd.concat([old, f], ignore_index=True)
    f.to_csv(out, index=False)
    log.info("features %s %s %d: %d polygons -> %s", method, window, year, len(sel), out.name)
    return f[(f["year"] == year) & (f["window"] == window) & (f["method"] == method)].reset_index(drop=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Per-polygon features for the cause classifier")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--window", default=None)
    p.add_argument("--method", default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    build_features(a.year, a.window, a.method, config_path=a.config)


if __name__ == "__main__":
    main()
