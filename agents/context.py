"""Context data for the cause classifier (Phase 6), all cropped to the AOI in ``data/context/``.

Sources (checked on the official pages, 2026-12-06):

| Layer | Source | Licence | Output |
|---|---|---|---|
| Roads, buildings, built-up / farm land use | Geofabrik ``morocco-latest.osm.pbf`` (OpenStreetMap) | ODbL 1.0 | ``osm_roads.gpkg``, ``osm_built.gpkg``, ``osm_landuse.gpkg`` |
| Burnt areas | EFFIS burnt-area database (``effis_layer.zip``, real-time updated shapefile) | CC BY 4.0 | ``effis_burnt.gpkg`` |
| Admin areas | geoBoundaries gbOpen MAR ADM1 (regions) + ADM2 (provinces) | ODbL (source OSM) | ``admin.gpkg`` |
| Land cover | ESA WorldCover 2021 (already in ``data/reference``) | CC BY 4.0 | reused |
| Plantations | **approximate** mask from Hansen loss history 2001–2020 inside the forest domain (stands clear-cut before = managed plantations) | CC BY 4.0 | ``plantation_approx.tif`` |

Not used (and why): NASA FIRMS (needs a MAP_KEY, not created by choice), MODIS MCD64A1 (needs the HDF4 driver),
GFW Spatial Database of Planted Trees (Morocco coverage not stated in its documentation).

The large national/global files are downloaded to ``data/context/raw/``, cropped, then deleted.

CLI::

    python -m agents.context              # all layers
    python -m agents.context --steps osm,effis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agents.common import free_space_gb, get_logger, load_config, project_path

log = get_logger("context")

STEPS = ("admin", "osm", "effis", "plantation")


def ctx_dir(cfg: dict) -> Path:
    d = project_path(cfg["context"]["dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def aoi_bbox(cfg: dict, buffer_deg: float = 0.02) -> tuple[float, float, float, float]:
    """AOI bounding box (lon/lat) with a small buffer, for spatial filters."""
    import geopandas as gpd

    b = gpd.read_file(project_path(cfg["aoi"]["path"])).to_crs("EPSG:4326").total_bounds
    return (b[0] - buffer_deg, b[1] - buffer_deg, b[2] + buffer_deg, b[3] + buffer_deg)


def download(url: str, dest: Path, min_free_gb: float = 5.0) -> Path:
    """Stream a file to ``dest`` after checking its size against the free disk space."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    h = requests.head(url, allow_redirects=True, timeout=60)
    size_gb = int(h.headers.get("Content-Length", 0)) / 1e9
    free = free_space_gb(dest.parent)
    if free - size_gb < min_free_gb:
        raise RuntimeError(f"not enough disk space for {url}: {size_gb:.2f} GB, {free:.1f} GB free")
    log.info("download %s (%.0f MB, %.1f GB free)", url, size_gb * 1000, free)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    return dest


# --------------------------------------------------------------------------- admin
def build_admin(cfg: dict) -> Path:
    """geoBoundaries ADM1 + ADM2 polygons intersecting the AOI -> admin.gpkg (layers adm1, adm2)."""
    import geopandas as gpd
    import requests

    out = ctx_dir(cfg) / "admin.gpkg"
    bbox = aoi_bbox(cfg)
    for level in cfg["context"]["admin_levels"]:
        meta = requests.get(cfg["context"]["geoboundaries_api"].format(level=level), timeout=60).json()
        raw = ctx_dir(cfg) / "raw" / f"geoBoundaries-MAR-{level}.geojson"
        raw.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(meta["gjDownloadURL"], timeout=300)
        r.raise_for_status()
        raw.write_bytes(r.content)
        gdf = gpd.read_file(raw, bbox=bbox)
        raw.unlink()
        gdf = gdf[["shapeName", "shapeID", "geometry"]].rename(columns={"shapeName": "name"})
        gdf["level"] = level
        gdf["source"] = f"geoBoundaries gbOpen MAR {level} ({meta.get('boundaryLicense', '')}, {meta.get('boundarySource', '')})"
        gdf.to_file(out, layer=level.lower(), driver="GPKG")
        log.info("admin %s: %d units in the AOI (%s)", level, len(gdf), ", ".join(sorted(gdf["name"])))
    return out


# ----------------------------------------------------------------------------- OSM
def build_osm(cfg: dict, keep_raw: bool = False) -> list[Path]:
    """Roads, buildings and land use from the Geofabrik Morocco extract, cropped to the AOI."""
    import geopandas as gpd
    import pyogrio

    c = cfg["context"]
    raw = ctx_dir(cfg) / "raw" / "morocco-latest.osm.pbf"
    if not raw.exists():
        download(c["geofabrik_url"], raw, cfg["storage"]["min_free_gb"])
    bbox = aoi_bbox(cfg)
    crs = cfg["grid"]["crs"]
    opts = {"OSM_USE_CUSTOM_INDEXING": "NO"}
    lines = pyogrio.read_dataframe(raw, layer="lines", bbox=bbox, columns=["osm_id", "name", "highway"],
                                   where="highway IS NOT NULL", **opts)
    lines = lines[lines["highway"].isin(c["road_types"])]
    polys = pyogrio.read_dataframe(raw, layer="multipolygons", bbox=bbox,
                                   columns=["osm_id", "osm_way_id", "name", "building", "landuse"],
                                   where="building IS NOT NULL OR landuse IS NOT NULL", **opts)
    built = polys[polys["building"].notna() | polys["landuse"].isin(c["built_landuse"])]
    farm = polys[polys["landuse"].isin(c["farm_landuse"])]
    outs = []
    for name, gdf in (("osm_roads", lines), ("osm_built", built), ("osm_landuse_farm", farm)):
        p = ctx_dir(cfg) / f"{name}.gpkg"
        gdf.to_crs(crs).to_file(p, driver="GPKG")
        outs.append(p)
        log.info("%s: %d features", name, len(gdf))
    if not keep_raw:
        raw.unlink()
    return outs


# --------------------------------------------------------------------------- EFFIS
def build_effis(cfg: dict, keep_raw: bool = False) -> Path:
    """EFFIS burnt-area polygons intersecting the AOI (empty layer if none)."""
    import geopandas as gpd
    import pyogrio

    raw = ctx_dir(cfg) / "raw" / "effis_layer.zip"
    if not raw.exists():
        download(cfg["context"]["effis_url"], raw, cfg["storage"]["min_free_gb"])
    import zipfile

    import pandas as pd
    from pyproj import Transformer

    with zipfile.ZipFile(raw) as z:                 # the shapefile sits in a sub-folder of the zip
        members = [n for n in z.namelist() if n.lower().endswith(".shp")]
    if not members:
        raise RuntimeError(f"no shapefile in {raw.name}")
    w, s_, e, n = aoi_bbox(cfg)                      # WGS84
    frames, crs = [], None
    for m in members:
        path = f"/vsizip/{raw.as_posix()}/{m}"
        info = pyogrio.read_info(path)
        crs = info["crs"]
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xs, ys = tr.transform([w, e, w, e], [s_, s_, n, n])
        g = pyogrio.read_dataframe(path, bbox=(min(xs), min(ys), max(xs), max(ys)))
        log.info("EFFIS %s: %d features in the AOI box (of %d), crs %s", m, len(g), info["features"], crs)
        if len(g):
            frames.append(g)
    if frames:
        gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    else:
        gdf = gpd.GeoDataFrame({"note": []}, geometry=[], crs=crs)
    out = ctx_dir(cfg) / "effis_burnt.gpkg"
    gdf.to_crs(cfg["grid"]["crs"]).to_file(out, driver="GPKG")
    log.info("EFFIS burnt areas in the AOI: %d polygons; columns %s", len(gdf), list(gdf.columns)[:15])
    if not keep_raw:
        raw.unlink()
    return out


# ---------------------------------------------------------------------- plantation
def plantation_approx(lossyear: np.ndarray, domain: np.ndarray, first: int, last: int,
                      close_px: int = 3) -> np.ndarray:
    """Approximate plantation mask: pixels clear-cut between ``first`` and ``last`` (Hansen lossyear
    codes) inside the forest domain, closed morphologically to fill the stand blocks."""
    from scipy import ndimage

    m = (lossyear >= first) & (lossyear <= last) & domain
    if close_px > 0:
        m = ndimage.binary_closing(m, structure=np.ones((2 * close_px + 1,) * 2, bool))
    return m & domain


def build_plantation(cfg: dict) -> Path:
    import rasterio

    from agents.reference import project_grid, write_grid_raster

    pc = cfg["context"]["plantation"]
    with rasterio.open(project_path("data/reference/hansen/lossyear_10m.tif")) as s:
        ly = s.read(1)
    with rasterio.open(project_path(cfg["reference"]["forest_mask"]["candidates_path"])) as s:
        dom = s.read(s.count).astype(bool)
    m = plantation_approx(ly, dom, pc["first_lossyear"], pc["last_lossyear"], pc["close_px"])
    out = ctx_dir(cfg) / "plantation_approx.tif"
    write_grid_raster(out, m.astype(np.uint8), project_grid(cfg), descriptions=["plantation_approx"])
    log.info("approximate plantation mask: %.0f ha (APPROXIMATE: Hansen clear-cuts %d-%d)",
             m.sum() / 100, 2000 + pc["first_lossyear"], 2000 + pc["last_lossyear"])
    return out


def build_context(steps=None, config_path=None) -> None:
    cfg = load_config(config_path)
    steps = list(steps or STEPS)
    if "admin" in steps:
        build_admin(cfg)
    if "osm" in steps:
        build_osm(cfg)
    if "effis" in steps:
        build_effis(cfg)
    if "plantation" in steps:
        build_plantation(cfg)
    manifest = {p.name: round(p.stat().st_size / 1e6, 2) for p in ctx_dir(cfg).glob("*") if p.is_file()}
    (ctx_dir(cfg) / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Context data for the cause classifier")
    p.add_argument("--steps", default=None, help="comma list of " + ",".join(STEPS))
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    build_context(a.steps.split(",") if a.steps else None, a.config)


if __name__ == "__main__":
    main()
