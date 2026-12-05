"""Build ``data/aoi/maamora_forest_osm.geojson`` from OpenStreetMap forest polygons.

Downloads every ``landuse=forest`` / ``natural=wood`` way and relation inside the AOI
bounding box (Overpass API), builds polygons, keeps those >= ``--min-ha`` hectares,
dissolves them and saves the result (WGS84). Data © OpenStreetMap contributors, ODbL.

Usage::

    python tools/build_forest_mask.py                 # download from Overpass
    python tools/build_forest_mask.py --raw cache.json  # reuse a saved Overpass answer
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import geopandas as gpd  # noqa: E402
from shapely.geometry import LineString, Polygon  # noqa: E402
from shapely.ops import polygonize, unary_union  # noqa: E402

from agents.collector import load_aoi  # noqa: E402
from agents.common import load_config, project_path  # noqa: E402

OVERPASS = "https://overpass-api.de/api/interpreter"


def fetch(bounds) -> dict:
    """Query Overpass for forest polygons in (W, S, E, N)."""
    w, s, e, n = bounds
    bb = f"({s},{w},{n},{e})"
    q = (f'[out:json][timeout:120];(way["landuse"="forest"]{bb};relation["landuse"="forest"]{bb};'
         f'way["natural"="wood"]{bb};relation["natural"="wood"]{bb};);out geom;')
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "maamora-deforestation-student-project/0.1"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def to_polygons(osm: dict) -> list:
    """Convert Overpass ``out geom`` elements to shapely polygons."""
    polys = []
    for el in osm["elements"]:
        if el["type"] == "way" and len(el.get("geometry", [])) >= 4:
            pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if pts[0] == pts[-1]:
                polys.append(Polygon(pts).buffer(0))
        elif el["type"] == "relation":
            outer, inner = [], []
            for m in el.get("members", []):
                if m.get("type") != "way" or "geometry" not in m:
                    continue
                line = LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                (inner if m.get("role") == "inner" else outer).append(line)
            shell = unary_union(list(polygonize(unary_union(outer)))) if outer else None
            if shell is None or shell.is_empty:
                continue
            if inner:
                shell = shell.difference(unary_union(list(polygonize(unary_union(inner)))))
            polys.append(shell.buffer(0))
    return [p for p in polys if not p.is_empty]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", help="saved Overpass JSON (skip the download)")
    ap.add_argument("--min-ha", type=float, default=5.0, help="drop polygons smaller than this")
    args = ap.parse_args()

    cfg = load_config()
    aoi = load_aoi(project_path(cfg["aoi"]["path"]))
    osm = json.load(open(args.raw, encoding="utf-8")) if args.raw else fetch(aoi.bounds)
    polys = to_polygons(osm)
    gdf = gpd.GeoDataFrame(geometry=polys, crs="EPSG:4326").clip(aoi)
    utm = gdf.to_crs(cfg["grid"]["crs"])
    utm = utm[utm.area >= args.min_ha * 1e4]
    dissolved = utm.geometry.union_all().simplify(10)
    parts = gpd.GeoDataFrame(geometry=[dissolved], crs=cfg["grid"]["crs"]).explode(index_parts=False)
    parts = parts[parts.area >= args.min_ha * 1e4]
    parts["area_ha"] = (parts.area / 1e4).round(1)
    out = parts.to_crs("EPSG:4326").reset_index(drop=True)
    out["source"] = "OpenStreetMap landuse=forest / natural=wood (c) OpenStreetMap contributors, ODbL"
    path = project_path(cfg["aoi"]["forest_mask"])
    out.to_file(path, driver="GeoJSON")
    print(f"{len(polys)} OSM polygons -> {len(out)} dissolved parts, "
          f"{out['area_ha'].sum():,.0f} ha of forest in the AOI -> {path}")


if __name__ == "__main__":
    main()
