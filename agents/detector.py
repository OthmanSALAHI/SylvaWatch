"""Détecteur-Changement agent (stub — implemented in Phase 4).

Input (read from shared storage)
    - ``data/index.csv``: list of collected dates and their COG paths
    - ``data/tiles/<date>/r###_c###.tif``: 256x256 tiles, bands
      B02, B03, B04, B08, B11, B12 (int16, reflectance x 10000), SCL; nodata = -32768

Output (written to shared storage)
    - ``data/detections/<date>.gpkg``: forest-loss polygons (EPSG:32629) with
      ``date_before``, ``date_after``, ``area_ha``, ``ndvi_drop``, ``nbr_drop``, ``score``
    - a ``detections`` table in the project database (Phase 4)

Planned baseline (Phase 4)
    1. Pick a target date and a reference image from the **same season of the
       previous year(s)** (avoids summer-drought false alarms).
    2. Forest mask: NDVI(reference) >= ``detection.ndvi_forest_min``.
    3. Candidate loss: NDVI drop >= ``detection.ndvi_drop`` (and NBR drop) on valid pixels.
    4. Morphological cleaning, polygonise, drop polygons < ``detection.min_area_ha``.
    5. Confirmation by a second observation (persistence) to reduce false alarms.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def detect(date: str, config_path: str | Path | None = None) -> Path:
    """Detect forest loss for ``date`` and return the path of the polygons file.

    Not implemented yet (Phase 4).
    """
    raise NotImplementedError("Détecteur-Changement is implemented in Phase 4.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Détecteur-Changement (stub)")
    parser.add_argument("--date", required=True, help="target date YYYY-MM-DD")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    detect(args.date, args.config)


if __name__ == "__main__":
    main()
