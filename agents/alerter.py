"""Alerteur-Géolocalisé agent (stub).

Input (read from shared storage)
    - classified polygons (cause + confidence) from the classifier

Output (written to shared storage)
    - an ``alerts`` table in the project database (one row per alert; an alert that
      overlaps an existing one is merged instead of duplicated)
    - ``data/alerts/alerts_<date>.geojson`` (EPSG:4326) with id, first_seen, last_seen,
      area_ha, cause, confidence, centroid lon/lat
    - a notification (e-mail / webhook, later) for new alerts
    - an interactive folium map ``data/alerts/map.html``
"""

from __future__ import annotations

import argparse
from pathlib import Path


def alert(classified_path: str | Path, config_path: str | Path | None = None) -> Path:
    """Store, deduplicate and export alerts; return the GeoJSON path.

    Not implemented yet.
    """
    raise NotImplementedError("Alerteur-Géolocalisé is not implemented yet.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Alerteur-Géolocalisé (stub)")
    parser.add_argument("--classified", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    alert(args.classified, args.config)


if __name__ == "__main__":
    main()
