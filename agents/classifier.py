"""Classificateur-Cause agent (stub).

Input (read from shared storage)
    - forest-loss polygons written by the detector (``data/detections/*.gpkg`` / database)
    - the image tiles before/after the change (``data/tiles/``)
    - context layers (roads, built-up areas, plantation blocks) in ``data/reference/``

Output (written to shared storage)
    - the same polygons with ``cause`` in
      {``harvest``, ``fire``, ``agriculture``, ``urban``, ``degradation``}
      and ``confidence`` in [0, 1]

Planned approach
    - V1: rules on spectral indices and context (dNBR + season -> fire; geometric
      block inside a plantation -> harvest; distance to built-up area + persistent
      high SWIR -> urban; crop phenology after clearing -> agriculture; else degradation).
    - V2: a classifier trained on labelled polygons (``data/labels/``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

CLASSES = ("harvest", "fire", "agriculture", "urban", "degradation")


def classify(detections_path: str | Path, config_path: str | Path | None = None) -> Path:
    """Add ``cause`` and ``confidence`` to each polygon and return the output path.

    Not implemented yet.
    """
    raise NotImplementedError("Classificateur-Cause is not implemented yet.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classificateur-Cause (stub)")
    parser.add_argument("--detections", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    classify(args.detections, args.config)


if __name__ == "__main__":
    main()
