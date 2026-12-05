"""Orchestrator (stub) — will become a Prefect flow.

The agents never call each other directly; the orchestrator runs them in order
and each one reads what the previous one wrote to shared storage:

    collector.collect()  ->  data/raw/*.tif, data/tiles/<date>/, data/index.csv
    detector.detect()    ->  data/detections/<date>.gpkg
    classifier.classify()->  polygons with cause + confidence
    alerter.alert()      ->  data/alerts/*.geojson, map, notifications

Planned (Prefect):

    @flow
    def deforestation_pipeline(start, end):
        dates = collect_task(start, end)
        for d in dates:
            det = detect_task(d)
            cls = classify_task(det)
            alert_task(cls)
"""

from __future__ import annotations

import argparse


def run(start: str, end: str) -> None:
    """Run the whole chain for a period (not implemented yet)."""
    raise NotImplementedError("The orchestrator is built after the agents (Prefect).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Deforestation pipeline (stub)")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args(argv)
    run(args.start, args.end)


if __name__ == "__main__":
    main()
