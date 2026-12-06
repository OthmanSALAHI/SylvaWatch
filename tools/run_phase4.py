"""Run the whole Phase 4 baseline on the collected data (composites -> detection -> evaluation).

    python tools/run_phase4.py                    # everything
    python tools/run_phase4.py --skip-composites  # reuse existing composites

Writes data/composites/, data/detections/ (scores, detections.gpkg, eval/*.json|csv) and
docs/figures/ (PR curves, case maps). Summary tables for docs/results_baseline.md are printed
and saved to data/detections/eval/summary.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agents import detector as D  # noqa: E402
from agents import evaluate as E  # noqa: E402
from agents.common import get_logger, load_config, project_path  # noqa: E402

log = get_logger("phase4")


def summary_rows(cfg: dict, years, windows) -> pd.DataFrame:
    """One row per (method, window, year) at its operating point and at the configured threshold."""
    rows = []
    for w in windows:
        for y in years:
            p = project_path(cfg["detection"]["dir"]) / "eval" / f"eval_{w}_{y}.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text(encoding="utf-8"))
            for m, r in res["methods"].items():
                for kind, row in (("operating", r["operating_point"]),
                                  ("configured", next((s for s in r["sweep"]
                                                       if s["threshold"] == r["configured_threshold"]), None))):
                    if row is None:
                        continue
                    d = r.get("delay_vs_dist", {})
                    rows.append({"window": w, "year": y, "method": m, "point": kind, "threshold": row["threshold"],
                                 "flagged_ha": row["flagged_ha"],
                                 **{k: row[k] for k in row if k.startswith(("px_", "obj_"))},
                                 "delay_median_days": d.get("median_days") if kind == "operating" else None,
                                 "before_dist_share": d.get("share_detected_before_dist") if kind == "operating" else None})
    return pd.DataFrame(rows)


def pooled_sweep(cfg: dict, years, window: str) -> pd.DataFrame:
    """Sweep summed over years (pixel counts are not stored, so F1 is averaged)."""
    frames = []
    for y in years:
        p = project_path(cfg["detection"]["dir"]) / "eval" / f"sweep_{window}_{y}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    cols = [c for c in df.columns if c.startswith(("px_", "obj_")) and c.endswith(("precision", "recall", "f1"))]
    return df.groupby(["method", "threshold"])[cols + ["flagged_ha"]].mean().round(3).reset_index()


def case_maps(cfg: dict, method: str, window: str, years, threshold: float) -> list[dict]:
    """3 good detections and 3 false alarms (pooled over years) -> docs/figures/case_*.png."""
    import geopandas as gpd

    grid = D.grid_from_raster(project_path(cfg["reference"]["forest_mask"]["path"]))
    cand = []
    for y in years:
        try:
            gdf = D.detect(y, method, window, threshold, cfg=cfg, save=False)
        except RuntimeError as e:          # e.g. zscore without enough baseline years
            log.info("case maps, skip: %s", e)
            continue
        if not len(gdf):
            continue
        refs, _ = E.reference(cfg, y)
        gdf["overlap"] = E.overlap_with_reference(gdf, refs["season"], grid)
        cand.append(gdf)
    allg = gpd.GeoDataFrame(pd.concat(cand, ignore_index=True), crs=cand[0].crs)
    good, bad = E.pick_cases(allg.drop(columns="overlap"), allg["overlap"].to_numpy())
    out = []
    for kind, df in (("good", good), ("false_alarm", bad)):
        for i, r in enumerate(df.itertuples(), 1):
            refs, _ = E.reference(cfg, int(r.year))
            path = project_path("docs/figures") / f"case_{kind}_{i}.png"
            E.case_figure(cfg, r, int(r.year), window, refs["season"],
                          "Good detection" if kind == "good" else "False alarm", path)
            out.append({"kind": kind, "n": i, "id": r.id, "year": int(r.year), "area_ha": r.area_ha,
                        "mean_dNDVI": r.mean_dNDVI, "mean_dNBR": r.mean_dNBR, "lat": r.lat, "lon": r.lon,
                        "overlap": round(float(allg.loc[allg["id"] == r.id, "overlap"].iloc[0]), 3),
                        "figure": str(path.relative_to(project_path(".")))})
    pd.DataFrame(out).to_csv(project_path(cfg["detection"]["dir"]) / "eval" / "cases.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-composites", action="store_true")
    ap.add_argument("--skip-detect", action="store_true")
    ap.add_argument("--case-method", default=None, help="method for the case maps (default: best F1)")
    ap.add_argument("--cases-only", action="store_true", help="only redo the case maps from summary.csv")
    a = ap.parse_args()
    cfg = load_config()
    years = cfg["composites"]["years"]
    windows = list(cfg["composites"]["windows"])
    eval_years = [y for y in years if y - 1 in years]
    if a.cases_only:
        summ = pd.read_csv(project_path(cfg["detection"]["dir"]) / "eval" / "summary.csv")
        return run_cases(cfg, summ, eval_years, a.case_method)
    if not a.skip_composites:
        for y in years:
            for w in windows:
                D.build_composite(y, w, cfg=cfg)
    eval_years = [y for y in years if y - 1 in years]
    if not a.skip_detect:
        for w in windows:
            for y in eval_years:
                for m in ("diff", "zscore"):
                    try:
                        D.detect(y, m, w, cfg=cfg)
                    except RuntimeError as e:
                        log.info("skip: %s", e)
    for w in windows:
        for y in eval_years:
            E.evaluate(y, ("diff", "zscore"), w, cfg=cfg)
    summ = summary_rows(cfg, eval_years, windows)
    out_dir = project_path(cfg["detection"]["dir"]) / "eval"
    summ.to_csv(out_dir / "summary.csv", index=False)
    for w in windows:
        pooled_sweep(cfg, [y for y in eval_years if y >= 2023], w).to_csv(out_dir / f"pooled_sweep_{w}.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ[summ["point"] == "operating"][["window", "year", "method", "threshold", "px_strict_f1", "px_season_precision",
                                               "px_season_recall", "px_season_f1", "obj_season_precision",
                                               "obj_season_recall", "delay_median_days"]].to_string(index=False))

    # early-detection mode (DIST years) with two confirmation delays
    early = []
    for y in [y for y in cfg["reference"]["dist"]["years"] if y in years and y - 1 in years]:
        for cd in (30, 45):
            gdf = D.early_detect(f"{y}-04-01", f"{y}-09-30", cfg=cfg, confirm_days=cd)
            early.append({"year": y, "confirm_days": cd, **E.evaluate_early(gdf, cfg, y)})
    pd.DataFrame(early).to_csv(out_dir / "early.csv", index=False)
    print(pd.DataFrame(early).to_string(index=False))

    run_cases(cfg, summ, eval_years, a.case_method)


def run_cases(cfg: dict, summ: pd.DataFrame, eval_years, case_method: str | None = None) -> None:
    """Case maps for the best method/window (mean season F1 over 2023-2025 at the operating point)."""
    op = summ[(summ["point"] == "operating") & (summ["year"] >= 2023)]
    best = op.groupby(["method", "window"])["px_season_f1"].mean().idxmax()
    method, window = (case_method, best[1]) if case_method else best
    thr = float(op[(op["method"] == method) & (op["window"] == window)]["threshold"].median())
    log.info("case maps: %s %s threshold %.2f", method, window, thr)
    for c in case_maps(cfg, method, window, eval_years, thr):
        print(c)


if __name__ == "__main__":
    main()
