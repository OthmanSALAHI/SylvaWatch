"""Phase 9 — replay evaluation: the images of a year are fed one by one, as in operation.

For every Hansen loss patch of year N (>= 0.5 ha, optionally only in the test blocks):

- ``last_intact``  last image where >= 50 % of the patch was seen clear and not flagged;
- ``first_clear``  first image after ``last_intact`` with >= 50 % of the patch seen clear
                   (= the first chance to see the loss with Sentinel-2);
- ``first_flag``   first image where >= 25 % of the patch is flagged (early mode, single image);
- ``confirmed``    second flag within ``confirm_days``;
- ``annual_date``  the date the annual same-season composite method (``cause.detector_method``) can see it
                   (last image of the N spring window if the patch is in those detections, else of N+1);
- delays: first_flag - first_clear (0 = seen at the first opportunity), confirmed - first_clear,
  and days *before* the end of year N (the earliest date a Hansen annual layer could exist —
  the real release is months later, so this advantage is a lower bound), and vs OPERA DIST when present.

Also a timeline: after each image, number of alerts (connected flagged patches), how many touch
Hansen loss (N-1 or N), how many are confirmed.

    python tools/replay.py --year 2024 --until 2025-09-30 --split test
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import detector as D  # noqa: E402
from agents import evaluate as E  # noqa: E402
from agents.collector import load_index  # noqa: E402
from agents.common import get_logger, load_config, project_path  # noqa: E402

log = get_logger("replay")
VALID_MIN, FLAG_MIN = 0.5, 0.25


def per_object_fraction(mask: np.ndarray, labels: np.ndarray, n: int, sizes: np.ndarray) -> np.ndarray:
    return np.bincount(labels[mask], minlength=n + 1)[1:] / np.maximum(sizes, 1)


def object_timeline(dates: list[str], valid: np.ndarray, flag: np.ndarray, confirm_days: int) -> list[dict]:
    """Per object dates from per-image fractions (``valid``, ``flag``: n_images x n_objects)."""
    days = np.array([D.day_number(d) for d in dates])
    out = []
    for j in range(valid.shape[1]):
        seen = valid[:, j] >= VALID_MIN
        hit = flag[:, j] >= FLAG_MIN
        k_first = int(np.argmax(hit)) if hit.any() else None
        before = range(k_first if k_first is not None else len(dates))
        intact = [k for k in before if seen[k] and flag[k, j] < 0.05]
        k_intact = intact[-1] if intact else None
        start = (k_intact + 1) if k_intact is not None else 0
        clear_after = [k for k in range(start, len(dates)) if seen[k]]
        k_clear = clear_after[0] if clear_after else None
        k_conf = None
        if k_first is not None:
            nxt = [k for k in range(k_first + 1, len(dates)) if hit[k] and days[k] - days[k_first] <= confirm_days]
            k_conf = nxt[0] if nxt else None
        out.append({"last_intact": dates[k_intact] if k_intact is not None else "",
                    "first_clear": dates[k_clear] if k_clear is not None else "",
                    "first_flag": dates[k_first] if k_first is not None else "",
                    "confirmed": dates[k_conf] if k_conf is not None else "",
                    "n_clear_images": int(seen.sum())})
    return out


def days_between(a: str, b: str) -> float:
    return float((dt.date.fromisoformat(a) - dt.date.fromisoformat(b)).days) if a and b else np.nan


def replay(year: int, until: str | None = None, split: str | None = "test", cfg: dict | None = None,
           threshold: float | None = None) -> dict:
    from agents.splits import split_mask

    cfg = cfg or load_config()
    ec = cfg["detection"]["early"]
    thr = ec["threshold"] if threshold is None else threshold
    cdays = ec["confirm_days"]
    wins = cfg["composites"]["windows"]
    win_of = lambda d: next((w for w in wins if wins[w][0] <= d[5:] <= wins[w][1]), None)  # noqa: E731
    until = until or f"{year}-12-31"
    idx = load_index(project_path(cfg["storage"]["index"]))
    ok = idx[(idx["status"] == "ok") & (idx["date"] >= f"{year}-01-01") & (idx["date"] <= until)].sort_values("date")
    ok = ok[[win_of(d) is not None for d in ok["date"]]]
    forest = D.forest_mask(cfg)
    refs, valid_land = E.reference(cfg, year)
    region = split_mask(cfg, split)
    region = forest if region is None else (forest & region)
    min_px = int(round(cfg["detection"]["min_area_ha"] * 1e4 / cfg["grid"]["resolution"] ** 2))
    obj = D.clean_mask(refs["strict"] & region, 0, min_px)
    labels, n = D.label_components(obj)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    log.info("%d Hansen %d loss patches >= %d px in %s", n, year, min_px, split or "all")
    first = np.zeros(forest.shape, np.int32)
    confirmed = np.zeros(forest.shape, np.int32)
    baselines: dict = {}
    used, vf, ff, timeline = [], [], [], []
    for d, p in zip(ok["date"], ok["path"]):
        y, w = int(d[:4]), win_of(d)
        if (y, w) not in baselines:
            yrs = [b for b in cfg["composites"]["years"] if b < y and D.composite_path(cfg, b, w).exists()]
            if len(yrs) < ec["min_baseline_years"]:
                log.warning("%s: no %s baseline, skipped", d, w)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                baselines[(y, w)] = np.nanmean(np.stack([D.read_composite_index(cfg, b, w, "NDVI") for b in yrs]), 0)
        drop = baselines[(y, w)] - D.image_ndvi(project_path(p))
        seen = np.isfinite(drop)
        flags = D.clean_mask((drop > thr) & forest & seen, cfg["detection"]["opening_radius_px"], min_px)
        D.update_alert_state(first, confirmed, flags, D.day_number(d), cdays)
        used.append(d)
        vf.append(per_object_fraction(seen, labels, n, sizes))
        ff.append(per_object_fraction(flags, labels, n, sizes))
        al, na = D.label_components((first > 0) & region)
        true_ids = np.unique(al[(al > 0) & refs["season"]])
        conf_ids = np.unique(al[(al > 0) & (confirmed > 0)])
        clear_pct = 100 * float((seen & forest).sum()) / max(int(forest.sum()), 1)
        timeline.append({"date": d, "window": w, "forest_clear_pct": round(clear_pct, 1),
                         "flagged_ha": round(float((flags & region).sum()) / 100, 1),
                         "alerts": int(na), "alerts_on_hansen": int(len(true_ids)),
                         "alerts_confirmed": int(len(conf_ids)),
                         "hansen_patches_flagged": int(sum(1 for v in np.array(ff).max(0) if v >= FLAG_MIN))})
        log.info("%s %-6s clear %.0f%%: %d alerts (%d on Hansen, %d confirmed)", d, w, clear_pct, na,
                 len(true_ids), len(conf_ids))
        del drop
    objs = pd.DataFrame(object_timeline(used, np.array(vf), np.array(ff), cdays))
    objs.insert(0, "patch", np.arange(1, n + 1))
    objs.insert(1, "area_ha", sizes / 100)
    cy, cx = [np.bincount(labels.ravel(), weights=a.ravel(), minlength=n + 1)[1:] / np.maximum(sizes, 1)
              for a in np.indices(labels.shape)]
    grid = D.grid_from_raster(project_path(cfg["reference"]["forest_mask"]["path"]))
    objs["x"], objs["y"] = grid.transform * (cx, cy)
    # annual same-season composite: date at which the spring composite N (or N+1) is complete
    annual = annual_dates(cfg, year, labels, n)
    objs["annual_date"] = annual
    dist = E.dist_first_day(cfg, year)
    if dist is not None:
        dd = np.where(dist > 0, dist, 0)
        cnt = np.bincount(labels[dd > 0], minlength=n + 1)[1:]
        s = np.bincount(labels[dd > 0], weights=dd[dd > 0], minlength=n + 1)[1:]
        objs["dist_date"] = [D.from_day_number(int(v)).isoformat() if c else "" for v, c in zip(s / np.maximum(cnt, 1), cnt)]
    else:
        objs["dist_date"] = ""
    end_year = f"{year}-12-31"
    objs["delay_first_vs_first_clear_d"] = [days_between(a, b) for a, b in zip(objs.first_flag, objs.first_clear)]
    objs["delay_confirmed_vs_first_clear_d"] = [days_between(a, b) for a, b in zip(objs.confirmed, objs.first_clear)]
    objs["days_before_hansen_year_end"] = [days_between(end_year, a) for a in objs.first_flag]
    objs["early_vs_annual_d"] = [days_between(b, a) for a, b in zip(objs.first_flag, objs.annual_date)]
    objs["delay_first_vs_dist_d"] = [days_between(a, b) for a, b in zip(objs.first_flag, objs.dist_date)]
    return {"objects": objs, "timeline": pd.DataFrame(timeline), "images": used, "threshold": thr, "confirm_days": cdays,
            "split": split or "all", "n_patches": n}


def annual_dates(cfg: dict, year: int, labels: np.ndarray, n: int) -> list[str]:
    """Date the annual same-season method (``cause.detector_method``, default window) sees each patch:
    spring N if detected there, else spring N+1."""
    import geopandas as gpd
    from rasterio.features import rasterize

    w = cfg["composites"]["default_window"]
    gp = project_path(cfg["detection"]["gpkg"])
    out = [""] * n
    if not gp.exists():
        return out
    det = gpd.read_file(gp, layer="detections")
    grid = D.grid_from_raster(project_path(cfg["reference"]["forest_mask"]["path"]))
    for yr in (year, year + 1):
        sel = det[(det["year"] == yr) & (det["method"] == cfg["cause"]["detector_method"]) & (det["window"] == w)]
        cp = D.composite_path(cfg, yr, w)
        if not len(sel) or not cp.exists():
            continue
        m = rasterize(((g, 1) for g in sel.to_crs(grid.crs).geometry), out_shape=labels.shape,
                      transform=grid.transform, dtype="uint8").astype(bool)
        hit = per_object_fraction(m, labels, n, np.bincount(labels.ravel(), minlength=n + 1)[1:]) >= FLAG_MIN
        day = D.from_day_number(E.composite_day(cfg, yr, w)).isoformat()
        out = [o or (day if h else "") for o, h in zip(out, hit)]
    return out


def summarise(r: dict) -> dict:
    o = r["objects"]
    det = o[o.first_flag != ""]
    med = lambda s: None if s.dropna().empty else float(s.dropna().median())  # noqa: E731
    return {
        "split": r["split"], "threshold": r["threshold"], "confirm_days": r.get("confirm_days"), "images": r["images"],
        "n_patches": int(len(o)),
        "detected_early": int(len(det)), "recall_early": round(len(det) / max(len(o), 1), 3),
        "confirmed": int((o.confirmed != "").sum()),
        "detected_annual": int((o.annual_date != "").sum()),
        "area_detected_ha": round(float(det.area_ha.sum()), 1), "area_total_ha": round(float(o.area_ha.sum()), 1),
        "median_delay_first_vs_first_clear_d": med(det.delay_first_vs_first_clear_d),
        "share_detected_at_first_clear_image": round(float((det.delay_first_vs_first_clear_d == 0).mean()), 3)
        if len(det) else None,
        "median_delay_confirmed_vs_first_clear_d": med(det.delay_confirmed_vs_first_clear_d),
        "median_days_before_year_end": med(det.days_before_hansen_year_end),
        "median_early_vs_annual_d": med(det.early_vs_annual_d),
        "median_delay_first_vs_dist_d": med(det.delay_first_vs_dist_d),
        "n_with_dist": int(det.delay_first_vs_dist_d.notna().sum()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--until", default=None, help="last image date (default: end of the year)")
    ap.add_argument("--split", default="test", help="test | val | all")
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args(argv)
    r = replay(a.year, a.until, None if a.split == "all" else a.split, threshold=a.threshold)
    out = project_path(load_config()["detection"]["dir"]) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.year}_{a.split}_t{r['threshold']:g}_c{r['confirm_days']}"
    r["objects"].to_csv(out / f"replay_objects_{tag}.csv", index=False)
    r["timeline"].to_csv(out / f"replay_timeline_{tag}.csv", index=False)
    s = summarise(r)
    (out / f"replay_summary_{tag}.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(r["timeline"].to_string(index=False))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
