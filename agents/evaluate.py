"""Evaluation of the baseline detector (Phase 4).

Compares the detections of a year N with the Hansen GFC loss labels (``data/labels/loss_<N>.tif``)
inside the forest mask, at **pixel** and **object** level, for both methods (``diff``, ``zscore``),
sweeps the threshold (precision-recall curves), picks an operating point, checks the manual
validation points (when labelled) and measures the detection delay against OPERA DIST dates.

Two reference sets are reported:
    ``strict``   Hansen loss of year N only.
    ``season``   Hansen loss of N-1 or N. A spring composite of N-1 (April–June) compared with the
                 spring composite of N sees every change between ~July N-1 and June N, half of
                 which Hansen labels N-1. This is the fair reference for a seasonal comparison
                 (``evaluation.year_tolerance`` = 1 year back).

Outputs: ``data/detections/eval/eval_<N>.json``, ``sweep_<N>.csv`` and
``docs/figures/pr_<N>.png``.

CLI::

    python -m agents.evaluate --year 2024
    python -m agents.evaluate --year 2024 --window dry --methods diff
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agents import detector as D
from agents.common import get_logger, load_config, project_path

log = get_logger("evaluate")


# --------------------------------------------------------------------------
# Metrics (pure, tested)
# --------------------------------------------------------------------------
def prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    """Precision, recall, F1 (0 when undefined)."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def pixel_metrics(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> dict:
    """Pixel confusion counts and P/R/F1 of a bool prediction vs a bool reference on ``valid`` pixels."""
    p, r = pred & valid, ref & valid
    tp = int(np.sum(p & r))
    fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r))
    return {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}


def object_metrics(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray, min_ref_px: int = 50) -> dict:
    """Object-level scores (8-connected components).

    - a **detected object** is correct if it overlaps at least one reference pixel;
    - a **reference object** (connected loss patch >= ``min_ref_px`` pixels inside ``valid``) is found
      if at least one of its pixels is predicted.
    """
    pl, pn = D.label_components(pred & valid)
    rl, rn = D.label_components(ref & valid)
    if rn:
        sizes = np.bincount(rl.ravel(), minlength=rn + 1)
        big = sizes >= min_ref_px
        big[0] = False
        n_ref = int(big[1:].sum())
        found_ids = np.unique(rl[(rl > 0) & pred])
        n_found = int(np.sum(big[found_ids]))
    else:
        n_ref = n_found = 0
    hit_ids = np.unique(pl[(pl > 0) & ref])
    n_correct = int(len(hit_ids[hit_ids > 0]))
    p = n_correct / pn if pn else 0.0
    r = n_found / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"n_pred": int(pn), "n_pred_correct": n_correct, "n_ref": n_ref, "n_ref_found": n_found,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def pr_curve(score: np.ndarray, ref: np.ndarray, valid: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    """Raw pixel precision/recall for many thresholds at once (no clean-up), from sorted scores."""
    s = score[valid & np.isfinite(score)]
    y = ref[valid & np.isfinite(score)]
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    ctp = np.cumsum(y)
    total_pos = int(y.sum()) + int(np.sum(ref & valid & ~np.isfinite(score)))
    out = []
    for t in thresholds:
        k = int(np.searchsorted(-s, -t, side="left"))   # number of scores > t
        tp = int(ctp[k - 1]) if k else 0
        fp = k - tp
        out.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": total_pos - tp,
                    **prf(tp, fp, total_pos - tp)})
    return out


def best_operating_point(rows: list[dict], key: str = "f1") -> dict:
    """Row with the highest ``key`` (ties: the higher threshold, i.e. fewer false alarms)."""
    return max(rows, key=lambda r: (r[key], r["threshold"]))


def delays_days(det_day: np.ndarray | int, ref_day: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Detection delay (days) = detection day - reference first-disturbance day, on ``mask`` pixels."""
    d = np.broadcast_to(det_day, ref_day.shape)
    m = mask & (ref_day > 0) & (np.asarray(d) > 0)
    return (np.asarray(d)[m] - ref_day[m]).astype(np.int32)


def points_agreement(labels: list[str], predicted: list[bool]) -> dict:
    """Agreement of detections with manual labels (``loss``/``no_loss``; ``unsure`` and blanks ignored)."""
    ref = [l == "loss" for l, _ in zip(labels, predicted) if l in ("loss", "no_loss")]
    pred = [p for l, p in zip(labels, predicted) if l in ("loss", "no_loss")]
    tp = sum(r and p for r, p in zip(ref, pred))
    fp = sum((not r) and p for r, p in zip(ref, pred))
    fn = sum(r and not p for r, p in zip(ref, pred))
    return {"n_labelled": len(ref), "tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def _read(path: Path, band: int = 1) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as s:
        return s.read(band)


def reference(cfg: dict, year: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Reference sets (``strict``, ``season``) and the valid-land mask from the Hansen labels."""
    lab_dir = project_path(cfg["labels"]["dir"])
    cur = _read(lab_dir / f"loss_{year}.tif")
    valid = cur != 255
    strict = cur == 1
    season = strict.copy()
    for k in range(1, cfg["evaluation"]["year_tolerance"] + 1):
        p = lab_dir / f"loss_{year - k}.tif"
        if p.exists():
            season |= _read(p) == 1
    return {"strict": strict, "season": season}, valid


def load_score(cfg: dict, method: str, window: str, year: int) -> np.ndarray | None:
    """Saved score raster (larger = stronger loss) as float, or None."""
    p = D.score_path(cfg, method, window, year)
    if not p.exists():
        return None
    return D.to_float(_read(p), D.SCORE_SCALE[method])


def composite_day(cfg: dict, year: int, window: str) -> int:
    """Day number at which the composite of ``year`` can first be computed (last image date)."""
    import rasterio

    with rasterio.open(D.composite_path(cfg, year, window)) as s:
        dates = s.tags().get("dates", "")
    last = max(dates.split(",")) if dates else f"{year}-{cfg['composites']['windows'][window][1]}"
    return D.day_number(last)


def dist_first_day(cfg: dict, year: int) -> np.ndarray | None:
    p = project_path(cfg["reference"]["dist"]["dir"]) / f"dist_ann_{year}_10m.tif"
    if not p.exists():
        return None
    conf = _read(p, 1)
    day = _read(p, 2).astype(np.int32)
    day[conf != 1] = 0
    return day


def manual_points(cfg: dict, year: int) -> list[dict]:
    p = project_path(cfg["labels"]["manual_points"])
    if not p.exists():
        return []
    feats = json.loads(p.read_text(encoding="utf-8"))["features"]
    return [f["properties"] for f in feats if f["properties"].get("year") == year]


# --------------------------------------------------------------------------
# Main evaluation
# --------------------------------------------------------------------------
def evaluate(year: int, methods=("diff", "zscore"), window: str | None = None, config_path=None,
             cfg: dict | None = None, make_plot: bool = True, split: str | None = None) -> dict:
    """Evaluate the detections of ``year`` (computing missing score rasters) and write the report files.

    ``split`` (``train`` / ``val`` / ``test``, agents.splits) restricts every metric to the pixels of
    those spatial blocks; files are then suffixed with the split name.
    """
    cfg = cfg or load_config(config_path)
    window = window or cfg["composites"]["default_window"]
    ev = cfg["evaluation"]
    refs, valid_land = reference(cfg, year)
    forest = D.forest_mask(cfg)
    min_px = int(round(cfg["detection"]["min_area_ha"] * 1e4 / cfg["grid"]["resolution"] ** 2))
    out_dir = project_path(cfg["detection"]["dir"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    from agents.splits import split_mask

    sm = split_mask(cfg, split)
    tag = f"_{split}" if split not in (None, "all") else ""
    result: dict = {"year": year, "window": window, "split": split or "all", "methods": {}}
    sweep_rows = []
    curves = {}
    for method in methods:
        score = load_score(cfg, method, window, year)
        if score is None:
            try:
                D.detect(year, method, window, cfg=cfg)
            except RuntimeError as e:
                log.warning("%s: %s", method, e)
                continue
            score = load_score(cfg, method, window, year)
        valid = forest & valid_land & np.isfinite(score)
        if sm is not None:
            valid &= sm
        thresholds = ev[f"{method}_thresholds"]
        rows = []
        for t in thresholds:
            flags = D.flags_from_score(score, t, forest, cfg)
            row = {"method": method, "window": window, "year": year, "threshold": t,
                   "flagged_ha": round(float(flags.sum()) * cfg["grid"]["resolution"] ** 2 / 1e4, 1)}
            for rname, ref in refs.items():
                pm = pixel_metrics(flags, ref, valid)
                om = object_metrics(flags, ref, valid, min_px)
                row.update({f"px_{rname}_{k}": pm[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")})
                row.update({f"obj_{rname}_{k}": om[k] for k in ("precision", "recall", "f1")})
                for k in ("n_pred", "n_pred_correct", "n_ref", "n_ref_found"):
                    row[f"obj_{rname}_{k}"] = om[k]
            rows.append(row)
        sweep_rows += rows
        fine = np.round(np.linspace(min(thresholds) * 0.5, max(thresholds) * 1.5, 60), 4)
        curves[method] = {r: pr_curve(score, ref, valid, fine) for r, ref in refs.items()}
        op = best_operating_point([{**r, "f1": r["px_season_f1"]} for r in rows])
        m_res = {"sweep": rows, "operating_point": op, "configured_threshold": cfg["detection"][method]["threshold"]}

        # detection delay vs DIST (pixels detected at the operating point, on Hansen loss and DIST)
        dist = dist_first_day(cfg, year)
        if dist is not None:
            flags = D.flags_from_score(score, op["threshold"], forest, cfg)
            dday = composite_day(cfg, year, window)
            dl = delays_days(dday, dist, flags & refs["season"])
            m_res["delay_vs_dist"] = {
                "detection_day": D.from_day_number(dday).isoformat(),
                "n_px": int(dl.size),
                "median_days": float(np.median(dl)) if dl.size else None,
                "p25_days": float(np.percentile(dl, 25)) if dl.size else None,
                "p75_days": float(np.percentile(dl, 75)) if dl.size else None,
                "share_detected_before_dist": round(float(np.mean(dl < 0)), 3) if dl.size else None,
            }
        # manual points
        pts = manual_points(cfg, year)
        if pts and any(p.get("label") for p in pts):
            flags = D.flags_from_score(score, op["threshold"], forest, cfg)
            m_res["manual_points"] = points_agreement([p.get("label", "") for p in pts],
                                                      [bool(flags[p["row"], p["col"]]) for p in pts])
        else:
            m_res["manual_points"] = {"n_labelled": 0, "note": "points not labelled yet"}
        result["methods"][method] = m_res
        log.info("%s %s %d: operating point t=%.2f  pixel(season) P=%.2f R=%.2f F1=%.2f  object P=%.2f R=%.2f",
                 method, window, year, op["threshold"], op["px_season_precision"], op["px_season_recall"],
                 op["px_season_f1"], op["obj_season_precision"], op["obj_season_recall"])
    import pandas as pd

    pd.DataFrame(sweep_rows).to_csv(out_dir / f"sweep_{window}_{year}{tag}.csv", index=False)
    (out_dir / f"eval_{window}_{year}{tag}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    if make_plot and curves:
        plot_pr(curves, result, project_path("docs/figures") / f"pr_{window}_{year}{tag}.png")
    return result


def plot_pr(curves: dict, result: dict, path: Path) -> Path:
    """Precision-recall curves (raw pixels, lines) + cleaned sweep points (markers)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"diff": "#1f77b4", "zscore": "#d62728", "multi": "#2ca02c", "rf": "#9467bd", "embed": "#ff7f0e"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, rname in zip(axes, ("strict", "season")):
        for m, cv in curves.items():
            c = cv[rname]
            ax.plot([r["recall"] for r in c], [r["precision"] for r in c], color=colors[m], lw=1.2, alpha=0.6,
                    label=f"{m} raw pixels")
            sw = result["methods"][m]["sweep"]
            ax.plot([r[f"px_{rname}_recall"] for r in sw], [r[f"px_{rname}_precision"] for r in sw], "o-",
                    color=colors[m], ms=4, label=f"{m} cleaned (sweep)")
            for r in sw:
                ax.annotate(f"{r['threshold']:g}", (r[f"px_{rname}_recall"], r[f"px_{rname}_precision"]),
                            fontsize=6, xytext=(3, 3), textcoords="offset points", color=colors[m])
            op = result["methods"][m]["operating_point"]
            ax.plot(op[f"px_{rname}_recall"], op[f"px_{rname}_precision"], "*", ms=14, color=colors[m],
                    mec="k", label=f"{m} operating point")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("recall"), ax.grid(alpha=0.3)
        ax.set_title(f"{rname}: Hansen loss {'N' if rname == 'strict' else 'N-1 or N'}")
    axes[0].set_ylabel("precision")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Pixel precision-recall, {result['window']} composites, year {result['year']}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def evaluate_early(gdf, cfg: dict, year: int) -> dict:
    """Delay of the early-detection alerts vs DIST (per alert polygon overlapping DIST and Hansen)."""
    from rasterio.features import rasterize

    dist = dist_first_day(cfg, year)
    refs, valid = reference(cfg, year)
    grid = D.grid_from_raster(project_path(cfg["reference"]["forest_mask"]["path"]))
    out = {"n_alerts": int(len(gdf)), "n_confirmed": int((gdf["status"] == "confirmed").sum()) if len(gdf) else 0}
    if not len(gdf):
        return out
    lab = rasterize(((g, i + 1) for i, g in enumerate(gdf.geometry)), out_shape=(grid.height, grid.width),
                    transform=grid.transform, dtype="int32")
    hit = np.zeros(len(gdf), bool)
    ids = np.unique(lab[(lab > 0) & refs["season"]])
    hit[ids - 1] = True
    out["alerts_on_hansen"] = int(hit.sum())
    out["alert_precision_objects"] = round(float(hit.mean()), 4)
    conf = (gdf["status"] == "confirmed").to_numpy()
    out["confirmed_precision_objects"] = round(float(hit[conf].mean()), 4) if conf.any() else None
    if dist is not None:
        rows = []
        for i, r in enumerate(gdf.itertuples()):
            m = (lab == i + 1) & (dist > 0)
            if not m.any():
                continue
            dd = int(np.median(dist[m]))
            first = D.day_number(r.first_date)
            conf_d = D.day_number(r.confirmed_date) if r.confirmed_date else None
            rows.append((first - dd, None if conf_d is None else conf_d - dd, bool(hit[i])))
        if rows:
            a = np.array([x[0] for x in rows if x[2]])
            c = np.array([x[1] for x in rows if x[2] and x[1] is not None])
            out["delay_first_vs_dist_days_median"] = float(np.median(a)) if a.size else None
            out["delay_confirmed_vs_dist_days_median"] = float(np.median(c)) if c.size else None
            out["n_alerts_with_dist"] = len(rows)
    return out


# --------------------------------------------------------------------------
# Case maps for the report (good detections / false alarms)
# --------------------------------------------------------------------------
def overlap_with_reference(gdf, ref: np.ndarray, grid) -> np.ndarray:
    """Fraction of each polygon's pixels that are reference (Hansen) loss."""
    from rasterio.features import rasterize

    lab = rasterize(((g, i + 1) for i, g in enumerate(gdf.geometry)), out_shape=(grid.height, grid.width),
                    transform=grid.transform, dtype="int32")
    n = len(gdf)
    tot = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    hit = np.bincount(lab[ref], minlength=n + 1)[1:]
    return np.where(tot > 0, hit / np.maximum(tot, 1), 0.0)


def pick_cases(gdf, overlap: np.ndarray, k: int = 3, min_ha: float = 1.0):
    """(good, false alarms): the k largest polygons with >= 50 % Hansen overlap, and the k largest
    with no overlap at all (distinct places, at least 2 km apart)."""
    g = gdf.assign(overlap=overlap)
    g = g[g["area_ha"] >= min_ha]

    def spread(df):
        keep = []
        for i, r in df.iterrows():
            if all(r.geometry.centroid.distance(df.loc[j].geometry.centroid) > 2000 for j in keep):
                keep.append(i)
            if len(keep) == k:
                break
        return df.loc[keep]

    good = spread(g[g["overlap"] >= 0.5].sort_values("area_ha", ascending=False))
    bad = spread(g[g["overlap"] == 0].sort_values("area_ha", ascending=False))
    return good, bad


def case_figure(cfg: dict, row, year: int, window: str, ref: np.ndarray, title: str, path: Path,
                half_px: int = 64) -> Path:
    """RGB N-1 | RGB N | dNDVI around a polygon: detection outline (red), Hansen loss (yellow)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window

    from agents.labeling import stretch_rgb

    c = row.geometry.centroid
    with rasterio.open(D.composite_path(cfg, year, window)) as s:
        r, col = s.index(c.x, c.y)
        b = row.geometry.bounds
        half = max(half_px, int(max(b[2] - b[0], b[3] - b[1]) / 20) + 15)
        win = Window(col - half, r - half, 2 * half, 2 * half)
        tr = s.window_transform(win)

    def rgb(y):
        p = D.composite_path(cfg, y, window)
        with rasterio.open(p) as s:
            names = list(s.descriptions)
            a = [D.to_float(s.read(names.index(n) + 1, window=win, boundless=True, fill_value=D.NODATA))
                 for n in ("B04", "B03", "B02")]
        return stretch_rgb(np.dstack(a))

    def ndvi(y):
        with rasterio.open(D.composite_path(cfg, y, window)) as s:
            return D.to_float(s.read(list(s.descriptions).index("NDVI") + 1, window=win, boundless=True,
                                     fill_value=D.NODATA))

    det = rasterize([(row.geometry, 1)], out_shape=(2 * half, 2 * half), transform=tr, dtype="uint8")
    rr = ref[max(r - half, 0):r + half, max(col - half, 0):col + half]
    refw = np.zeros((2 * half, 2 * half), bool)
    refw[max(half - r, 0):max(half - r, 0) + rr.shape[0], max(half - col, 0):max(half - col, 0) + rr.shape[1]] = rr
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    panels = [(rgb(year - 1), f"{window} {year - 1}"), (rgb(year), f"{window} {year}"),
              (ndvi(year - 1) - ndvi(year), "dNDVI (N-1 - N)")]
    for ax, (img, t) in zip(axes, panels):
        if img.ndim == 3:
            ax.imshow(img)
        else:
            im = ax.imshow(img, cmap="RdYlGn_r", vmin=-0.3, vmax=0.5)
            fig.colorbar(im, ax=ax, fraction=0.046)
        ax.contour(det, levels=[0.5], colors="red", linewidths=1.2)
        if refw.any():
            ax.contour(refw.astype(float), levels=[0.5], colors="yellow", linewidths=0.9, linestyles="--")
        ax.set_title(t, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{title} — {row.id}: {row.area_ha:.1f} ha, mean dNDVI {row.mean_dNDVI:.2f}, "
                 f"(lat {row.lat:.4f}, lon {row.lon:.4f})\n"
                 f"red = detection, yellow dashed = Hansen loss {year - 1}-{year}",
                 fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate the baseline detector against Hansen / DIST")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--methods", nargs="*", default=["diff", "zscore"],
                   help="any of diff zscore multi rf embed")
    p.add_argument("--window", default=None)
    p.add_argument("--split", default=None, choices=["train", "val", "test", "all"],
                   help="restrict the metrics to the spatial blocks of one split")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    res = evaluate(a.year, tuple(a.methods), a.window, a.config, split=a.split)
    for m, r in res["methods"].items():
        op = r["operating_point"]
        print(f"{m:7s} t={op['threshold']:<5g} pixel season P/R/F1 = {op['px_season_precision']:.3f} / "
              f"{op['px_season_recall']:.3f} / {op['px_season_f1']:.3f}   strict F1 = {op['px_strict_f1']:.3f}   "
              f"object season P/R = {op['obj_season_precision']:.3f} / {op['obj_season_recall']:.3f}")


if __name__ == "__main__":
    main()
