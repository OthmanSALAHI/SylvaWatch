"""Phase 6 — summary of the cause classification on the real detections (no labels needed).

    python tools/phase6_report.py                 # detector and window from config.yaml

Outputs:
- data/detections/eval/causes_summary.csv   count / area / mean confidence per year and cause
- data/detections/eval/effis_check.csv      every EFFIS fire 2021-2025: inside the forest? detected? classified fire?
- docs/figures/cause_map.png                all detections coloured by cause
- docs/figures/cause_examples_<cause>.png   the two most confident detections of each cause (N-1 / N / N+1 dry)
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agents.common import get_logger, load_config, project_path  # noqa: E402

log = get_logger("phase6")
CAUSES = ["plantation_harvest", "fire", "agriculture", "urban_infrastructure", "degradation_other", "unknown"]
COLORS = {"plantation_harvest": "#2e86c1", "fire": "#e74c3c", "agriculture": "#f1c40f",
          "urban_infrastructure": "#8e44ad", "degradation_other": "#16a085", "unknown": "#7f8c8d"}


def load_detections(cfg: dict, method: str, window: str):
    import geopandas as gpd

    det = gpd.read_file(project_path(cfg["detection"]["gpkg"]), layer="detections")
    det = det[(det["method"] == method) & (det["window"] == window) & det["cause"].notna()].copy()
    det["cause_confidence"] = pd.to_numeric(det["cause_confidence"], errors="coerce")
    return det


def summary_table(det) -> pd.DataFrame:
    g = det.groupby(["year", "cause"]).agg(n=("id", "size"), area_ha=("area_ha", "sum"),
                                          mean_conf=("cause_confidence", "mean")).reset_index()
    return g.round({"area_ha": 1, "mean_conf": 2})


def effis_check(cfg: dict, det, window: str) -> pd.DataFrame:
    """For each EFFIS fire 2021-2025: does it touch the forest domain, a detection, a 'fire' detection?"""
    import geopandas as gpd

    from agents.features import event_window

    eff = gpd.read_file(project_path(cfg["context"]["dir"]) / "effis_burnt.gpkg").to_crs(det.crs)
    eff["date"] = pd.to_datetime(eff["FIREDATE"], errors="coerce").dt.date
    years = sorted(det["year"].unique())
    forest = gpd.read_file(project_path(cfg["aoi"]["forest_mask"])).to_crs(det.crs) \
        if project_path(cfg["aoi"]["forest_mask"]).exists() else None
    rows = []
    days = cfg["cause"]["fire"]["fire_days"]
    for _, f in eff.iterrows():
        if f["date"] is None or pd.isna(f["date"]) or not (2021 <= f["date"].year <= 2025):
            continue
        # detection years whose event window contains the fire date (+- fire_days)
        cand = [y for y in years if (lambda w: w[0] - timedelta(days=days) <= f["date"] <= w[1] + timedelta(days=days))(
            event_window(cfg, int(y), window))]
        d = det[det["year"].isin(cand)]
        hit = d[d.intersects(f.geometry)]
        rows.append({"fire_date": str(f["date"]), "effis_area_ha": float(f["AREA_HA"]),
                     "in_forest_domain": bool(forest is not None and forest.intersects(f.geometry).any()),
                     "detection_years": ",".join(map(str, cand)), "detected": len(hit) > 0,
                     "detected_ha": round(float(hit.intersection(f.geometry).area.sum() / 1e4), 1),
                     "causes": ",".join(sorted(hit["cause"].unique())), "classified_fire": bool((hit["cause"] == "fire").any())})
    return pd.DataFrame(rows)


def cause_map(cfg: dict, det, path: Path) -> None:
    import matplotlib.pyplot as plt
    import rasterio
    from matplotlib.patches import Patch
    from rasterio.enums import Resampling

    from agents.labeling import stretch_rgb

    comp = sorted(project_path(cfg["composites"]["dir"]).glob("*/composite_spring.tif"))[-1]
    F = 8
    with rasterio.open(comp) as s:
        names = list(s.descriptions)
        rgb = np.dstack([s.read(names.index(b) + 1, out_shape=(s.height // F, s.width // F),
                                resampling=Resampling.average).astype(float) for b in ("B04", "B03", "B02")])
        b = s.bounds
    rgb[rgb <= -32768] = np.nan
    disp = stretch_rgb(rgb / 10000)
    disp = np.where(np.isnan(disp), 1.0, disp)
    fig, ax = plt.subplots(figsize=(12, 7.6), constrained_layout=True)
    ax.imshow(disp, extent=(b.left, b.right, b.bottom, b.top), alpha=0.75)
    for c in CAUSES:
        sub = det[det["cause"] == c]
        if len(sub):
            sub.plot(ax=ax, facecolor=COLORS[c], edgecolor=COLORS[c], linewidth=1.2)
    counts = det["cause"].value_counts()
    ax.legend(handles=[Patch(color=COLORS[c], label=f"{c} ({counts.get(c, 0)})") for c in CAUSES],
              loc="lower right", fontsize=9)
    ax.set_title(f"Detections {det['year'].min()}-{det['year'].max()} coloured by likely cause "
                 f"(background: spring composite {comp.parent.name})")
    ax.set_xticks([]), ax.set_yticks([])
    fig.savefig(path, dpi=110)
    plt.close(fig)


def examples(cfg: dict, det, cause: str, path: Path, n: int = 2, chip_px: int = 96) -> list[str]:
    """Figure with ``n`` clear examples of ``cause``: the largest polygons (<= 60 ha, so they fit the chip)
    among those within 0.1 of the best confidence of that cause, from different years when possible."""
    import matplotlib.pyplot as plt

    from agents.labeling import ChipReader, stretch_rgb

    sub = det[(det["cause"] == cause) & (det["area_ha"] <= 60)]
    if len(sub):
        top = sub[sub["cause_confidence"] >= sub["cause_confidence"].max() - 0.1].sort_values("area_ha", ascending=False)
        rest = sub.sort_values(["cause_confidence", "area_ha"], ascending=False)
        sub = pd.concat([top.drop_duplicates("year"), top, rest]).drop_duplicates("id").head(n)
    chip_px = max(chip_px, int(np.ceil(2.2 * np.sqrt(sub["area_ha"].max() * 1e4) / 10))) if len(sub) else chip_px
    if sub.empty:
        return []
    reader = ChipReader(cfg)
    fig, axes = plt.subplots(len(sub), 3, figsize=(11, 3.9 * len(sub)), constrained_layout=True, squeeze=False)
    half = chip_px * 10 / 2
    for row, (_, r) in zip(axes, sub.iterrows()):
        c = r.geometry.centroid
        yr = int(r["year"])
        for ax, (y, ss) in zip(row, [(yr - 1, r["window"]), (yr, r["window"]), (yr + 1, "dry")]):
            rgb, src = reader.chip(c.x, c.y, y, ss, chip_px) if y <= 2025 else (None, "no image yet")
            if rgb is None:
                ax.text(0.5, 0.5, src, ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(stretch_rgb(rgb), extent=(c.x - half, c.x + half, c.y - half, c.y + half))
                for g in getattr(r.geometry, "geoms", [r.geometry]):
                    ax.plot(*g.exterior.xy, color="yellow", lw=1.2)
            ax.set_title(f"{ss} {y}", fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
        row[0].set_ylabel(f"{r['id']}\n{r['area_ha']:.1f} ha, conf {r['cause_confidence']:.2f}", fontsize=9)
    fig.suptitle(cause, fontsize=11)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return list(sub["id"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", default=None)
    p.add_argument("--window", default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    method = a.method or cfg["cause"]["detector_method"]
    window = a.window or cfg["composites"]["default_window"]
    det = load_detections(cfg, method, window)
    ev = project_path(cfg["detection"]["dir"]) / "eval"
    fig = project_path("docs/figures")
    s = summary_table(det)
    s.to_csv(ev / "causes_summary.csv", index=False)
    print(s.pivot_table(index="cause", columns="year", values="n", fill_value=0).to_string())
    print(s.pivot_table(index="cause", columns="year", values="area_ha", fill_value=0).to_string())
    e = effis_check(cfg, det, window)
    e.to_csv(ev / "effis_check.csv", index=False)
    print(e.to_string(index=False))
    cause_map(cfg, det, fig / "cause_map.png")
    for c in CAUSES:
        ids = examples(cfg, det, c, fig / f"cause_examples_{c}.png")
        if ids:
            print(c, ids, det.set_index("id").loc[ids, "cause_reason"].tolist())
    log.info("phase 6 report written")


if __name__ == "__main__":
    main()
