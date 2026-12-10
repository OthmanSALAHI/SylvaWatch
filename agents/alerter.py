"""Alerteur-Géolocalisé agent (Phase 7): detections + causes -> deduplicated, prioritised alerts.

Input: ``data/detections/detections.gpkg`` (layer ``detections`` with cause columns from the classifier,
layer ``early`` for first / confirmation dates). Output: the alert store (agents.db), exports in
``data/alerts/`` (GeoJSON, CSV), before/after thumbnails, and an HTML e-mail summary.

Every alert says **what** (forest loss of X ha, detection confidence and why), **where** (lon/lat,
province, region), **when** (earliest possible date, first detection, confirmation), **likely cause and why**
(cause_reason of the classifier) and **how urgent** (priority + priority_reason).

Rules (all values in ``config.yaml`` -> ``alerts``):
- detection_confidence = w_strength * strength + w_area * size + w_agree * agreement, where strength =
  how far the polygon's mean dNDVI is above the detection threshold, size = area vs ``area_full_ha``,
  agreement = the NBR also dropped (``dnbr_agree``) — two indices agree.
- Deduplication: a new polygon that intersects an existing alert with IoU >= ``iou_min`` (or covers at
  least ``overlap_min`` of the smaller one) and whose date is within ``dedup_days`` updates that alert
  (detection ids appended, geometry merged, dates kept earliest / latest) instead of creating one.
- Priority: points for area, detection confidence and cause (fire / urban highest; plantation harvest
  lowest because it is usually planned forest management); high >= ``priority.high``, medium >= ``medium``.
- Level: ``alert`` (sent by e-mail) if detection_confidence >= ``send_min_confidence``, otherwise
  ``candidate`` (visible on the dashboard only).
- E-mail: dry run by default (HTML file in ``data/alerts/outbox/``). Real sending only with ``--send`` and
  SMTP settings in ``.env`` (see README).

CLI::

    python -m agents.alerter --year 2024
    python -m agents.alerter --year 2024 --notify            # write the e-mail (dry run)
    python -m agents.alerter --year 2024 --notify --send     # really send (needs .env SMTP settings)
"""

from __future__ import annotations

import argparse
import base64
import html
from datetime import date
from pathlib import Path

import numpy as np

from agents import detector as D
from agents.common import get_logger, load_config, project_path
from agents.db import AlertStore, now, open_store

log = get_logger("alerter")

CAUSE_FR = {"plantation_harvest": "coupe de plantation", "fire": "incendie", "agriculture": "mise en culture",
            "urban_infrastructure": "urbanisation / infrastructure", "degradation_other": "dégradation / autre",
            "unknown": "cause inconnue"}


# ------------------------------------------------------------------ pure rules
SCORE_NAMES = {"diff": "NDVI drop", "early": "NDVI drop", "zscore": "z-score drop", "multi": "corrected drop",
               "rf": "loss probability", "embed": "embedding change"}


def detection_confidence(mean_d: float, threshold: float, area_ha: float, mean_dnbr: float | None,
                         ac: dict, method: str = "diff") -> tuple[float, str]:
    """(confidence 0..1, plain explanation) of a detection polygon.

    ``mean_d`` is the polygon's mean detector score (same units as ``threshold``): strength = how far it is
    above the threshold, divided by the method's ``strength_span``; plus size and NBR agreement.
    """
    span = ac["strength_span"]
    span = span.get(method, span.get("diff", 0.25)) if isinstance(span, dict) else span
    strength = float(np.clip((mean_d - threshold) / span, 0, 1)) if np.isfinite(mean_d) else 0.0
    size = float(np.clip(area_ha / ac["area_full_ha"], 0, 1))
    agree = 1.0 if (mean_dnbr is not None and np.isfinite(mean_dnbr) and mean_dnbr >= ac["dnbr_agree"]) else 0.0
    w = ac["weights"]
    conf = round(w["strength"] * strength + w["area"] * size + w["agreement"] * agree, 3)
    name = SCORE_NAMES.get(method, "score")
    why = (f"{name} {mean_d:.2f} (threshold {threshold:.2f}), {area_ha:.1f} ha, "
           f"NBR drop {mean_dnbr:.2f} {'confirms' if agree else 'does not confirm'} the loss"
           if mean_dnbr is not None and np.isfinite(mean_dnbr) else
           f"{name} {mean_d:.2f} (threshold {threshold:.2f}), {area_ha:.1f} ha")
    return conf, why


def priority(area_ha: float, det_conf: float, cause: str, cause_conf: float, pc: dict) -> tuple[str, str]:
    """(high | medium | low, explanation) from area, detection confidence and cause."""
    pts, why = 0, []
    for lim, p in sorted(pc["area_points"], reverse=True):
        if area_ha >= lim:
            pts += p
            why.append(f"area {area_ha:.1f} ha (+{p})")
            break
    for lim, p in sorted(pc["confidence_points"], reverse=True):
        if det_conf >= lim:
            pts += p
            why.append(f"detection confidence {det_conf:.2f} (+{p})")
            break
    cp = pc["cause_points"].get(cause, 0) if cause_conf >= pc["cause_min_confidence"] else 0
    if cp:
        pts += cp
        why.append(f"cause {cause} (+{cp})")
    level = "high" if pts >= pc["high"] else "medium" if pts >= pc["medium"] else "low"
    return level, f"{level} priority ({pts} points: {', '.join(why) if why else 'no criterion'})"


def iou(a, b) -> float:
    inter = a.intersection(b).area
    union = a.union(b).area
    return inter / union if union else 0.0


def is_duplicate(new_geom, new_date: str, old_geom, old_date: str, dc: dict) -> bool:
    """Same event if the polygons overlap enough and the dates are close (geometries in a metric CRS)."""
    from shapely import make_valid

    # a WKT round trip through EPSG:4326 can leave self-touching rings: repair before the overlay
    new_geom = new_geom if new_geom.is_valid else make_valid(new_geom)
    old_geom = old_geom if old_geom.is_valid else make_valid(old_geom)
    if not new_geom.intersects(old_geom):
        return False
    inter = new_geom.intersection(old_geom).area
    small = min(new_geom.area, old_geom.area) or 1.0
    overlap_ok = iou(new_geom, old_geom) >= dc["iou_min"] or inter / small >= dc["overlap_min"]
    if not overlap_ok:
        return False
    if not (new_date and old_date):
        return True
    days = abs((date.fromisoformat(new_date[:10]) - date.fromisoformat(old_date[:10])).days)
    return days <= dc["dedup_days"]


# ----------------------------------------------------------------- dates
def early_dates(cfg: dict, geom_utm, start: str, end: str) -> tuple[str, str]:
    """(first_date, confirmed_date) of early-mode polygons overlapping ``geom_utm`` whose first flag falls in
    [start, end] (the event window of the detection); '' if none. Only runs with the configured confirm_days."""
    ea = early_layer(cfg)
    if ea is None:
        return "", ""
    sel = ea[(ea["first_date"] >= start) & (ea["first_date"] <= end) & ea.intersects(geom_utm)]
    if sel.empty:
        return "", ""
    conf = [d for d in sel["confirmed_date"] if isinstance(d, str) and d]
    return min(sel["first_date"]), (min(conf) if conf else "")


early_cache: dict = {}


def early_layer(cfg: dict):
    """The ``early`` layer (current confirm_days only), cached per run; None if it does not exist."""
    import geopandas as gpd
    import pyogrio

    p = project_path(cfg["detection"]["gpkg"])
    if not p.exists() or "early" not in [l[0] for l in pyogrio.list_layers(p)]:
        return None
    if str(p) not in early_cache:
        ea = gpd.read_file(p, layer="early")
        ea = ea[ea["confirm_days"].astype(int) == int(cfg["detection"]["early"]["confirm_days"])]
        ea["geometry"] = ea.geometry.make_valid()
        early_cache[str(p)] = ea
    return early_cache[str(p)]


def store_detection(store: AlertStore, cfg: dict, det_id: str, geom_utm, utm, rec: dict, first: str,
                    confirmed: str, event_start: str) -> tuple[str, str]:
    """Create a new alert for one detection, or merge it into an existing alert of the same event.

    ``rec`` holds the detection's own fields (area, cause, confidences, priority, level...). Returns
    (alert_id, "created" | "merged" | "same"). When merging, the earliest first date and the better-supported
    cause are kept, the geometries are united and the priority recomputed.
    """
    import geopandas as gpd
    from shapely import wkt
    from shapely.ops import unary_union

    ac = cfg["alerts"]
    g = gpd.GeoSeries([geom_utm], crs=utm)
    g4326 = g.to_crs("EPSG:4326").iloc[0]
    c4326 = g.centroid.to_crs("EPSG:4326").iloc[0]
    match = None
    for a in store.candidates_near(g4326.bounds, 0.001):          # bbox pre-filter, then exact test in UTM
        old = gpd.GeoSeries([wkt.loads(a["geometry_wkt"])], crs="EPSG:4326").to_crs(utm).make_valid().iloc[0]
        if is_duplicate(geom_utm, first, old, a["first_detected_date"], ac["dedup"]):
            match = (a, old)
            break
    if match is None:
        # detection ids are renumbered on each run: never reuse the id of an alert at another place
        aid, k = f"A-{det_id}", 1
        while store.get(aid) is not None:
            k += 1
            aid = f"A-{det_id}-{k}"
        rec = {**rec, "alert_id": aid, "detection_ids": det_id, "geometry": g4326,
               "lon": round(c4326.x, 6), "lat": round(c4326.y, 6), "first_detected_date": first,
               "confirmed_date": confirmed, "event_start": event_start}
        store.upsert(rec, "created")
        return rec["alert_id"], "created"
    a, old = match
    ids = sorted(set(a["detection_ids"].split(",")) | {det_id})
    keep_cause = (a["cause_confidence"] or 0) > (rec.get("cause_confidence") or 0)
    if ",".join(ids) == a["detection_ids"]:                       # same detection again: idempotent
        upd = {k: rec[k] for k in ("priority", "priority_reason", "level", "detection_confidence",
                                   "detection_reason") if k in rec}
        if not keep_cause:
            upd.update({k: rec[k] for k in ("cause", "cause_confidence", "cause_reason") if k in rec})
        store.set_field(a["alert_id"], **upd)
        return a["alert_id"], "same"
    merged = gpd.GeoSeries([unary_union([old, geom_utm])], crs=utm)
    mc = merged.centroid.to_crs("EPSG:4326").iloc[0]
    area = round(float(merged.area.iloc[0]) / 1e4, 2)
    dconf = max(rec.get("detection_confidence") or 0, a["detection_confidence"] or 0)
    out = {**rec, "alert_id": a["alert_id"], "detection_ids": ",".join(ids),
           "geometry": merged.to_crs("EPSG:4326").iloc[0], "lon": round(mc.x, 6), "lat": round(mc.y, 6),
           "area_ha": area, "first_detected_date": min(a["first_detected_date"], first),
           "confirmed_date": min(d for d in (a["confirmed_date"], confirmed) if d) if (a["confirmed_date"] or confirmed) else "",
           "event_start": min(d for d in (a.get("event_start"), event_start) if d),
           "detection_confidence": dconf, "level": "alert" if "alert" in (a["level"], rec.get("level")) else "candidate"}
    if keep_cause:
        for k in ("cause", "cause_confidence", "cause_reason"):
            out[k] = a[k]
    out["priority"], out["priority_reason"] = priority(area, dconf, out["cause"], out["cause_confidence"] or 0,
                                                       ac["priority"])
    store.upsert(out, "merged")
    return a["alert_id"], "merged"


def build_alerts(year: int, method: str | None = None, window: str | None = None, cfg: dict | None = None,
                 store: AlertStore | None = None, config_path=None, thumbs: bool = True) -> dict:
    """Create / update the alerts of the (annual, same-season) detections of ``year``; returns counts."""
    import geopandas as gpd
    import pandas as pd

    from agents.features import admin_names, event_window

    cfg = cfg or load_config(config_path)
    ac = cfg["alerts"]
    method = method or cfg["cause"]["detector_method"]
    window = window or cfg["composites"]["default_window"]
    store = store or open_store(cfg)
    det = gpd.read_file(project_path(cfg["detection"]["gpkg"]), layer="detections")
    det = det[(det["year"] == year) & (det["method"] == method) & (det["window"] == window)]
    det = det[D.is_new_drop(det, cfg)].reset_index(drop=True)   # no alert for land already bare in N-1
    if det.empty:
        return {"created": 0, "updated": 0, "n_detections": 0}
    det["geometry"] = det.geometry.make_valid()
    utm = det.crs
    for c in ("cause", "cause_confidence", "cause_reason"):
        if c not in det:
            det[c] = None
    province, region = admin_names(det, cfg)
    ev_start, ev_end = event_window(cfg, year, window)
    thr = float(det["threshold"].iloc[0]) if "threshold" in det else cfg["detection"]["diff"]["threshold"]
    n = {"created": 0, "merged": 0, "same": 0}
    early_cache.clear()
    for i, r in det.iterrows():
        first, confirmed = early_dates(cfg, r.geometry, ev_start.isoformat(), ev_end.isoformat())
        first = first or ev_end.isoformat()
        confirmed = confirmed or ev_end.isoformat()       # a multi-image composite is itself a confirmation
        score = float(r["mean_score"]) if "mean_score" in r and pd.notna(r["mean_score"]) else (
            float(r.get("mean_dNDVI", np.nan)) if method in ("diff", "early") else np.nan)
        dconf, dwhy = detection_confidence(score, thr, float(r["area_ha"]),
                                           float(r.get("mean_dNBR", np.nan)), ac["confidence"], method)
        cause = r["cause"] if isinstance(r["cause"], str) and r["cause"] else "unknown"
        cconf = float(r["cause_confidence"]) if r["cause_confidence"] is not None and np.isfinite(
            float(r["cause_confidence"] or np.nan)) else 0.0
        creason = r["cause_reason"] if isinstance(r["cause_reason"], str) else "Cause not classified yet."
        prio, pwhy = priority(float(r["area_ha"]), dconf, cause, cconf, ac["priority"])
        rec = {"area_ha": round(float(r["area_ha"]), 2), "year": year, "method": method,
               "cause": cause, "cause_confidence": round(cconf, 3), "cause_reason": creason,
               "detection_confidence": dconf, "detection_reason": dwhy, "priority": prio, "priority_reason": pwhy,
               "level": "alert" if dconf >= ac["send_min_confidence"] else "candidate",
               "province": province[i], "region": region[i]}
        aid, what = store_detection(store, cfg, r["id"], r.geometry, utm, rec, first, confirmed, ev_start.isoformat())
        n[what] += 1
        if thumbs and what != "same":
            try:
                p = make_thumb(cfg, aid, r.geometry, year, window)
                store.set_field(aid, thumb=p.name)
            except Exception as e:  # noqa: BLE001 - a missing composite must not stop the alerts
                log.warning("thumbnail %s: %s", aid, e)
    log.info("alerts %s %s %d: %d detections -> %d created, %d merged, %d unchanged (store: %d alerts)", method,
             window, year, len(det), n["created"], n["merged"], n["same"], store.count())
    return {"created": n["created"], "updated": n["merged"], "n_detections": len(det)}


def build_early_alerts(year: int, cfg: dict | None = None, store: AlertStore | None = None,
                       thumbs: bool = True) -> dict:
    """Alerts from the single-image early mode of ``year``: one per **confirmed** early polygon (flagged on two
    images within ``confirm_days``), cause unknown until the season composite exists. A later annual detection
    of the same place merges into it (keeping the early date and bringing the cause)."""
    from agents.features import admin_names

    cfg = cfg or load_config()
    ac = cfg["alerts"]
    store = store or open_store(cfg)
    early_cache.clear()
    ea = early_layer(cfg)
    if ea is None:
        return {"created": 0, "updated": 0, "n_detections": 0}
    ea = ea[(ea["year"] == year) & (ea["status"] == "confirmed")].reset_index(drop=True)
    if ea.empty:
        return {"created": 0, "updated": 0, "n_detections": 0}
    province, region = admin_names(ea, cfg)
    thr = float(cfg["detection"]["early"]["threshold"])
    window = cfg["composites"]["default_window"]
    n = {"created": 0, "merged": 0, "same": 0}
    for i, r in ea.iterrows():
        dconf, dwhy = detection_confidence(float(r.get("mean_dNDVI", np.nan)), thr, float(r["area_ha"]), None,
                                           ac["confidence"], "early")
        dwhy += f"; seen on two images ({r['first_date']}, {r['confirmed_date']})"
        prio, pwhy = priority(float(r["area_ha"]), dconf, "unknown", 0.0, ac["priority"])
        rec = {"area_ha": round(float(r["area_ha"]), 2), "year": year, "method": "early", "cause": "unknown",
               "cause_confidence": 0.0,
               "cause_reason": "Early single-image alert: the cause is estimated when the season composite is ready.",
               "detection_confidence": dconf, "detection_reason": dwhy, "priority": prio, "priority_reason": pwhy,
               "level": "alert", "province": province[i], "region": region[i]}
        start = (np.datetime64(r["first_date"]) - np.timedelta64(int(r["confirm_days"]), "D")).astype(str)
        aid, what = store_detection(store, cfg, r["id"], r.geometry, ea.crs, rec, r["first_date"],
                                    r["confirmed_date"], start)
        n[what] += 1
        if thumbs and what == "created":
            try:
                p = make_thumb(cfg, aid, r.geometry, year, window)
                store.set_field(aid, thumb=p.name)
            except Exception as e:  # noqa: BLE001
                log.warning("thumbnail %s: %s", aid, e)
    log.info("early alerts %d: %d confirmed polygons -> %d created, %d merged, %d unchanged (store: %d)", year,
             len(ea), n["created"], n["merged"], n["same"], store.count())
    return {"created": n["created"], "updated": n["merged"], "n_detections": len(ea)}


# ------------------------------------------------------------------ outputs
def make_thumb(cfg: dict, alert_id: str, geom_utm, year: int, window: str, half_px: int = 48) -> Path:
    """Before/after RGB thumbnail (composites year-1 and year) with the polygon outline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window

    from agents import detector as D
    from agents.labeling import stretch_rgb

    out = project_path(cfg["alerts"]["dir"]) / "thumbs" / f"{alert_id}.jpg"     # JPEG: ~10x smaller than PNG
    out.parent.mkdir(parents=True, exist_ok=True)
    c = geom_utm.centroid
    b = geom_utm.bounds
    half = max(half_px, int(max(b[2] - b[0], b[3] - b[1]) / 20) + 12)
    imgs = []
    for y in (year - 1, year):
        with rasterio.open(D.composite_path(cfg, y, window)) as s:
            r, col = s.index(c.x, c.y)
            win = Window(col - half, r - half, 2 * half, 2 * half)
            names = list(s.descriptions)
            rgb = [D.to_float(s.read(names.index(n) + 1, window=win, boundless=True, fill_value=D.NODATA))
                   for n in ("B04", "B03", "B02")]
            tr = s.window_transform(win)
        imgs.append(stretch_rgb(np.dstack(rgb)))
    mask = rasterize([(geom_utm, 1)], out_shape=(2 * half, 2 * half), transform=tr, dtype="uint8")
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.4))
    for ax, img, t in zip(axes, imgs, (f"before ({window} {year - 1})", f"after ({window} {year})")):
        ax.imshow(img)
        ax.contour(mask, levels=[0.5], colors="red", linewidths=1)
        ax.set_title(t, fontsize=7)
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=90, pil_kwargs={"quality": 80})
    plt.close(fig)
    return out


def redo_thumbs(cfg: dict, store: AlertStore | None = None) -> int:
    """(Re)make the thumbnail of every alert from its stored geometry (latest year of the alert)."""
    import geopandas as gpd
    from shapely import wkt

    store = store or open_store(cfg)
    window = cfg["composites"]["default_window"]
    tdir = project_path(cfg["alerts"]["dir"]) / "thumbs"
    n = 0
    for a in store.query():
        g = gpd.GeoSeries([wkt.loads(a["geometry_wkt"])], crs="EPSG:4326").to_crs(cfg["grid"]["crs"]).iloc[0]
        try:
            p = make_thumb(cfg, a["alert_id"], g, int(a["year"]), window)
        except Exception as e:  # noqa: BLE001
            log.warning("thumbnail %s: %s", a["alert_id"], e)
            continue
        old = a.get("thumb")
        if old and old != p.name and (tdir / old).is_file():
            (tdir / old).unlink()
        store.set_field(a["alert_id"], thumb=p.name)
        n += 1
    log.info("thumbnails redone: %d", n)
    return n


def export(cfg: dict, store: AlertStore | None = None, stamp: str | None = None) -> tuple[Path, Path]:
    """All alerts -> data/alerts/alerts_<date>.geojson and .csv."""
    store = store or open_store(cfg)
    stamp = stamp or date.today().isoformat()
    d = project_path(cfg["alerts"]["dir"])
    d.mkdir(parents=True, exist_ok=True)
    gdf = store.to_geodataframe()
    gj, csv = d / f"alerts_{stamp}.geojson", d / f"alerts_{stamp}.csv"
    gdf.to_file(gj, driver="GeoJSON")
    gdf.drop(columns="geometry").to_csv(csv, index=False)
    log.info("exported %d alerts -> %s, %s", len(gdf), gj.name, csv.name)
    return gj, csv


def email_html(alerts: list[dict], cfg: dict, others: dict | None = None) -> str:
    """HTML e-mail body listing the alerts (thumbnails inlined)."""
    rows = []
    for a in alerts:
        img = ""
        tp = project_path(cfg["alerts"]["dir"]) / "thumbs" / str(a.get("thumb") or "")
        if a.get("thumb") and tp.is_file():
            b64 = base64.b64encode(tp.read_bytes()).decode()
            mime = "image/jpeg" if tp.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            img = f'<img src="data:{mime};base64,{b64}" width="330" alt="before / after">'
        osm = f"https://www.openstreetmap.org/?mlat={a['lat']:.5f}&mlon={a['lon']:.5f}#map=15/{a['lat']:.5f}/{a['lon']:.5f}"
        rows.append(f"""
<tr><td style="vertical-align:top;padding:8px;border-bottom:1px solid #ddd">
<b>{html.escape(a['alert_id'])}</b> — <span style="color:{'#c0392b' if a['priority'] == 'high' else '#d68910' if a['priority'] == 'medium' else '#555'}">
{html.escape(a['priority'])} priority</span><br>
<b>What:</b> forest loss of {a['area_ha']:.1f} ha (detection confidence {a['detection_confidence']:.2f}: {html.escape(a.get('detection_reason') or '')})<br>
<b>Where:</b> {a['lat']:.5f} N, {abs(a['lon']):.5f} W — {html.escape(a.get('province') or '')}, {html.escape(a.get('region') or '')}
(<a href="{osm}">map</a>)<br>
<b>When:</b> between {a.get('event_start', '')} and {a['first_detected_date']} (first detection), confirmed {a.get('confirmed_date') or '—'}<br>
<b>Likely cause:</b> {html.escape(a['cause'])} (confidence {a['cause_confidence']:.2f}) — {html.escape(a.get('cause_reason') or '')}<br>
<b>Priority:</b> {html.escape(a.get('priority_reason') or '')}
{f"<br><i>{html.escape(a['summary_fr'])}</i>" if a.get('summary_fr') else ''}
</td><td style="padding:8px;border-bottom:1px solid #ddd">{img}</td></tr>""")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Maamora forest-loss alerts</title></head>
<body style="font-family:Arial,sans-serif;font-size:13px">
<h2>Maamora forest-loss alerts — {date.today().isoformat()}</h2>
<p>{len(alerts)} new alert(s) in this e-mail. Generated by the Alerteur-Géolocalisé agent (Sentinel-2, explainable rules).
Dashboard: <code>python dashboard/app.py</code> → http://localhost:{cfg['dashboard']['port']}</p>
{('<p>Not in this e-mail (see the dashboard): ' + ', '.join(f'{v} {html.escape(k)}' for k, v in others.items()) + '.</p>') if others else ''}
<table style="border-collapse:collapse">{''.join(rows)}</table>
<p style="color:#777">Data: Copernicus Sentinel-2 (ESA), Hansen GFC, ESA WorldCover, OpenStreetMap (ODbL), EFFIS, geoBoundaries.</p>
</body></html>"""


def notify(cfg: dict, store: AlertStore | None = None, send: bool = False) -> Path | None:
    """E-mail the new alerts (level = alert, status = new). Dry run: write the HTML in the outbox.

    Only the priorities in ``alerts.email.priorities`` are listed, the most recent first, at most
    ``alerts.email.max_alerts``; the others are counted in one line and stay on the dashboard.
    """
    store = store or open_store(cfg)
    ec = cfg["alerts"].get("email", {})
    pri, cap = ec.get("priorities", ["high"]), int(ec.get("max_alerts", 25))
    new = store.query(statuses=["new"], levels=["alert"])
    chosen = sorted([a for a in new if a["priority"] in pri],
                    key=lambda a: (a["first_detected_date"], a["area_ha"]), reverse=True)
    alerts = chosen[:cap]
    if not alerts:
        log.info("notify: no new alert to send")
        return None
    others: dict = {}
    if len(chosen) > cap:
        others[f"older {'/'.join(pri)}-priority alerts"] = len(chosen) - cap
    for p in ("high", "medium", "low"):
        k = sum(1 for a in new if a["priority"] == p and p not in pri)
        if k:
            others[f"{p}-priority alerts"] = k
    body = email_html(alerts, cfg, others)
    out = project_path(cfg["alerts"]["dir"]) / "outbox" / f"alerts_{now()[:19].replace(':', '')}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    if not send:
        log.info("notify (dry run): %d alerts -> %s", len(alerts), out)
        return out
    send_smtp(body, f"[Maamora] {len(alerts)} forest-loss alert(s)")
    for a in alerts:
        store.set_status(a["alert_id"], "sent", "e-mail sent")
    log.info("notify: e-mail sent for %d alerts", len(alerts))
    return out


def send_smtp(body: str, subject: str) -> None:
    """Send an HTML e-mail with the SMTP settings of .env (SMTP_HOST, SMTP_PORT, SMTP_USER,
    SMTP_PASSWORD, ALERT_TO). Never called without ``--send``."""
    import os
    import smtplib
    import ssl
    from email.mime.text import MIMEText

    from agents.common import load_env, require_env

    load_env()
    host, user, pwd, to = (require_env(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_TO"))
    port = int(os.environ.get("SMTP_PORT", "465"))
    msg = MIMEText(body, "html", "utf-8")
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    with smtplib.SMTP_SSL(host, port, context=ssl.create_default_context()) as s:
        s.login(user, pwd)
        s.sendmail(user, [t.strip() for t in to.split(",")], msg.as_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Alerteur-Géolocalisé")
    p.add_argument("--year", type=int, default=None)
    p.add_argument("--method", default=None)
    p.add_argument("--window", default=None)
    p.add_argument("--notify", action="store_true", help="write the e-mail summary (dry run)")
    p.add_argument("--send", action="store_true", help="really send the e-mail (needs SMTP settings in .env)")
    p.add_argument("--no-thumbs", action="store_true")
    p.add_argument("--redo-thumbs", action="store_true", help="remake every alert thumbnail")
    p.add_argument("--early", action="store_true", help="with --year: alerts from the confirmed early-mode polygons")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    store = open_store(cfg)
    if a.redo_thumbs:
        redo_thumbs(cfg, store)
    if a.year and a.early:
        print(build_early_alerts(a.year, cfg=cfg, store=store, thumbs=not a.no_thumbs))
    elif a.year:
        print(build_alerts(a.year, a.method, a.window, cfg=cfg, store=store, thumbs=not a.no_thumbs))
    export(cfg, store)
    if a.notify or a.send:
        print(notify(cfg, store, send=a.send))


if __name__ == "__main__":
    main()
