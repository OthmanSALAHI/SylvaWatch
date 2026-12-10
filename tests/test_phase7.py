"""Offline tests of the alert database and alert logic (Phase 7)."""

from __future__ import annotations

import copy
import json

import geopandas as gpd
import pytest
from shapely.geometry import box

from agents import alerter as A
from agents.common import load_config
from agents.db import AlertStore, InvalidTransition

CFG = load_config()
AC = CFG["alerts"]


def _rec(aid, x=-6.5, day="2024-05-20", **kw):
    g = box(x, 34.1, x + 0.003, 34.103)
    return {"alert_id": aid, "detection_ids": aid, "geometry": g, "lon": x, "lat": 34.1, "area_ha": 3.0,
            "first_detected_date": day, "confirmed_date": day, "cause": "fire", "cause_confidence": 0.8,
            "cause_reason": "test", "detection_confidence": 0.7, "priority": "high", "level": "alert", **kw}


# --------------------------------------------------------------------- store
def test_store_upsert_query_and_history(tmp_path):
    s = AlertStore(tmp_path / "a.sqlite")
    s.upsert(_rec("A1"))
    s.upsert(_rec("A2", x=-6.3, day="2023-06-01", cause="agriculture", priority="low", level="candidate"))
    assert s.count() == 2
    assert [a["alert_id"] for a in s.query(start="2024-01-01")] == ["A1"]
    assert [a["alert_id"] for a in s.query(causes=["agriculture"])] == ["A2"]
    assert [a["alert_id"] for a in s.query(levels=["alert"], priorities=["high"])] == ["A1"]
    s.upsert({**_rec("A1"), "area_ha": 5.0}, "merged")                   # update keeps status / created_at
    a = s.get("A1")
    assert a["area_ha"] == 5.0 and a["status"] == "new" and a["created_at"]
    assert [h["event"] for h in s.history("A1")] == ["created", "merged"]
    near = s.candidates_near((-6.501, 34.099, -6.499, 34.101))
    assert [a["alert_id"] for a in near] == ["A1"]


def test_status_transitions(tmp_path):
    s = AlertStore(tmp_path / "a.sqlite")
    s.upsert(_rec("A1"))
    assert s.set_status("A1", "confirmed")["status"] == "confirmed"
    a = s.set_status("A1", "sent")
    assert a["status"] == "sent" and a["sent_at"]
    s.set_status("A1", "resolved")
    with pytest.raises(InvalidTransition):
        s.set_status("A1", "new")                                          # resolved is final
    s.upsert(_rec("A2"))
    with pytest.raises(InvalidTransition):
        s.set_status("A2", "resolved")                                     # new -> resolved not allowed
    s.set_status("A2", "false_alarm")
    assert s.set_status("A2", "new")["status"] == "new"                    # re-opened
    with pytest.raises(InvalidTransition):
        s.set_status("A2", "flying")


def test_feedback_updates_status(tmp_path):
    s = AlertStore(tmp_path / "a.sqlite")
    s.upsert(_rec("A1"))
    s.upsert(_rec("A2"))
    a = s.feedback("A1", "real", "seen in the field")
    assert a["user_feedback"] == "real" and a["status"] == "confirmed" and a["feedback_date"]
    b = s.feedback("A2", "false_alarm")
    assert b["status"] == "false_alarm"
    with pytest.raises(ValueError):
        s.feedback("A1", "maybe")
    st = s.stats()
    assert {r["user_feedback"]: r["n"] for r in st["feedback"]} == {"real": 1, "false_alarm": 1}


# --------------------------------------------------------------------- rules
def test_detection_confidence_rf_uses_probability():
    c, why = A.detection_confidence(0.90, 0.70, 5.0, 0.30, AC["confidence"], method="rf")
    assert c > 0.8 and "loss probability 0.90" in why
    weak, _ = A.detection_confidence(0.71, 0.70, 0.6, 0.0, AC["confidence"], method="rf")
    assert weak < 0.6                                     # just above the threshold, small, no NBR -> candidate


def test_detection_confidence():
    c, why = A.detection_confidence(0.50, 0.25, 5.0, 0.30, AC["confidence"])
    assert c == pytest.approx(1.0) and "confirms" in why
    c2, why2 = A.detection_confidence(0.30, 0.25, 0.5, 0.05, AC["confidence"])
    assert c2 < 0.3 and "does not confirm" in why2


def test_priority_rules():
    pc = AC["priority"]
    assert A.priority(25, 0.9, "fire", 0.8, pc)[0] == "high"
    assert A.priority(6, 0.7, "plantation_harvest", 0.9, pc)[0] == "medium"       # managed harvest: lower
    assert A.priority(0.6, 0.4, "plantation_harvest", 0.9, pc)[0] == "low"
    assert A.priority(1.5, 0.65, "urban_infrastructure", 0.7, pc)[0] == "high"     # small but urban
    lvl, why = A.priority(1.5, 0.65, "urban_infrastructure", 0.3, pc)              # cause too uncertain
    assert lvl == "low" and "cause" not in why


def test_is_duplicate():
    dc = AC["dedup"]
    a = box(0, 0, 100, 100)
    assert A.is_duplicate(box(10, 10, 110, 110), "2024-05-01", a, "2024-04-01", dc)       # IoU 0.68
    assert A.is_duplicate(box(0, 0, 40, 40), "2024-05-01", a, "2024-04-01", dc)           # inside
    assert not A.is_duplicate(box(90, 90, 190, 190), "2024-05-01", a, "2024-04-01", dc)   # small overlap
    assert not A.is_duplicate(box(10, 10, 110, 110), "2026-05-01", a, "2024-04-01", dc)   # too far in time
    assert not A.is_duplicate(box(200, 0, 300, 100), "2024-05-01", a, "2024-04-01", dc)


# ----------------------------------------------------- build_alerts + export
def test_build_alerts_dedup_idempotent_and_export(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["detection"]["gpkg"] = str(tmp_path / "d.gpkg")
    cfg["composites"]["dir"] = str(tmp_path / "comp")              # no composites -> default event window
    cfg["context"]["dir"] = str(tmp_path / "ctx")                  # no admin layer -> empty names
    cfg["alerts"]["dir"] = str(tmp_path / "alerts")
    x0, y0 = 360000, 3770000
    det = gpd.GeoDataFrame({
        "id": ["DS2024-00001", "DS2024-00002"], "year": [2024, 2024], "method": ["diff", "diff"],
        "window": ["spring", "spring"], "threshold": [0.25, 0.25], "area_ha": [4.0, 1.0],
        "mean_dNDVI": [0.5, 0.3], "mean_dNBR": [0.3, 0.05], "lon": [-6.5, -6.4], "lat": [34.1, 34.1],
        "cause": ["fire", "unknown"], "cause_confidence": [0.8, 0.2], "cause_reason": ["burnt", "weak"]},
        geometry=[box(x0, y0, x0 + 200, y0 + 200), box(x0 + 5000, y0, x0 + 5100, y0 + 100)], crs="EPSG:32629")
    det.to_file(cfg["detection"]["gpkg"], layer="detections", driver="GPKG")
    store = AlertStore(tmp_path / "alerts.sqlite")
    r1 = A.build_alerts(2024, "diff", "spring", cfg=cfg, store=store, thumbs=False)
    assert r1 == {"created": 2, "updated": 0, "n_detections": 2}
    r2 = A.build_alerts(2024, "diff", "spring", cfg=cfg, store=store, thumbs=False)   # rerun: idempotent
    assert r2["created"] == 0 and store.count() == 2
    a = store.get("A-DS2024-00001")
    assert a["level"] == "alert" and a["priority"] == "high" and a["first_detected_date"] == "2024-06-30"
    assert store.get("A-DS2024-00002")["level"] == "candidate"
    # a new detection of the same clearing (next run) is merged, not duplicated
    det2 = det.iloc[[0]].copy()
    det2["id"] = ["DD2024-00001"]
    det2["geometry"] = [box(x0 + 20, y0, x0 + 220, y0 + 200)]
    det2["method"] = ["diff"]
    gpd.GeoDataFrame(gpd.pd.concat([det, det2]), crs=det.crs).to_file(cfg["detection"]["gpkg"], layer="detections",
                                                                        driver="GPKG")
    r3 = A.build_alerts(2024, "diff", "spring", cfg=cfg, store=store, thumbs=False)
    assert r3["updated"] == 1 and store.count() == 2
    assert store.get("A-DS2024-00001")["detection_ids"] == "DD2024-00001,DS2024-00001"
    gj, csv = A.export(cfg, store, stamp="test")
    fc = json.loads(gj.read_text(encoding="utf-8"))
    props = fc["features"][0]["properties"]
    for k in ("alert_id", "cause", "cause_reason", "priority", "status", "first_detected_date", "lon", "lat"):
        assert k in props
    assert csv.read_text(encoding="utf-8").splitlines()[0].startswith("alert_id")
    out = A.notify(cfg, store, send=False)                                  # dry run only
    assert out.exists() and "A-DS2024-00001" in out.read_text(encoding="utf-8")
    assert "A-DS2024-00002" not in out.read_text(encoding="utf-8")         # candidates are not e-mailed
    assert store.get("A-DS2024-00001")["status"] == "new"                  # dry run does not mark as sent


# ------------------------------------------------------------------ dashboard
def test_dashboard_api(tmp_path):
    import threading
    import urllib.request

    from dashboard.app import make_server

    store = AlertStore(tmp_path / "a.sqlite")
    store.upsert(_rec("A1"))
    srv = make_server(CFG, store, port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"Maamora forest-loss alerts" in urllib.request.urlopen(base + "/").read()
        fc = json.loads(urllib.request.urlopen(base + "/api/alerts?cause=fire").read())
        assert [f["properties"]["alert_id"] for f in fc["features"]] == ["A1"]
        fc2 = json.loads(urllib.request.urlopen(base + "/api/alerts?cause=agriculture").read())
        assert fc2["features"] == []
        req = urllib.request.Request(base + "/api/feedback", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"alert_id": "A1", "verdict": "false_alarm"}).encode())
        assert json.loads(urllib.request.urlopen(req).read())["status"] == "false_alarm"
        assert store.get("A1")["user_feedback"] == "false_alarm"
        forged = urllib.request.Request(base + "/api/feedback", method="POST", headers={"Content-Type": "text/plain"},
                                        data=json.dumps({"alert_id": "A1", "verdict": "real"}).encode())
        with pytest.raises(urllib.error.HTTPError) as e:                    # what another website can send
            urllib.request.urlopen(forged)
        assert e.value.code == 415 and store.get("A1")["user_feedback"] == "false_alarm"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/thumbs/../../config.yaml")          # no path traversal
    finally:
        srv.shutdown()


def test_renumbered_detection_does_not_overwrite_other_alert(tmp_path):
    store = AlertStore(tmp_path / "a.sqlite")
    rec = {"area_ha": 4.0, "cause": "unknown", "cause_confidence": 0.0, "level": "alert", "priority": "low"}
    utm = "EPSG:32629"
    A.store_detection(store, CFG, "RS2025-00001", box(700000, 3780000, 700200, 3780200), utm, rec,
                      "2025-05-01", "2025-05-01", "2025-04-01")
    store.feedback("A-RS2025-00001", "false_alarm", "nothing on the ground")
    # next run: the numbering restarts, the same id now belongs to a polygon 20 km away
    aid, what = A.store_detection(store, CFG, "RS2025-00001", box(720000, 3790000, 720200, 3790200), utm, rec,
                                  "2025-06-01", "2025-06-01", "2025-04-01")
    assert (aid, what) == ("A-RS2025-00001-2", "created")
    assert store.count() == 2
    assert store.get(aid)["status"] == "new" and store.get(aid)["user_feedback"] is None
    assert store.get("A-RS2025-00001")["status"] == "false_alarm"


def test_is_duplicate_repairs_invalid_geometry():
    from shapely.geometry import Polygon

    bow = Polygon([(0, 0), (100, 100), (100, 0), (0, 100)])            # self-intersecting "bow tie"
    sq = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    assert not bow.is_valid
    assert A.is_duplicate(sq, "2024-05-01", bow, "2024-04-01", AC["dedup"]) in (True, False)   # no GEOS error


def test_notify_lists_only_recent_high_priority(tmp_path):
    import copy

    from shapely.geometry import box

    from agents.db import AlertStore

    cfg = copy.deepcopy(CFG)
    cfg["alerts"]["dir"] = str(tmp_path)
    cfg["alerts"]["email"] = {"priorities": ["high"], "max_alerts": 2}
    store = AlertStore(tmp_path / "a.sqlite")
    for i, (p, d) in enumerate([("high", "2024-05-01"), ("high", "2025-05-01"), ("high", "2023-05-01"),
                                ("low", "2025-05-02")]):
        store.upsert({"alert_id": f"A{i}", "detection_ids": f"A{i}", "priority": p, "level": "alert",
                      "geometry": box(-6.5, 34.1, -6.49, 34.11), "lon": -6.495, "lat": 34.105, "area_ha": 3.0,
                      "first_detected_date": d, "cause": "fire", "cause_confidence": 0.8,
                      "detection_confidence": 0.9})
    out = A.notify(cfg, store, send=False)
    body = out.read_text(encoding="utf-8")
    assert "A1" in body and "A0" in body and "<b>A2</b>" not in body and "<b>A3</b>" not in body
    assert "1 older high-priority alerts" in body and "1 low-priority alerts" in body
    assert all(a["status"] == "new" for a in store.query())                  # dry run changes nothing


def test_early_alert_then_annual_detection_merge(tmp_path):
    """Early single-image alert first (cause unknown); the annual detection of the same cut merges into it:
    one alert, early date kept, cause from the annual detection."""
    from shapely.geometry import box

    from agents.db import AlertStore

    store = AlertStore(tmp_path / "a.sqlite")
    utm = "EPSG:32629"
    early = box(380000, 3780000, 380200, 3780200)                           # 4 ha
    annual = box(380020, 3780000, 380220, 3780200)                          # same cut, shifted 20 m
    base = {"area_ha": 4.0, "year": 2024, "detection_confidence": 0.7, "detection_reason": "x",
            "priority": "medium", "priority_reason": "x", "level": "alert", "province": "", "region": ""}
    aid, what = A.store_detection(store, CFG, "EA2024-00001", early, utm,
                                  {**base, "method": "early", "cause": "unknown", "cause_confidence": 0.0,
                                   "cause_reason": "early"}, "2024-04-15", "2024-05-10", "2024-03-16")
    assert what == "created" and aid == "A-EA2024-00001"
    aid2, what2 = A.store_detection(store, CFG, "RS2024-00007", annual, utm,
                                    {**base, "method": "rf", "cause": "plantation_harvest", "cause_confidence": 0.8,
                                     "cause_reason": "dense canopy"}, "2024-06-24", "2024-06-24", "2023-06-30")
    a = store.get(aid)
    assert what2 == "merged" and aid2 == aid and store.count() == 1
    assert a["first_detected_date"] == "2024-04-15" and a["confirmed_date"] == "2024-05-10"
    assert a["cause"] == "plantation_harvest" and a["detection_ids"] == "EA2024-00001,RS2024-00007"
    assert 4.3 <= a["area_ha"] <= 4.5                                       # union of the two polygons
    assert A.store_detection(store, CFG, "RS2024-00007", annual, utm,      # same detection again: no change
                             {**base, "method": "rf", "cause": "plantation_harvest", "cause_confidence": 0.8,
                              "cause_reason": "dense canopy"}, "2024-06-24", "2024-06-24", "2023-06-30")[1] == "same"
