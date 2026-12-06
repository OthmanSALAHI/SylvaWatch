"""Phase 8: pipeline runner (retries, state, idempotence) and supervisor guards, on synthetic data."""

from __future__ import annotations

import copy
import json
import time

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import Affine

from agents import detector as D
from agents.common import load_config
from orchestrator import pipeline as P
from orchestrator import supervisor as S

CFG = load_config()


# ------------------------------------------------------------------ runner
def test_run_step_retries_then_succeeds():
    run = P.Run("t")
    calls = {"n": 0}
    waits = []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("network down")
        return 42

    r = P.run_step(run, "flaky", flaky, retries=2, delay_s=1, sleep=waits.append)
    assert r.status == "ok" and r.detail == 42 and r.attempts == 3 and waits == [1, 2]   # back-off doubles
    r2 = P.run_step(run, "broken", lambda: 1 / 0, retries=1, delay_s=0, sleep=lambda s: None)
    assert r2.status == "failed" and "ZeroDivisionError" in r2.error and r2.attempts == 2


def test_state_signature_and_freshness(tmp_path):
    st = P.load_state(tmp_path / "state.json")
    sig = P.signature(["2024-05-01"], 1)
    assert not P.is_fresh(st, "composite/2024/spring", sig)
    P.mark(st, "composite/2024/spring", sig)
    P.save_state(st, tmp_path / "state.json")
    st2 = P.load_state(tmp_path / "state.json")
    assert P.is_fresh(st2, "composite/2024/spring", sig)
    assert not P.is_fresh(st2, "composite/2024/spring", P.signature(["2024-05-01", "2024-06-10"], 1))


# -------------------------------------------------------------- supervisor
def test_rule_decisions():
    sc = CFG["supervisor"]
    assert S.rule_decision(95, sc)[0] == "use"
    assert S.rule_decision(10, sc)[0] == "wait"
    assert S.rule_decision(50, sc)[0] == "ask"


def test_summary_template_and_number_guard():
    a = {"alert_id": "A-1", "area_ha": 12.34, "first_detected_date": "2024-06-24", "event_start": "2024-04-10",
         "lat": 34.2035, "lon": -6.545, "province": "Kénitra", "cause": "fire", "cause_confidence": 0.82,
         "priority": "high", "priority_reason": "large (3); fire (3)", "detection_confidence": 0.9}
    f = S.alert_facts(a)
    t = S.template_summary(f)
    assert "incendie" in t and "12.3 ha" in t and "haute" in t and S.numbers_ok(t, f)
    assert S.numbers_ok("Incendie probable (82 %) sur 12,34 ha le 2024-06-24.", f)
    assert not S.numbers_ok("Incendie de 250 ha détecté le 2024-06-24.", f)          # invented number


def test_summaries_without_key_use_template(tmp_path, monkeypatch):
    from shapely.geometry import box

    from agents.db import AlertStore

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(S, "load_env", lambda: None)
    store = AlertStore(tmp_path / "a.sqlite")
    base = {"geometry": box(-6.5, 34.1, -6.49, 34.11), "lon": -6.495, "lat": 34.105, "area_ha": 8.0,
            "first_detected_date": "2024-06-24", "cause": "fire", "cause_confidence": 0.8, "level": "alert"}
    store.upsert({"alert_id": "H", "detection_ids": "H", "priority": "high", **base})
    store.upsert({"alert_id": "L", "detection_ids": "L", "priority": "low", **base})
    n = S.summarise_alerts(CFG, store=store, use_llm=True)
    assert n == {"llm": 0, "template": 1, "rejected": 0}
    assert "incendie" in store.get("H")["summary_fr"] and not store.get("L")["summary_fr"]
    assert store.get("H")["cause"] == "fire" and store.get("H")["priority"] == "high"   # never changed


class FakeLLM:
    """Scripted chat client: asks for get_alert, then answers with the given text."""

    def __init__(self, final):
        self.final, self.turn = final, 0

    def chat(self, messages, tools=None):
        self.turn += 1
        if self.turn == 1:
            return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "get_alert", "arguments": json.dumps({"alert_id": "H"})}}]}
        assert messages[-1]["role"] == "tool" and json.loads(messages[-1]["content"])["area_ha"] == 8.0
        return {"content": self.final}


def test_llm_summary_tool_loop_and_rejection(tmp_path, monkeypatch):
    from shapely.geometry import box

    from agents.db import AlertStore

    store = AlertStore(tmp_path / "a.sqlite")
    store.upsert({"alert_id": "H", "detection_ids": "H", "priority": "high", "level": "alert", "area_ha": 8.0,
                  "geometry": box(-6.5, 34.1, -6.49, 34.11), "lon": -6.495, "lat": 34.105, "cause": "fire",
                  "cause_confidence": 0.8, "first_detected_date": "2024-06-24"})
    monkeypatch.setattr(S, "get_client", lambda cfg, use: FakeLLM("Incendie probable sur 8 ha (2024-06-24)."))
    assert S.summarise_alerts(CFG, store=store)["llm"] == 1
    assert store.get("H")["summary_fr"].startswith("Incendie probable sur 8 ha")
    monkeypatch.setattr(S, "get_client", lambda cfg, use: FakeLLM("Incendie de 300 ha, 40 maisons menacées."))
    n = S.summarise_alerts(CFG, store=store, redo=True)
    assert n["rejected"] == 1 and n["template"] == 1                     # hallucinated numbers -> template


# ------------------------------------------------------------ end to end
def _write_image(path, ndvi_cut: bool, H, W, tr):
    import rasterio

    # reflectances giving NDVI 0.70 (forest) or ~0.15 (cut) and a matching NBR drop
    b = {"B02": 300, "B03": 500, "B04": 400, "B08": 2266, "B11": 1500, "B12": 800}
    arrs = {k: np.full((H, W), v, np.int16) for k, v in b.items()}
    if ndvi_cut:
        arrs["B04"][8:28, 8:28] = 1700
        arrs["B08"][8:28, 8:28] = 2300
        arrs["B12"][8:28, 8:28] = 2600
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=6, dtype="int16", crs="EPSG:32629",
                       transform=tr, nodata=-32768) as d:
        for i, k in enumerate(D.REFL_BANDS):
            d.write(arrs[k], i + 1)
        d.descriptions = D.REFL_BANDS


def test_pipeline_end_to_end_idempotent(tmp_path):
    """2 synthetic images per year 2023-2024, a 4 ha cut in 2024 -> 1 detection, 1 alert; rerun does nothing."""
    import rasterio

    t0 = time.perf_counter()
    H = W = 60
    tr = Affine(10, 0, 380000, 0, -10, 3780000)
    cfg = copy.deepcopy(CFG)
    cfg["storage"]["index"] = str(tmp_path / "index.csv")
    cfg["aoi"]["forest_mask"] = str(tmp_path / "none.geojson")             # no domain blanking
    cfg["composites"].update(dir=str(tmp_path / "comp"), years=[2023, 2024])
    cfg["detection"].update(dir=str(tmp_path / "det"), gpkg=str(tmp_path / "det" / "d.gpkg"))
    cfg["reference"]["forest_mask"]["path"] = str(tmp_path / "forest.tif")
    cfg["reference"]["worldcover"]["path"] = str(tmp_path / "none_wc.tif")
    cfg["context"]["dir"] = str(tmp_path / "ctx")
    cfg["cause"].update(features=str(tmp_path / "det" / "features.csv"), labels=str(tmp_path / "labels.csv"),
                        detector_method="diff")
    cfg["alerts"].update(dir=str(tmp_path / "alerts"), db=str(tmp_path / "alerts" / "a.sqlite"))
    cfg["orchestrator"].update(state=str(tmp_path / "state.json"), logs_dir=str(tmp_path / "logs"))
    rows = []
    for d in ("2023-04-20", "2023-05-30", "2024-04-25", "2024-05-25"):
        p = tmp_path / "raw" / f"S2L2A_{d}.tif"
        _write_image(p, d.startswith("2024"), H, W, tr)
        rows.append({"date": d, "status": "ok", "path": str(p), "valid_pct": 99.0})
    pd.DataFrame(rows).to_csv(cfg["storage"]["index"], index=False)
    with rasterio.open(tmp_path / "forest.tif", "w", driver="GTiff", width=W, height=H, count=1, dtype="uint8",
                       crs="EPSG:32629", transform=tr) as d:
        d.write(np.ones((H, W), np.uint8), 1)

    pipe = P.Pipeline(cfg, collect=False, thumbs=False, retries=0)
    run = pipe.incremental()
    st = {s.name: s.status for s in run.steps}
    assert run.status == "ok", [(s.name, s.error) for s in run.steps if s.error]
    assert st["composite/2023/spring"] == "ok" and st["detect/2024/spring/diff"] == "ok"
    assert st["alerts/2024/spring/diff"] == "ok" and st["export + outbox"] == "ok"
    from agents.db import AlertStore

    store = AlertStore(cfg["alerts"]["db"])
    alerts = store.query()
    assert len(alerts) == 1 and 3.5 <= alerts[0]["area_ha"] <= 4.5
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["last_image_date"] == "2024-05-25" and state["products"]["detect/2024/spring/diff"]["polygons"] == 1

    run2 = P.Pipeline(cfg, collect=False, thumbs=False, retries=0).incremental()   # idempotent rerun
    assert all(s.status == "skipped" for s in run2.steps), [(s.name, s.status) for s in run2.steps]
    assert len(store.query()) == 1
    assert list((tmp_path / "logs").glob("pipeline_*.log"))

    (tmp_path / "state.json").unlink()                                       # first run on existing files
    run3 = P.Pipeline(cfg, collect=False, thumbs=False, retries=0).incremental()
    st3 = {s.name: (s.status, s.detail) for s in run3.steps}
    assert st3["composite/2024/spring"] == ("skipped", "existing file, same images")
    assert st3["detect/2024/spring/diff"][0] == "ok" and len(store.query()) == 1   # same alert, not duplicated
    assert time.perf_counter() - t0 < 60


# ----------------------------------------------------------- replay (Phase 9)
def test_replay_object_timeline():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("replay", Path(__file__).parent.parent / "tools" / "replay.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    dates = ["2024-04-10", "2024-05-05", "2024-06-24", "2024-07-09"]
    # patch 1: intact, cloudy, cut seen, seen again (confirmed within 30 d) -> missed nothing
    # patch 2: intact, intact, missed (seen, not flagged), flagged
    valid = np.array([[1.0, 1.0], [0.1, 1.0], [1.0, 1.0], [1.0, 1.0]])
    flag = np.array([[0.0, 0.0], [0.0, 0.0], [0.9, 0.0], [0.8, 0.6]])
    t = R.object_timeline(dates, valid, flag, 30)
    assert t[0] == {"last_intact": "2024-04-10", "first_clear": "2024-06-24", "first_flag": "2024-06-24",
                    "confirmed": "2024-07-09", "n_clear_images": 3}
    assert t[1]["last_intact"] == "2024-06-24" and t[1]["first_flag"] == "2024-07-09"
    assert t[1]["first_clear"] == "2024-07-09" and t[1]["confirmed"] == ""
