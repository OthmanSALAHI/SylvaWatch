"""Offline tests of the cause classifier (Phase 6): features and rules on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from agents import classifier as C
from agents import context as X
from agents import features as F
from agents.common import load_config

CFG = load_config()
RC = CFG["cause"]


# ----------------------------------------------------------------- features
def test_shape_metrics_rectangle_and_irregular():
    r = F.shape_metrics(box(0, 0, 400, 100))
    assert r["rectangularity"] == pytest.approx(1.0)
    assert r["elongation"] == pytest.approx(4.0)
    assert r["compactness"] == pytest.approx(4 * np.pi * 40000 / 1000 ** 2)
    star = Polygon([(0, 0), (50, 200), (100, 0), (300, 60), (120, 120), (300, 250), (50, 300), (-150, 150)])
    assert F.shape_metrics(star)["rectangularity"] < 0.75


def test_ndbi_bsi_values():
    b = {"B02": np.array([0.05]), "B04": np.array([0.10]), "B08": np.array([0.20]), "B11": np.array([0.30])}
    assert F.ndbi(b)[0] == pytest.approx(0.2)
    assert F.bsi(b)[0] == pytest.approx((0.40 - 0.25) / 0.65)


def test_regrowth_share():
    before = np.array([0.7, 0.7, 0.5])
    after = np.array([0.3, 0.3, 0.5])
    later = np.array([0.5, 0.3, 0.6])
    r = F.regrowth_share(before, after, later)
    np.testing.assert_allclose(r[:2], [0.5, 0.0])
    assert np.isnan(r[2])                               # no drop -> undefined


def test_zonal_mean_and_min():
    lab = np.array([[1, 1, 2], [0, 2, 2]])
    v = np.array([[1.0, 3.0, 5.0], [9.0, np.nan, 1.0]])
    np.testing.assert_allclose(F.zonal_mean(v, lab, 2), [2.0, 3.0])
    np.testing.assert_allclose(F.zonal_min(v, lab, 2), [1.0, 1.0])


def test_distance_raster():
    m = np.zeros((1, 5), bool)
    m[0, 0] = True
    np.testing.assert_allclose(F.distance_raster(m, 10)[0], [0, 10, 20, 30, 40])
    assert np.isinf(F.distance_raster(np.zeros((2, 2), bool), 10)).all()


def test_plantation_approx_closing_and_domain():
    ly = np.zeros((20, 20), np.uint8)
    ly[5:15, 5:15] = 12                                 # clear-cut in 2012
    ly[9, 9] = 0                                        # hole inside the block
    ly[0:3, 0:3] = 23                                   # 2023 loss: not a past rotation
    dom = np.ones_like(ly, bool)
    dom[:, 18:] = False
    m = X.plantation_approx(ly, dom, 1, 20, close_px=1)
    assert m[9, 9] and m[5:15, 5:15].all() and not m[0:3, 0:3].any() and not m[:, 18:].any()


# ------------------------------------------------------------------- rules
BASE = dict(dNDVI=0.35, dNBR=0.30, dNDMI=0.2, ndvi_after=0.3, nbr_after=0.1, ndbi_after=-0.1, bsi_after=0.0,
            ndvi_next=np.nan, regrowth=np.nan, ndvi_dry_after=np.nan, seasonal_amp=np.nan, area_ha=3.0,
            compactness=0.6, rectangularity=0.55, elongation=1.5, plantation_frac=0.0, ndvi_dry_before=0.35, wc_crop_frac=0.0,
            wc_built_frac=0.0, dist_crop_m=2000, dist_built_m=2000, dist_road_m=500, burnt_effis=0, effis_overlap=0.0)


def run(**kw):
    return C.classify_features({**BASE, **kw}, RC)


def test_rule_plantation_harvest():
    r = run(ndvi_dry_before=0.6, plantation_frac=0.3, rectangularity=0.85, regrowth=0.5, area_ha=6.0)
    assert r["cause"] == "plantation_harvest" and r["cause_confidence"] > 0.7
    assert "rectangularity 0.85" in r["cause_reason"] and r["cause_reason"].startswith("Likely plantation harvest")


def test_rule_fire_with_effis():
    r = run(burnt_effis=1, dNBR=0.6, dNDVI=0.3, nbr_after=-0.15, rectangularity=0.35)
    assert r["cause"] == "fire" and "EFFIS" in r["cause_reason"]


def test_rule_fire_inside_burnt_area_beats_degradation():
    """Understorey fire mapped by EFFIS on the polygon: moderate drops, but the burnt area decides
    (case RS2024-00480 on the real data)."""
    r = run(burnt_effis=1, effis_overlap=0.8, dNDVI=0.22, dNBR=0.23, nbr_after=-0.16, rectangularity=0.56,
            area_ha=28.0, regrowth=0.1)
    assert r["cause"] == "fire" and "80% of the polygon inside an EFFIS burnt area" in r["cause_reason"]


def test_effis_overlap_share(tmp_path):
    import copy
    from datetime import date

    import geopandas as gpd
    from shapely.geometry import box

    from agents import features as F

    cfg = copy.deepcopy(CFG)
    cfg["context"]["dir"] = str(tmp_path)
    gpd.GeoDataFrame({"FIREDATE": ["2024-05-11"]}, geometry=[box(0, 0, 100, 100)], crs="EPSG:32629").to_file(
        tmp_path / "effis_burnt.gpkg")
    polys = gpd.GeoDataFrame(geometry=[box(50, 0, 150, 100), box(500, 500, 600, 600)], crs="EPSG:32629")
    ov = F.fire_evidence(polys, cfg, date(2023, 6, 30), date(2024, 6, 20), overlap=True)
    assert np.allclose(ov, [0.5, 0.0])
    assert list(F.fire_evidence(polys, cfg, date(2023, 6, 30), date(2024, 6, 20))) == [1, 1]   # both within 1 km


def test_rule_agriculture():
    r = run(dist_crop_m=50, seasonal_amp=0.3, wc_crop_frac=0.6, regrowth=0.05)
    assert r["cause"] == "agriculture" and "crop-like seasonal cycle" in r["cause_reason"]


def test_rule_urban():
    r = run(dist_built_m=20, ndbi_after=0.12, bsi_after=0.2, dist_road_m=30, regrowth=0.0)
    assert r["cause"] == "urban_infrastructure"


def test_rule_degradation():
    r = run(dNDVI=0.18, area_ha=0.8, rectangularity=0.35, dNBR=0.1)
    assert r["cause"] == "degradation_other"


def test_unknown_when_evidence_is_weak():
    r = run(dNDVI=0.5, dNBR=0.2, rectangularity=0.62, area_ha=3.0)   # big drop, no context evidence
    assert r["cause"] == "unknown" and r["cause_reason"].startswith("Cause unknown")


def test_missing_trajectory_lowers_confidence():
    full = run(ndvi_dry_before=0.6, plantation_frac=0.3, rectangularity=0.85, regrowth=0.5, area_ha=6.0)
    partial = run(ndvi_dry_before=0.6, plantation_frac=0.3, rectangularity=0.85, regrowth=np.nan, area_ha=6.0)
    assert partial["cause"] == "plantation_harvest"
    assert partial["cause_confidence"] < full["cause_confidence"]


def test_classify_frame_columns():
    df = pd.DataFrame([{**BASE, "id": "a", "ndvi_dry_before": 0.6, "rectangularity": 0.9, "regrowth": 0.5},
                       {**BASE, "id": "b"}])
    out = C.classify_frame(df, RC)
    assert {"cause", "cause_confidence", "cause_reason", "score_fire"} <= set(out.columns)
    assert out.loc[0, "cause"] == "plantation_harvest"


# ------------------------------------------------------------ cause labelling
def test_sample_for_causes_balanced_and_save(tmp_path):
    import pandas as pd

    from agents.labeling import sample_for_causes, save_cause_label

    det = pd.DataFrame({"id": [f"D{i}" for i in range(30)],
                        "cause": ["plantation_harvest"] * 24 + ["fire"] * 3 + ["urban_infrastructure"] * 3})
    ids = sample_for_causes(det, n=9)
    got = det.set_index("id").loc[ids, "cause"].value_counts().to_dict()
    assert got == {"plantation_harvest": 3, "fire": 3, "urban_infrastructure": 3}
    p = tmp_path / "cause_labels.csv"
    save_cause_label(p, "D1", "fire")
    df = save_cause_label(p, "D1", "plantation_harvest", "relabelled")     # replaces, no duplicate
    assert len(df) == 1 and df.iloc[0]["cause_label"] == "plantation_harvest"
    with pytest.raises(ValueError):
        save_cause_label(p, "D2", "aliens")


def test_built_patches_drop_roads_keep_villages():
    m = np.zeros((60, 60), bool)
    m[30, :] = True                      # 1-pixel road
    m[10:12, :] = True                   # 2-pixel track
    m[40:55, 5:20] = True                # 15 x 15 px village (2.25 ha)
    m[40:45, 40:45] = True               # 5 x 5 px hamlet (0.25 ha) -> below 1 ha
    out = F.built_patches(m, {"built_min_ha": 1.0})
    assert not out[30].any() and not out[10:12].any()
    assert out[40:55, 5:20].all() and not out[40:45, 40:45].any()
