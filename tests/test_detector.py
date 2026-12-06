"""Offline tests of the detector and evaluation logic on small synthetic arrays."""

from __future__ import annotations

import numpy as np
import pytest
from affine import Affine

from agents import detector as D
from agents import evaluate as E
from agents.collector import NODATA


# ------------------------------------------------------------------ indices
def test_indices_known_values():
    b = {"B04": np.array([0.05, 0.1]), "B08": np.array([0.35, 0.1]),
         "B11": np.array([0.15, 0.3]), "B12": np.array([0.05, np.nan])}
    idx = D.compute_indices(b)
    np.testing.assert_allclose(idx["NDVI"], [0.75, 0.0], atol=1e-6)
    np.testing.assert_allclose(idx["NDMI"], [0.4, -0.5], atol=1e-6)
    assert idx["NBR"][0] == pytest.approx(0.75)
    assert np.isnan(idx["NBR"][1])                         # NaN input -> NaN


def test_normalized_difference_zero_sum_is_nan():
    assert np.isnan(D.normalized_difference(np.array([0.0]), np.array([0.0]))[0])


def test_int16_round_trip_and_nodata():
    x = np.array([0.1234, -0.5, np.nan], np.float32)
    s = D.to_int16(x)
    assert s.dtype == np.int16 and s[2] == NODATA
    back = D.to_float(s)
    np.testing.assert_allclose(back[:2], [0.1234, -0.5], atol=1e-4)
    assert np.isnan(back[2])


def test_median_composite_ignores_clouds_and_counts_obs():
    stack = np.array([[[100, NODATA]], [[300, NODATA]], [[NODATA, NODATA]], [[200, 50]]], np.int16)
    med, nobs = D.median_composite(stack, min_obs=1)
    np.testing.assert_array_equal(med, [[200, 50]])
    np.testing.assert_array_equal(nobs, [[3, 1]])
    med2, _ = D.median_composite(stack, min_obs=2)
    assert med2[0, 1] == NODATA                            # only 1 valid image < min_obs


# ------------------------------------------------------------------ scores
def test_diff_score_sign():
    np.testing.assert_allclose(D.diff_score(np.array([0.8, 0.6]), np.array([0.3, 0.7])), [0.5, -0.1], atol=1e-6)


def test_zscore_values_floor_and_min_years():
    base = np.array([[0.70, 0.80, 0.70], [0.72, 0.80, np.nan], [0.68, 0.80, np.nan]], np.float32)
    cur = np.array([0.40, 0.70, 0.30], np.float32)
    z = D.zscore(base, cur, min_years=2, min_std=0.03)
    # pixel 0: mean 0.70, std 0.02 -> floored to 0.03 -> z = -10
    assert z[0] == pytest.approx(-10.0, abs=1e-4)
    # pixel 1: std 0 (stable) -> floor 0.03 -> z = -3.33
    assert z[1] == pytest.approx(-0.1 / 0.03, abs=1e-4)
    # pixel 2: one baseline year only -> NaN
    assert np.isnan(z[2])


def test_zscore_uses_sample_std():
    base = np.array([[0.5], [0.7], [0.9]], np.float32)     # mean 0.7, sample std 0.2
    z = D.zscore(base, np.array([0.3], np.float32), min_years=2, min_std=0.0)
    assert z[0] == pytest.approx(-2.0, abs=1e-5)


def test_combine_z_modes():
    a = np.array([-3.0, -3.0, np.nan])
    b = np.array([-1.0, -4.0, -5.0])
    np.testing.assert_allclose(D.combine_z([a, b], "both")[:2], [-1.0, -3.0])
    assert np.isnan(D.combine_z([a, b], "both")[2])
    np.testing.assert_allclose(D.combine_z([a, b], "either"), [-3.0, -4.0, -5.0])
    with pytest.raises(ValueError):
        D.combine_z([a, b], "xx")


# ------------------------------------------------------------ clean / polygons
def test_clean_mask_opening_and_min_area():
    m = np.zeros((40, 40), bool)
    m[2:12, 2:12] = True          # 100 px block -> kept
    m[20:26, 20:26] = True        # 36 px block -> removed (< 50)
    m[30, 5:35] = True            # 1-px line -> removed by the opening
    out = D.clean_mask(m, opening_radius=1, min_pixels=50)
    assert out[2:12, 2:12].all()
    assert not out[20:26, 20:26].any()
    assert not out[30].any()
    assert out.sum() == 100


def test_clean_mask_without_opening_keeps_thin_large_patch():
    m = np.zeros((10, 80), bool)
    m[5, 5:70] = True             # 65 px thin line
    assert D.clean_mask(m, opening_radius=0, min_pixels=50).sum() == 65
    assert D.clean_mask(m, opening_radius=1, min_pixels=50).sum() == 0


def test_polygonize_areas_and_stats():
    m = np.zeros((30, 30), bool)
    m[0:10, 0:10] = True          # 100 px = 1 ha
    m[20:25, 20:30] = True        # 50 px = 0.5 ha
    val = np.where(m, 0.3, np.nan).astype(np.float32)
    val[20:25, 20:30] = 0.5
    tr = Affine(10, 0, 500000, 0, -10, 3800000)
    gdf = D.polygonize(m, tr, "EPSG:32629", {"dNDVI": val})
    gdf = gdf.sort_values("area_ha").reset_index(drop=True)
    assert len(gdf) == 2
    np.testing.assert_allclose(gdf["area_ha"], [0.5, 1.0])
    np.testing.assert_allclose(gdf.geometry.area / 1e4, [0.5, 1.0])
    np.testing.assert_allclose(gdf["mean_dNDVI"], [0.5, 0.3], atol=1e-6)
    assert gdf["lon"].between(-10, -8).all() and gdf["lat"].between(33, 35).all()


def test_polygonize_empty():
    gdf = D.polygonize(np.zeros((5, 5), bool), Affine(10, 0, 0, 0, -10, 0), "EPSG:32629", {"dNDVI": np.zeros((5, 5))})
    assert len(gdf) == 0 and "area_ha" in gdf


def test_flags_from_score_threshold_forest_and_area():
    cfg = {"detection": {"min_area_ha": 0.5, "opening_radius_px": 1}, "grid": {"resolution": 10}}
    score = np.zeros((30, 30), np.float32)
    score[0:10, 0:10] = 0.4
    score[15:25, 15:25] = 0.4
    forest = np.ones_like(score, bool)
    forest[15:25, 15:25] = False                           # second block outside the forest
    flags = D.flags_from_score(score, 0.25, forest, cfg)
    assert flags.sum() == 100 and flags[0:10, 0:10].all()


# ------------------------------------------------------------- early mode
def test_alert_state_confirm_and_expire():
    first = np.zeros(3, np.int32)
    conf = np.zeros(3, np.int32)
    D.update_alert_state(first, conf, np.array([1, 1, 0], bool), day=100)
    D.update_alert_state(first, conf, np.array([1, 0, 1], bool), day=120)   # px0 confirmed in 20 d
    np.testing.assert_array_equal(first, [100, 100, 120])
    np.testing.assert_array_equal(conf, [120, 0, 0])
    D.update_alert_state(first, conf, np.array([0, 1, 0], bool), day=140)   # px1: 40 d > 30 -> expired, new
    np.testing.assert_array_equal(first, [100, 140, 120])
    np.testing.assert_array_equal(conf, [120, 0, 0])
    D.update_alert_state(first, conf, np.array([0, 1, 1], bool), day=150)   # px1 & px2 confirmed
    np.testing.assert_array_equal(conf, [120, 150, 150])


def test_day_numbers():
    assert D.day_number("2021-01-01") == 1
    assert D.from_day_number(D.day_number("2024-05-17")).isoformat() == "2024-05-17"


# ------------------------------------------------------------------ metrics
def test_prf_and_pixel_metrics():
    assert E.prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    pred = np.array([1, 1, 0, 0, 1], bool)
    ref = np.array([1, 0, 1, 0, 1], bool)
    valid = np.array([1, 1, 1, 1, 0], bool)                # last pixel ignored
    m = E.pixel_metrics(pred, ref, valid)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


def test_object_metrics():
    ref = np.zeros((20, 40), bool)
    ref[0:10, 0:10] = True        # ref object A (100 px), found
    ref[0:10, 20:30] = True       # ref object B (100 px), missed
    ref[15, 35] = True            # tiny ref object (< min) ignored in recall
    pred = np.zeros_like(ref)
    pred[5:12, 5:12] = True       # overlaps A -> correct
    pred[15:20, 0:5] = True       # false alarm
    m = E.object_metrics(pred, ref, np.ones_like(ref), min_ref_px=50)
    assert (m["n_pred"], m["n_pred_correct"], m["n_ref"], m["n_ref_found"]) == (2, 1, 2, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_pr_curve_matches_direct_count():
    rng = np.random.default_rng(0)
    score = rng.normal(size=(50, 50)).astype(np.float32)
    ref = score + rng.normal(scale=0.7, size=score.shape) > 1.0
    score[0, :5] = np.nan
    valid = np.ones_like(ref)
    for row in E.pr_curve(score, ref, valid, np.array([-0.5, 0.0, 0.8, 1.5])):
        pred = np.nan_to_num(score, nan=-np.inf) > row["threshold"]
        direct = E.pixel_metrics(pred, ref, valid)
        assert (row["tp"], row["fp"], row["fn"]) == (direct["tp"], direct["fp"], direct["fn"])


def test_best_operating_point_and_delays_and_points():
    rows = [{"threshold": 0.1, "f1": 0.3}, {"threshold": 0.2, "f1": 0.5}, {"threshold": 0.3, "f1": 0.5}]
    assert E.best_operating_point(rows)["threshold"] == 0.3
    ref_day = np.array([100, 200, 0, 150])
    d = E.delays_days(180, ref_day, np.array([1, 1, 1, 0], bool))
    np.testing.assert_array_equal(d, [80, -20])            # no DIST date -> ignored; masked out
    a = E.points_agreement(["loss", "no_loss", "loss", "unsure", ""], [True, True, False, True, True])
    assert (a["n_labelled"], a["tp"], a["fp"], a["fn"]) == (3, 1, 1, 1)


# --------------------------------------------- end-to-end on a tiny synthetic grid
def _write(path, arrs, names, tr, nodata=NODATA, tags=None):
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.stack(arrs)
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0],
                       dtype=a.dtype.name, crs="EPSG:32629", transform=tr, nodata=nodata) as d:
        d.write(a)
        d.descriptions = tuple(names)
        if tags:
            d.update_tags(**tags)


def test_detect_and_evaluate_end_to_end(tmp_path):
    """Synthetic composites 2021-2023: a 20x20 px clear-cut appears in 2023 -> one polygon, F1 = 1."""
    H = W = 60
    tr = Affine(10, 0, 500000, 0, -10, 3800000)
    rng = np.random.default_rng(1)
    cfg = {
        "grid": {"resolution": 10},
        "composites": {"dir": str(tmp_path / "comp"), "years": [2021, 2022, 2023],
                       "windows": {"spring": ["04-01", "06-30"]}, "default_window": "spring"},
        "detection": {"dir": str(tmp_path / "det"), "gpkg": str(tmp_path / "det" / "d.gpkg"),
                      "diff": {"index": "NDVI", "threshold": 0.25},
                      "zscore": {"indices": ["NDVI", "NBR"], "combine": "both", "threshold": 2.0,
                                 "min_baseline_years": 2, "min_std": 0.03},
                      "min_area_ha": 0.5, "opening_radius_px": 1},
        "reference": {"forest_mask": {"path": str(tmp_path / "forest.tif")},
                      "dist": {"dir": str(tmp_path / "dist")}},
        "labels": {"dir": str(tmp_path / "labels"), "manual_points": str(tmp_path / "none.geojson")},
        "evaluation": {"year_tolerance": 1, "diff_thresholds": [0.1, 0.25, 0.4], "zscore_thresholds": [1, 2, 3]},
    }
    for y in (2021, 2022, 2023):
        ndvi = 0.7 + rng.normal(scale=0.01, size=(H, W))
        nbr = 0.4 + rng.normal(scale=0.01, size=(H, W))
        if y == 2023:
            ndvi[10:30, 10:30] = 0.2
            nbr[10:30, 10:30] = -0.1
        refl = [np.full((H, W), 500, np.int16)] * 6
        bands = refl + [D.to_int16(ndvi), D.to_int16(nbr), D.to_int16(nbr), np.full((H, W), 3, np.int16)]
        _write(D.composite_path(cfg, y, "spring"), bands, D.COMPOSITE_BANDS, tr, tags={"dates": f"{y}-05-20"})
    _write(tmp_path / "forest.tif", [np.ones((H, W), np.uint8)], ["forest"], tr, nodata=None)
    for y in (2022, 2023):
        lab = np.zeros((H, W), np.uint8)
        if y == 2023:
            lab[10:30, 10:30] = 1
        _write(tmp_path / "labels" / f"loss_{y}.tif", [lab], ["loss"], tr, nodata=255)

    for method in ("diff", "zscore"):
        gdf = D.detect(2023, method, cfg=cfg)
        assert len(gdf) == 1
        assert gdf["area_ha"].iloc[0] == pytest.approx(4.0)
        assert gdf["mean_dNDVI"].iloc[0] == pytest.approx(0.5, abs=0.02)
        assert gdf["status"].iloc[0] == "candidate"
    import geopandas as gpd

    stored = gpd.read_file(cfg["detection"]["gpkg"], layer="detections")
    assert sorted(stored["method"]) == ["diff", "zscore"]
    D.detect(2023, "diff", cfg=cfg)                           # re-run replaces, no duplicates
    assert len(gpd.read_file(cfg["detection"]["gpkg"], layer="detections")) == 2

    res = E.evaluate(2023, cfg=cfg, make_plot=False)
    for method in ("diff", "zscore"):
        op = res["methods"][method]["operating_point"]
        assert op["px_strict_f1"] == pytest.approx(1.0)
        assert op["obj_season_precision"] == 1.0 and op["obj_season_recall"] == 1.0
    with pytest.raises(RuntimeError):
        D.detect(2021, "diff", cfg=cfg)                       # no 2020 composite


def test_early_detect_end_to_end(tmp_path):
    """A cut appears on 2023-05-01 and is seen again on 2023-05-20 -> confirmed alert with both dates."""
    H = W = 40
    tr = Affine(10, 0, 500000, 0, -10, 3800000)
    cfg = {
        "grid": {"resolution": 10},
        "storage": {"index": str(tmp_path / "index.csv")},
        "composites": {"dir": str(tmp_path / "comp"), "years": [2021, 2022, 2023],
                       "windows": {"spring": ["04-01", "06-30"]}, "default_window": "spring"},
        "detection": {"dir": str(tmp_path / "det"), "gpkg": str(tmp_path / "det" / "d.gpkg"), "min_area_ha": 0.5,
                      "opening_radius_px": 1,
                      "early": {"window": "spring", "threshold": 0.25, "confirm_days": 30, "min_baseline_years": 1}},
        "reference": {"forest_mask": {"path": str(tmp_path / "forest.tif")}},
    }
    ndvi_ok = np.full((H, W), 0.7, np.float32)
    for y in (2021, 2022):
        bands = [np.full((H, W), 500, np.int16)] * 6 + [D.to_int16(ndvi_ok)] * 3 + [np.full((H, W), 3, np.int16)]
        _write(D.composite_path(cfg, y, "spring"), bands, D.COMPOSITE_BANDS, tr)
    _write(tmp_path / "forest.tif", [np.ones((H, W), np.uint8)], ["forest"], tr, nodata=None)
    rows = []
    for d, cut in (("2023-04-10", False), ("2023-05-01", True), ("2023-05-20", True), ("2023-07-15", True)):
        b04 = np.full((H, W), 400, np.int16)       # NDVI = (2266-400)/(2266+400) = 0.70
        b08 = np.full((H, W), 2266, np.int16)
        if cut:
            b04[5:20, 5:20] = 1500                  # NDVI ~ 0.20 -> drop 0.5
        p = tmp_path / "raw" / f"S2L2A_{d}.tif"
        _write(p, [b04, b08], ["B04", "B08"], tr)
        rows.append({"date": d, "status": "ok", "path": str(p)})
    import pandas as pd

    pd.DataFrame(rows).to_csv(cfg["storage"]["index"], index=False)
    gdf = D.early_detect("2023-04-01", "2023-12-31", cfg=cfg)   # 07-15 is outside the spring window
    assert len(gdf) == 1
    r = gdf.iloc[0]
    assert r["first_date"] == "2023-05-01" and r["confirmed_date"] == "2023-05-20"
    assert r["status"] == "confirmed" and r["area_ha"] == pytest.approx(2.25)
