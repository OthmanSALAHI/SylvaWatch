"""Tests of the reference-data logic (synthetic arrays) and of the grid alignment of the
real reference layers (skipped when the data has not been built yet)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio

from agents import labeling as LB
from agents import reference as R
from agents.common import load_config, project_path


# ---------------------------------------------------------------- forest masks
def test_hansen_forest_threshold_and_early_loss():
    tc = np.array([[10, 25, 30, 80]], np.uint8)
    ly = np.array([[0, 0, 15, 22]], np.uint8)        # 2015 = before window, 2022 = inside
    m = R.hansen_forest(tc, ly, 25, first_year=2021)
    np.testing.assert_array_equal(m, [[False, True, False, True]])


def test_combine_forest_union_domain_and_early_loss():
    a = np.array([[1, 0, 0, 1]], bool)
    b = np.array([[0, 1, 0, 1]], bool)
    dom = np.array([[1, 1, 1, 0]], bool)
    ly = np.array([[20, 0, 0, 0]], np.uint8)          # first pixel lost in 2020
    m = R.combine_forest({"a": a, "b": b}, ["a", "b"], dom, ly, 2021)
    np.testing.assert_array_equal(m, [[False, True, False, False]])
    with pytest.raises(KeyError):
        R.combine_forest({"a": a}, ["zzz"], dom, ly)


def test_worldcover_forest():
    np.testing.assert_array_equal(R.worldcover_forest(np.array([10, 20, 30])), [True, False, False])


# ------------------------------------------------------------------ labels
def test_loss_label():
    ly = np.array([[0, 23, 24, 23]], np.uint8)
    dm = np.array([[1, 1, 1, 2]], np.uint8)            # last pixel = water
    lab = R.loss_label(ly, dm, 2023)
    np.testing.assert_array_equal(lab, [[0, 1, 0, 255]])


# -------------------------------------------------------------------- DIST
def test_dist_dates():
    assert R.dist_date_to_date(1) == date(2021, 1, 1)
    assert R.date_to_dist_days("2024-04-10") == (date(2024, 4, 10) - date(2020, 12, 31)).days
    assert R.dist_date_to_date(R.date_to_dist_days("2025-07-14")) == date(2025, 7, 14)


def test_combine_dist_overlapping_tiles():
    # tile A sees pixels 0-2, tile B sees pixels 1-3 (255 / -1 = outside the tile)
    st_a = np.array([[6, 3, 0, 255]], np.uint8)
    dt_a = np.array([[100, 300, 0, -1]], np.int16)
    an_a = np.array([[50, 30, 0, 255]], np.uint8)
    st_b = np.array([[255, 6, 9, 0]], np.uint8)        # 9 = confirmed previous year -> ignored
    dt_b = np.array([[-1, 200, 50, 0]], np.int16)
    an_b = np.array([[255, 60, 40, 0]], np.uint8)
    conf, first, anom = R.combine_dist([st_a, st_b], [dt_a, dt_b], [an_a, an_b])
    np.testing.assert_array_equal(conf, [[1, 1, 0, 0]])
    np.testing.assert_array_equal(first, [[100, 200, 0, 0]])   # earliest date among tiles
    np.testing.assert_array_equal(anom, [[50, 60, 0, 0]])
    conf2, _, _ = R.combine_dist([np.array([[255]], np.uint8)], [np.array([[-1]], np.int16)],
                                 [np.array([[255]], np.uint8)])
    assert conf2[0, 0] == 255                                   # never observed


# ------------------------------------------------------------------ points
def test_sample_points_stratified_and_spaced():
    rng = np.random.default_rng(0)
    forest = np.ones((200, 200), bool)
    loss_year = np.zeros((200, 200), np.int16)
    loss_year[:100, :100] = 2022
    loss_year[100:, 100:] = 2023
    loss_any = loss_year > 0
    pts = R.sample_points(loss_any, loss_year, forest, n_loss=10, n_noloss=10,
                          years=[2022, 2023], seed=1, min_dist_px=10)
    loss = [p for p in pts if p["stratum"] == "hansen_loss"]
    no = [p for p in pts if p["stratum"] == "no_loss"]
    assert len(loss) == 10 and len(no) == 10
    assert sum(p["year"] == 2022 for p in loss) == 5
    assert all(loss_year[p["row"], p["col"]] == p["year"] for p in loss)
    assert all(not loss_any[p["row"], p["col"]] for p in no)
    rc = np.array([(p["row"], p["col"]) for p in pts])
    d = np.sqrt(((rc[:, None] - rc[None]) ** 2).sum(-1)) + np.eye(len(rc)) * 1e9
    assert d.min() >= 10
    _ = rng


# ---------------------------------------------------------------- labelling
def test_set_label_and_progress():
    recs = [dict(label="", cause="", comment="") for _ in range(3)]
    LB.set_label(recs, 1, "loss", "harvest", "clear-cut block")
    LB.set_label(recs, 2, "no_loss", "harvest")              # cause dropped for no_loss
    assert recs[1] == dict(label="loss", cause="harvest", comment="clear-cut block")
    assert recs[2]["cause"] == ""
    assert LB.progress(recs) == (2, 3)
    assert LB.next_unlabelled(recs, 1) == 0
    with pytest.raises(ValueError):
        LB.set_label(recs, 0, "maybe")
    LB.set_label(recs, 0, "unsure")
    assert LB.next_unlabelled(recs) is None


def test_stretch_rgb_fixed_and_nan_white():
    rgb = np.array([[[0.0, 0.125, np.nan]]], np.float32)
    out = LB.stretch_rgb(rgb, 0, 0.25)
    np.testing.assert_allclose(out, [[[0.0, 0.5, 1.0]]])


# ------------------------------------------------- alignment of real layers
CFG = load_config()
LAYERS = [
    "data/reference/hansen/treecover2000_10m.tif",
    "data/reference/hansen/lossyear_10m.tif",
    "data/reference/hansen/datamask_10m.tif",
    "data/reference/worldcover/worldcover_2021_10m.tif",
    "data/reference/forest_mask.tif",
    "data/reference/forest_mask_candidates.tif",
] + [f"data/labels/loss_{y}.tif" for y in CFG["labels"]["years"]] + [
    f"data/reference/dist_alert/dist_ann_{y}_10m.tif" for y in CFG["reference"]["dist"]["years"]]


@pytest.mark.parametrize("rel", LAYERS)
def test_reference_layer_on_project_grid(rel):
    path = project_path(rel)
    if not path.exists():
        pytest.skip(f"{rel} not built")
    grid = R.project_grid(CFG)
    with rasterio.open(path) as src:
        assert src.crs.to_string() == grid.crs
        assert src.transform.almost_equals(grid.transform)
        assert (src.height, src.width) == (grid.height, grid.width)


def test_reference_grid_matches_sentinel2_cogs():
    cogs = sorted(Path(project_path(CFG["storage"]["raw_dir"])).glob("S2L2A_*.tif"))
    if not cogs:
        pytest.skip("no Sentinel-2 COG collected")
    grid = R.project_grid(CFG)
    with rasterio.open(cogs[0]) as src:
        assert src.crs.to_string() == grid.crs
        assert src.transform.almost_equals(grid.transform)
        assert (src.height, src.width) == (grid.height, grid.width)


def test_dry_tree_and_regrown_early_loss():
    ndvi = np.array([[0.6, 0.3, np.nan, 0.5]], np.float32)
    dry = R.dry_tree(ndvi, 0.45)
    np.testing.assert_array_equal(dry, [[True, False, False, True]])
    ly = np.array([[15, 15, 0, 0]], np.uint8)                     # pixels 0-1 lost in 2015
    m = R.combine_forest({"d": dry, "s": np.array([[1, 1, 0, 0]], bool)}, ["d", "s"], None, ly, 2021,
                         regrown=dry)
    np.testing.assert_array_equal(m, [[True, False, False, True]])  # regrown coppice kept
