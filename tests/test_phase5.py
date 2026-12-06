"""Offline tests of the Phase 5 logic (splits, multi-index + drought correction, RF sampling,
embedding change) on small synthetic arrays. No download, no pretrained weights."""

from __future__ import annotations

import numpy as np
import pytest

from agents import embedding as EM
from agents import improved as I
from agents import rf as RF
from agents import splits as S


# ------------------------------------------------------------------ splits
def test_block_ids_numbering():
    ids = S.block_ids(5, 7, 3)                     # 2 x 3 blocks
    assert ids[0, 0] == 0 and ids[0, 3] == 1 and ids[0, 6] == 2 and ids[3, 0] == 3 and ids[4, 6] == 5
    assert ids.max() == 5


def test_deal_splits_fractions_and_balance():
    rng = np.random.default_rng(0)
    loss = rng.gamma(1.0, 50.0, size=100)
    elig = np.ones(100, bool)
    elig[:10] = False
    codes = S.deal_splits(loss, elig, {"train": 0.4, "val": 0.3, "test": 0.3}, seed=1)
    assert (codes[:10] == 0).all()
    n = {k: int((codes == v).sum()) for k, v in S.SPLITS.items() if v}
    assert n == {"train": 36, "val": 27, "test": 27}
    shares = {k: loss[codes == v].sum() / loss[elig].sum() for k, v in S.SPLITS.items() if v}
    assert abs(shares["val"] - 0.3) < 0.08 and abs(shares["test"] - 0.3) < 0.08   # loss balanced


# --------------------------------------------------- drought correction / multi
def test_robust_stats_ignores_outliers():
    d = np.r_[np.full(95, 0.10), np.full(5, 0.6)].astype(np.float32)
    med, s = I.robust_stats(d, np.ones_like(d, bool))
    assert med == pytest.approx(0.10) and s == pytest.approx(1e-6)       # MAD of a constant = floor


def test_global_drought_correction_removes_dry_year_shift():
    rng = np.random.default_rng(0)
    d = (0.15 + rng.normal(0, 0.03, (100, 100))).astype(np.float32)     # dry year: whole forest drops 0.15
    d[10:20, 10:20] += 0.4                                               # a real clear-cut
    forest = np.ones_like(d, bool)
    norm = I.normalized_drops({"NDVI": d}, forest, "global")["NDVI"]
    assert abs(np.median(norm)) < 0.05                                   # stable forest centred on 0
    assert norm[10:20, 10:20].mean() > 10                                # cut ~ +13 robust z
    assert (np.abs(norm[50:, 50:]) > 4).mean() < 0.01                    # almost no false alarm
    raw_flags = (d > 0.25).mean()                                        # absolute threshold flags more
    assert raw_flags > (norm > 4).mean()


def test_local_drought_offset_per_block():
    d = np.zeros((20, 20), np.float32)
    d[:, 10:] = 0.2                                                      # drought only in the east
    off = I.drought_offset(d, np.ones_like(d, bool), "local", block_px=10, min_px=50)
    assert off[0, 0] == pytest.approx(0.0) and off[0, 15] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        I.drought_offset(d, np.ones_like(d, bool), "weird")


def test_kth_largest_is_k_of_n_rule():
    stack = np.array([[5.0, 1.0, np.nan], [4.0, 6.0, 2.0], [0.0, 0.5, np.nan]])
    second = I.kth_largest(stack, 2)
    np.testing.assert_allclose(second[:2], [4.0, 1.0])
    assert np.isnan(second[2])                                           # only one valid index
    t = 3.0                                                              # 2-of-3 rule == second largest > t
    votes = (np.nan_to_num(stack, nan=-np.inf) > t).sum(0) >= 2
    np.testing.assert_array_equal(np.nan_to_num(second, nan=-np.inf) > t, votes)


def test_multi_score_rules():
    norm = {"NDVI": np.array([5.0, 0.0]), "NBR": np.array([4.0, 6.0]), "NDMI": np.array([0.0, 0.0])}
    np.testing.assert_allclose(I.multi_score(norm, "k_of_n", 2), [4.0, 0.0])
    np.testing.assert_allclose(I.multi_score(norm, "mean"), [3.0, 2.0])
    np.testing.assert_allclose(I.multi_score(norm, "ndvi"), [5.0, 0.0])
    with pytest.raises(ValueError):
        I.multi_score(norm, "xx")


# ---------------------------------------------------------------------- RF
def test_rf_sampling_balanced_and_feature_names():
    rng = np.random.default_rng(0)
    pos = np.zeros(1000, bool)
    pos[:30] = True
    p, n = RF.sample_pixels(pos, ~pos, 100, rng)
    assert p.size == 30 and n.size == 100 and pos[p].all() and not pos[n].any()
    names = RF.feature_names()
    assert len(names) == 26 and len(set(names)) == 26


def test_rf_learns_synthetic_change():
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 26)).astype(np.float32)
    y = (X[:, 18] > 1.0).astype(int)                                     # dNDVI drives the label
    X[rng.random(X.shape) < 0.05] = np.nan                               # missing values are supported
    m = RandomForestClassifier(n_estimators=30, random_state=0, n_jobs=1).fit(X, y)
    assert int(np.argmax(m.feature_importances_)) == 18


# --------------------------------------------------------------- embedding
def test_thirteen_bands_order_and_interpolation():
    b = {k: np.full((2, 2), v, np.float32) for k, v in
         {"B02": 0.02, "B03": 0.04, "B04": 0.03, "B08": 0.30, "B11": 0.15, "B12": 0.08}.items()}
    x = EM.thirteen_bands(b)
    assert x.shape == (13, 2, 2)
    assert x[0, 0, 0] == pytest.approx(0.02) and x[3, 0, 0] == pytest.approx(0.03)
    assert x[4, 0, 0] == pytest.approx(0.03 + (705 - 665) / (842 - 665) * 0.27)   # B5 interpolated
    assert x[7, 0, 0] == x[8, 0, 0] == x[9, 0, 0] == pytest.approx(0.30)          # B8, B8a, B9
    assert x[10, 0, 0] == 0 and x[12, 0, 0] == pytest.approx(0.08)


def test_cosine_distance_and_fill_nan():
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    b = np.array([[2.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(EM.cosine_distance(a, b), [0.0, 1 - np.sqrt(0.5)], atol=1e-6)
    x = np.array([[[1.0, np.nan], [3.0, 5.0]]], np.float32)
    assert EM.fill_nan(x)[0, 0, 1] == pytest.approx(3.0)


def test_encode_feature_map_shape_random_weights():
    timm = pytest.importorskip("timm")
    model = timm.create_model("resnet18", in_chans=13, pretrained=False).eval()
    f2 = EM.encode(model, np.random.rand(13, 128, 96).astype(np.float32), "layer2")
    f3 = EM.encode(model, np.random.rand(13, 128, 96).astype(np.float32), "layer3")
    assert f2.shape == (128, 16, 12) and f3.shape == (256, 8, 6)
