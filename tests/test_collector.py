"""Offline tests of the Collecteur-Imagerie agent (synthetic data, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from shapely.geometry import box

from agents import collector as C


# ---------------------------------------------------------------- masking
def test_cloud_mask_classes():
    scl = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=np.uint8)
    invalid = C.build_cloud_mask(scl, [0, 1, 3, 8, 9, 10])
    expected = np.array([[1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 1, 0]], dtype=bool)
    np.testing.assert_array_equal(invalid, expected)
    assert C.valid_percentage(invalid) == pytest.approx(100 * 6 / 12)


def test_valid_percentage_edge_cases():
    assert C.valid_percentage(np.zeros((0,), dtype=bool)) == 0.0
    assert C.valid_percentage(np.ones((3, 3), dtype=bool)) == 0.0
    assert C.valid_percentage(np.zeros((3, 3), dtype=bool)) == 100.0


def test_harmonize_baselines():
    dn = np.array([0, 1000, 2500, 11000], dtype=np.uint16)
    old = C.harmonize(dn, 3.01)            # before 25 Jan 2022: no offset
    new = C.harmonize(dn, 5.10)            # baseline >= 04.00: offset -1000
    np.testing.assert_array_equal(old, [C.NODATA, 1000, 2500, 11000])
    np.testing.assert_array_equal(new, [C.NODATA, 0, 1500, 10000])
    assert new.dtype == np.int16


def test_parse_baseline():
    assert C.parse_baseline("S2B_MSIL2A_20240530T110619_N0510_R137_T30STD_20240530T135208") == 5.10
    assert C.parse_baseline("x", {"processing:version": "04.00"}) == 4.0


# ---------------------------------------------------------- item selection
def _item(date, tile, cloud, geom, epsg=32629, baseline=5.10, pid=None):
    return C.S2Item(id=pid or f"{tile}_{date}_{baseline}", date=date, tile=tile, epsg=epsg,
                    cloud=cloud, baseline=baseline, geometry=geom)


def test_dedupe_items_keeps_latest_baseline():
    g = box(0, 0, 1, 1)
    items = [_item("2024-05-30", "29SQT", 5, g, baseline=5.00),
             _item("2024-05-30", "29SQT", 5, g, baseline=5.10),
             _item("2024-05-30", "29SQU", 5, g)]
    out = C.dedupe_items(items)
    assert len(out) == 2
    assert {i.baseline for i in out if i.tile == "29SQT"} == {5.10}


def test_select_items_prefers_target_crs_and_skips_redundant():
    aoi = box(0, 0, 10, 10)
    west = _item("d", "29A", 30, box(0, 0, 6, 10))
    east = _item("d", "30B", 1, box(5, 0, 11, 10), epsg=32630)
    copy = _item("d", "29C", 50, box(0, 0, 5.9, 10))       # adds nothing new
    sel, cov = C.select_items_for_aoi([east, copy, west], aoi, 32629)
    assert [i.tile for i in sel] == ["29A", "30B"]
    assert cov == pytest.approx(1.0)


def test_group_by_date():
    g = box(0, 0, 1, 1)
    groups = C.group_by_date([_item("2024-05-30", "A", 1, g), _item("2024-05-25", "A", 1, g),
                              _item("2024-05-30", "B", 1, g)])
    assert list(groups) == ["2024-05-25", "2024-05-30"]
    assert len(groups["2024-05-30"]) == 2


# ----------------------------------------------------------------- tiling
def test_iter_tile_windows_covers_raster():
    wins = list(C.iter_tile_windows(600, 300, 256))
    assert len(wins) == 3 * 2
    assert sum(w.width * w.height for _, _, w in wins) == 600 * 300
    r, c, last = wins[-1]
    assert (r, c, last.width, last.height) == (1, 2, 600 - 512, 300 - 256)


def _write_raster(path, data, nodata=C.NODATA):
    profile = dict(driver="GTiff", width=data.shape[2], height=data.shape[1], count=data.shape[0],
                   dtype="int16", crs="EPSG:32629", transform=Affine(10, 0, 500000, 0, -10, 3800000),
                   nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)


def test_cut_tiles_sizes_padding_and_georef(tmp_path):
    data = np.arange(2 * 300 * 600, dtype=np.int16).reshape(2, 300, 600) % 1000
    src = tmp_path / "img.tif"
    _write_raster(src, data)
    tiles = C.cut_tiles(src, tmp_path / "tiles", size=256, min_valid_frac=0.0)
    assert len(tiles) == 6
    with rasterio.open(tmp_path / "tiles" / "r001_c002.tif") as t:
        arr = t.read()
        assert arr.shape == (2, 256, 256)
        # top-left pixel of tile (1, 2) = pixel (256, 512) of the source
        assert arr[0, 0, 0] == data[0, 256, 512]
        assert t.transform.c == 500000 + 512 * 10 and t.transform.f == 3800000 - 256 * 10
        # padded area is nodata
        assert (arr[:, 300 - 256:, :] == C.NODATA).all()
        assert (arr[:, :, 600 - 512:] == C.NODATA).all()


def test_cut_tiles_skips_empty_and_unkept(tmp_path):
    data = np.full((1, 512, 512), C.NODATA, dtype=np.int16)
    data[0, :256, :256] = 1                            # only tile (0, 0) has data
    src = tmp_path / "img.tif"
    _write_raster(src, data)
    tiles = C.cut_tiles(src, tmp_path / "t1", size=256, min_valid_frac=0.05)
    assert [p.name for p in tiles] == ["r000_c000.tif"]
    keep = {(0, 0): False, (0, 1): True, (1, 0): True, (1, 1): True}
    assert C.cut_tiles(src, tmp_path / "t2", size=256, keep=keep, min_valid_frac=0.05) == []


def test_make_grid_is_snapped():
    g = C.make_grid(box(-6.80, 33.95, -5.95, 34.36), "EPSG:32629", 10)
    assert g.transform.c % 10 == 0 and g.transform.f % 10 == 0
    assert 7000 < g.width < 9000 and 4000 < g.height < 5500


# ------------------------------------------------------------------ index
def _row(date, status="ok", at="2026-01-01T00:00:00", path="data/raw/x.tif"):
    return dict(date=date, product_id="P", tiles="29SQT", cloud_pct=1, aoi_cloud_pct=1,
                valid_pct=90, path=path, tiles_dir="", n_tiles=1, status=status, processed_at=at)


def test_index_upsert_deduplicates(tmp_path):
    df = C.load_index(tmp_path / "index.csv")
    assert df.empty and list(df.columns) == C.INDEX_COLUMNS
    df = C.upsert_index_row(df, _row("2024-05-30", at="2026-01-01T00:00:00"))
    df = C.upsert_index_row(df, _row("2024-05-25"))
    df = C.upsert_index_row(df, _row("2024-05-30", status="skipped_low_valid", at="2026-02-01T00:00:00"))
    assert list(df["date"]) == ["2024-05-25", "2024-05-30"]
    assert df.set_index("date").loc["2024-05-30", "status"] == "skipped_low_valid"
    C.save_index(df, tmp_path / "index.csv")
    again = C.load_index(tmp_path / "index.csv")
    pd.testing.assert_frame_equal(again.astype(str), df.astype(str))


def test_deduplicate_index_keeps_latest():
    df = pd.DataFrame([_row("2024-05-30", at="2026-01-02T00:00:00"),
                       _row("2024-05-30", at="2026-01-01T00:00:00", path="old.tif")])
    out = C.deduplicate_index(df)
    assert len(out) == 1 and out.loc[0, "path"] == "data/raw/x.tif"


def test_done_dates_requires_existing_file(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "a.tif").write_bytes(b"x")
    df = pd.DataFrame([_row("2024-01-01", path="data/raw/a.tif"),
                       _row("2024-01-02", path="data/raw/missing.tif"),
                       _row("2024-01-03", status="skipped_low_valid", path="")])
    assert C.done_dates(df, tmp_path) == {"2024-01-01", "2024-01-03"}


def test_vrt_tiles_match_gtiff_tiles(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(-500, 9000, size=(3, 300, 600)).astype(np.int16)
    data[:, :20, :] = C.NODATA
    raw = tmp_path / "raw"
    raw.mkdir()
    src = raw / "img.tif"
    _write_raster(src, data)
    with rasterio.open(src, "r+") as d:
        d.descriptions = ("B02", "B03", "SCL")
    gt = C.cut_tiles(src, tmp_path / "tiles" / "gt", 256, min_valid_frac=0.0, fmt="gtiff")
    vr = C.cut_tiles(src, tmp_path / "tiles" / "vrt", 256, min_valid_frac=0.0, fmt="vrt")
    assert [p.stem for p in gt] == [p.stem for p in vr]
    for a, b in zip(gt, vr):
        with rasterio.open(a) as ta, rasterio.open(b) as tb:
            np.testing.assert_array_equal(ta.read(), tb.read())
            assert ta.transform == tb.transform and ta.crs == tb.crs
            assert tb.nodata == C.NODATA and tb.descriptions == ("B02", "B03", "SCL")
    assert all(p.stat().st_size < 10_000 for p in vr)


def test_write_cog_roundtrip(tmp_path):
    g = C.Grid(crs="EPSG:32629", transform=Affine(10, 0, 500000, 0, -10, 3800000), width=700, height=600)
    bands = np.random.default_rng(1).integers(0, 5000, size=(2, 600, 700)).astype(np.int16)
    scl = np.full((600, 700), 4, np.uint8)
    path = tmp_path / "x.tif"
    C.write_cog(path, bands, scl, g, ["B02", "B03", "SCL"])
    with rasterio.open(path) as s:
        assert s.count == 3 and s.nodata == C.NODATA and s.crs.to_epsg() == 32629
        assert s.descriptions == ("B02", "B03", "SCL")
        np.testing.assert_array_equal(s.read(1), bands[0])
        assert (s.read(3) == 4).all()


def test_select_per_month_counts_done_dates():
    g = box(0, 0, 1, 1)
    it = lambda cl: [_item("d", "T", cl, g)]
    plan = [("2024-04-10", it(5), 1.0, "done"), ("2024-04-20", it(1), 1.0, "todo"),
            ("2024-05-02", it(9), 0.9, "todo"), ("2024-05-12", it(3), 1.0, "todo"),
            ("2024-05-22", it(1), 1.0, "todo"), ("2024-06-01", it(1), 0.5, "low_coverage")]
    out = C.select_per_month(plan, 1)
    assert [p[0] for p in out] == ["2024-05-22"]          # April already has a done date
    out2 = C.select_per_month(plan, 2)
    assert [p[0] for p in out2] == ["2024-04-20", "2024-05-12", "2024-05-22"]
