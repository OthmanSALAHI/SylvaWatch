"""Spatial split of the AOI into ~5 x 5 km blocks (Phase 5).

Whole blocks are assigned to one split, so neighbouring (spatially correlated) pixels never end up
on both sides:

    train  only used to fit the random forest (5b)
    val    threshold tuning of every method (baseline, multi-index, RF, embedding)
    test   final, fair comparison (never used for any choice)

Blocks with less than ``min_forest_ha`` of forest are left out (split 0). Blocks are sorted by
their amount of Hansen loss (2022–2025) and dealt in turn to the splits following the configured
fractions, so each split gets a similar mix of high-loss and low-loss blocks.

Output: ``data/reference/blocks.tif`` (band 1 = block id, band 2 = split code 0/1/2/3) and
``data/reference/blocks.geojson`` (one polygon per block with split, forest_ha, loss_ha).

CLI::

    python -m agents.splits
"""

from __future__ import annotations

import argparse

import numpy as np

from agents.common import get_logger, load_config, project_path

log = get_logger("splits")

SPLITS = {"none": 0, "train": 1, "val": 2, "test": 3}


def block_ids(height: int, width: int, block_px: int) -> np.ndarray:
    """Block id of every pixel (row-major numbering of block_px x block_px blocks)."""
    nbc = -(-width // block_px)
    r = np.arange(height) // block_px
    c = np.arange(width) // block_px
    return (r[:, None] * nbc + c[None, :]).astype(np.int32)


def deal_splits(loss: np.ndarray, eligible: np.ndarray, fractions: dict[str, float], seed: int = 42) -> np.ndarray:
    """Split code per block: eligible blocks sorted by loss (random tie-break) and dealt in a
    repeating pattern that follows ``fractions``; ineligible blocks get 0."""
    rng = np.random.default_rng(seed)
    names = [n for n in ("train", "val", "test") if fractions.get(n, 0) > 0]
    fr = np.array([fractions[n] for n in names], float)
    fr = fr / fr.sum()
    idx = np.flatnonzero(eligible)
    order = idx[np.lexsort((rng.random(idx.size), -loss[idx]))]
    codes = np.zeros(loss.size, np.uint8)
    counts = np.zeros(len(names))
    for k, b in enumerate(order):
        # give the block to the split furthest below its target share (deterministic, balanced)
        target = fr * (k + 1)
        j = int(np.argmax(target - counts))
        codes[b] = SPLITS[names[j]]
        counts[j] += 1
    return codes


def build_blocks(cfg: dict | None = None, config_path=None):
    """Compute the blocks and their split, write blocks.tif and blocks.geojson."""
    import geopandas as gpd
    import rasterio
    from shapely.geometry import box

    from agents import detector as D
    from agents.reference import project_grid, write_grid_raster

    cfg = cfg or load_config(config_path)
    sc = cfg["splits"]
    grid = project_grid(cfg)
    res = cfg["grid"]["resolution"]
    bpx = int(round(sc["block_m"] / res))
    ids = block_ids(grid.height, grid.width, bpx)
    n = int(ids.max()) + 1
    forest = D.forest_mask(cfg)
    loss = np.zeros(forest.shape, bool)
    for y in sc.get("loss_years", [2022, 2023, 2024, 2025]):
        with rasterio.open(project_path(cfg["labels"]["dir"]) / f"loss_{y}.tif") as s:
            loss |= s.read(1) == 1
    px_ha = res * res / 1e4
    forest_ha = np.bincount(ids[forest], minlength=n) * px_ha
    loss_ha = np.bincount(ids[forest & loss], minlength=n) * px_ha
    eligible = forest_ha >= sc["min_forest_ha"]
    codes = deal_splits(loss_ha, eligible, sc["fractions"], sc.get("seed", 42))
    write_grid_raster(project_path(sc["path"]), np.stack([ids, codes[ids].astype(np.int32)]).astype(np.int32),
                      grid, descriptions=["block_id", "split_code"])
    nbc = -(-grid.width // bpx)
    inv = {v: k for k, v in SPLITS.items()}
    rows, geoms = [], []
    for b in range(n):
        r0, c0 = divmod(b, nbc)
        x0, y0 = grid.transform * (c0 * bpx, r0 * bpx)
        x1, y1 = grid.transform * (min((c0 + 1) * bpx, grid.width), min((r0 + 1) * bpx, grid.height))
        geoms.append(box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        rows.append({"block": b, "split": inv[int(codes[b])], "forest_ha": round(float(forest_ha[b]), 1),
                     "loss_ha": round(float(loss_ha[b]), 1)})
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=grid.crs)
    gj = project_path(sc["path"]).with_suffix(".geojson")
    gdf.to_crs("EPSG:4326").to_file(gj, driver="GeoJSON")
    summ = gdf.groupby("split")[["forest_ha", "loss_ha"]].agg(["count", "sum"]) if len(gdf) else None
    log.info("blocks %d x %d m: %d blocks, %d eligible\n%s", sc["block_m"], sc["block_m"], n, int(eligible.sum()), summ)
    return gdf


def split_mask(cfg: dict, split: str | None) -> np.ndarray | None:
    """Bool mask of the pixels of a split (None = no restriction)."""
    if split in (None, "all"):
        return None
    import rasterio

    with rasterio.open(project_path(cfg["splits"]["path"])) as s:
        return s.read(2) == SPLITS[split]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Spatial train / val / test blocks")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    build_blocks(config_path=a.config)


if __name__ == "__main__":
    main()
