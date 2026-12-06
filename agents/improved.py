"""Phase 5a — improved baseline without any model: drought correction + multi-index rule.

**Drought correction.** In a dry year the whole forest loses greenness, so an absolute
dNDVI threshold flags large areas of intact forest. The correction subtracts the *typical* change of
the forest in the same year: the median of the index drop over the forest-mask pixels (loss covers
only 0.3–6 % of the forest per year, so the median is the change of stable forest). ``global`` uses one
median for the AOI; ``local`` one median per 5 km block (droughts are not uniform), with the global
median where a block has too few forest pixels.

**Normalised drops.** For each index (NDVI, NBR, NDMI) the corrected drop is divided by a robust spread
of the forest drops (1.4826 x MAD), so the three indices are in the same units (≈ z-scores of the
year-to-year change) and one threshold works for all of them.

**Multi-index rule.** ``k_of_n`` (default 2 of 3): a pixel is flagged when at least k normalised drops
pass the threshold t; this is exactly "the k-th largest normalised drop > t", so the score is the k-th
largest value and the usual threshold sweep applies. ``mean`` = mean of the normalised drops (combined
score). ``ndvi`` = NDVI only, drought-corrected (to measure the gain of the correction alone).
"""

from __future__ import annotations

import warnings

import numpy as np

from agents.common import get_logger

log = get_logger("improved")

MAD_K = 1.4826                          # MAD -> standard deviation for a normal distribution


def robust_stats(d: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(median, 1.4826 * MAD) of ``d`` over the finite pixels of ``mask``."""
    v = d[mask & np.isfinite(d)]
    if v.size == 0:
        return 0.0, 1.0
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * MAD_K
    return med, max(mad, 1e-6)


def drought_offset(d: np.ndarray, stable: np.ndarray, mode: str = "global", block_px: int = 500,
                   min_px: int = 2000) -> np.ndarray | float:
    """Typical change of stable forest: a scalar (``global``) or a per-block map (``local``)."""
    gmed, _ = robust_stats(d, stable)
    if mode == "none":
        return 0.0
    if mode == "global":
        return gmed
    if mode != "local":
        raise ValueError(f"unknown drought mode {mode!r}")
    h, w = d.shape
    off = np.full(d.shape, gmed, np.float32)
    for r0 in range(0, h, block_px):
        for c0 in range(0, w, block_px):
            sl = (slice(r0, r0 + block_px), slice(c0, c0 + block_px))
            v = d[sl][stable[sl] & np.isfinite(d[sl])]
            if v.size >= min_px:
                off[sl] = np.median(v)
    return off


def normalized_drops(drops: dict[str, np.ndarray], stable: np.ndarray, mode: str = "global",
                     block_px: int = 500) -> dict[str, np.ndarray]:
    """Drought-corrected drops divided by their robust spread over stable forest."""
    out = {}
    for k, d in drops.items():
        corr = d - drought_offset(d, stable, mode, block_px)
        _, s = robust_stats(corr, stable)
        out[k] = (corr / s).astype(np.float32)
    return out


def kth_largest(stack: np.ndarray, k: int) -> np.ndarray:
    """k-th largest value along axis 0 (NaN counts as missing; NaN if fewer than k values)."""
    s = np.where(np.isnan(stack), -np.inf, stack)
    s = -np.sort(-s, axis=0)                 # descending
    out = s[k - 1].astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    return out


def multi_score(norm: dict[str, np.ndarray], rule: str = "k_of_n", k: int = 2) -> np.ndarray:
    """Combined loss score from normalised drops (larger = stronger loss)."""
    names = list(norm)
    if rule == "ndvi":
        return norm["NDVI"]
    stack = np.stack([norm[n] for n in names])
    if rule == "k_of_n":
        return kth_largest(stack, k)
    if rule == "mean":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(stack, axis=0).astype(np.float32)
    raise ValueError(f"unknown multi rule {rule!r}")


def index_drops(cfg: dict, year: int, window: str, indices=("NDVI", "NBR", "NDMI")) -> dict[str, np.ndarray] | None:
    """Raw drops prev - cur of each index between the composites of year-1 and year."""
    from agents import detector as D

    out = {}
    for name in indices:
        a = D.read_composite_index(cfg, year - 1, window, name)
        b = D.read_composite_index(cfg, year, window, name)
        if a is None or b is None:
            return None
        out[name] = D.diff_score(a, b)
    return out


def multi_change_score(cfg: dict, year: int, window: str, forest: np.ndarray) -> np.ndarray | None:
    """Score of the ``multi`` method (config ``detection.multi``)."""
    mc = cfg["detection"]["multi"]
    drops = index_drops(cfg, year, window, tuple(mc["indices"]))
    if drops is None:
        return None
    block_px = int(round(cfg["splits"]["block_m"] / cfg["grid"]["resolution"]))
    norm = normalized_drops(drops, forest, mc["drought"], block_px)
    return multi_score(norm, mc["rule"], mc.get("k", 2))
