"""Phase 5c — change score from a pretrained Sentinel-2 encoder, **inference only on CPU** (no training).

Encoder: torchgeo ``ResNet18_Weights.SENTINEL2_ALL_MOCO`` (SSL4EO-S12, MoCo self-supervised, 13 bands
B1 B2 B3 B4 B5 B6 B7 B8 B8a B9 B10 B11 B12; torchgeo 0.8.1 ``torchgeo/models/resnet.py``). Its attached
transform divides by 10000 (= reflectance for our composites stored x 10000) after a resize to 224 px.

Choices:
- **Native 10 m resolution, no resize.** SSL4EO-S12 patches are Sentinel-2 at 10 m, so the encoder is
  run on our 10 m composites as they are (the 224-px resize would only rescale its input patches, and
  costs ~30 min per year on this CPU instead of < 1 min).
- **Missing bands.** We store 6 L2A bands (B02 B03 B04 B08 B11 B12). The 7 others are filled from their
  neighbours: B1 = B2; B5, B6, B7 = linear interpolation in wavelength between B4 (665 nm) and B8 (842 nm);
  B8a = B9 = B8; B10 (cirrus, absent from L2A) = 0. The encoder was trained on L1C top-of-atmosphere
  data, so this is a domain shift; the ``rgb`` variant (``SENTINEL2_RGB_MOCO``, bands B4 B3 B2 only,
  which we have exactly) is available as a check.
- **Grid of patch embeddings in one pass.** Instead of cutting separate 32x32 / 64x64 patches, the encoder
  runs on large tiles (1024 px + 64 px margin) and its feature map at ``layer`` is kept: each cell is the
  embedding of a patch on a regular grid (stride 8 px = 80 m for layer2, 16 px = 160 m for layer3), with
  a receptive field of a few hundred metres. Same idea as patches, ~5x faster.
- **Score** = cosine distance 1 - cos(e_{N-1}, e_N) per cell, upsampled (bilinear) to 10 m; then the usual
  forest mask, threshold, 0.5 ha minimum area and polygons (agents.detector).
"""

from __future__ import annotations

import os
import time

import numpy as np

from agents.common import get_logger, project_path

log = get_logger("embedding")

STRIDES = {"layer1": 4, "layer2": 8, "layer3": 16, "layer4": 32}
WAVE = {"B04": 665.0, "B05": 705.0, "B06": 740.0, "B07": 783.0, "B08": 842.0}


def thirteen_bands(b: dict[str, np.ndarray]) -> np.ndarray:
    """(13, H, W) reflectance in the SSL4EO-S12 band order from our 6 bands (see module doc)."""
    b4, b8 = b["B04"], b["B08"]

    def interp(name):
        w = (WAVE[name] - WAVE["B04"]) / (WAVE["B08"] - WAVE["B04"])
        return b4 + w * (b8 - b4)

    zero = np.zeros_like(b4)
    return np.stack([b["B02"], b["B02"], b["B03"], b4, interp("B05"), interp("B06"), interp("B07"),
                     b8, b8, b8, zero, b["B11"], b["B12"]]).astype(np.float32)


def rgb_bands(b: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([b["B04"], b["B03"], b["B02"]]).astype(np.float32)


def fill_nan(x: np.ndarray) -> np.ndarray:
    """Replace NaN by the band median of the valid pixels (0 if none) so the encoder sees no holes."""
    x = x.copy()
    for i in range(x.shape[0]):
        m = np.isnan(x[i])
        if m.any():
            v = x[i][~m]
            x[i][m] = np.median(v) if v.size else 0.0
    return x


def cosine_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """1 - cosine similarity along axis 0 of two (C, ...) arrays."""
    na = np.sqrt((a * a).sum(0)) + eps
    nb = np.sqrt((b * b).sum(0)) + eps
    return (1.0 - (a * b).sum(0) / (na * nb)).astype(np.float32)


_MODEL_CACHE: dict = {}


def load_encoder(variant: str = "all"):
    """Pretrained ResNet18 (SSL4EO-S12 MoCo) in eval mode; weights cached in models/torch_cache."""
    import torch
    from torchgeo.models import ResNet18_Weights, resnet18

    if variant in _MODEL_CACHE:
        return _MODEL_CACHE[variant]
    torch.hub.set_dir(str(project_path("models/torch_cache")))
    torch.set_num_threads(os.cpu_count() or 4)
    w = ResNet18_Weights.SENTINEL2_ALL_MOCO if variant == "all" else ResNet18_Weights.SENTINEL2_RGB_MOCO
    model = resnet18(weights=w).eval()
    _MODEL_CACHE[variant] = model
    return model


def encode(model, x: np.ndarray, layer: str = "layer2"):
    """Feature map of ``x`` (C, H, W reflectance) at ``layer`` -> (F, H/stride, W/stride) float32."""
    import torch

    with torch.no_grad():
        h = torch.from_numpy(x[None])
        h = model.act1(model.bn1(model.conv1(h)))
        h = model.maxpool(h)
        for name in ("layer1", "layer2", "layer3", "layer4"):
            h = getattr(model, name)(h)
            if name == layer:
                break
    return h[0].numpy()


def read_bands(cfg: dict, year: int, window: str, win=None) -> dict[str, np.ndarray]:
    import rasterio

    from agents import detector as D

    with rasterio.open(D.composite_path(cfg, year, window)) as s:
        names = list(s.descriptions)
        return {b: D.to_float(s.read(names.index(b) + 1, window=win, boundless=win is not None,
                                     fill_value=D.NODATA)) for b in D.REFL_BANDS}


def embed_change_score(cfg: dict, year: int, window: str, forest: np.ndarray | None = None,
                       rows: tuple[int, int] | None = None) -> np.ndarray | None:
    """Cosine-distance change score (H, W) between the composites of year-1 and year.

    ``rows`` = (r0, r1) limits the computation to a band of rows (timing tests).
    """
    import torch
    import torch.nn.functional as Fnn
    from rasterio.windows import Window

    from agents import detector as D

    ec = cfg["detection"]["embed"]
    if not (D.composite_path(cfg, year - 1, window).exists() and D.composite_path(cfg, year, window).exists()):
        return None
    grid = D.grid_from_raster(D.composite_path(cfg, year, window))
    layer, tile, margin = ec["layer"], ec["tile"], ec["margin"]
    stride = STRIDES[layer]
    model = load_encoder(ec["variant"])
    to_in = thirteen_bands if ec["variant"] == "all" else rgb_bands
    H, W = grid.height, grid.width
    r_start, r_end = rows or (0, H)
    out = np.full((H, W), np.nan, np.float32)
    t0 = time.time()
    n_tiles = 0
    for r0 in range(r_start, r_end, tile):
        for c0 in range(0, W, tile):
            th, tw = min(tile, r_end - r0), min(tile, W - c0)
            if forest is not None and not forest[r0:r0 + th, c0:c0 + tw].any():
                continue
            # input size rounded up to a multiple of 32 so every ResNet stage divides exactly
            wh, ww = (-(-(th + 2 * margin) // 32) * 32, -(-(tw + 2 * margin) // 32) * 32)
            win = Window(c0 - margin, r0 - margin, ww, wh)
            fa = encode(model, fill_nan(to_in(read_bands(cfg, year - 1, window, win))), layer)
            fb = encode(model, fill_nan(to_in(read_bands(cfg, year, window, win))), layer)
            d = cosine_distance(fa, fb)                                   # (h/stride, w/stride)
            up = Fnn.interpolate(torch.from_numpy(d)[None, None], scale_factor=stride, mode="bilinear",
                                 align_corners=False)[0, 0].numpy()
            out[r0:r0 + th, c0:c0 + tw] = up[margin:margin + th, margin:margin + tw]
            n_tiles += 1
    log.info("embed %s %s %d: %d tiles in %.0f s", ec["variant"], layer, year, n_tiles, time.time() - t0)
    return out
