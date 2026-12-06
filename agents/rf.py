"""Phase 5b — per-pixel random forest (scikit-learn, CPU, a few minutes; no deep learning).

Features of a pixel for year N (window w), all from the two same-season composites N-1 and N:
    - reflectance B02 B03 B04 B08 B11 B12 of N-1 and N                 (12)
    - NDVI, NBR, NDMI of N-1 and N                                     (6)
    - raw drops dNDVI, dNBR, dNDMI (N-1 - N)                            (3)
    - drought-corrected, normalised drops (agents.improved)             (3)
    - z-scores of NDVI and NBR vs all previous years (NaN if < 2 years) (2)

Training uses **only the train blocks** (agents.splits), inside the forest mask, label = Hansen loss of
N-1 or N (the "season" reference), with balanced sampling (``rf.n_per_class`` pixels of each class,
spread over the training years). Missing values (NaN) are supported natively by scikit-learn's
RandomForestClassifier (>= 1.4). The model predicts P(loss), used as the change score.

CLI::

    python -m agents.rf --train          # -> models/rf_v1.joblib + models/rf_v1_importance.csv
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from agents.common import get_logger, load_config, project_path

log = get_logger("rf")

REFL = ("B02", "B03", "B04", "B08", "B11", "B12")
IDX = ("NDVI", "NBR", "NDMI")


def feature_names() -> list[str]:
    names = [f"{b}_prev" for b in REFL] + [f"{b}_cur" for b in REFL]
    names += [f"{i}_prev" for i in IDX] + [f"{i}_cur" for i in IDX]
    names += [f"d{i}" for i in IDX] + [f"d{i}_norm" for i in IDX] + ["zNDVI", "zNBR"]
    return names


def feature_matrix(cfg: dict, year: int, window: str, forest: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(len(idx), 26) float32 features of the flat pixel indices ``idx`` for ``year``.

    Features are computed one full-grid layer at a time and only the requested pixels are kept,
    so memory stays at a few full-grid arrays (the full 26-layer stack would need ~4 GB).
    """
    from agents import detector as D
    from agents import improved as I

    pa, pb = D.composite_path(cfg, year - 1, window), D.composite_path(cfg, year, window)
    cols = []
    for p in (pa, pb):
        for b in REFL:
            cols.append(D.to_float(D.read_band(p, b)).ravel()[idx])
    full = {}
    for tag, p in (("prev", pa), ("cur", pb)):
        for i in IDX:
            full[(tag, i)] = D.to_float(D.read_band(p, i))
            cols.append(full[(tag, i)].ravel()[idx])
    drops = {i: full[("prev", i)] - full[("cur", i)] for i in IDX}
    del full
    cols += [drops[i].ravel()[idx] for i in IDX]
    block_px = int(round(cfg["splits"]["block_m"] / cfg["grid"]["resolution"]))
    norm = I.normalized_drops(drops, forest, cfg["detection"]["multi"]["drought"], block_px)
    cols += [norm[i].ravel()[idx] for i in IDX]
    del drops, norm
    zc = cfg["detection"]["zscore"]
    base_years = [y for y in cfg["composites"]["years"] if y < year and D.composite_path(cfg, y, window).exists()]
    for name in ("NDVI", "NBR"):
        if len(base_years) >= zc["min_baseline_years"]:
            base = np.stack([D.read_composite_index(cfg, y, window, name).ravel()[idx] for y in base_years])
            cur = D.read_composite_index(cfg, year, window, name).ravel()[idx]
            cols.append(D.zscore(base, cur, zc["min_baseline_years"], zc["min_std"]))
        else:
            cols.append(np.full(idx.size, np.nan, np.float32))
    return np.stack(cols, axis=1).astype(np.float32)


def valid_pixels(cfg: dict, year: int, window: str, forest: np.ndarray) -> np.ndarray | None:
    """Forest pixels with NDVI in both composites (None if a composite is missing)."""
    from agents import detector as D

    a = D.read_composite_index(cfg, year - 1, window, "NDVI")
    b = D.read_composite_index(cfg, year, window, "NDVI")
    if a is None or b is None:
        return None
    return forest & np.isfinite(a) & np.isfinite(b)


def sample_pixels(pos: np.ndarray, neg: np.ndarray, n_per_class: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Balanced sample of flat pixel indices: up to n_per_class of each class."""
    p = np.flatnonzero(pos)
    n = np.flatnonzero(neg)
    p = rng.choice(p, min(n_per_class, p.size), replace=False) if p.size else p
    n = rng.choice(n, min(n_per_class, n.size), replace=False) if n.size else n
    return p, n


def train(cfg: dict | None = None, config_path=None, window: str | None = None):
    """Train the RF on the train blocks; save the model, its metadata and the feature importance."""
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance

    from agents import detector as D
    from agents import evaluate as E
    from agents.splits import split_mask

    cfg = cfg or load_config(config_path)
    rc = cfg["detection"]["rf"]
    window = window or cfg["composites"]["default_window"]
    rng = np.random.default_rng(rc.get("seed", 42))
    forest = D.forest_mask(cfg)
    train_px = split_mask(cfg, "train")
    years = [y for y in rc["train_years"] if D.composite_path(cfg, y - 1, window).exists()
             and D.composite_path(cfg, y, window).exists()]
    per_year = rc["n_per_class"] // max(len(years), 1)
    X, y_, grp = [], [], []
    for yr in years:
        t0 = time.time()
        refs, valid = E.reference(cfg, yr)
        ok = valid_pixels(cfg, yr, window, forest) & valid & train_px
        pi, ni = sample_pixels(ok & refs["season"], ok & ~refs["season"], per_year, rng)
        idx = np.concatenate([pi, ni])
        X.append(feature_matrix(cfg, yr, window, forest, idx))
        y_.append(np.r_[np.ones(pi.size, np.uint8), np.zeros(ni.size, np.uint8)])
        grp.append(np.full(idx.size, yr))
        log.info("rf features %d: %d loss + %d no-loss pixels sampled (%.0f s)", yr, pi.size, ni.size, time.time() - t0)
    X = np.concatenate(X)
    y_ = np.concatenate(y_)
    t0 = time.time()
    model = RandomForestClassifier(n_estimators=rc["n_estimators"], min_samples_leaf=rc["min_samples_leaf"],
                                   max_features="sqrt", n_jobs=-1, random_state=rc.get("seed", 42),
                                   oob_score=True)
    model.fit(X, y_)
    fit_s = time.time() - t0
    names = feature_names()
    imp = pd.DataFrame({"feature": names, "gini_importance": model.feature_importances_})
    # permutation importance on a held-out subsample of the training pixels (OOB-like check, fast)
    sub = rng.choice(len(y_), min(20000, len(y_)), replace=False)
    perm = permutation_importance(model, X[sub], y_[sub], n_repeats=3, random_state=0, n_jobs=-1,
                                  scoring="f1")
    imp["permutation_f1_drop"] = perm.importances_mean
    imp = imp.sort_values("gini_importance", ascending=False).round(4)
    mpath = project_path(rc["model"])
    mpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, mpath, compress=3)
    imp.to_csv(mpath.with_name(mpath.stem + "_importance.csv"), index=False)
    meta = {"window": window, "train_years": years, "n_samples": int(len(y_)), "n_loss": int(y_.sum()),
            "features": names, "oob_score": round(float(model.oob_score_), 4), "fit_seconds": round(fit_s, 1),
            "params": model.get_params(), "label": "Hansen loss N-1 or N (season), train blocks only"}
    mpath.with_name(mpath.stem + "_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log.info("rf trained on %d pixels in %.0f s, OOB accuracy %.3f -> %s", len(y_), fit_s, model.oob_score_, mpath)
    return model, imp, meta


def rf_change_score(cfg: dict, year: int, window: str, forest: np.ndarray, chunk: int = 500_000) -> np.ndarray | None:
    """P(loss) per forest pixel from the saved model (NaN outside the forest mask)."""
    import joblib

    mpath = project_path(cfg["detection"]["rf"]["model"])
    if not mpath.exists():
        raise RuntimeError(f"{mpath} not found: run python -m agents.rf --train")
    model = joblib.load(mpath)
    model.set_params(n_jobs=-1)
    ok = valid_pixels(cfg, year, window, forest)
    if ok is None:
        return None
    idx = np.flatnonzero(ok)
    out = np.full(forest.shape, np.nan, np.float32)
    X = feature_matrix(cfg, year, window, forest, idx)        # ~0.8 GB for the whole forest mask
    res = np.empty(idx.size, np.float32)
    for i in range(0, idx.size, chunk):
        res[i:i + chunk] = model.predict_proba(X[i:i + chunk])[:, 1]
    out.ravel()[idx] = res
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Random forest change detector (CPU)")
    p.add_argument("--train", action="store_true")
    p.add_argument("--window", default=None)
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    if a.train:
        _, imp, meta = train(config_path=a.config, window=a.window)
        print(json.dumps({k: meta[k] for k in ("train_years", "n_samples", "oob_score", "fit_seconds")}))
        print(imp.to_string(index=False))


if __name__ == "__main__":
    main()
