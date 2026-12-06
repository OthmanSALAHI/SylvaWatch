"""Classificateur-Cause agent (Phase 6): likely cause of each detected forest loss, with its evidence.

Classes: ``plantation_harvest``, ``fire``, ``agriculture``, ``urban_infrastructure``, ``degradation_other``,
and ``unknown`` when the evidence is too weak (a class is never forced).

Default method = **rules** (transparent; thresholds in ``config.yaml`` -> ``cause``; documented in
``docs/cause_rules.md``). Each class has weighted criteria on the polygon features (agents.features).
For each class:

    score = sum(weights of the criteria that are met) / sum(weights of the criteria that could be tested)
    coverage = sum(weights that could be tested) / sum(all weights of the class)
    evidence = score * (0.5 + 0.5 * coverage)          # untestable criteria (missing data) lower it

The class with the highest evidence wins if it has at least one *required* criterion met;
``cause_confidence`` = its evidence minus half of the margin lost to the runner-up, and ``unknown`` is
returned when the confidence is below ``cause.min_confidence``. ``cause_reason`` is one plain sentence
listing the evidence (values included).

Optional method = **rf** (random forest on the same features, trained on the user's cause labels
``data/labels/cause_labels.csv``; only with >= ``cause.rf.min_labels`` labels).

Writes ``cause``, ``cause_confidence``, ``cause_reason`` back into ``detections.gpkg``.

CLI::

    python -m agents.classifier --year 2024 --method rules
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np

from agents.common import get_logger, load_config, project_path

log = get_logger("classifier")

CLASSES = ("plantation_harvest", "fire", "agriculture", "urban_infrastructure", "degradation_other")
UNKNOWN = "unknown"
LABELS = {
    "plantation_harvest": "plantation harvest",
    "fire": "fire",
    "agriculture": "conversion to agriculture",
    "urban_infrastructure": "urban expansion / infrastructure",
    "degradation_other": "degradation / other loss",
}


@dataclass
class Criterion:
    """One piece of evidence: ``test(features) -> True/False/None`` (None = cannot be tested)."""

    name: str
    weight: float
    test: callable
    text: callable              # evidence sentence fragment (uses the feature values)
    required: bool = False      # at least one required criterion must be met for the class to win


def _v(f: dict, k: str):
    x = f.get(k)
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _gt(f, k, t):
    x = _v(f, k)
    return None if x is None else x > t


def _lt(f, k, t):
    x = _v(f, k)
    return None if x is None else x < t


def criteria(rc: dict) -> dict[str, list[Criterion]]:
    """The rule set, built from the ``cause`` section of config.yaml."""
    h, fi, ag, ur, de = rc["harvest"], rc["fire"], rc["agriculture"], rc["urban"], rc["degradation"]

    def burnt(f):
        """A mapped EFFIS burnt area covers the polygon: the fire explains the drop (not 'other' loss)."""
        return (_v(f, "effis_overlap") or 0) > fi["effis_overlap_min"]

    def ratio_nbr(f):
        a, b = _v(f, "dNBR"), _v(f, "dNDVI")
        if a is None or b is None or b <= 0:
            return None
        return a / b >= fi["nbr_ndvi_ratio_min"]

    return {
        "plantation_harvest": [
            Criterion("dense_canopy", 3, lambda f: _gt(f, "ndvi_dry_before", h["ndvi_dry_before_min"]),
                      lambda f: f"dense evergreen canopy before the cut (dry-season NDVI {_v(f, 'ndvi_dry_before'):.2f}, "
                                f"typical of eucalyptus / pine stands; the cork-oak woodland is open)", required=True),
            Criterion("rectangular", 2, lambda f: _gt(f, "rectangularity", h["rectangularity_min"]),
                      lambda f: f"regular block shape (rectangularity {_v(f, 'rectangularity'):.2f})"),
            Criterion("managed_area", 1, lambda f: _gt(f, "plantation_frac", h["plantation_frac_min"]),
                      lambda f: f"{100 * _v(f, 'plantation_frac'):.0f}% of the surroundings (250 m) clear-cut in "
                                f"2001-2020 (managed stands)"),
            Criterion("regrowth", 2, lambda f: _gt(f, "regrowth", h["regrowth_min"]),
                      lambda f: f"vegetation regrowing one year later ({100 * _v(f, 'regrowth'):.0f}% of the NDVI "
                                f"drop recovered, as eucalyptus coppice does after a harvest)", required=True),
            Criterion("large", 1, lambda f: _gt(f, "area_ha", h["area_min_ha"]),
                      lambda f: f"large clearing ({_v(f, 'area_ha'):.1f} ha)"),
            Criterion("not_built", 1, lambda f: _gt(f, "dist_built_m", h["dist_built_min_m"]),
                      lambda f: f"away from built-up areas ({_v(f, 'dist_built_m'):.0f} m)"),
        ],
        "fire": [
            Criterion("effis", 4, lambda f: None if _v(f, "burnt_effis") is None else _v(f, "burnt_effis") > 0,
                      lambda f: (f"{100 * _v(f, 'effis_overlap'):.0f}% of the polygon inside an EFFIS burnt area "
                                 f"of the same period" if (_v(f, "effis_overlap") or 0) > fi["effis_overlap_min"] else
                                 f"EFFIS burnt area within {fi['fire_radius_m']} m and {fi['fire_days']} days"),
                      required=True),
            Criterion("nbr_drop", 2, lambda f: _gt(f, "dNBR", fi["dnbr_min"]),
                      lambda f: f"strong NBR drop (dNBR {_v(f, 'dNBR'):.2f})", required=True),
            Criterion("nbr_vs_ndvi", 1, ratio_nbr,
                      lambda f: f"NBR dropped much more than NDVI ({_v(f, 'dNBR'):.2f} vs {_v(f, 'dNDVI'):.2f}), "
                                f"typical of charred surfaces"),
            Criterion("burnt_surface", 1, lambda f: _lt(f, "nbr_after", fi["nbr_after_max"]),
                      lambda f: f"very low NBR after the event ({_v(f, 'nbr_after'):.2f})"),
            Criterion("irregular", 1, lambda f: _lt(f, "rectangularity", fi["rectangularity_max"]),
                      lambda f: f"irregular outline (rectangularity {_v(f, 'rectangularity'):.2f})"),
        ],
        "agriculture": [
            Criterion("near_crops", 2, lambda f: _lt(f, "dist_crop_m", ag["dist_crop_max_m"]),
                      lambda f: f"next to cropland ({_v(f, 'dist_crop_m'):.0f} m)", required=True),
            Criterion("crop_cycle", 3, lambda f: _gt(f, "seasonal_amp", ag["seasonal_amp_min"]),
                      lambda f: f"crop-like seasonal cycle after the loss (spring - summer NDVI "
                                f"{_v(f, 'seasonal_amp'):.2f})", required=True),
            Criterion("cropland_cover", 1, lambda f: _gt(f, "wc_crop_frac", ag["wc_crop_frac_min"]),
                      lambda f: f"{100 * _v(f, 'wc_crop_frac'):.0f}% mapped as cropland by WorldCover"),
            Criterion("not_plantation", 1, lambda f: _lt(f, "ndvi_dry_before", ag["ndvi_dry_before_max"]),
                      lambda f: "not a dense plantation stand before the loss"),
            Criterion("no_regrowth", 1, lambda f: _lt(f, "regrowth", ag["regrowth_max"]),
                      lambda f: "no tree regrowth one year later"),
        ],
        "urban_infrastructure": [
            Criterion("near_built", 3, lambda f: _lt(f, "dist_built_m", ur["dist_built_max_m"]),
                      lambda f: f"touching built-up areas ({_v(f, 'dist_built_m'):.0f} m)", required=True),
            Criterion("built_signal", 1, lambda f: _gt(f, "ndbi_after", ur["ndbi_after_min"]),
                      lambda f: f"built-up / sealed surface signal after the loss (NDBI {_v(f, 'ndbi_after'):.2f})"),
            Criterion("bare", 1, lambda f: _gt(f, "bsi_after", ur["bsi_after_min"]),
                      lambda f: f"bare soil after the loss (BSI {_v(f, 'bsi_after'):.2f})"),
            Criterion("near_road", 1, lambda f: _lt(f, "dist_road_m", ur["dist_road_max_m"]),
                      lambda f: f"close to a road ({_v(f, 'dist_road_m'):.0f} m)"),
            Criterion("permanent", 2, lambda f: _lt(f, "regrowth", ur["regrowth_max"]),
                      lambda f: "no regrowth one year later (permanent change)"),
        ],
        "degradation_other": [
            Criterion("moderate_drop", 2, lambda f: _lt(f, "dNDVI", de["dndvi_max"]) and not burnt(f),
                      lambda f: f"moderate NDVI drop ({_v(f, 'dNDVI'):.2f}), partial canopy loss", required=True),
            Criterion("small", 1, lambda f: _lt(f, "area_ha", de["area_max_ha"]),
                      lambda f: f"small patch ({_v(f, 'area_ha'):.1f} ha)"),
            Criterion("irregular", 1, lambda f: _lt(f, "rectangularity", de["rectangularity_max"]),
                      lambda f: f"irregular outline (rectangularity {_v(f, 'rectangularity'):.2f})"),
            Criterion("open_woodland", 1, lambda f: _lt(f, "ndvi_dry_before", de["ndvi_dry_before_max"]),
                      lambda f: f"open woodland before the loss (dry-season NDVI {_v(f, 'ndvi_dry_before'):.2f}, "
                                f"natural cork-oak type)"),
            Criterion("persistent", 2, lambda f: _lt(f, "regrowth", de["regrowth_max"]),
                      lambda f: "no regrowth one year later (lasting canopy loss)"),
        ],
    }


def class_evidence(f: dict, crits: list[Criterion]) -> tuple[float, bool, list[str]]:
    """(evidence 0..1, a required criterion is met, evidence fragments) for one class."""
    total = sum(c.weight for c in crits)
    tested = met_w = 0.0
    req = False
    texts = []
    for c in crits:
        r = c.test(f)
        if r is None:
            continue
        tested += c.weight
        if r:
            met_w += c.weight
            req |= c.required
            texts.append(c.text(f))
    if tested == 0:
        return 0.0, False, []
    score = met_w / tested
    coverage = tested / total
    return score * (0.5 + 0.5 * coverage), req, texts


def classify_features(f: dict, rc: dict, crits: dict | None = None) -> dict:
    """Rule-based cause of one polygon -> {cause, cause_confidence, cause_reason, scores}."""
    crits = crits or criteria(rc)
    ev = {}
    for cls, cs in crits.items():
        e, req, texts = class_evidence(f, cs)
        ev[cls] = (e if req else 0.0, texts)
    order = sorted(ev, key=lambda c: ev[c][0], reverse=True)
    best, second = order[0], order[1]
    e1, e2 = ev[best][0], ev[second][0]
    conf = round(max(0.0, e1 - 0.5 * max(0.0, e2 - (e1 - rc["margin"]))), 3) if e1 > 0 else 0.0
    scores = {c: round(ev[c][0], 3) for c in order}
    if conf < rc["min_confidence"] or e1 == 0:
        hint = f" Best guess: {LABELS[best]} ({e1:.2f}), but the evidence is too weak" if e1 > 0 else \
            " No class has its key evidence"
        reason = f"Cause unknown.{hint}" + (f" ({'; '.join(ev[best][1])})." if ev[best][1] else ".")
        return {"cause": UNKNOWN, "cause_confidence": conf, "cause_reason": reason, "scores": scores}
    reason = f"Likely {LABELS[best]}: " + "; ".join(ev[best][1]) + "."
    if e2 > 0 and e1 - e2 < rc["margin"]:
        reason += f" Also possible: {LABELS[second]} ({e2:.2f})."
    return {"cause": best, "cause_confidence": conf, "cause_reason": reason, "scores": scores}


def classify_frame(feats, rc: dict):
    """Apply the rules to a features DataFrame (adds cause, cause_confidence, cause_reason, score_<class>)."""
    crits = criteria(rc)
    out = [classify_features(r, rc, crits) for r in feats.to_dict("records")]
    feats = feats.copy()
    feats["cause"] = [o["cause"] for o in out]
    feats["cause_confidence"] = [o["cause_confidence"] for o in out]
    feats["cause_reason"] = [o["cause_reason"] for o in out]
    for c in CLASSES:
        feats[f"score_{c}"] = [o["scores"][c] for o in out]
    return feats


# ------------------------------------------------------------------------ RF
RF_FEATURES = ["dNDVI", "dNBR", "dNDMI", "ndvi_dry_before", "ndvi_after", "nbr_after", "ndbi_after", "bsi_after", "ndvi_next",
               "regrowth", "ndvi_dry_after", "seasonal_amp", "area_ha", "compactness", "rectangularity",
               "elongation", "plantation_frac", "wc_crop_frac", "wc_built_frac", "dist_crop_m", "dist_built_m",
               "dist_road_m", "burnt_effis", "effis_overlap"]


def load_cause_labels(cfg: dict):
    import pandas as pd

    p = project_path(cfg["cause"]["labels"])
    if not p.exists():
        return pd.DataFrame(columns=["id", "cause_label"])
    lab = pd.read_csv(p, dtype=str).fillna("")
    return lab[lab["cause_label"].isin(CLASSES)]


def classify_rf(feats, cfg: dict):
    """Random forest on the user's cause labels (needs enough labels; rules stay the default)."""
    from sklearn.ensemble import RandomForestClassifier

    rc = cfg["cause"]
    lab = load_cause_labels(cfg)
    if len(lab) < rc["rf"]["min_labels"]:
        raise RuntimeError(f"only {len(lab)} labelled polygons in {rc['labels']} "
                           f"(need {rc['rf']['min_labels']}): label causes first, rules stay the default")
    import pandas as pd

    allf = pd.read_csv(project_path(rc["features"]))
    tr = allf.merge(lab, on="id")
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=0)
    m.fit(tr[RF_FEATURES].to_numpy(float), tr["cause_label"])
    proba = m.predict_proba(feats[RF_FEATURES].to_numpy(float))
    best = proba.argmax(1)
    feats = feats.copy()
    feats["cause_confidence"] = proba.max(1).round(3)
    feats["cause"] = [m.classes_[i] if c >= rc["min_confidence"] else UNKNOWN
                      for i, c in zip(best, feats["cause_confidence"])]
    imp = sorted(zip(m.feature_importances_, RF_FEATURES), reverse=True)[:3]
    feats["cause_reason"] = [f"Random forest ({len(tr)} labelled polygons): {LABELS.get(c, c)} with probability "
                             f"{p:.2f}; most used features: {', '.join(n for _, n in imp)}."
                             for c, p in zip(feats["cause"], feats["cause_confidence"])]
    return feats


# ---------------------------------------------------------------- write back
def write_back(res, cfg: dict, scope: dict | None = None) -> None:
    """Store cause, cause_confidence, cause_reason in the detections layer (matched by id).

    ``scope`` (e.g. year / window / method): rows of that scope that are not in ``res`` (polygons without a
    new drop) get their cause cleared, so an older classification does not stay behind.
    """
    import geopandas as gpd

    path = project_path(cfg["detection"]["gpkg"])
    det = gpd.read_file(path, layer="detections")
    import pandas as pd

    m = res.set_index("id")
    sel = det["id"].isin(m.index)
    stale = pd.Series(False, index=det.index)
    if scope:
        stale = ~sel
        for k, v in scope.items():
            stale &= det[k] == v
    for c in ("cause", "cause_reason"):
        col = det[c].astype(object) if c in det else pd.Series([None] * len(det), index=det.index, dtype=object)
        col[sel] = det.loc[sel, "id"].map(m[c]).to_numpy()
        col[stale] = None
        det[c] = col
    conf = pd.to_numeric(det["cause_confidence"], errors="coerce") if "cause_confidence" in det else         pd.Series(float("nan"), index=det.index)
    conf[sel] = det.loc[sel, "id"].map(m["cause_confidence"]).astype(float).to_numpy()
    conf[stale] = float("nan")
    det["cause_confidence"] = conf.astype(float)
    det.to_file(path, layer="detections", driver="GPKG")


def classify(year: int, method: str = "rules", window: str | None = None, det_method: str | None = None,
             cfg: dict | None = None, config_path=None, rebuild_features: bool = False):
    """Classify the causes of the detections of ``year``; returns the features + causes DataFrame."""
    import pandas as pd

    from agents.features import build_features

    cfg = cfg or load_config(config_path)
    window = window or cfg["composites"]["default_window"]
    det_method = det_method or cfg["cause"]["detector_method"]
    fp = project_path(cfg["cause"]["features"])
    feats = None
    if fp.exists() and not rebuild_features:
        allf = pd.read_csv(fp)
        feats = allf[(allf["year"] == year) & (allf["window"] == window) & (allf["method"] == det_method)]
        g = cfg["detection"].get("new_drop_min")
        if g is not None and {"dNDVI", "dNBR"} <= set(feats):           # same gate as features / alerts
            feats = feats[(feats["dNDVI"] >= g) | (feats["dNBR"] >= g) | (feats["dNDVI"].isna() & feats["dNBR"].isna())]
        if feats.empty:
            feats = None
    if feats is None:
        feats = build_features(year, window, det_method, cfg=cfg)
    res = classify_frame(feats, cfg["cause"]) if method == "rules" else classify_rf(feats, cfg)
    write_back(res, cfg, {"year": year, "window": window, "method": det_method})
    out = project_path(cfg["detection"]["dir"]) / f"causes_{det_method}_{window}_{year}.csv"
    res.to_csv(out, index=False)
    counts = res["cause"].value_counts().to_dict()
    log.info("causes %s %s %d (%s): %s", det_method, window, year, method, counts)
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Classificateur-Cause")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--method", choices=["rules", "rf"], default="rules")
    p.add_argument("--window", default=None)
    p.add_argument("--detector", default=None, help="detection method whose polygons are classified")
    p.add_argument("--rebuild-features", action="store_true")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    res = classify(a.year, a.method, a.window, a.detector, config_path=a.config, rebuild_features=a.rebuild_features)
    print(res["cause"].value_counts().to_string())


if __name__ == "__main__":
    main()
