"""Phase 5 — fair comparison of all change-detection methods on the spatial test blocks.

    python tools/compare_methods.py                 # spring window, years 2023-2025
    python tools/compare_methods.py --window dry

Protocol (agents.splits: train / val / test blocks of ~5 x 5 km):
1. **Screening on val** — every variant (drought correction none/global/local x rule ndvi / 2-of-3 / mean;
   embedding layer2 / layer3 / rgb) is scored with raw pixel precision-recall (no clean-up, fast) on the
   val blocks; the best variant of each method (highest pooled season F1) is kept.
2. **Threshold tuning on val** — full sweep with the detector's clean-up (opening, 0.5 ha), pixel and
   object metrics pooled over the years; the threshold with the best val season F1 is chosen.
3. **Report on test** — the chosen variant + threshold of every method is evaluated on the test blocks,
   which are never used for any choice. The random forest is trained on the train blocks only.

Outputs in data/detections/eval/: screening_<w>.csv, sweep5_<w>.csv, compare_<w>.csv (+ .json) and
docs/figures/compare_pr_<w>.png.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agents import detector as D  # noqa: E402
from agents import evaluate as E  # noqa: E402
from agents import improved as I  # noqa: E402
from agents.common import get_logger, load_config, project_path  # noqa: E402
from agents.splits import split_mask  # noqa: E402

log = get_logger("compare")

MULTI_VARIANTS = [{"drought": d, "rule": r, "k": 2} for d in ("none", "global", "local")
                  for r in ("ndvi", "k_of_n", "mean")]
EMBED_VARIANTS = [{"variant": "all", "layer": "layer2"}, {"variant": "all", "layer": "layer3"},
                  {"variant": "rgb", "layer": "layer2"}]


def vname(v: dict) -> str:
    return ",".join(f"{k}={x}" for k, x in v.items()) if v else "default"


def score_for(cfg: dict, method: str, variant: dict, year: int, window: str, forest: np.ndarray):
    """Change score of one method variant (larger = stronger loss)."""
    if method == "multi":
        drops = I.index_drops(cfg, year, window, ("NDVI", "NBR", "NDMI"))
        if drops is None:
            return None
        bpx = int(round(cfg["splits"]["block_m"] / cfg["grid"]["resolution"]))
        norm = I.normalized_drops(drops, forest, variant["drought"], bpx)
        return I.multi_score(norm, variant["rule"], variant["k"])
    c = copy.deepcopy(cfg)
    if method == "embed":
        c["detection"]["embed"].update(variant)
    s, _ = D.change_score(c, year, method, window, forest)
    return s


def pooled(df: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
    """Sum pixel / object counts over years and recompute P/R/F1."""
    cols = [c for c in df.columns if c.startswith(prefix) and c.split("_")[-1] in ("tp", "fp", "fn")]
    obj = [c for c in df.columns if c.startswith("obj_") and c.endswith(("n_pred", "n_pred_correct", "n_ref", "n_ref_found"))]
    g = df.groupby(keys)[cols + obj + (["flagged_ha"] if "flagged_ha" in df else [])].sum().reset_index()
    for ref in ("strict", "season"):
        if f"{prefix}{ref}_tp" in g:
            m = g.apply(lambda r: E.prf(r[f"{prefix}{ref}_tp"], r[f"{prefix}{ref}_fp"], r[f"{prefix}{ref}_fn"]), axis=1)
            for k in ("precision", "recall", "f1"):
                g[f"{prefix}{ref}_{k}"] = [x[k] for x in m]
        if f"obj_{ref}_n_pred" in g:
            p = g[f"obj_{ref}_n_pred_correct"] / g[f"obj_{ref}_n_pred"].clip(lower=1)
            r = g[f"obj_{ref}_n_ref_found"] / g[f"obj_{ref}_n_ref"].clip(lower=1)
            g[f"obj_{ref}_precision"], g[f"obj_{ref}_recall"] = p.round(4), r.round(4)
            g[f"obj_{ref}_f1"] = (2 * p * r / (p + r).where(p + r > 0, 1)).round(4)
    return g


def screening(cfg, methods, years, window, forest, masks, refs_by_year) -> pd.DataFrame:
    rows = []
    for m in methods:
        variants = MULTI_VARIANTS if m == "multi" else EMBED_VARIANTS if m == "embed" else [{}]
        thr = np.array(cfg["evaluation"][f"{m}_thresholds"], float)
        fine = np.unique(np.round(np.linspace(thr.min() * 0.5, thr.max() * 1.2, 40), 4))
        for v in variants:
            for y in years:
                t0 = time.time()
                s = score_for(cfg, m, v, y, window, forest)
                if s is None:
                    continue
                refs, valid_land = refs_by_year[y]
                for split in ("val", "test"):
                    valid = forest & valid_land & masks[split] & np.isfinite(s)
                    for r in E.pr_curve(s, refs["season"], valid, fine):
                        rows.append({"method": m, "variant": vname(v), "year": y, "split": split,
                                     "threshold": r["threshold"], "px_season_tp": r["tp"],
                                     "px_season_fp": r["fp"], "px_season_fn": r["fn"]})
                log.info("screen %s %s %d (%.0f s)", m, vname(v), y, time.time() - t0)
                del s
    return pd.DataFrame(rows)


def full_sweep(cfg, chosen: dict, years, window, forest, masks, refs_by_year) -> pd.DataFrame:
    min_px = int(round(cfg["detection"]["min_area_ha"] * 1e4 / cfg["grid"]["resolution"] ** 2))
    rows = []
    for m, v in chosen.items():
        for y in years:
            t0 = time.time()
            s = score_for(cfg, m, v, y, window, forest)
            if s is None:
                continue
            refs, valid_land = refs_by_year[y]
            for t in cfg["evaluation"][f"{m}_thresholds"]:
                flags = D.flags_from_score(s, t, forest, cfg)
                for split in ("val", "test"):
                    valid = forest & valid_land & masks[split] & np.isfinite(s)
                    row = {"method": m, "variant": vname(v), "year": y, "split": split, "threshold": t,
                           "flagged_ha": float((flags & valid).sum()) / 100}
                    for rn in ("strict", "season"):
                        pm = E.pixel_metrics(flags, refs[rn], valid)
                        row.update({f"px_{rn}_{k}": pm[k] for k in ("tp", "fp", "fn")})
                    om = E.object_metrics(flags, refs["season"], valid, min_px)
                    row.update({f"obj_season_{k}": om[k] for k in ("n_pred", "n_pred_correct", "n_ref", "n_ref_found")})
                    rows.append(row)
            log.info("sweep %s %s %d (%.0f s)", m, vname(v), y, time.time() - t0)
            del s
    return pd.DataFrame(rows)


def plot_compare(sw: pd.DataFrame, comp: pd.DataFrame, path: Path, window: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"diff": "#1f77b4", "zscore": "#d62728", "multi": "#2ca02c", "rf": "#9467bd", "embed": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(6.5, 5))
    test = pooled(sw[sw.split == "test"], ["method", "variant", "threshold"], "px_")
    for m, g in test.groupby("method"):
        g = g.sort_values("threshold")
        ax.plot(g["px_season_recall"], g["px_season_precision"], "o-", ms=3, color=colors.get(m), label=m)
        c = comp[comp.method == m].iloc[0]
        ax.plot(c["test_px_season_recall"], c["test_px_season_precision"], "*", ms=15, mec="k", color=colors.get(m))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.grid(alpha=0.3)
    ax.set_xlabel("recall (test blocks, pixels)"), ax.set_ylabel("precision")
    ax.set_title(f"All methods on the test blocks, {window} composites, 2023-2025\n"
                 "star = threshold chosen on the validation blocks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default=None)
    ap.add_argument("--years", type=int, nargs="*", default=[2023, 2024, 2025])
    ap.add_argument("--methods", nargs="*", default=["diff", "zscore", "multi", "rf", "embed"])
    a = ap.parse_args()
    cfg = load_config()
    window = a.window or cfg["composites"]["default_window"]
    out = project_path(cfg["detection"]["dir"]) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    forest = D.forest_mask(cfg)
    masks = {s: split_mask(cfg, s) for s in ("val", "test")}
    refs_by_year = {y: E.reference(cfg, y) for y in a.years}
    t_all = time.time()

    scr = screening(cfg, a.methods, a.years, window, forest, masks, refs_by_year)
    scr.to_csv(out / f"screening_{window}.csv", index=False)
    pv = pooled(scr, ["method", "variant", "split", "threshold"], "px_")
    chosen, scr_rows = {}, []
    for m in a.methods:
        val = pv[(pv.method == m) & (pv.split == "val")]
        if val.empty:
            continue
        best_per_var = val.loc[val.groupby("variant")["px_season_f1"].idxmax()]
        for _, r in best_per_var.iterrows():
            te = pv[(pv.method == m) & (pv.variant == r.variant) & (pv.split == "test") & (pv.threshold == r.threshold)]
            scr_rows.append({"method": m, "variant": r.variant, "val_threshold": r.threshold,
                             "val_px_season_f1": r.px_season_f1,
                             "test_px_season_f1_at_val_threshold": te.px_season_f1.iloc[0] if len(te) else None})
        best = best_per_var.sort_values("px_season_f1").iloc[-1].variant
        variants = MULTI_VARIANTS if m == "multi" else EMBED_VARIANTS if m == "embed" else [{}]
        chosen[m] = next(v for v in variants if vname(v) == best)
    pd.DataFrame(scr_rows).to_csv(out / f"screening_summary_{window}.csv", index=False)
    log.info("chosen variants: %s", chosen)

    sw = full_sweep(cfg, chosen, a.years, window, forest, masks, refs_by_year)
    sw.to_csv(out / f"sweep5_{window}.csv", index=False)
    pv = pooled(sw, ["method", "variant", "split", "threshold"], "px_")
    comp = []
    for m in chosen:
        val = pv[(pv.method == m) & (pv.split == "val")]
        t = val.loc[val["px_season_f1"].idxmax(), "threshold"]
        te = pv[(pv.method == m) & (pv.split == "test") & (pv.threshold == t)].iloc[0]
        va = val[val.threshold == t].iloc[0]
        row = {"method": m, "variant": vname(chosen[m]), "threshold_from_val": t, "val_px_season_f1": va.px_season_f1}
        for k in ("px_strict_precision", "px_strict_recall", "px_strict_f1", "px_season_precision",
                  "px_season_recall", "px_season_f1", "obj_season_precision", "obj_season_recall",
                  "obj_season_f1", "flagged_ha"):
            row[f"test_{k}"] = te[k]
        # per-year test F1 (stability)
        for y in a.years:
            g = pooled(sw[(sw.method == m) & (sw.split == "test") & (sw.year == y) & (sw.threshold == t)],
                       ["method"], "px_")
            row[f"test_px_season_f1_{y}"] = g.px_season_f1.iloc[0] if len(g) else None
        comp.append(row)
    comp = pd.DataFrame(comp).sort_values("test_px_season_f1", ascending=False)
    comp.to_csv(out / f"compare_{window}.csv", index=False)
    (out / f"compare_{window}.json").write_text(json.dumps({"window": window, "years": a.years, "chosen": chosen,
                                                            "minutes": round((time.time() - t_all) / 60, 1),
                                                            "rows": comp.to_dict("records")}, indent=2, default=str),
                                                 encoding="utf-8")
    plot_compare(sw, comp, project_path("docs/figures") / f"compare_pr_{window}.png", window)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(scr_rows).to_string(index=False))
    print(comp.to_string(index=False))
    log.info("comparison done in %.1f min", (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
