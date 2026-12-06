"""Figure of the Phase 9 replay: recall vs threshold and per-patch delays.

    python tools/plot_replay.py      # -> docs/figures/replay_delays.png (reads data/detections/eval/replay_*)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "data" / "detections" / "eval"
OUT = ROOT / "docs" / "figures" / "replay_delays.png"
RUNS = [("0.25", "c30"), ("0.15", "c45"), ("0.1", "c30")]
COL = {2024: "#2e86c1", 2025: "#e67e22"}


def main() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
    for y in (2024, 2025):
        rec, annual = [], None
        for t, c in RUNS:
            s = json.loads((EV / f"replay_summary_{y}_test_t{t}_{c}.json").read_text())
            rec.append(100 * s["recall_early"])
            annual = 100 * s["detected_annual"] / s["n_patches"]
        a.plot([float(t) for t, _ in RUNS], rec, "o-", color=COL[y], label=f"early mode {y}")
        a.axhline(annual, color=COL[y], ls="--", lw=1, label=f"annual RF {y}")
    a.set_xlabel("single-image NDVI drop threshold")
    a.set_ylabel("Hansen loss patches found (%)")
    a.set_title("(a) Patches found (test blocks)")
    a.axvline(0.15, color="grey", lw=0.8, ls=":")
    a.text(0.152, 3, "chosen", fontsize=8, color="grey")
    a.set_ylim(0, 100), a.legend(fontsize=8), a.grid(alpha=0.3)

    data, labels, colors = [], [], []
    for y in (2024, 2025):
        o = pd.read_csv(EV / f"replay_objects_{y}_test_t0.15_c45.csv")
        d = o[o["first_flag"].notna()]
        for col, lab in (("early_vs_annual_d", "earlier than\nannual RF"),
                         ("delay_first_vs_dist_d", "after OPERA\nDIST (−: before)")):
            v = d[col].dropna().to_numpy()
            data.append(v), colors.append(COL[y])
            labels.append(f"{lab}\n{y} (n={len(v)})\nmedian {np.nanmedian(v):.0f} d")
    pos = np.arange(len(data))
    bp = b.boxplot(data, positions=pos, widths=0.5, patch_artist=True, showfliers=False)
    for p, c in zip(bp["boxes"], colors):
        p.set_facecolor(c), p.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for i, (v, c) in enumerate(zip(data, colors)):
        b.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=c, alpha=0.8)
    b.axhline(0, color="black", lw=0.8)
    b.set_xticks(pos, labels, fontsize=8)
    b.set_ylabel("days")
    b.set_title("(b) Early flag (threshold 0.15) per patch")
    b.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print(OUT)


if __name__ == "__main__":
    main()
