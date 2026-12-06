"""Architecture figure for the final report (same content as the Mermaid diagram in docs/architecture.md).

    python tools/make_arch_fig.py        # -> docs/figures/architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures" / "architecture.png"
AGENT, STORE, EXT, OPT = "#d6eaf8", "#fdebd0", "#e8f6f3", "#f4ecf7"


def box(ax, x, y, w, h, text, color, bold_first=True, fs=8.5, style="round,pad=0.02"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=color, ec="#34495e", lw=1))
    lines = text.split("\n")
    if bold_first:
        ax.text(x + w / 2, y + h - 0.13, lines[0], ha="center", va="top", fontsize=fs, weight="bold")
        ax.text(x + w / 2, y + h - 0.40, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 1.3,
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs - 1, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, a, b, style="-|>", ls="-", color="#2c3e50", rad=0.0, text=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.1, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, text, fontsize=6.5, ha="center", color=color,
                style="italic")


def main() -> None:
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13), ax.set_ylim(0, 7.2), ax.axis("off")
    # external data
    box(ax, 0.2, 5.9, 2.6, 1.1, "Copernicus Data Space\nSentinel-2 L2A (STAC + S3)\n2021–2025, Apr–Sep", EXT)
    box(ax, 10.2, 5.9, 2.6, 1.1, "Context & reference\nHansen GFC, OPERA DIST, WorldCover,\nOSM, EFFIS, geoBoundaries", EXT)
    # runner frame
    ax.add_patch(FancyBboxPatch((0.1, 2.75), 12.8, 2.85, boxstyle="round,pad=0.02", fc="white", ec="#7f8c8d",
                                lw=1, ls="--"))
    ax.text(0.25, 5.45, "orchestrator/pipeline.py — deterministic runner (signatures → idempotent, retries, "
                        "timings, logs)", fontsize=8, color="#555")
    y, h, w = 3.4, 1.75, 2.3
    xs = [0.3, 2.85, 5.4, 7.95, 10.5]
    names = ["1 Collecteur-Imagerie\ncollector.py\nsearch, download, crop\nto AOI, cloud mask,\n10 m COG",
             "2 Composites\nsame season, N−1 and N\nper-pixel median\n(spring / dry)",
             "3 Détecteur-Changement\ndetector.py\ndiff · zscore · multi\nrandom forest (chosen)\nembeddings",
             "4 Classifieur-Causes\nfeatures.py + classifier.py\nrules → cause,\nconfidence, reason",
             "5 Alerteur-Géolocalisé\nalerter.py\ndedup · confidence ·\npriority · thumbnails"]
    boxes = [box(ax, x, y, w, h, t, AGENT) for x, t in zip(xs, names)]
    for b1, b2 in zip(boxes, boxes[1:]):
        arrow(ax, (b1[0] + b1[2], y + h / 2), (b2[0], y + h / 2))
    # early mode under detector
    e = box(ax, 4.35, 1.55 + 0.05, 3.3, 0.95, "3a Early mode (each new image)\nNDVI drop vs earlier years > 0.15,\n"
            "confirmed on a 2nd image ≤ 45 days", AGENT, fs=8)
    arrow(ax, (1.45, y), (4.35, 2.05), rad=0.15, text="each new image")
    arrow(ax, (7.65, 2.05), (11.65, y), rad=0.15, text="early alerts first; annual detections merge into them")
    # storage row
    sy = 0.15
    st = [box(ax, 0.2, sy, 2.4, 1.15, "data/raw + index.csv\nCOG per date\n(6.3 GB, cropped)", STORE),
          box(ax, 2.8, sy, 2.4, 1.15, "data/composites\nYEAR/composite_SEASON.tif", STORE),
          box(ax, 5.4, sy, 2.4, 1.15, "detections.gpkg\nlayers detections, early\n+ features.csv", STORE),
          box(ax, 8.0, sy, 2.4, 1.15, "alerts.sqlite\nalerts + history\nthumbs, GeoJSON, CSV", STORE),
          box(ax, 10.6, sy, 2.2, 1.15, "state.json, logs/\nrun_report_*.md\ndecisions.jsonl", STORE)]
    for i, j in [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3)]:            # agent -> store it writes
        bx, _, bw, _ = boxes[i]
        sx, _, sw, sh = st[j]
        dx = 0.45 if i == 3 else 0
        arrow(ax, (bx + bw / 2 - dx, y), (sx + sw / 2 + dx, sy + sh), ls=":", color="#a04000")
    arrow(ax, (12.8, 2.85), (11.7, sy + 1.15), ls=":", color="#a04000")  # runner -> state / logs
    arrow(ax, (1.5, 5.9), (1.45, y + h))
    arrow(ax, (11.5, 5.9), (9.1, y + h), rad=-0.1)
    # outputs and supervisor (both work on alerts.sqlite)
    box(ax, 3.3, 5.9, 3.0, 1.1, "Dashboard (dashboard/app.py)\nreads alerts.sqlite: map, filters,\n"
        "details; writes real / false alarm", OPT)
    box(ax, 6.6, 5.9, 3.3, 1.1, "Supervisor (optional, Groq LLM)\nimage use / wait, French summaries,\n"
        "run report — never changes detections", OPT)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
