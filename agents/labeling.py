"""Manual labelling tool for the validation points (Phase 3).

For each point of ``data/labels/manual_points.geojson`` it shows the Sentinel-2 RGB of
the **same season** in year N-1 and year N side by side (1.28 km x 1.28 km chip, the
labelled pixel in the centre, a 0.5 ha square drawn for scale) and lets the user choose:

- label: ``loss`` / ``no_loss`` / ``unsure``
- cause (if loss): ``harvest``, ``fire``, ``agriculture``, ``urban``, ``degradation``
- a free comment

Each answer is saved immediately to the GeoJSON (atomic write), so the work can be
stopped and resumed. Points are shown in a shuffled order and the Hansen stratum is
hidden by default (blind labelling).

Image source for a (year, season): the composite ``data/composites/<year>/composite_<season>.tif``
when it exists (Phase 4), otherwise the median of the raw dates of that season found in
``data/index.csv``.

Usage in a notebook::

    from agents.labeling import LabelTool
    tool = LabelTool()          # season from config (composites.default_window)
    tool.show()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.collector import NODATA, load_index
from agents.common import load_config, project_path

LABELS = ("loss", "no_loss", "unsure")
CAUSES = ("", "harvest", "fire", "agriculture", "urban", "degradation")
RGB_BANDS = ("B04", "B03", "B02")


# --------------------------------------------------------------------------
# Pure helpers (tested offline)
# --------------------------------------------------------------------------
def set_label(records: list[dict], idx: int, label: str, cause: str = "", comment: str = "") -> list[dict]:
    """Set the label of point ``idx`` (validates the values). Returns the same list."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    if cause not in CAUSES:
        raise ValueError(f"cause must be one of {CAUSES}")
    if label != "loss":
        cause = ""
    records[idx].update(label=label, cause=cause, comment=comment)
    return records


def progress(records: list[dict]) -> tuple[int, int]:
    """(number labelled, total)."""
    return sum(1 for r in records if r.get("label")), len(records)


def next_unlabelled(records: list[dict], start: int = 0) -> int | None:
    """Index of the next point without label at or after ``start`` (wraps around)."""
    n = len(records)
    for k in range(n):
        i = (start + k) % n
        if not records[i].get("label"):
            return i
    return None


def stretch_rgb(rgb: np.ndarray, lo: float = 0.0, hi: float = 0.25) -> np.ndarray:
    """Reflectance (float, 0..1) -> displayable RGB with a fixed linear stretch.

    A **fixed** stretch (same for both years) keeps the two images comparable.
    NaN (no data) becomes white.
    """
    out = np.clip((rgb - lo) / (hi - lo), 0, 1)
    out[np.isnan(out)] = 1.0
    return out


def season_dates(index, year: int, window: tuple[str, str]) -> list[str]:
    """Paths of the raw COGs of ``year`` whose date falls in ``window`` (MM-DD, MM-DD)."""
    start, end = f"{year}-{window[0]}", f"{year}-{window[1]}"
    ok = index[(index["status"] == "ok") & (index["date"] >= start) & (index["date"] <= end)]
    return list(ok["path"])


# --------------------------------------------------------------------------
# Chip reader
# --------------------------------------------------------------------------
class ChipReader:
    """Read small RGB chips of a (year, season) around a point (project CRS coordinates)."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.windows = {k: tuple(v) for k, v in self.cfg["composites"]["windows"].items()}
        self.index = load_index(project_path(self.cfg["storage"]["index"]))

    def sources(self, year: int, season: str) -> list[Path]:
        comp = project_path(self.cfg["composites"]["dir"]) / str(year) / f"composite_{season}.tif"
        if comp.exists():
            return [comp]
        return [project_path(p) for p in season_dates(self.index, year, self.windows[season])]

    def chip(self, x: float, y: float, year: int, season: str, size_px: int = 128) -> tuple[np.ndarray | None, str]:
        """RGB reflectance chip (size_px x size_px x 3, float, NaN = no data) and its source text."""
        import rasterio
        from rasterio.windows import Window

        srcs = self.sources(year, season)
        if not srcs:
            return None, f"no image for {season} {year}"
        stack = []
        for p in srcs:
            with rasterio.open(p) as src:
                names = list(src.descriptions)
                r, c = src.index(x, y)
                win = Window(c - size_px // 2, r - size_px // 2, size_px, size_px)
                bands = [names.index(b) + 1 for b in RGB_BANDS]
                arr = src.read(bands, window=win, boundless=True, fill_value=NODATA).astype(np.float32)
                arr[arr == NODATA] = np.nan
                stack.append(arr / 10000.0)
        with np.errstate(all="ignore"):
            rgb = np.nanmedian(np.stack(stack), axis=0) if len(stack) > 1 else stack[0]
        label = "composite" if srcs[0].name.startswith("composite") else f"median of {len(srcs)} date(s)"
        return np.moveaxis(rgb, 0, -1), label


# --------------------------------------------------------------------------
# Interactive tool (ipywidgets)
# --------------------------------------------------------------------------
class LabelTool:
    """ipywidgets UI to label the manual validation points."""

    def __init__(self, points_path: str | Path | None = None, season: str | None = None,
                 chip_px: int = 128, show_stratum: bool = False, cfg: dict | None = None):
        import geopandas as gpd

        self.cfg = cfg or load_config()
        self.path = Path(points_path) if points_path else project_path(self.cfg["labels"]["manual_points"])
        self.season = season or self.cfg["composites"]["default_window"]
        self.chip_px = chip_px
        self.show_stratum = show_stratum
        gdf = gpd.read_file(self.path)
        self.crs = gdf.crs
        self.xy = gdf.to_crs(self.cfg["grid"]["crs"]).geometry
        self.gdf = gdf
        for col in ("label", "cause", "comment"):
            self.gdf[col] = self.gdf[col].fillna("").astype(str)
        self.reader = ChipReader(self.cfg)
        self.i = next_unlabelled(self.records()) or 0

    # ---- data ----
    def records(self) -> list[dict]:
        return self.gdf[["label", "cause", "comment"]].to_dict("records")

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp.geojson")
        self.gdf.to_file(tmp, driver="GeoJSON")
        tmp.replace(self.path)

    def set(self, label: str, cause: str = "", comment: str = "") -> None:
        recs = set_label(self.records(), self.i, label, cause, comment)
        for col in ("label", "cause", "comment"):
            self.gdf.at[self.i, col] = recs[self.i][col]
        self.save()

    # ---- display ----
    def figure(self, i: int):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        row = self.gdf.iloc[i]
        x, y = self.xy.iloc[i].x, self.xy.iloc[i].y
        year = int(row["year"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), constrained_layout=True)
        half = self.chip_px * 10 / 2
        for ax, yr in zip(axes, (year - 1, year)):
            rgb, src = self.reader.chip(x, y, yr, self.season, self.chip_px)
            if rgb is None:
                ax.text(0.5, 0.5, src, ha="center", va="center", transform=ax.transAxes)
            else:
                ax.imshow(stretch_rgb(rgb), extent=(-half, half, -half, half))
                # 0.5 ha square (70.7 m side) centred on the point
                s = np.sqrt(5000) / 2
                ax.add_patch(Rectangle((-s, -s), 2 * s, 2 * s, fill=False, ec="yellow", lw=1.5))
                ax.plot(0, 0, "+", color="cyan", ms=10, mew=1.5)
            ax.set_title(f"{self.season} {yr}  ({src})")
            ax.set_xticks([]), ax.set_yticks([])
        lab = row["label"] or "-"
        strat = f" | stratum: {row['stratum']}" if self.show_stratum else ""
        fig.suptitle(f"Point {i + 1}/{len(self.gdf)} (id {row['id']}) | year N = {year} | "
                     f"current label: {lab} {row['cause']}{strat}")
        return fig

    def show(self):
        """Display the widget (call in a notebook cell)."""
        import ipywidgets as w
        import matplotlib.pyplot as plt
        from IPython.display import display

        out = w.Output()
        lab = w.ToggleButtons(options=list(LABELS), value=None, description="Label")
        cause = w.Dropdown(options=list(CAUSES), value="", description="Cause")
        comment = w.Text(placeholder="comment (optional)", description="Comment",
                         layout=w.Layout(width="60%"))
        b_prev, b_next = w.Button(description="< Previous"), w.Button(description="Next >")
        b_save = w.Button(description="Save & next unlabelled", button_style="success")
        b_season = w.ToggleButtons(options=list(self.reader.windows), value=self.season,
                                   description="Season")
        status = w.HTML()

        def render():
            row = self.gdf.iloc[self.i]
            lab.value = row["label"] or None
            cause.value = row["cause"] if row["cause"] in CAUSES else ""
            comment.value = row["comment"]
            done, total = progress(self.records())
            status.value = f"<b>{done}/{total}</b> labelled — saved to <code>{self.path.name}</code>"
            with out:
                out.clear_output(wait=True)
                fig = self.figure(self.i)
                plt.show(fig)

        def go(delta):
            self.i = (self.i + delta) % len(self.gdf)
            render()

        def save_next(_):
            if lab.value is None:
                status.value = "<span style='color:red'>choose a label first</span>"
                return
            if lab.value == "loss" and not cause.value:
                status.value = "<span style='color:red'>choose a cause for a loss</span>"
                return
            self.set(lab.value, cause.value, comment.value)
            nxt = next_unlabelled(self.records(), self.i + 1)
            self.i = self.i if nxt is None else nxt
            render()

        def change_season(change):
            self.season = change["new"]
            render()

        b_prev.on_click(lambda _: go(-1))
        b_next.on_click(lambda _: go(+1))
        b_save.on_click(save_next)
        b_season.observe(change_season, names="value")
        display(w.VBox([b_season, out, lab, cause, comment, w.HBox([b_prev, b_save, b_next]), status]))
        render()
