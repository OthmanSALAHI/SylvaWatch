"""Generate notebooks/03_baseline_detector.ipynb (run it with nbconvert afterwards)."""

from pathlib import Path

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# 03 — Baseline change detector (Phase 4)

Détection précoce de la déforestation — Maamora. Othman SALAHI, Groupe 2.

This notebook **reads** what `tools/run_phase4.py` produced (composites, scores, detections,
evaluation files) and shows it. Heavy steps are run from the command line:

```
python -m agents.detector --composites            # seasonal median composites
python -m agents.detector --year 2024 --method diff
python -m agents.evaluate --year 2024
python tools/run_phase4.py                        # everything
```

Rule followed everywhere: **the same season is compared across years** (spring N-1 vs spring N,
dry N-1 vs dry N), never two consecutive images from different seasons.
""")

code("""
%config InlineBackend.figure_formats = ['jpeg']
import json, sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, geopandas as gpd, rasterio
import matplotlib.pyplot as plt
from IPython.display import Image, display
from agents import detector as D, evaluate as E
from agents.common import load_config, project_path
from agents.collector import load_index
from agents.labeling import stretch_rgb
warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi'] = 60
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
cfg = load_config()
EV = project_path(cfg['detection']['dir']) / 'eval'
forest = D.forest_mask(cfg)
print('forest mask:', forest.sum() / 100, 'ha')
""")

md("## 1. Images used for each seasonal composite")
code("""
idx = load_index(project_path(cfg['storage']['index']))
idx = idx[idx.status == 'ok'].copy()
rows = []
for y in cfg['composites']['years']:
    for w, (a, b) in cfg['composites']['windows'].items():
        sel = idx[(idx.date >= f'{y}-{a}') & (idx.date <= f'{y}-{b}')]
        p = D.composite_path(cfg, y, w)
        nobs = None
        if p.exists():
            with rasterio.open(p) as s:
                n = s.read(s.count)
            nobs = np.round(np.mean(n[forest] >= 1) * 100, 1)
        rows.append(dict(year=y, window=w, n_images=len(sel), dates=' '.join(sel.date),
                         mean_valid_pct=round(pd.to_numeric(sel.valid_pct).mean(), 1),
                         forest_px_with_obs_pct=nobs))
comp_table = pd.DataFrame(rows); comp_table
""")

md("""
## 2. Composites: spring vs dry window

Spring (April–June): everything is green (crops, grass, trees). Dry (July–September): grass and
crops are dry and only trees and irrigated fields stay green. So the dry window separates trees from
the ground layer better, while spring shows the year's changes sooner.
""")
code("""
def comp_rgb(y, w, win):
    with rasterio.open(D.composite_path(cfg, y, w)) as s:
        names = list(s.descriptions)
        a = [D.to_float(s.read(names.index(n) + 1, window=win)) for n in ('B04', 'B03', 'B02')]
    return stretch_rgb(np.dstack(a))

from rasterio.windows import Window
win = Window(3600, 1500, 1400, 900)          # central Maamora, 14 x 9 km
fig, ax = plt.subplots(2, 3, figsize=(15, 6.5))
for j, w in enumerate(['spring', 'dry']):
    ax[j, 0].imshow(comp_rgb(2023, w, win)); ax[j, 0].set_title(f'{w} 2023 RGB')
    ax[j, 1].imshow(comp_rgb(2024, w, win)); ax[j, 1].set_title(f'{w} 2024 RGB')
    n23 = D.read_composite_index(cfg, 2023, w, 'NDVI')[win.row_off:win.row_off + win.height, win.col_off:win.col_off + win.width]
    n24 = D.read_composite_index(cfg, 2024, w, 'NDVI')[win.row_off:win.row_off + win.height, win.col_off:win.col_off + win.width]
    im = ax[j, 2].imshow(n23 - n24, cmap='RdYlGn_r', vmin=-0.3, vmax=0.5); ax[j, 2].set_title(f'dNDVI {w} 2023-2024')
    plt.colorbar(im, ax=ax[j, 2], fraction=0.03)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(project_path('docs/figures/composites_spring_dry.png'), dpi=80); plt.show()
""")
code("""
wc = rasterio.open(project_path(cfg['reference']['worldcover']['path'])).read(1)
with rasterio.open(project_path(cfg['reference']['forest_mask']['candidates_path'])) as s:
    dom = s.read(s.count).astype(bool)          # OSM forest domain (+1 km)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for a, w in zip(ax, ['spring', 'dry']):
    nd = D.read_composite_index(cfg, 2021, w, 'NDVI')
    for cls, name, c in ((10, 'WC tree', 'darkgreen'), (20, 'WC shrub', 'olive'), (30, 'WC grass', 'orange'), (40, 'WC crop', 'purple')):
        v = nd[(wc == cls) & dom & np.isfinite(nd)]
        a.hist(v[::20], bins=80, range=(-0.1, 0.9), histtype='step', density=True, color=c, label=name)
    a.axvline(cfg['reference']['forest_mask']['s2_dry_ndvi_threshold'], color='k', ls='--', lw=1)
    a.set_title(f'NDVI 2021 {w} composite by WorldCover class'); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(project_path('docs/figures/ndvi_by_class_2021.png'), dpi=80); plt.show()
""")

md("""
## 3. Forest mask with the Sentinel-2 dry-season source

`s2_dry_ndvi` = dry-season 2021 NDVI ≥ threshold (dashed line above), added to the mask sources
(Phase 3 follow-up). The step is `python -m agents.reference --steps s2dry,mask`.
""")
code("""
fm = cfg['reference']['forest_mask']
print('sources:', fm['sources'], '| regrown_source:', fm.get('regrown_source'))
ly = rasterio.open(project_path('data/reference/hansen/lossyear_10m.tif')).read(1)
loss_win = (ly >= 21) & (ly <= 25)
print(f'forest mask {forest.sum()/100:,.0f} ha; holds {100*(forest & loss_win).sum()/(dom & loss_win).sum():.1f} % '
      'of the 2021-2025 Hansen loss in the domain')
print('loss in mask per year (ha):', {y: round(float(((ly == y - 2000) & forest).sum()) / 100) for y in range(2021, 2026)})
""")

md("## 4. Detections per year and method (configured thresholds)")
code("""
det = gpd.read_file(project_path(cfg['detection']['gpkg']), layer='detections')
det.groupby(['window', 'method', 'year']).agg(n=('id', 'size'), area_ha=('area_ha', 'sum'),
        median_ha=('area_ha', 'median'), mean_dNDVI=('mean_dNDVI', 'mean')).round(2)
""")

md("""
## 5. Evaluation against Hansen

* **strict**: reference = Hansen loss of year N only.
* **season**: reference = Hansen loss of N-1 or N. The spring N-1 → spring N comparison covers
  July N-1 to June N, and Hansen assigns part of that period to N-1. This is the fair score.
* **pixel**: counts of 10 m pixels; **object**: a detected polygon is correct if it touches
  Hansen loss, and a Hansen patch (≥ 0.5 ha) is found if a detection touches it.
""")
code("""
summ = pd.read_csv(EV / 'summary.csv')
cols = ['window', 'year', 'method', 'threshold', 'flagged_ha', 'px_strict_f1', 'px_season_precision',
        'px_season_recall', 'px_season_f1', 'obj_season_precision', 'obj_season_recall', 'obj_season_f1']
print('At the CONFIGURED thresholds (diff 0.25, z 2.0):')
display(summ[summ.point == 'configured'][cols])
print('At the OPERATING POINT (best season F1 per year):')
display(summ[summ.point == 'operating'][cols + ['delay_median_days', 'before_dist_share']])
""")
code("""
for w in cfg['composites']['windows']:
    print(f'Threshold sweep, {w} window, mean over 2023-2025:')
    display(pd.read_csv(EV / f'pooled_sweep_{w}.csv')[['method', 'threshold', 'flagged_ha', 'px_season_precision',
            'px_season_recall', 'px_season_f1', 'obj_season_precision', 'obj_season_recall', 'obj_season_f1']])
""")
code("""
for f in sorted(project_path('docs/figures').glob('pr_*.png')):
    print(f.name); display(Image(filename=str(f), width=800))
""")

md("## 6. Good detections and false alarms")
code("""
cases = pd.read_csv(EV / 'cases.csv'); display(cases)
for f in cases.figure:
    display(Image(filename=str(project_path(f)), width=850))
""")

md("""
## 7. Early-detection mode (single images)

Each new image is compared with the mean NDVI of the previous years' composites **of the same window**.
A pixel flagged once is a *candidate*; flagged again within `confirm_days` it is *confirmed*. Delays are
measured against the OPERA DIST first-detection date (HLS, Landsat + Sentinel-2) on the alerts that touch
Hansen loss: a negative delay means we flagged **before** DIST.
""")
code("""
early = pd.read_csv(EV / 'early.csv'); display(early)
ea = gpd.read_file(project_path(cfg['detection']['gpkg']), layer='early')
display(ea.groupby(['year', 'confirm_days', 'status']).agg(n=('id', 'size'), area_ha=('area_ha', 'sum')).round(1))
""")

md("""
## 8. Manual validation points

`data/labels/manual_points.geojson`: 150 points to label with `LabelTool().show()`
(notebook 02, now using the seasonal composites).
""")
code("""
pts = gpd.read_file(project_path(cfg['labels']['manual_points']))
print(pts['label'].replace('', 'not labelled').value_counts())
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent.parent / "notebooks" / "03_baseline_detector.ipynb"
nbf.write(nb, out)
print("written", out)
