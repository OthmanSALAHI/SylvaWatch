# Reference data (Phase 3)

*Built by `python -m agents.reference` — figures in `notebooks/02_reference_data.ipynb`.*

All layers are aligned on the **project grid**: EPSG:32629 (UTM 29N), 10 m, 7956 × 4750 px,
the same grid as the Sentinel-2 COGs (checked by `tests/test_reference.py`: CRS, transform and shape
of every layer).

## 1. Sources

| Source | Version / date | Where | Licence | Access | Used for |
|---|---|---|---|---|---|
| **Hansen Global Forest Change** (UMD/Google/USGS/NASA) | **v1.13, 2000–2025** (`GFC-2025-v1.13`, latest release listed on the official download page) | `https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/Hansen_GFC-2025-v1.13_<layer>_40N_010W.tif` | CC BY 4.0 | public, no login | annual loss labels, forest-mask candidate |
| **ESA WorldCover** | **2021 v200** (10 m) | `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_<tile>_Map.tif`, tiles `N33W009` + `N33W006` | CC BY 4.0 | public S3 bucket, no login | forest-mask candidates |
| **OPERA DIST-ANN-HLS** (NASA JPL / UMD, LP DAAC) | **v1**, years 2023, 2024, 2025 (DIST starts 2023-01-01) | found through NASA CMR (`short_name=OPERA_L3_DIST-ANN-HLS_V1`), files on `data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/...` | NASA open data policy (free, cite) | **free NASA Earthdata Login** (bearer token in `.env` as `EARTHDATA_TOKEN`) | dated disturbance → detection delay |
| OpenStreetMap forest polygons | retrieved 2026-12-05 | Overpass API (`tools/build_forest_mask.py`) | ODbL | public | forest *domain* (state forest estate) |

Citations: Hansen et al. (2013) *Science* 342:850–853; Zanaga et al. (2022) ESA WorldCover 10 m 2021 v200,
doi:10.5281/zenodo.7254221; OPERA DIST-ANN-HLS V1, doi:10.5067/SNWG/OPERA_L3_DIST-ANN-HLS_V1.001
(product specification JPL D-108277, v1.0, Feb 2024).

Tropical alert products (RADD, GLAD-L, GLAD-S2) do **not** cover Morocco and are not used.

## 2. Hansen GFC (`data/reference/hansen/`)

- Granule `40N_010W` (10° × 10° tile named by its top-left corner). Layers **treecover2000**
  (% canopy in 2000), **lossyear** (0 = no loss, *k* = loss in 2000 + *k*, here 1–25),
  **datamask** (0 no data, 1 land, 2 water).
- Only the AOI rows are read over HTTP (files are striped GeoTIFFs; ~1,700 of 40,000 rows).
  Native crops (EPSG:4326, 0.00025° ≈ 25–30 m) are kept as `<layer>_aoi_4326.tif`.
- Reprojected to the grid as `<layer>_10m.tif`: **bilinear** for treecover2000, **nearest** for
  lossyear and datamask (categorical). Nodata = 255 (0 is a real value in these layers).

**Finding.** treecover2000 is almost zero in Maamora: only 1 % of the AOI has ≥ 25 % cover.
The open cork-oak canopy and the plantations planted after 2000 are missed. Hansen
**loss**, on the other hand, follows the plantation harvest blocks very well (geometric blocks
visible on Sentinel-2), even where treecover2000 = 0. Hansen loss in the AOI: 2,573 ha (2021),
3,581 (2022), 4,860 (2023), 2,093 (2024), 1,096 (2025).

## 3. Forest mask (`data/reference/forest_mask.tif`)

Candidates (all in `forest_mask_candidates.tif`, one band each), compared on the map and
by how much of the 2021–2025 Hansen loss they contain (inside the OSM forest domain):

| Candidate | Area in domain (ha) | Share of Hansen loss 2021–25 inside |
|---|---|---|
| Hansen treecover2000 ≥ 25 % | 3,384 | 1.2 % |
| Hansen treecover2000 ≥ 30 % | 2,777 | 0.9 % |
| WorldCover 2021 *Tree cover* (10) | 29,581 | 32.4 % |
| WorldCover 2021 *Shrubland* (20) | 66,913 | 42.3 % |
| WorldCover *Grassland* (30), for information | 94,477 | 23.0 % |
| **Final mask** | **72,718** | **74.8 %** |

- **25 % vs 30 %:** both thresholds fail in Maamora. Hansen 2000 sees only the densest stands near
  Salé (see the zooms in the notebook), so the choice between 25 and 30 % barely matters (3,684 vs
  3,027 ha). 25 % is kept because it is the closest to the open canopy.
- **WorldCover** at 10 m matches Sentinel-2 much better: *tree cover* = dense eucalyptus / pine blocks and
  closed cork oak; *shrubland* = open cork-oak stands and young plantations, i.e. most of the forest.

**Recommendation (used):**
`forest = (Hansen ≥ 25 %  OR  WorldCover tree  OR  WorldCover shrub)  AND  OSM forest domain (+1 km)  −  Hansen loss before 2021`

- WorldCover 2021 describes the forest at the **start of the window** (better than Hansen 2000).
- The OSM domain (forest estate + 1 km) removes orchards, hedges and shrubby fallow in the Gharb farmland,
  which are not forest. It keeps the forest edge, where encroachment happens.
- Pixels lost before 2021 (Hansen lossyear 1–20, 44,600 ha in the domain) are removed, as required.

**Known limits and next step.**
1. About **25 % of the 2021–2025 loss is outside the mask**, mostly WorldCover *grassland*. These are young
   or recently cut plantations that grew back. Phase 4 adds a Sentinel-2 **dry-season NDVI 2021** test
   (`s2_dry_ndvi` source). In July–September the grass is dry and only trees stay green. This test should
   bring these stands back without using any future information.
2. Removing every pre-2021 loss also removes plantations that were cut before 2021 and have grown back
   (coppice), which could be harvested again in 2021–2025. The dry-season test identifies these stands too.
3. WorldCover 2021 already shows the 2021 harvests as non-forest: only 231 of 2,573 ha of 2021 loss
   is inside the mask. This does not matter for evaluation, which starts in 2022 (year N−1 must be in the window).

## 4. Annual loss labels (`data/labels/loss_<year>.tif`)

`1` where Hansen lossyear == year, `0` elsewhere, `255` where Hansen datamask ≠ land
(no data / water). Years 2021–2025, uint8, project grid. Loss inside the forest mask:
231 ha (2021), 2,947 (2022), 4,421 (2023), 1,900 (2024), 870 (2025).

**What Hansen can and cannot tell:**
- Annual only: it gives the year, not the date.
- 30 m: patches under ~0.3 ha and thin strips are unreliable.
- Stand-replacing loss only: it misses gradual cork-oak degradation.
- The loss year is the year the loss was *detected*. A harvest in November 2023 can be labelled
  2023 but seen by a spring composite only in 2024. The evaluation therefore also gives a
  ±1-year *lenient* score.

## 5. OPERA DIST (`data/reference/dist_alert/`)

- Product: **DIST-ANN-HLS v1**, the annual summary of DIST-ALERT. It is derived from HLS
  (Landsat 8/9 + Sentinel-2) at 30 m. One granule per MGRS tile and year keeps the most confident
  disturbance of that year, so 15 granules (5 tiles × 2023–2025, 92 MB) replace hundreds of daily
  DIST-ALERT granules. MGRS tiles found: 29SPT, 29SQT, 29SQU, 30STC, 30STD.
- Layers used:
  - `VEG-DIST-STATUS`: 3/6 = confirmed ongoing, 7/8 = confirmed finished, <50 % / ≥50 % loss;
    9/10 = confirmed in the previous year, ignored.
  - `VEG-DIST-DATE`: first detection, in days since 2020-12-31.
  - `VEG-ANOM-MAX`: maximum vegetation-cover loss, %.
- Output per year: `dist_ann_<year>_10m.tif` on the grid (nearest), bands `confirmed` (0/1),
  `first_date_days_since_2020-12-31`, `veg_anom_max`. Overlapping tiles are combined:
  confirmed in any tile, earliest date.
- Inside the forest mask:

| Year | DIST confirmed (ha) | Hansen loss (ha) | Hansen pixels also in DIST | DIST pixels also in Hansen | DIST date on Hansen loss (median) |
|---|---|---|---|---|---|
| 2023 | 14,013 | 4,421 | 92.5 % | 29.2 % | 2023-04-11 |
| 2024 | 5,272 | 1,900 | 80.9 % | 29.1 % | 2024-07-23 |
| 2025 | 2,946 | 870 | 75.2 % | 22.2 % | 2025-07-14 |

  DIST catches most Hansen losses and **dates** them, so it is used for detection delay in Phase 4.
  It also flags ~3× more area: partial loss, degradation, and drought stress (2023 was a severe
  drought year). It is therefore not used as a "loss" label.

## 6. Manual validation points (`data/labels/manual_points.geojson`)

- 150 points inside the forest mask, at least 200 m apart (seed 42):
  - 75 in Hansen loss, spread over 2022–2025 (19/19/19/18);
  - 75 in forest without loss (2021–2025), each given a random year N.
- Fields: `id, stratum, year, row, col, label, cause, comment` (EPSG:4326). Order is shuffled, and the
  tool hides the stratum (blind labelling). This file is tracked in git (exception in `.gitignore`).
- Labelling: `agents/labeling.py` → `LabelTool().show()` in notebook 02 (ipywidgets).
  - It shows the same-season RGB of year N−1 and year N, 1.28 km chips, fixed stretch, with a 0.5 ha square.
  - Labels: loss / no_loss / unsure. Causes: harvest, fire, agriculture, urban, degradation.
  - Each answer is saved immediately.
  - Images come from the seasonal composites (Phase 4), or from the raw dates of that season until the composites exist.
