# Project scope — Early detection of deforestation by remote sensing (Maamora, Morocco)

*AI Agentique, S9 — Othman SALAHI, Groupe 2*

## 1. Study area

| Item | Value |
|---|---|
| Forest | Maamora forest (Forêt de la Maâmora), Rabat-Salé-Kénitra region, Morocco |
| Type | Mediterranean lowland cork oak (*Quercus suber*) forest + eucalyptus, pine and acacia plantations |
| Size | ~130,000–133,000 ha; 5 management cantons (A → E, west → east) |
| Published extent | 6°00'–6°45' W, 34°00'–34°20' N (~68 km W–E × 38 km N–S) |
| **AOI used (bbox, WGS84)** | **lon −6.80 → −5.95, lat 33.95 → 34.36** |
| AOI file | [`data/aoi/maamora.geojson`](../data/aoi/maamora.geojson) |
| Forest mask | [`data/aoi/maamora_forest_osm.geojson`](../data/aoi/maamora_forest_osm.geojson) (OSM `landuse=forest` / `natural=wood` inside the AOI, © OpenStreetMap contributors, ODbL) |
| Processing grid | EPSG:32629 (WGS 84 / UTM 29N), 10 m pixels |

**How the AOI was checked.** The first bounding box (lon −6.80 → −6.25, lat 33.95 → 34.30)
was compared with (a) the OSM relation *Forêt de la Maâmora* (id 22115010, lon −6.75 → −6.39,
lat 34.00 → 34.29, only the western cantons, ~35,000 ha mapped), (b) all OSM forest polygons
around it, which continue east to about −5.97 (cantons D and E, north-east of Tiflet / west of
Sidi Slimane), and (c) the published extent above. The box was therefore extended east to −5.95
and north to 34.36. The AOI is about 78 km × 46 km (~3,600 km²). Only ~35–40 % of it is forest;
the rest (farmland, Salé/Kénitra suburbs) is kept because encroachment and urban expansion
happen at the forest edge.

Sentinel-2 MGRS tiles covering the AOI: 29SPT, 29SPU, 29SQT, 29SQU, 30STC, 30STD
(relative orbit 137 covers the whole AOI; orbit 94 only covers the eastern edge).

## 2. Time window

- **2021-01-01 → 2025-12-31** (Sentinel-2 L2A, Sentinel-2A/B/C).
- Comparisons are made **between the same season of different years** (e.g. April–May 2023 vs
  April–May 2024), never between consecutive images, because summer drought lowers NDVI every year
  (cork oak understorey, annual grasses, plantations).
- Note: Sentinel-2 processing baseline 04.00 (from 25 Jan 2022) adds a radiometric offset
  (BOA_ADD_OFFSET = −1000). The collector harmonises all dates to the same scale so that 2021
  images can be compared with later ones.

## 3. Minimum mapping unit

- **Minimum clearing size: 0.5 ha** = 50 pixels at 10 m (e.g. ~70 m × 70 m).
- Detections smaller than 0.5 ha are dropped (they are mostly isolated tree loss, shadows or noise).

## 4. Target classes (cause of loss)

| Code | Class | Typical signature in Maamora |
|---|---|---|
| `harvest` | **Plantation harvest** | Clear-cut of eucalyptus / pine stands; regular geometric blocks along forest roads; regrowth (coppice) after 1–2 years |
| `fire` | **Fire** | Summer (Jun–Oct), sharp NIR drop and SWIR rise (dNBR), irregular shape, burnt scar |
| `agriculture` | **Agriculture** | Clearing at the forest edge, then crop phenology (green in winter/spring, bare in summer), field patterns |
| `urban` | **Urban / infrastructure** | Near Salé, Kénitra, Sidi Yahya, Tiflet, roads/highways; persistent bright, built-up spectrum (high SWIR, low NDVI all year) |
| `degradation` | **Degradation / other** | Gradual canopy thinning of cork oak (dieback, overgrazing, illegal cutting), small diffuse losses, anything not in the classes above |

## 5. Metrics

| Metric | Definition | How it is computed |
|---|---|---|
| **Precision** | Share of alerts that are real forest loss | TP / (TP + FP), at polygon level (an alert is TP if it overlaps a reference loss polygon by ≥ 50 % of its area or ≥ 0.5 ha) |
| **Recall** | Share of real loss that is detected | TP / (TP + FN), on reference polygons ≥ 0.5 ha |
| **Detection delay (days)** | How early the loss is detected | `date of first alert − date of the event` (event date from the reference: DIST-ALERT first-detection date, or manual interpretation of Sentinel-2 time series; Hansen only gives the year). Reported as median and 90th percentile |

Area-based precision/recall (in hectares) will also be reported, because many small polygons can
hide errors on large ones.

## 6. Reference data (for Phase 3)

| Dataset | Covers Maamora? | Use |
|---|---|---|
| RADD, GLAD-L, GLAD-S2 | **No** (tropics only) | — |
| **Hansen Global Forest Change** v1.13 (2000–2025), tile `40N_010W` | Yes, 30 m, **annual** loss year | Yearly validation of 2021–2025 detections (no exact dates) |
| **OPERA DIST-ALERT-HLS** (NASA, global, 30 m, from HLS) | **Yes**, granules for MGRS tiles 29SPT/29SQT/29SQU/30STC/30STD from **2023-01-01** to today | Dated vegetation-disturbance alerts → detection delay for 2023–2025 |
| OPERA DIST-ANN-HLS (annual summary) | Yes, 2023, 2024, 2025 | Yearly disturbance summary |
| Manual labels (photo-interpretation of Sentinel-2 + Google/Esri imagery) | — | Cause labels (Phase 3/4) and checking of the products above |

## 7. Out of scope for the first version

- Sentinel-1 radar (clouds are a smaller problem here); added later as a second source.
- Deep-learning models (torchgeo, Phase 5).
- Selective logging below 0.5 ha.
