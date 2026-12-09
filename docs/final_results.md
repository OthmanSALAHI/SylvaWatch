# Final results (Phase 9)

*Maamora forest (Morocco), Sentinel-2 L2A 2021–2025, ~1 image a month April–September (29 dates).
Reference: Hansen Global Forest Change v1.13 (annual loss) and NASA OPERA DIST-ALERT (date of the first
disturbance, Landsat + Sentinel-2). All numbers are on the **test blocks** (5 × 5 km blocks never used for any
choice) unless written otherwise. Files: `data/detections/eval/compare_spring.csv`,
`replay_*_test_t0.15_c45.*`, `causes_summary.csv`, `effis_check.csv`, the pipeline run report.*

## 1. Final results table

| What | Method | Result |
|---|---|---|
| **Annual detection** (same season N−1 → N, spring composites, 2023–2025) | dNDVI difference (baseline) | pixel F1 0.18 (P 0.13, R 0.29) |
| | z-score of NDVI and NBR vs earlier years | pixel F1 0.36 (P 0.35, R 0.38) |
| | multi-index, drought-corrected per 5 km block | pixel F1 0.37 (P 0.42, R 0.33) |
| | pretrained embeddings (SSL4EO ResNet18, inference only) | pixel F1 0.41 (P 0.38, R 0.44) |
| | **random forest, 26 features (chosen)** | **pixel F1 0.68 (P 0.72, R 0.64); object F1 0.65** |
| | RF polygons with a new drop (used for causes / alerts) | pixel F1 0.61 (P 0.77, R 0.50) |
| **Early detection** (single images, NDVI drop > 0.15 vs earlier years, confirmed within 45 days), replay of 2024 and 2025 | Hansen loss patches ≥ 0.5 ha found | 2024: 38 / 100 (45 % of the area); 2025: 43 / 79 (82 % of the area) |
| | … among patches cut before the last image of the year | 2024: 45 %; 2025: 69 % (early + annual RF: 85 % / 94 %) |
| | flagged on the **first clear image** after the cut | 79 % (2024), 93 % (2025) |
| | end-of-season alerts on real loss (Hansen N−1 or N) | 60 % (2024: 56/94), 66 % (2025: 106/160) |
| **Cause** (rules, no labels) | 2,016 RF polygons 2022–2025 (13,408 ha) | degradation / other 52 % of the area, harvest 19 %, unknown 19 %, urban 5 %, fire 5 %, agriculture 0.5 % |
| | EFFIS fires inside the forest detected / called fire | 7 of 11 detected; 7 of 7 called fire |
| **Run time** (laptop CPU, no GPU) | RF training | 117 s |
| | full pipeline on 5 years, from composites to alerts | 46 min; second run 2.6 s (all skipped) |

## 2. Detection delay (the main question)

Replay: the images of 2024 and 2025 are given to the system one by one, in date order, as in operation
(`python tools/replay.py --year 2024 --until 2025-09-30 --split test`). For each Hansen loss patch:

| Median over the patches found early | 2024 (38 patches) | 2025 (43 patches) |
|---|---|---|
| days between the first clear image after the cut and the first flag | **0** (79 % at the first image) | **0** (93 %) |
| days between the first clear image and the confirmation (second flag) | 35 (next monthly image) | 35 |
| **days earlier than the annual composite method** (RF on the spring composites) | **70** | **35** |
| days before the end of the Hansen year (earliest date an annual map could exist; it is published months later) | ≥ 182 | ≥ 220 |
| days after OPERA DIST's first detection (DIST uses Landsat + Sentinel-2, every 2–3 days) | +40 | **−14** (before DIST) |

**Answer:** when a clear Sentinel-2 image shows the cut, the system flags it on that image (median delay 0 days
after the first clear image), it confirms it on the next image (~35 days with one image a month), and it is
1–2.5 months ahead of the annual composite method and at least half a year ahead of an annual product such as
Hansen. Compared with OPERA DIST, which uses many more images, it is about as fast (2 weeks earlier in 2025,
6 weeks later in 2024). With every clear Sentinel-2 image (every 5 days) instead of one a month, the
confirmation delay would fall to ~5–10 days.

The spread in `docs/figures/replay_delays.png` (b) has two groups one year away from the median. In 2024, 10 patches cut in June–July, after the spring composite window, are flagged at once by the early mode but reach the annual method only with the 2025 composite (+355 to +370 days). In 5 others the annual random forest already flagged a first, partial loss in spring 2024, and the early mode saw the main cut only on the first image of 2025 (−335 to −370 days): the clearing happened after the last image of 2024.

### Threshold choice (single-image NDVI drop)

| Threshold (confirmation) | 2024 patches found | 2025 patches found | End-of-season alerts on real loss | Peak number of open candidates on one image | Median vs DIST (2024 / 2025) |
|---|---|---|---|---|---|
| 0.25, 30 d (Phase 4 default) | 16 % | 20 % | 51 % / 60 % | 89 | +28 / +14 d |
| **0.15 (chosen, 45 d)** | **38 %** | **54 %** | 60 % / 66 % | 553 | +40 / −14 d |
| 0.10, 30 d | 73 % | 80 % | 66 % / 58 % | 1,471 | −4 / −10 d |

0.25 is precise but misses most cuts (in Maamora a clear-cut lowers NDVI by only 0.14–0.20: open canopy, sandy
soil). 0.10 finds most patches but one hazy image (June 2025) opens ~1,400 candidates at once. 0.15 is the
compromise; the end-of-season precision is about the same for all three because unconfirmed candidates expire.
The confirmation window was raised from 30 to 45 days because the archive has ~1 image a month (confirmed
early patches 2024: 14 → 27 of 38; 2025: 4 → 33 of 43).

## 3. Error analysis

### False alarms
1. **Drought browning** (2023): whole areas of intact open woodland look browner in a dry year. Measured
   effect: removing the median change of the forest per 5 km block raises F1 from 0.22 to 0.33; the RF learns
   the same from the "before" moisture (NDMI) and SWIR bands.
2. **Single bad images**: the 29 June 2025 image opens 525 candidates at threshold 0.15 (haze / phenology);
   most are never confirmed and expire. A cloud / haze score per image (the supervisor's image decision) or a
   higher threshold for one-off flags would cut this.
3. **Land already bare in N−1**: the RF, trained on Hansen loss of N−1 or N, also flags last year's cuts (in
   2024, 608 of its 833 polygons). They are not new events → the new-drop gate (dNDVI or dNBR ≥ 0.05) keeps
   them out of causes and alerts (year-N precision 0.25 → 0.34).

### Missed loss
1. **Cuts after the last image of the season**: the archive only has April–September images. In 2025, 20 of
   the 36 missed patches were cut in October–November (OPERA DIST dates); they can only be seen in spring
   2026. An operational system would use all images of the year.
2. **Small NDVI drops**: thinning, selective cutting, understorey fires, cuts in open woodland lower NDVI by
   < 0.15; the single-image mode misses them, the RF (which uses SWIR and NBR) finds part of them later.
3. **Small patches** (median 1.1–1.3 ha) at the limit of the 0.5 ha minimum and of Hansen's 30 m pixels.

### Wrong causes (from the example images, no labels yet)
- Medium-density plantation compartments cut in the latest year: no dense canopy and no regrowth yet →
  `unknown`, or `urban_infrastructure` when a village is within 150 m (2 of 12 examples).
- A large clearing within 1 km of a small EFFIS fire can be called fire (salvage cut or harvest).
- Most small partial losses are `degradation_other`: correct as "other / partial loss", not more specific.

### Reference data limits
Hansen is annual and at 30 m, misses some degradation, and its year is the year the loss was mapped; OPERA DIST
exists only from 2023. The forest mask (OSM) excludes stands cut before 2021. All metrics carry this noise.

## 4. Operational run (pipeline)

Command: `python -m orchestrator.pipeline --incremental --no-collect` on the 29 real images (2021–2025),
starting from an empty alert database (log `data/logs/pipeline_20261206_044644.log`).

| Step (4 years, 2022–2025) | Time | Output |
|---|---|---|
| composites (spring, 2021–2025) | 0 s | existing files adopted (same image dates) |
| early mode (each image vs earlier years) | 849 s | 2,429 candidate polygons, 2,118 confirmed → 1,801 alerts created, 317 merged |
| annual detection (RF, spring composites) | 597 s | 2,924 polygons, 18,171 ha |
| causes (new-drop gate, rules) | 665 s | 2,016 polygons |
| alerts (dedup, priority, thumbnails) | 647 s | 1,123 created, 893 merged into existing alerts |
| export + e-mail (dry run) | 3 s | GeoJSON + CSV of 2,924 alerts; HTML e-mail with the 25 most recent high-priority alerts (0.7 MB) |
| **total** | **2,760 s (46 min)**, 0 failed | |
| **second run in a row** | **2.6 s** | all 25 steps skipped (*up to date*), database unchanged |

Alerts in the database (2,924, 15,808 ha):

| Origin | Alerts | Area (ha) | Level | Cause |
|---|---|---|---|---|
| early flag, later confirmed by the annual detector | 749 | 10,089 | all *alert* | from the annual polygon |
| annual detector only | 1,084 | 3,191 | 338 alert, 746 candidate | from the polygon |
| early flag only (no annual polygon with a new drop) | 1,091 | 2,528 | all *alert* | *unknown* (no cause without an annual polygon) |

- **76 % of the area** of the annual alerts (41 % of the alerts) had already been flagged by the early mode,
  in line with the replay (§ 2).
- Priority: 244 high (8,495 ha: degradation 136, urban 64, agriculture 13, unknown 12, fire 11, harvest 8),
  526 medium, 2,154 low. The 1,091 early-only alerts are small (median ~1 ha) and almost all low priority:
  part of them are real losses the annual detector misses, part are short-lived drops (haze, phenology).
- Data on disk: 6.8 GB in total (under the 8 GB limit); alert database 13 MB, thumbnails 58 MB.
- The dashboard opened on this database (2,924 alerts, high-priority filter → 244) with no browser error;
  screenshot `docs/figures/dashboard_detail.jpg` (redesigned dashboard).
