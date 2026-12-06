# Phase 4 — Baseline change detector: results

*Maamora forest, Sentinel-2 L2A 2021–2025, April–September images (29 dates, ≤ 30 % cloud, best date per
month). Reference: Hansen Global Forest Change v1.13 loss inside the forest mask. Produced by
`python tools/run_phase4.py`; numbers from `data/detections/eval/summary.csv`, `pooled_sweep_*.csv`,
`early.csv`.*

## 1. What was compared

| | |
|---|---|
| Composites | per-pixel median of the clear observations of each season window: **spring** (Apr–Jun) and **dry** (Jul–Sep), 2021–2025; 2–3 images per composite |
| `diff` | dNDVI = NDVI(N−1) − NDVI(N) of the **same season** > threshold |
| `zscore` | z of NDVI and NBR in year N against the mean / std of all earlier years (same season, std floor 0.03); flag if both z < −threshold |
| Clean-up | 3×3 opening, patches < 0.5 ha removed, polygons in `detections.gpkg` |
| Reference | **strict** = Hansen loss in year N; **season** = Hansen loss in N−1 or N (a loss after the N−1 composite date is only visible in N) |
| Metrics | pixel precision / recall / F1, object precision (share of polygons touching the reference) and recall (share of reference patches ≥ 0.5 ha found) |

## 2. Results per year (operating point = best season F1 of the sweep)

| Season | Year | Method | Threshold | Pixel P | Pixel R | **Pixel F1** | Object P | Object R | Median delay vs DIST (d) |
|---|---|---|---|---|---|---|---|---|---|
| spring | 2022 | diff | 0.10 | 0.79 | 0.42 | **0.55** | 0.83 | 0.49 | — |
| spring | 2023 | diff | 0.10 | 0.28 | 0.43 | 0.34 | 0.23 | 0.54 | 103 |
| spring | 2023 | zscore | 2.0 | 0.40 | 0.40 | **0.40** | 0.30 | 0.48 | 108 |
| spring | 2024 | diff | 0.10 | 0.79 | 0.06 | 0.11 | 0.84 | 0.11 | 76 |
| spring | 2024 | zscore | 1.0 | 0.74 | 0.31 | **0.43** | 0.78 | 0.31 | 75 |
| spring | 2025 | diff | 0.20 | 0.21 | 0.18 | 0.19 | 0.20 | 0.29 | 62 |
| spring | 2025 | zscore | 2.0 | 0.52 | 0.42 | **0.46** | 0.55 | 0.45 | 65 |
| dry | 2022 | diff | 0.10 | 0.41 | 0.45 | 0.43 | 0.39 | 0.57 | — |
| dry | 2023 | zscore | 1.0 | 0.29 | 0.49 | 0.36 | 0.28 | 0.57 | 160 |
| dry | 2024 | zscore | 1.0 | 0.55 | 0.33 | 0.41 | 0.54 | 0.41 | 100 |
| dry | 2025 | zscore | 1.0 | 0.56 | 0.38 | 0.45 | 0.57 | 0.42 | 110 |

(z-score needs at least two earlier years, so it starts in 2023. Dry-season `diff` 2023–2025: F1 0.12–0.21.)

Pooled over 2023–2025 (sum of the three years, season reference):

| Season | Method | Best threshold | Pixel P | Pixel R | Pixel F1 | Object P | Object R | Flagged (ha) |
|---|---|---|---|---|---|---|---|---|
| spring | diff | 0.10 | 0.39 | 0.32 | 0.20 | 0.39 | 0.41 | 8,818 |
| spring | diff | **0.25 (config)** | 0.58 | **0.05** | 0.08 | 0.62 | 0.12 | 363 |
| spring | zscore | **1.5** | 0.50 | 0.42 | **0.39** | 0.50 | 0.47 | 5,803 |
| spring | zscore | 2.0 (config) | 0.60 | 0.33 | 0.38 | 0.59 | 0.37 | 3,564 |
| dry | zscore | 1.0 | 0.47 | 0.40 | 0.41 | 0.47 | 0.47 | 6,095 |

![Pixel precision-recall, spring 2024](figures/pr_spring_2024.png)

## 3. What the numbers say

1. **The usual dNDVI > 0.25 threshold misses most of the loss here** (recall 5 % pooled). Real clear-cuts in
   Maamora drop by only 0.14–0.20 on average (cases below): the canopy is open (dry-season NDVI of the
   forest: median 0.36) and the sandy ground left after a cut still has some vegetation. The best `diff`
   threshold is the lowest one tested (0.10).
2. **z-score is the better baseline** (pooled spring F1 0.39 vs 0.20; it beats `diff` every year from 2023):
   comparing with several years and dividing by each pixel's own variability removes much of the
   difference between a naturally variable pixel and a real loss.
3. **`diff` 2024 has a very low recall (0.06)**: 2023 was the year with the most loss (442,063 Hansen pixels);
   most 2023 clearing happened before the 2023 spring images, so it is already in the N−1 composite and the
   2023→2024 difference cannot see it, while the season reference still counts it. z-score, which compares
   with 2021–2022 as well, finds it (recall 0.31).
4. **Most false alarms are drought, not clearing.** 2023 was a severe drought year in Morocco: whole areas of
   intact open woodland are browner in spring 2023 (false alarms 1–3 below, mean dNDVI 0.13–0.17 over
   90–124 ha, no Hansen loss, no visible cut). This is the reason for the drought correction of Phase 5.
5. **Delay.** Annual composites can only flag a loss after the season ends: median 62–160 days after OPERA
   DIST's first disturbance date. The single-image early mode (next section) is much faster.

## 4. Early-detection mode (one image at a time)

Each new image is compared with the mean NDVI of the earlier same-season composites (drop > 0.25); an alert
is *confirmed* when flagged again within 30 (or 45) days. Evaluated on the DIST years.

| Year | Confirm days | Alerts | Confirmed | Alerts on Hansen | Object precision (all / confirmed) | Median delay vs DIST: first / confirmed (days) |
|---|---|---|---|---|---|---|
| 2023 | 30 | 220 | 199 | 180 | 0.82 / 0.85 | 45 / 55 |
| 2024 | 30 | 110 | 88 | 84 | 0.76 / **0.86** | **1 / 10** |
| 2025 | 30 | 84 | 65 | 62 | 0.74 / 0.80 | 42.5 / 55 |
| 2025 | 45 | 129 | 121 | 95 | 0.74 / 0.76 | 27 / 62 |

Single-image alerts are **precise** (74–86 % of the polygons are real Hansen loss) and, in 2024, as fast as
OPERA DIST (median 1 day after DIST's first detection; DIST uses Landsat + Sentinel-2, so more images).
The 30-day confirmation adds about 10 days and raises precision. 45 days confirms more alerts in 2025
(the May–June 2025 gap) at a small cost in precision. Recall of the early mode is in the replay
evaluation (Phase 9).

## 5. Three good detections and three false alarms

Best method / season over 2023–2025: z-score, spring, threshold 2.0 (`docs/figures/case_*.png`).

| Case | Id | Year | Area (ha) | Mean dNDVI | Hansen overlap | What is seen |
|---|---|---|---|---|---|---|
| Good 1 | ZS2023-00234 | 2023 | 223 | 0.17 | 75 % | large block cut in plantation compartments |
| Good 2 | ZS2023-00113 | 2023 | 163 | 0.20 | 92 % | rectangular stand cleared, grid of tracks |
| Good 3 | ZS2023-01032 | 2023 | 146 | 0.14 | 50 % | two rectangular blocks cleared (dark canopy → bare sand) |
| False alarm 1 | ZS2023-01565 | 2023 | 124 | 0.13 | 0 % | intact open woodland, browner in the 2023 drought |
| False alarm 2 | ZS2023-01102 | 2023 | 123 | 0.15 | 0 % | same: understorey drying, trees still there |
| False alarm 3 | ZS2023-01427 | 2023 | 91 | 0.17 | 0 % | woodland near a road and fields, uniform browning of the whole area |

![Good detection 2](figures/case_good_2.png)
![Good detection 3](figures/case_good_3.png)
![False alarm 1](figures/case_false_alarm_1.png)
![False alarm 3](figures/case_false_alarm_3.png)

## 6. Choices for the next phases

- Keep **same-season comparisons** only (spring and dry kept separate); spring is the default window.
- Keep z-score (threshold from the validation blocks in Phase 5) as the baseline to beat; `diff` is kept as the
  simplest, explainable method, with a lower threshold.
- Correct the **drought / phenology shift** (median change of the stable forest) — Phase 5a.
- The early mode is kept for alerts (precise and fast); its recall is measured in the Phase 9 replay.
- The forest mask is unchanged: adding the Sentinel-2 dry-season NDVI layer was tested and rejected (inside the
  mask the median dry NDVI is 0.36, so a 0.45 threshold keeps only 23 % of the known forest and adds ~9,900 ha
  of irrigated fields and orchards around it).
