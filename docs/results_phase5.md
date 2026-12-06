# Phase 5 — Improved change detector: results

*Maamora forest, spring composites (April–June), years 2023–2025 (z-score needs two earlier years).
Reference: Hansen GFC v1.13 loss inside the forest mask. Produced by `python -m agents.rf --train` and
`python tools/compare_methods.py --window spring` (67.7 min on the laptop CPU); numbers from
`data/detections/eval/screening_summary_spring.csv`, `sweep5_spring.csv`, `compare_spring.csv`.*

## 1. Protocol: nothing chosen on the test blocks

The AOI is cut into 5 × 5 km blocks (109 blocks with ≥ 100 ha of forest), dealt into three groups with a
similar amount of loss (`data/reference/blocks.tif`):

| Split | Share | Loss 2022–25 | Used for |
|---|---|---|---|
| train | 40 % | 4,069 ha | random forest training only |
| val | 30 % | 3,093 ha | every choice: variant, drought correction, threshold |
| test | 30 % | 2,932 ha | the numbers below, nothing else |

1. **Screening on val**: every variant scored with raw pixel precision-recall (no clean-up).
2. **Threshold on val**: full sweep with the detector's clean-up (3×3 opening, ≥ 0.5 ha), pooled 2023–2025;
   the best val season F1 gives the threshold.
3. **Test**: each method with its chosen variant and threshold, evaluated once on the test blocks.

"Season" reference = Hansen loss of year N−1 or N (a spring-to-spring comparison covers July N−1 → June N);
"strict" = loss of year N only.

## 2. Drought correction (5a, no model)

Screening on the val blocks, raw pixels, best threshold of each variant:

| Drought correction | Rule | Val pixel F1 (season) | Test F1 at the same threshold |
|---|---|---|---|
| none | 2 of 3 indices (NDVI, NBR, NDMI) | 0.22 | 0.18 |
| global (median drop of the whole forest) | 2 of 3 | 0.31 | 0.26 |
| **local (median drop per 5 km block)** | **2 of 3** | **0.33** | **0.33** |
| local | mean of the 3 | 0.33 | 0.32 |
| local | NDVI only | 0.30 | 0.29 |

Removing the drought / phenology shift is the single largest gain without a model (+0.11 F1): in a dry year
the whole woodland is browner, and subtracting the median change of the surrounding forest removes most of
it. A local (per block) correction works better than one value for the whole forest because the drought is
not uniform (sandy east vs coastal west). Using two of three indices is slightly better than NDVI alone.

## 3. All methods on the test blocks

| Method | Variant | Threshold (val) | Pixel P | Pixel R | **Pixel F1** | Object P | Object R | Object F1 | Flagged (ha) | F1 2023 | F1 2024 | F1 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `diff` (dNDVI) | — | 0.10 | 0.13 | 0.29 | 0.18 | 0.13 | 0.36 | 0.19 | 9,746 | 0.28 | 0.07 | 0.12 |
| `zscore` | NDVI + NBR | 1.5 | 0.35 | 0.38 | 0.36 | 0.31 | 0.44 | 0.36 | 4,890 | 0.33 | 0.37 | 0.43 |
| `multi` | local drought, 2 of 3 | 1.5 | 0.42 | 0.33 | 0.37 | 0.29 | 0.35 | 0.32 | 3,599 | 0.35 | 0.49 | 0.19 |
| `embed` | SSL4EO ResNet18, 13 bands, layer2 | 0.20 | 0.38 | 0.44 | 0.41 | 0.31 | 0.60 | 0.41 | 5,280 | 0.52 | 0.41 | 0.25 |
| **`rf`** | 26 features, 200 trees | **0.7** | **0.72** | **0.64** | **0.68** | **0.73** | **0.59** | **0.65** | 4,034 | **0.71** | **0.68** | **0.59** |

(Pixel metrics: season reference. With the strict reference the RF reaches P 0.25 / R 0.50 / F1 0.33: it was
trained on season labels, so a loss of N−1 seen in the N composite counts as an error there.)

![All methods on the test blocks](figures/compare_pr_spring.png)

## 4. What the numbers say

1. **The random forest is by far the best** (test pixel F1 0.68 vs 0.36 for the z-score baseline, best every
   year). At its validation threshold 72 % of the flagged pixels are real loss and it finds 64 % of the loss,
   while flagging less area than the z-score (4,034 vs 4,890 ha).
2. **Why it works:** its most useful features are the NBR / moisture ones, not NDVI (permutation importance:
   F1 drop when the feature is shuffled):

   | Feature | Gini | F1 drop |
   |---|---|---|
   | zNBR (NBR z-score vs earlier years) | 0.087 | **0.093** |
   | dNBR_norm (drought-corrected NBR drop) | 0.109 | 0.036 |
   | zNDVI | 0.071 | 0.032 |
   | NDMI_prev (moisture the year before) | 0.070 | 0.021 |
   | B11_cur (SWIR after) | 0.064 | 0.020 |
   | B08_prev (NIR before) | 0.033 | 0.016 |

   SWIR (B11, B12) sees the bare sand left after a cut much better than the red band; the "before" values
   (NDMI_prev, B08_prev) tell dense stands from open woodland, where the same drop means less.
3. **Drought correction alone** (`multi`) gives about the same F1 as the z-score (0.37 vs 0.36) with fewer
   false alarms (precision 0.42 vs 0.35) and no need for two baseline years, but it is unstable from year to
   year (0.49 in 2024, 0.19 in 2025).
4. **Pretrained embeddings** (inference only, no training) beat the hand-made indices (0.41) and have the
   best object recall (0.60), but they work on an 80 m grid, so polygon edges are coarse and many objects
   are too large; they do not reach the RF.
5. `diff` (dNDVI) stays the weakest (0.18). It is kept only as the simplest explainable method.

## 5. Choice and limits

- **`rf` is the default detector** for the cause classifier, the alerts and the pipeline
  (`cause.detector_method: rf`, `detection.rf.threshold: 0.7`). The other thresholds in `config.yaml` were
  also set to their validation values (diff 0.10, zscore 1.5, multi 1.5 with local correction, embed 0.20).
- The RF was trained on the train blocks of 2022–2025, so the test numbers measure **spatial**
  generalisation (new places, same years). A new year with a different climate is not tested; retraining
  once a year with the new Hansen loss is planned (`python -m agents.rf --train`).
- Blocks touch each other: some spatial auto-correlation across block edges may make the test score a
  little optimistic for all methods.
- Hansen labels are themselves imperfect (30 m, annual, some degradation missed) and the forest mask
  removes the plantation stands cut before 2021.
- Cost on the CPU: RF training 117 s (300,000 pixels), RF inference ~2.8 min per year, embeddings
  ~2.5 min per year for the whole AOI; no GPU and no deep-learning training.
