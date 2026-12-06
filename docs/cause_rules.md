# Cause rules (Phase 6)

Each detected polygon gets a **likely cause**, a **confidence** (0–1) and a **reason** in plain words.
The rules are in [`agents/classifier.py`](../agents/classifier.py) (`criteria()`); every threshold
is in the `cause:` section of [`config.yaml`](../config.yaml). Nothing is learned from data: the rules
are a written-down version of what a forester looks at in the images.

```
python -m agents.classifier --year 2024 --method rules      # rules (default)
python -m agents.classifier --year 2024 --method rf         # only with >= 80 labelled polygons
```

Only polygons with a **new drop** get a cause (mean dNDVI or dNBR ≥ `detection.new_drop_min` = 0.05):
the random forest detector also flags land that was already bare in the N−1 image, which is not a new
event (see [results_phase6.md](results_phase6.md)).

## 1. Features per polygon

Computed by [`agents/features.py`](../agents/features.py) and saved in `data/detections/features.csv`.

| Group | Feature | Meaning |
|---|---|---|
| Spectral change | `dNDVI`, `dNBR`, `dNDMI` | mean drop of the index, year N-1 → N (same season) |
| After the loss | `ndvi_after`, `nbr_after`, `ndbi_after`, `bsi_after` | surface just after the event (NDBI = built-up, BSI = bare soil) |
| One year later | `ndvi_next`, `regrowth` | `regrowth` = share of the NDVI drop recovered in N+1 |
| Seasonality | `ndvi_dry_after`, `seasonal_amp` | spring NDVI − dry-season NDVI after the loss: crops green in spring and are bare in summer |
| Canopy type | `ndvi_dry_before` | dry-season (Jul–Sep) NDVI of year N−1: dense evergreen eucalyptus / pine stands stay green, the open cork-oak woodland much less (forest median 0.36, densest 15 % ≥ 0.5) |
| Shape | `area_ha`, `compactness`, `rectangularity`, `elongation` | rectangularity = polygon area / minimum rotated rectangle area |
| Land use | `plantation_frac` | share of a 250 m ring around the polygon that was clear-cut in 2001–2020 (Hansen); the ring is used because the forest mask excludes those pixels themselves |
| | `wc_crop_frac`, `wc_built_frac` | ESA WorldCover 2021 cropland / built-up share |
| Distances | `dist_crop_m`, `dist_built_m`, `dist_road_m` | cropland: WorldCover + OSM farmland; built-up: OSM buildings and built land use (military areas excluded) + WorldCover built-up patches ≥ 1 ha after a 3×3 opening (removes forest roads mapped as built-up); roads: OSM |
| Fire | `burnt_effis` | an EFFIS burnt area within 1 km and ±30 days of the event window |
| | `effis_overlap` | share of the polygon inside such a burnt area |
| Admin | `province`, `region` | geoBoundaries ADM2 / ADM1 |

## 2. Criteria (evidence) per class

`R` = required: a class can only win if at least one of its required criteria is met.

### Plantation harvest (`plantation_harvest`)
| Criterion | Weight | Test |
|---|---|---|
| dense_canopy (R) | 3 | `ndvi_dry_before > 0.5` |
| rectangular | 2 | `rectangularity > 0.6` |
| managed_area | 1 | `plantation_frac > 0.2` |
| regrowth (R) | 2 | `regrowth > 0.25` (eucalyptus coppice regrows within a year) |
| large | 1 | `area_ha > 1` |
| not_built | 1 | `dist_built_m > 300` |

### Fire (`fire`)
| Criterion | Weight | Test |
|---|---|---|
| effis (R) | 4 | EFFIS burnt area within 1000 m and 30 days |
| nbr_drop (R) | 2 | `dNBR > 0.3` |
| nbr_vs_ndvi | 1 | `dNBR / dNDVI ≥ 1.3` (charred surface) |
| burnt_surface | 1 | `nbr_after < 0` |
| irregular | 1 | `rectangularity < 0.5` |

### Conversion to agriculture (`agriculture`)
| Criterion | Weight | Test |
|---|---|---|
| near_crops (R) | 2 | `dist_crop_m < 300` |
| crop_cycle (R) | 3 | `seasonal_amp > 0.15` |
| cropland_cover | 1 | `wc_crop_frac > 0.3` |
| not_plantation | 1 | `ndvi_dry_before < 0.5` |
| no_regrowth | 1 | `regrowth < 0.2` |

### Urban expansion / infrastructure (`urban_infrastructure`)
| Criterion | Weight | Test |
|---|---|---|
| near_built (R) | 3 | `dist_built_m < 150` |
| built_signal | 1 | `ndbi_after > 0.25` |
| bare | 1 | `bsi_after > 0.1` |
| near_road | 1 | `dist_road_m < 100` |
| permanent | 2 | `regrowth < 0.2` |

### Degradation / other (`degradation_other`)
| Criterion | Weight | Test |
|---|---|---|
| moderate_drop (R) | 2 | `dNDVI < 0.3` and **not** inside a mapped burnt area (`effis_overlap > 0.3`: the fire explains the drop) |
| small | 1 | `area_ha < 2` |
| irregular | 1 | `rectangularity < 0.5` |
| open_woodland | 1 | `ndvi_dry_before < 0.45` |
| persistent | 2 | `regrowth < 0.2` |

## 3. From criteria to a decision

For each class, only the criteria that **can be tested** count (a missing feature, e.g. no N+1 image
for `regrowth`, is skipped instead of counted as "no"):

$$\text{score} = \frac{\sum \text{weights met}}{\sum \text{weights tested}}, \qquad
\text{coverage} = \frac{\sum \text{weights tested}}{\sum \text{all weights}}$$

$$\text{evidence} = \text{score} \times (0.5 + 0.5 \times \text{coverage})$$

so a class judged on half of its evidence cannot reach full confidence. A class with no required
criterion met gets evidence 0.

With $e_1 \ge e_2$ the two best classes and margin $m = 0.15$:

$$\text{confidence} = e_1 - 0.5 \cdot \max\bigl(0,\; e_2 - (e_1 - m)\bigr)$$

(a close second class lowers the confidence). If `confidence < 0.5` the cause is **unknown** and
the reason gives the best guess and why it is too weak.

### Example

A 4 ha polygon, dry-season NDVI 0.60 the year before, rectangularity 0.72, 5 % of its 250 m ring
clear-cut in 2001–2020, 900 m from built-up areas, no N+1 image yet:

| Class | Tested | Met | score | coverage | evidence |
|---|---|---|---|---|---|
| harvest | 3+2+1+1+1 = 8 | 3+2+1+1 = 7 | 0.875 | 8/10 | 0.79 |
| others | — | no required | — | — | 0 |

→ `plantation_harvest`, confidence 0.79, reason *"Likely plantation harvest: dense evergreen canopy before
the cut (dry-season NDVI 0.60, typical of eucalyptus / pine stands; the cork-oak woodland is open);
regular block shape (rectangularity 0.72); large clearing (4.0 ha); away from built-up areas (900 m)."*

## 4. Known limits

- There is **no plantation map** for Morocco in SDPT. A first version used past Hansen clear-cuts
  (2001–2020) as a plantation mask, but on the real data it never overlapped a detection (the forest
  mask removes those pixels) and, in a 250 m ring, it does not separate loss from stable forest (62 %
  of the 2021–25 loss vs 50 % of stable forest have a past clear-cut nearby). It is kept as weak support
  only; the key harvest evidence is the dense dry-season canopy before the cut.
- NDBI does not separate buildings from bare sand on Maamora's sandy soils (median NDBI after a
  clear-cut ≈ 0.28): it is supporting evidence only, urban needs to be next to mapped built-up land.
- Dense canopy is not only plantations: a dense natural stand cut in blocks would also look like a harvest.
- WorldCover is from 2021: new fields or buildings are only seen through the spectral features.
- Without FIRMS (no key), fire relies on EFFIS (fires ≳ 30 ha) and the NBR signature: small fires
  can end up as `degradation_other` or `unknown`.
- Harvest needs a dense canopy before the cut **or** regrowth one year later: medium-density compartments cut
  in the latest year (no N+1 image yet) end up `unknown` or, next to a village, `urban_infrastructure`.
- `regrowth` and `seasonal_amp` need the next images: recent detections are judged on less
  evidence (lower coverage, so lower confidence) until those images exist.

## 5. Labels and the optional random forest

`CauseLabelTool` in [`agents/labeling.py`](../agents/labeling.py) shows N-1 / N / N+1-dry chips of a
balanced sample of polygons (predicted cause hidden) and writes `data/labels/cause_labels.csv`
(`id, cause_label, comment, labelled_at`). With ≥ 80 labels in the 5 classes, `--method rf` trains a
random forest on the same features (cross-validated in `docs/results_phase6.md`); otherwise the rules
stay the default.
