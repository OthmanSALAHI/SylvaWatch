# Phase 6 — Likely cause of each detection: results

*Detections of the Phase 5 random forest (`rf`, spring, threshold 0.7), years 2022–2025. Rules in
[cause_rules.md](cause_rules.md). Produced by `python -m agents.classifier --year N --detector rf` and
`python tools/phase6_report.py`; numbers from `data/detections/eval/causes_summary.csv` and `effis_check.csv`.*

**No cause labels exist yet** (`data/labels/cause_labels.csv` is empty), so there is no confusion matrix:
the checks below are the EFFIS fire records, the example images, and the plausibility of the numbers.
The optional random forest for causes stays off until ≥ 80 polygons are labelled with `CauseLabelTool`.

## 1. Which polygons get a cause

The RF was trained on Hansen loss of N−1 **or** N, so it also flags land that was **already bare in the N−1
composite** (cut before the previous spring). Those polygons have no spectral change between the two
composites, so their cause cannot be read from the images, and they are not new events. Checked on 2023 and
2024: polygons with mean dNDVI < 0.05 cover Hansen loss of **N−1** on 41–43 % of their area and loss of N on
only 7–9 % (polygons with a real drop: 42–46 % loss of N).

New rule (`detection.new_drop_min: 0.05`): a polygon gets a cause and an alert only if its mean dNDVI **or**
dNBR is ≥ 0.05. The pixel detections are unchanged. Effect on the test blocks, 2023–2025:

| RF polygons | Pixel P (N−1 or N) | Pixel R (N−1 or N) | F1 | Pixel P (year N only) | F1 (year N only) | Flagged (ha) |
|---|---|---|---|---|---|---|
| all | 0.71 | 0.63 | 0.67 | 0.25 | 0.34 | 4,062 |
| with a new drop | **0.77** | 0.50 | 0.61 | **0.34** | **0.41** | 2,984 |

| Year | RF polygons | With a new drop (classified) |
|---|---|---|
| 2022 | 525 | 504 |
| 2023 | 904 | 653 |
| 2024 | 833 | 411 (most of the rest is 2023 loss seen again) |
| 2025 | 662 | 448 |

## 2. Causes per year

Number of polygons (area in ha):

| Cause | 2022 | 2023 | 2024 | 2025 | Total | Share of area | Mean confidence |
|---|---|---|---|---|---|---|---|
| plantation_harvest | 51 (133) | 204 (1,851) | 73 (589) | 8 (7) | 336 (2,580) | 19 % | 0.64 |
| fire | 2 (2) | 3 (469) | 9 (84) | 4 (83) | 18 (639) | 5 % | 0.68 |
| agriculture | 10 (18) | 25 (47) | 8 (5) | 0 | 43 (70) | 0.5 % | 0.63 |
| urban_infrastructure | 34 (114) | 30 (193) | 23 (234) | 38 (110) | 125 (651) | 5 % | 0.73 |
| degradation_other | 387 (2,306) | 300 (2,074) | 262 (1,695) | 277 (868) | 1,226 (6,944) | 52 % | 0.71 |
| unknown | 20 (190) | 91 (881) | 36 (494) | 121 (961) | 268 (2,525) | 19 % | 0.41 |
| **Total** | 504 | 653 | 411 | 448 | **2,016 (13,408 ha)** | | |

![Detections 2022–2025 by likely cause](figures/cause_map.png)

What the numbers say:

1. **Most polygons are small, moderate drops in open woodland** (median 1.3 ha, dNDVI 0.15, dry-season NDVI
   before 0.33): partial canopy loss, thinning, dieback. The rules call these `degradation_other`. Without
   labels this cannot be split further; it is the "other / partial loss" class, not proof of illegal cutting.
2. **2023 is the harvest year** (204 polygons, 1,851 ha), consistent with 2023 being the year of most Hansen
   loss (Phase 4). Harvest is recognised by a dense canopy before the cut **or** fast regrowth one year later
   (eucalyptus coppice). In 2025 there is no N+1 image yet, so regrowth cannot be tested: only 8 harvests, and
   `unknown` rises to 121. These polygons will be re-classified when the 2026 images arrive.
3. **Urban** polygons are along the coast and near Salé / Kénitra and the villages inside the forest
   (west and north of the map); **fire** polygons are few and match EFFIS records (next section).

## 3. Check against EFFIS burnt areas

All EFFIS fires 2021–2025 in the AOI (`effis_check.csv`); a fire is "detected" if an RF polygon (with a new
drop) of the matching detection year touches it:

| Fire date | EFFIS (ha) | In forest domain | Detected | Cause given |
|---|---|---|---|---|
| 2021-07-16 | 4 | yes | yes (0.9 ha) | **fire** |
| 2021-11-10 | 34 | no | — | — |
| 2022-05-16 | 25 | no | — | — |
| 2022-07-25 | 6 | yes | no | — |
| 2023-06-27 | 17 | yes | yes | **fire** |
| 2023-06-27 | 2 | yes | yes | **fire** |
| 2023-06-27 | 9 | yes | no | — |
| 2024-05-11 | 29 | yes | yes (26 ha) | **fire** |
| 2024-06-27 | 4 | yes | no | — |
| 2024-07-08 | 20 | yes | yes | **fire** |
| 2024-08-16 | 42 | yes | no | — |
| 2025-04-23 | 8 | yes | yes (7.8 ha) | **fire** |
| 2025-05-09 | 2 | yes | yes (2.2 ha) | **fire** |
| 2025-11-01 | 39 | yes | not yet (after the last image) | — |

- **7 of the 11 fires** inside the forest domain (before the last image) touch a detection, and **all 7 are
  classified as fire**.
- First version: only 5 of 7. The 2021-07-16 fire (0.9 ha detected) and the 2024-05-11 fire (26 ha) were
  called degradation: understorey fires, the trees survived, NBR drop 0.20–0.23 (below 0.3), so the fire
  evidence (EFFIS within 1 km + burnt surface) lost to "moderate drop in open woodland". Fix: a polygon at
  least 30 % inside an EFFIS burnt area of the same period (`effis_overlap`) no longer counts as a moderate
  'other' drop — the fire explains it. (Giving the overlap its own weight was tried first and rejected: it
  also lowered the fire score of every polygon near, but not inside, a burnt area.)
- Missed fires are mostly understorey fires in open woodland (small NDVI change) or fires after the spring
  composite (2024-08-16 → should appear in spring 2025 but the canopy recovered).
- Fire class is driven by EFFIS: the 2023 fire area (469 ha) is dominated by one large polygon within 1 km of
  an EFFIS fire. A large clearing next to a small fire can be called fire (example 1 below may be a salvage
  cut after the fire).

## 4. Two examples per cause

N−1 spring | N spring | N+1 dry season (chips from the composites; yellow = detection).

![Harvest](figures/cause_examples_plantation_harvest.png)
*Harvest — top: a dense stand cleared to bare sand, green again in the dry season of 2024 (coppice regrowth).
Bottom: part of a dense stand cut in 2022, the rest of the block cut by 2023. Both look right.*

![Fire](figures/cause_examples_fire.png)
*Fire — top: 44 ha in a dense compartment next to an EFFIS fire (April 2025); straight edges, so it may be a
harvest or a salvage cut after the fire. Bottom: small patch near a road. Plausible but not certain.*

![Agriculture](figures/cause_examples_agriculture.png)
*Agriculture — top: woodland next to greenhouses becomes bare / plastic-covered (greenhouse expansion).
Bottom: at the edge of the AOI (white = outside), weak evidence.*

![Urban / infrastructure](figures/cause_examples_urban_infrastructure.png)
*Urban — top: clearing along the motorway. Bottom: **error** — a 21 ha clear-cut of a dense compartment
next to a village; it is a harvest, but the canopy was below the dense threshold and no regrowth was seen
yet, so "next to built-up land" won.*

![Degradation](figures/cause_examples_degradation_other.png)
*Degradation — stands becoming more open (thinning / dieback), small irregular patches. Plausible.*

![Unknown](figures/cause_examples_unknown.png)
*Unknown — top: 2025, no N+1 image, weak evidence. Bottom: a clear-cut compartment in 2023 that should be a
harvest (missed for the same reason as the urban error).*

## 5. Changes made after looking at the real data

| Change | Why |
|---|---|
| New-drop gate (dNDVI or dNBR ≥ 0.05) for causes and alerts | the RF also flags land already bare in N−1 |
| Harvest: fast regrowth is a second required criterion (besides dense canopy) | eucalyptus coppice regrows within a year; dense canopy alone found almost no harvest in the open stands |
| Degradation: new "persistent" criterion (no regrowth, weight 2) | separates lasting loss from harvest |
| `effis_overlap` feature; inside a burnt area → the moderate drop is not 'other' loss | 2 EFFIS fires were called degradation |
| Features: rows filtered by detector method; a rebuild replaces the whole year / window / method block | bugs: `diff` and `rf` features mixed; old rows of gated-out polygons kept |

## 6. Limits

- No labels → no accuracy number for the causes; the examples show both good and wrong calls (2 clear errors
  out of 12 examples, both harvests of medium-density stands). Labelling 80–100 polygons with
  `CauseLabelTool` is the next step.
- The dense-canopy threshold (dry NDVI 0.5) misses medium-density plantation compartments; the shape is not
  a good substitute at RF resolution (large polygons merge several compartments, rectangularity 0.53).
- Recent detections (no N+1 image) have less evidence → more `unknown`.
- Fire depends on EFFIS (fires ≳ 30 ha mapped, some smaller); there is no FIRMS key.
