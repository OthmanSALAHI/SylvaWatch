# Early Detection of Deforestation by Remote Sensing in the Maamora Forest (Morocco)

**An agentic system from Sentinel-2 images to geolocated alerts**

Othman SALAHI — Groupe 2 — AI Agentique, Master S9 (Big Data / AI) — December 2026

## Abstract

The Maamora forest, next to Rabat, Salé and Kénitra, loses canopy to plantation harvests, clearing for
farms and houses, fires and drought dieback. Annual loss maps such as Hansen Global Forest Change are
published months after the year ends. This project builds a system that detects forest loss from free
Sentinel-2 images **as soon as a clear image shows it**, estimates its **likely cause with a written
reason**, and produces **geolocated alerts** (database, dashboard, exports, e-mail). It is made of four
agents — collector, change detector, cause classifier, alerter — that share files, chained by a
deterministic, idempotent runner, with an optional LLM supervisor that can only read. Everything runs on a
laptop CPU, with no deep-learning training. On spatial test blocks never used for any choice, a random forest
on 26 per-pixel features reaches a pixel F1 of 0.68 for annual same-season detection, against 0.36 for a
z-score baseline and 0.18 for the classic NDVI-difference rule. Replaying 2024 and 2025 image by image, a
cut is flagged on the first clear image after it (median 0 days), 35–70 days before the annual composite
method and at least six months before an annual map; in 2025 it is 14 days ahead of NASA OPERA DIST. The
early single-image mode finds 38–54 % of the loss patches; the misses are mostly small NDVI drops and cuts
made after the last image of the season.

## 1. Introduction

### 1.1 Problem
Maamora is a Mediterranean lowland forest of about 130,000 ha: natural cork oak (*Quercus suber*) and
plantations of eucalyptus, pine and acacia, divided into five cantons from west to east. It is under
pressure from the cities on its western edge, from farms on its north and east edges, from summer fires,
and from drought, which makes the open cork-oak woodland browner every dry year. Forest managers and the
public need to know **where** canopy was lost, **when**, and **why**, quickly enough to act.

### 1.2 Objectives
1. Detect forest loss of at least 0.5 ha from Sentinel-2 L2A (10 m, every 5 days, free).
2. Detect it **early**: measure the delay between the first clear image that shows the loss and the alert.
3. Give a **likely cause** — plantation harvest, fire, agriculture, urban / infrastructure, degradation /
   other — with a confidence and a reason a person can check, or *unknown*.
4. Produce **alerts**: deduplicated, prioritised, geolocated, with before / after images, on a dashboard and
   by e-mail.
5. Run as a **reproducible pipeline** on a laptop (no GPU, no deep-learning training), every step tested.

### 1.3 Constraints
CPU only, data cropped to the area of interest (total data under 8 GB), credentials in a `.env` file never
committed, no real e-mail or scheduled task without the user's agreement, and one rule for every
comparison: **the same season is compared across years**, never two consecutive images of different
seasons (the summer drought lowers NDVI every year).

## 2. Study area and data

| Item | Value |
|---|---|
| Area of interest | lon −6.80 → −5.95, lat 33.95 → 34.36 (~78 × 46 km), EPSG:32629, 10 m grid |
| Forest mask | (Hansen tree cover ≥ 25 % or WorldCover tree / shrub) inside the OSM forest domain, minus loss before 2021: 72,718 ha |
| Images | Sentinel-2 L2A from the Copernicus Data Space Ecosystem (STAC + S3), 2021–2025, April–September, best date per month (≤ 30 % cloud): 29 dates, cropped Cloud-Optimised GeoTIFFs, 6.3 GB |
| Seasons | spring = April–June (green), dry = July–September; per-pixel median composites per season and year |
| Loss reference | Hansen Global Forest Change v1.13 (annual, 30 m): 231 / 2,947 / 4,421 / 1,900 / 870 ha of loss in the mask in 2021–2025 |
| Date reference | NASA OPERA DIST-ALERT (Landsat + Sentinel-2, first disturbance date), 2023–2025 |
| Context | ESA WorldCover 2021, OpenStreetMap (Geofabrik: roads, buildings, farmland), EFFIS burnt areas, geoBoundaries |

The collector harmonises the radiometric offset introduced by the Sentinel-2 processing baseline 04.00
(2022), masks clouds and shadows with the scene classification layer, and writes one 10 m image per date.

## 3. System architecture

<!-- figure: figures/architecture.png | Architecture: four agents chained by a deterministic runner, shared storage, dashboard and optional supervisor. -->
```mermaid
flowchart LR
  C[Collector] --> K[Composites] --> D[Detector] --> X[Cause classifier] --> A[Alerter]
  C --> E[Early mode] --> A
```

The agents never call each other: each one reads the files the previous one wrote and has its own command
line, so it can be run and tested alone.

| Agent | Reads | Writes |
|---|---|---|
| **Collecteur-Imagerie** (`agents/collector.py`) | Copernicus STAC + S3 | one cropped COG per date, `data/index.csv` (date, cloud %, valid %, status) |
| **Détecteur-Changement** (`agents/detector.py`, `rf.py`, `improved.py`, `embedding.py`) | images, seasonal composites, forest mask | polygons in `detections.gpkg` (layers `detections` and `early`) |
| **Classificateur-Cause** (`agents/context.py`, `features.py`, `classifier.py`) | polygons, composites N−1 / N / N+1, context layers | 25 features per polygon, cause, confidence, reason |
| **Alerteur-Géolocalisé** (`agents/alerter.py`, `db.py`, `dashboard/`) | polygons with causes, early polygons | `alerts.sqlite` (alerts + history), thumbnails, GeoJSON / CSV, e-mail in an outbox |

**Runner** (`orchestrator/pipeline.py`). Plain Python, no workflow engine: collect → composites → early mode
→ annual detection → causes → alerts → export and e-mail (dry run). Each step has retries with a doubling
delay, its time is measured and logged, and every product has a **signature** (hash of the image dates and
settings it was built from) stored in `data/state.json`. A step whose signature did not change is skipped,
so a second run in a row does nothing, and a new image only redoes what it changes.

**Supervisor** (`orchestrator/supervisor.py`, optional `--agent`). An LLM (Groq, OpenAI-compatible API with
tool calls) is used only for three advisory tasks: deciding whether a borderline image (30–60 % clear) is
worth using, writing a French summary of each high-priority alert from the database fields (it reads them
through a `get_alert` tool), and writing a short run report. Every number in its text must exist in the
fields, otherwise a template is used. It never changes a detection, a cause or a priority; without an API key
the rules and templates are used.

## 4. Methods

### 4.1 Baseline detectors (Phase 4)
- **dNDVI**: NDVI(N−1) − NDVI(N) of the same season > threshold.
- **z-score**: for NDVI and NBR, z = (value N − mean of earlier years) / max(std, 0.03); loss if both
  z < −threshold. Each pixel is compared with its own variability.
- **Clean-up**: 3 × 3 morphological opening, patches < 0.5 ha removed, polygons with mean statistics.

### 4.2 Improved detectors (Phase 5)
- **Spatial split**: the area is cut into 5 × 5 km blocks (109 with ≥ 100 ha of forest), dealt into train
  (40 %), validation (30 %) and test (30 %) with similar loss. Train is used only to fit the random forest;
  every threshold and variant is chosen on validation; the test blocks are used once, for the numbers below.
- **Drought correction (`multi`)**: the median drop of the forest in the same year (whole forest or per
  5 km block) is subtracted, drops of NDVI, NBR and NDMI are divided by a robust spread (1.4826 × MAD),
  and a pixel is flagged when 2 of the 3 indices pass the threshold.
- **Random forest (`rf`)**: 26 per-pixel features from the two same-season composites (bands and indices of
  both years, raw and drought-corrected drops, z-scores), 200 trees, balanced sample of 300,000 pixels from
  the train blocks, label = Hansen loss of N−1 or N. Training: 117 s on the CPU.
- **Pretrained embeddings (`embed`)**: SSL4EO-S12 ResNet18 (MoCo, 13 bands) from TorchGeo, inference only;
  cosine distance between the feature maps of N−1 and N (80 m grid).

### 4.3 Early single-image mode
Each new image is compared with the mean NDVI of the earlier years' composites **of the same season**;
pixels whose drop exceeds 0.15 form candidate polygons (after the same clean-up); a candidate flagged again
on a later image within 45 days is **confirmed**. The first and confirmation dates are stored. The threshold
and the confirmation window were chosen in the replay (§ 6.2).

### 4.4 Cause classification
For each polygon, 25 features: spectral drops (NDVI, NBR, NDMI), surface after the loss (NDBI, bare-soil
index), regrowth one year later, crop-like seasonality, dry-season NDVI of the year before (dense evergreen
plantations stay green, the open cork-oak woodland does not), shape, distance to crops, buildings and roads,
EFFIS burnt areas (near and overlapping), administrative names. Weighted criteria per class, some required,
give an evidence score:

$$\text{evidence} = \frac{\sum \text{weights met}}{\sum \text{weights tested}} \times \left(0.5 + 0.5\,\frac{\sum \text{weights tested}}{\sum \text{all weights}}\right)$$

so missing data (e.g. no image one year later) lowers the confidence instead of counting as "no". A close
second class lowers the confidence again; below 0.5 the cause is *unknown*, and the reason gives the best
guess. Every decision comes with a sentence built from the criteria that were met. A random forest on the
same features is ready but only used with at least 80 labelled polygons (a labelling tool is provided).

### 4.5 Alerts
Each polygon becomes an alert or is merged into an existing alert of the same event (IoU ≥ 0.3 or ≥ 50 % of
the smaller polygon, within ~13 months): an early alert is created first, and the annual detection of the same
cut merges into it, keeping the early date and bringing the cause. Detection confidence combines the
detector score above its threshold, the size and the NBR agreement; priority (high / medium / low) adds
points for size, confidence and cause (fire and urban first, plantation harvest last). The SQLite database
keeps every change in a history table, and the dashboard's *real alert / false alarm* buttons write the
user's feedback there. The e-mail (dry run by default) lists the 25 most recent high-priority alerts with
their before / after thumbnails and counts the rest.

## 5. Evaluation protocol

| Question | Data | Metric |
|---|---|---|
| Annual detection quality | spring composites 2023–2025, test blocks | pixel and object precision, recall, F1 vs Hansen loss of N−1 or N ("season" reference: a spring-to-spring comparison covers July N−1 → June N) |
| Early detection and delay | 2024 and 2025 images replayed one by one, test blocks | per Hansen patch ≥ 0.5 ha: first clear image after the cut, first flag, confirmation, date the annual method sees it, OPERA DIST date |
| Cause | 2,016 RF polygons 2022–2025 | distribution, agreement with EFFIS fires, inspection of 2 examples per class (no labels) |
| Operation | full pipeline on the real data | step times, idempotence, alert counts |

## 6. Results

### 6.1 Annual detection

| Method | Threshold (val) | Pixel P | Pixel R | **Pixel F1** | Object F1 | Flagged (ha) |
|---|---|---|---|---|---|---|
| dNDVI | 0.10 | 0.13 | 0.29 | 0.18 | 0.19 | 9,746 |
| z-score (NDVI + NBR) | 1.5 | 0.35 | 0.38 | 0.36 | 0.36 | 4,890 |
| multi, drought-corrected per block | 1.5 | 0.42 | 0.33 | 0.37 | 0.32 | 3,599 |
| embeddings (SSL4EO ResNet18) | 0.20 | 0.38 | 0.44 | 0.41 | 0.41 | 5,280 |
| **random forest** | **0.7** | **0.72** | **0.64** | **0.68** | **0.65** | 4,034 |

![Precision-recall of all methods on the test blocks; stars = threshold chosen on validation.](figures/compare_pr_spring.png)

- The usual rule dNDVI > 0.25 finds only 5 % of the loss here: in Maamora a clear-cut lowers NDVI by only
  0.14–0.20 (open canopy, sandy soil that keeps some vegetation).
- Most false alarms of the simple methods are the **2023 drought**: intact woodland is browner. Subtracting
  the median change of the surrounding forest per 5 km block raises the validation F1 from 0.22 to 0.33.
- The random forest relies on NBR and moisture (SWIR) more than on NDVI: the most useful features are the
  NBR z-score, the drought-corrected NBR drop, the NDVI z-score and the moisture index the year before.
- The random forest, trained on loss of N−1 or N, also flags land that was **already bare** in the N−1
  image (in 2024, 608 of 833 polygons). A polygon only becomes an alert or gets a cause if its mean NDVI or
  NBR dropped by at least 0.05; this raises the precision against year-N loss from 0.25 to 0.34 (season F1
  0.61).

![Good detection: a plantation block cleared in 2023 (left: 2022, right: 2023).](figures/case_good_2.png)

![False alarm: intact open woodland, browner in the 2023 drought.](figures/case_false_alarm_1.png)

### 6.2 How early? Replay of 2024 and 2025

| Median over the patches found early (threshold 0.15, 45 days) | 2024 (38 / 100 patches) | 2025 (43 / 79 patches) |
|---|---|---|
| first clear image after the cut → first flag | **0 days** (79 % at the first image) | **0 days** (93 %) |
| first clear image → confirmation | 35 days | 35 days |
| **gain over the annual composite method** (RF) | **70 days** | **35 days** |
| gain over an annual map (end of year N, a lower bound) | ≥ 182 days | ≥ 220 days |
| delay after OPERA DIST (− = before) | +40 days | **−14 days** |

![(a) Share of Hansen loss patches found by the early mode for three thresholds and by the annual random forest; (b) per patch, days gained over the annual method and delay after OPERA DIST.](figures/replay_delays.png)

The threshold sets the trade-off. At 0.25 (the first choice) the early mode is precise but finds only
16–20 % of the patches; at 0.10 it finds 73–80 % but one hazy image (June 2025) opens about 1,400 candidates
at once. 0.15 finds 38–54 % (45–82 % of the loss area), with about 60–66 % of the alerts still open at the end
of the season on real loss. The confirmation window was raised from 30 to 45 days because the archive has
about one image a month: confirmed patches went from 14 to 27 of 38 (2024) and from 4 to 33 of 43 (2025).
Among the patches cut before the last image of the year, the early mode finds 45 % (2024) and 69 % (2025);
early mode and annual random forest together find 85 % and 94 %.

The spread in the per-patch figure has two groups one year away from the median. In 2024, 10 patches cut in June–July, after the spring composite window, are flagged at once by the early mode but reach the annual method only with the 2025 composite (+355 to +370 days). In 5 others the annual random forest already flagged a first, partial loss in spring 2024, and the early mode saw the main cut only on the first image of 2025 (−335 to −370 days): the clearing happened after the last image of 2024.

### 6.3 Causes

| Cause | Polygons | Area (ha) | Share of area | Mean confidence |
|---|---|---|---|---|
| plantation harvest | 336 | 2,580 | 19 % | 0.64 |
| fire | 18 | 639 | 5 % | 0.68 |
| agriculture | 43 | 70 | 0.5 % | 0.63 |
| urban / infrastructure | 125 | 651 | 5 % | 0.73 |
| degradation / other | 1,226 | 6,944 | 52 % | 0.71 |
| unknown | 268 | 2,525 | 19 % | 0.41 |

![Detections 2022–2025 by likely cause.](figures/cause_map.png)

- **2023 is the harvest year** (204 polygons, 1,851 ha), consistent with Hansen, where 2023 has the most loss.
- **Fires:** 7 of the 11 EFFIS fires inside the forest (before the last image) touch a detection, and all 7
  are classified as fire. A first version called two understorey fires "degradation"; a polygon at least
  30 % inside an EFFIS burnt area no longer counts as "other" loss.
- **Most polygons are small partial losses** in open woodland (median 1.3 ha, NDVI drop 0.15): thinning,
  dieback, selective cutting. Without labels they stay *degradation / other*.
- In the 12 example images (2 per class), 10 look right and 2 are wrong, both harvests of medium-density
  stands (see § 7).

![Plantation harvest examples: before (N−1 spring), after (N spring), one year later (dry season). Top: a dense stand cleared and regrowing (coppice).](figures/cause_examples_plantation_harvest.png)

### 6.4 Operational run

The whole pipeline was run on the real archive from an empty alert database
(pipeline with `--incremental --no-collect`): 26 steps, none failed, **46 minutes** on the
laptop CPU (early mode 14 min, annual detection 10 min, causes 11 min, alerts 11 min). A **second run** skips
all 25 steps in **2.6 seconds** and leaves the database unchanged.

| Origin of the alert | Alerts | Area (ha) |
|---|---|---|
| early flag, later confirmed by the annual detector | 749 | 10,089 |
| annual detector only | 1,084 | 3,191 |
| early flag only (cause *unknown*) | 1,091 | 2,528 |
| **total** | **2,924** | **15,808** |

76 % of the area of the annual alerts had been flagged earlier by the early mode, as in the replay.
244 alerts are high priority (8,495 ha), 526 medium and 2,154 low; the e-mail (dry run) lists the 25 most
recent high-priority ones. The early-only alerts are small and almost all low priority: some are real
losses the annual detector misses, others short-lived drops. The project data take 6.8 GB.

![Dashboard on the real database: high-priority filter, a fire alert found early and confirmed by the annual detector.](figures/dashboard.jpg)

## 7. Error analysis

**False alarms.**
1. *Drought browning* (2023): addressed by the per-block drought correction and, in the random forest, by
   the moisture and SWIR features.
2. *Single bad images*: the 29 June 2025 image opens hundreds of short-lived candidates (haze, phenology).
   Most are never confirmed and expire, but they appear on the dashboard as candidates. An image-quality
   check before the early mode (the supervisor's decision) would remove most of them.
3. *Land already bare in N−1* flagged by the random forest: removed from alerts by the new-drop rule.

**Missed loss.**
1. *Cuts after the last image of the season*: the archive has no image after September, so cuts made in
   October–November are only seen the next spring (in 2025, 20 of the 36 missed patches).
2. *Small NDVI drops*: thinning, selective cutting, understorey fires and cuts in open woodland lower NDVI
   by less than 0.15; the random forest finds part of them later from SWIR and NBR.
3. *Small patches*, at the limit of the 0.5 ha minimum and of Hansen's 30 m pixels.

**Wrong causes.** Medium-density plantation compartments cut in the latest year have neither a dense
canopy before nor regrowth after (no image yet), so they end up *unknown*, or *urban* when a village is within
150 m. A large clearing within 1 km of a small fire can be called fire (salvage cut). Labelling about 100
polygons with the provided tool and training the cause random forest is the way to measure and fix this.

**Reference limits.** Hansen is annual, 30 m, and misses gradual degradation; its year is the year the loss
was mapped. OPERA DIST only exists from 2023 and also flags drought stress. The forest mask excludes stands
cut before 2021. All metrics include this noise.

## 8. Limitations

- One image a month, April–September only (to keep the data small): with every clear image the confirmation
  delay would fall from ~35 days to ~5–10 days, and autumn cuts would be seen in autumn.
- The random forest was tested on new places, not on a new year with a different climate; it should be
  retrained every year with the new Hansen loss.
- No cause labels yet, so the cause accuracy is not measured.
- Fire evidence relies on EFFIS (no NASA FIRMS key); small fires may be missed.
- The LLM supervisor was tested with a scripted client; without a Groq key the system uses rules and
  templates.

## 9. Conclusion and next steps

The system detects forest loss in Maamora from free Sentinel-2 images on a laptop: a random forest on
same-season composites doubles the F1 of the z-score baseline (0.68 vs 0.36), and the single-image early mode
flags a cut on the first clear image that shows it, one to two and a half months before the annual method and
months before an annual map, at the cost of finding only part of the patches. Each alert says what, where,
when, the likely cause and why, and is stored, shown, exported and (with the user's agreement) e-mailed.

Next steps: label 100 polygons and train the cause model; use every clear image; add FIRMS active fires;
schedule the weekly run (`schtasks`, command in `docs/architecture.md`); retrain the detector each year.

## Appendix A — How to run

```powershell
conda activate .\.conda\deforest
python -m orchestrator.pipeline --incremental          # collect new images and update everything
python dashboard/app.py                                # http://localhost:8501
python -m pytest -q                                    # tests
python tools/replay.py --year 2024 --until 2025-09-30 --split test   # delay replay
```

## Appendix B — Data sources and licences

Copernicus Sentinel-2 data (ESA, via the Copernicus Data Space Ecosystem); Hansen / UMD / Google / USGS / NASA
Global Forest Change v1.13 (CC BY 4.0); NASA OPERA DIST-ALERT (LP DAAC); ESA WorldCover 2021 v200
(CC BY 4.0); OpenStreetMap contributors via Geofabrik (ODbL); EFFIS burnt areas, European Commission JRC;
geoBoundaries (gbOpen); SSL4EO-S12 weights via TorchGeo; Leaflet (BSD-2).
