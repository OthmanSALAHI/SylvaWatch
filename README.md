# Détection précoce de la déforestation par télédétection — Maamora (Maroc)

AI Agentique (S9) — Othman SALAHI/Abderrahmane HASSANI, Groupe 2.

An agentic system that detects forest loss in the Maamora forest from free Sentinel-2
images as early as possible, estimates its cause and produces geolocated alerts.
Scope, classes and metrics: [docs/scope.md](docs/scope.md). Steps followed in each phase: [docs/steps.md](docs/steps.md).
Final report: [docs/report/final_report.pdf](docs/report/final_report.pdf) (LaTeX source in `docs/report/`); results:
[docs/final_results.md](docs/final_results.md); demo: [docs/demo_script.md](docs/demo_script.md).

## Quick start (3 commands)

```powershell
conda activate .\.conda\deforest                         # environment (section 1); CDSE keys in .env (section 2)
python -m orchestrator.pipeline --incremental            # new images -> early mode -> detection -> causes -> alerts
python dashboard/app.py                                  # map of the alerts: http://localhost:8501
```

## Results at a glance

| | |
|---|---|
| Annual detection (spring N−1 → N, test blocks 2023–2025) | random forest pixel F1 **0.68** (z-score 0.36, dNDVI 0.18) |
| Early detection (replay 2024–2025, test blocks) | flagged on the **first clear image** after the cut (median 0 d), **35–70 d before** the annual method; 38–54 % of the loss patches |
| Causes 2022–2025 (2,016 polygons) | degradation / other 52 % of the area, harvest 19 %, unknown 19 %, urban 5 %, fire 5 % |
| Alerts 2022–2025 | 2,924 alerts (15,808 ha), 244 high priority; 76 % of the annual-alert area was flagged early |
| Run | laptop CPU only, no GPU, no deep-learning training: full pipeline 46 min, second run 2.6 s (all skipped) |

## Agents

| Agent | Module | Status |
|---|---|---|
| Collecteur-Imagerie | `agents/collector.py` | **done** (Phase 2) |
| Reference data | `agents/reference.py`, `agents/labeling.py` | **done** (Phase 3) |
| Détecteur-Changement (baseline) | `agents/detector.py`, `agents/evaluate.py` | **done** (Phase 4) |
| Détecteur-Changement (improved) | `agents/improved.py`, `agents/rf.py`, `agents/embedding.py`, `agents/splits.py` | **done** (Phase 5) |
| Early mode (single images) | `agents/detector.py` (`early_detect`), alerts in `agents/alerter.py` | **done** (Phases 4, 9) |
| Classificateur-Cause | `agents/context.py`, `agents/features.py`, `agents/classifier.py` | **done** (Phase 6) |
| Alerteur-Géolocalisé | `agents/alerter.py`, `agents/db.py`, `dashboard/app.py` | **done** (Phase 7) |
| Orchestrator + supervisor | `orchestrator/pipeline.py`, `orchestrator/supervisor.py` | **done** (Phase 8) |
| Evaluation and report tools | `tools/compare_methods.py`, `tools/replay.py`, `tools/export_report.py` | **done** (Phase 9) |

Agents never call each other: each one reads from and writes to shared storage
(`data/` files, `data/index.csv`, `detections.gpkg`, `alerts.sqlite`). Each module has one main
function (`collect`, `detect`, `classify`, `build_alerts`) and a CLI. Diagram: [docs/architecture.md](docs/architecture.md).

```
projet/
├── agents/          collector, reference, labeling, detector, evaluate, splits, improved, rf, embedding,
│                    context, features, classifier, alerter, db, common
├── orchestrator/    pipeline.py (runner), supervisor.py (optional LLM)
├── dashboard/       app.py + index.html (standard-library web server + Leaflet)
├── data/            (git-ignored except aoi/)
│   ├── aoi/         maamora.geojson (AOI bbox), maamora_forest_osm.geojson (forest mask)
│   ├── raw/         S2L2A_<date>.tif  — one COG per date, 10 m, EPSG:32629
│   ├── tiles/       <date>/r###_c###.tif — 256x256 tiles (same grid for all dates)
│   ├── labels/  reference/
│   ├── composites/<year>/composite_<window>.tif   seasonal medians (Phase 4)
│   ├── detections/  detections.gpkg (layers detections, early), features.csv, scores/, eval/
│   ├── context/     OSM, EFFIS, admin boundaries (cropped)
│   ├── alerts/      alerts.sqlite, thumbs/, GeoJSON / CSV exports, outbox/
│   ├── state.json   what was built from which images (pipeline)
│   └── index.csv    date, product ids, cloud %, valid %, paths, status
├── models/          rf_v1.joblib (random forest), importance, torch_cache/ (pretrained weights)
├── notebooks/  tests/  docs/  tools/
├── config.yaml      every setting: AOI, dates, thresholds, rules, alerts, pipeline
└── environment.yml
```

## 1. Environment (conda, created inside the project)

```powershell
cd "D:\studies\S9\AI AGENTIQUE\projet"
$env:CONDA_PKGS_DIRS = "$PWD\.conda\pkgs"
conda env create -f environment.yml -p .conda\deforest
conda activate .\.conda\deforest
```

(If `conda` is not on the PATH, use the *Anaconda Prompt* or
`C:\ProgramData\anaconda3\Scripts\conda.exe`.) torch / torchvision (CPU builds) and torchgeo 0.8.1 are
installed by pip from `environment.yml` (inference only, for the embedding detector).

Always **activate** the env before running anything: activation sets `GDAL_DATA`,
`PROJ_DATA` and `GDAL_DRIVER_PATH`. Without `GDAL_DRIVER_PATH`, GDAL cannot load the
JPEG2000 plugin (`libgdal-jp2openjpeg`) and reading Sentinel-2 `.jp2` files fails with
*"plugin gdal_JP2OpenJPEG.dll is not available"*.

## 2. Copernicus Data Space Ecosystem (CDSE) credentials

Free account, needed to read Sentinel-2 files (the STAC search itself is public).

1. Go to <https://dataspace.copernicus.eu> → **Login** → **Register**. Fill in the form,
   accept the terms and confirm the e-mail.
2. Log in to the **S3 key manager**: <https://eodata-s3keysmanager.dataspace.copernicus.eu/>
   → *Add credentials* → choose an expiry date → copy the **access key** and the
   **secret key** (the secret is shown only once).
3. Copy `.env.example` to `.env` (same folder) and fill in:

```
CDSE_S3_ACCESS_KEY=...
CDSE_S3_SECRET_KEY=...
CDSE_USERNAME=...        # optional for now (OAuth token, later phases)
CDSE_PASSWORD=...
```

`.env` is in `.gitignore`: never commit it and never put keys in the code.

## 3. Collecteur-Imagerie

```powershell
# search only (no credentials needed): shows dates, tiles and AOI coverage
python -m agents.collector --start 2024-04-01 --end 2024-06-30 --max-cloud 20 --dry-run
# small test: one date
python -m agents.collector --start 2024-05-01 --end 2024-05-31 --max-cloud 20 --max-dates 1
# a full season
python -m agents.collector --start 2024-04-01 --end 2024-06-30 --max-cloud 20
```

What it does, for each date: search CDSE STAC (`https://stac.dataspace.copernicus.eu/v1`,
collection `sentinel-2-l2a`) → choose the MGRS tiles needed to cover the AOI → read **only
the AOI window** of B02, B03, B04, B08 (10 m), B11, B12, SCL (20 m) directly from CDSE S3
(GDAL `/vsis3/`, HTTP range requests, no full-product download) → warp to the 10 m
EPSG:32629 grid → harmonise the radiometry (baseline ≥ 04.00 offset) → mask SCL classes
0, 1, 3, 8, 9, 10 → write a COG in `data/raw/` → cut 256×256 tiles touching the forest
→ update `data/index.csv`. Dates already in the index are skipped. The agent stops
before downloading if `data/` would exceed `max_data_gb` (8 GB) or the disk has less
than `min_free_gb` free.

Stored values: int16, reflectance × 10000, nodata = −32768; band 7 = SCL.

Rebuild the forest mask from OpenStreetMap: `python tools/build_forest_mask.py`.

## 4. Reference data (Phase 3)

```powershell
python -m agents.reference                       # all steps
python -m agents.reference --steps mask,labels   # rebuild only some steps
```

Hansen GFC v1.13, ESA WorldCover 2021, OPERA DIST-ANN (needs `EARTHDATA_TOKEN` in `.env`:
free account at <https://urs.earthdata.nasa.gov/users/new> → *Generate Token*), forest mask,
`data/labels/loss_<year>.tif`, and 150 points to label by hand
(`notebooks/02_reference_data.ipynb`, last cell: `LabelTool().show()`).
Details and choices: [docs/reference_data.md](docs/reference_data.md).

Collecting seasonal images for the composites (best date per month, April–September):

```powershell
python -m agents.collector --start 2023-04-01 --end 2023-09-30 --max-cloud 30 --per-month 1
```

## 5. Baseline change detector (Phase 4)

```powershell
python -m agents.detector --composites                    # median composites, every year, spring + dry
python -m agents.detector --year 2024 --method diff       # dNDVI(N-1 -> N) > 0.10 in the forest mask
python -m agents.detector --year 2024 --method zscore     # z(NDVI) and z(NBR) < -1.5 vs previous years
python -m agents.detector --year 2024 --method diff --window dry
python -m agents.detector --early --start 2024-04-01 --end 2024-09-30   # single-image early mode
python -m agents.evaluate --year 2024                     # P/R/F1 vs Hansen, sweep, PR curves, delay vs DIST
python tools/run_phase4.py                                # everything + summary tables + case maps
```

- Composites: per-pixel median of the cloud-free observations of a fixed window (spring = April–June,
  dry = July–September), bands B02–B12 + NDVI, NBR (B08, B12), NDMI (B08, B11) + NOBS.
  **Same season compared across years only.**
- Clean-up: 3×3 opening, patches < 0.5 ha removed, polygons in `data/detections/detections.gpkg`
  (layer `detections`: id, year, method, window, area_ha, mean_dNDVI, mean_dNBR, lon, lat, status).
- Early mode (layer `early`): each image vs the earlier years of its season, NDVI drop > 0.15;
  candidate at the first flag, confirmed if flagged again within 45 days; first and confirmation dates stored.
- Results and choices: [docs/results_baseline.md](docs/results_baseline.md); figures in
  `notebooks/03_baseline_detector.ipynb`.

## 6. Improved detector (Phase 5, CPU only)

```powershell
python -m agents.splits                                   # 5 km blocks -> train / val / test (by Hansen loss)
python -m agents.detector --year 2024 --method multi      # 2 of 3 index drops, drought-corrected
python -m agents.rf --train                               # random forest on per-pixel features -> models/rf_v1.joblib
python -m agents.detector --year 2024 --method rf         # the default detector (threshold 0.7)
python -m agents.detector --year 2024 --method embed      # pretrained SSL4EO-S12 ResNet18, inference only
python tools/compare_methods.py --window spring           # thresholds on val blocks, scores on test blocks
```

Results: [docs/results_phase5.md](docs/results_phase5.md).

## 7. Cause of each detection (Phase 6)

```powershell
python -m agents.context --steps admin,osm,effis,plantation   # context layers, cropped to the AOI
python -m agents.classifier --year 2024 --detector rf --rebuild-features   # features.csv + cause, confidence, reason
python tools/phase6_report.py                                  # tables, EFFIS check, cause map, examples
```

Classes: plantation harvest, fire, agriculture, urban / infrastructure, degradation / other, unknown.
Rules and thresholds: [docs/cause_rules.md](docs/cause_rules.md). To label causes yourself
(needed for the optional random forest, 80+ labels): in a notebook
`from agents.labeling import CauseLabelTool; CauseLabelTool(year=2024).show()`.

## 8. Alerts and dashboard (Phase 7)

```powershell
python -m agents.alerter --year 2024 --early              # alerts from the confirmed early-mode polygons
python -m agents.alerter --year 2024 --notify             # annual detections (merged into the early alerts) + exports + e-mail
python dashboard/app.py                                   # http://localhost:8501
```

- One SQLite file `data/alerts/alerts.sqlite` (`agents/db.py`): one row per alert (geometry, dates,
  cause and reason, detection confidence, priority and reason, status, feedback, French summary) and
  a history table. Status: new → confirmed / sent / false_alarm → resolved.
- A new detection that overlaps an existing alert (IoU ≥ 0.3 or ≥ 50 % of the smaller one, within
  ~13 months) updates that alert instead of creating a new one.
- `level = alert` when detection confidence ≥ 0.6 or the early polygon is confirmed, otherwise `candidate`
  (dashboard only). The e-mail lists the 25 most recent high-priority alerts and counts the others.
- Priority high / medium / low from area, confidence and cause (fire and urban first, plantation harvest last).
- Dashboard: map (dark / satellite / streets), filter studio (presets, cause, priority, area, confidence,
  province, status, feedback, with live counts), timeline of first detections with a play button (10 days
  per step), details with before/after thumbnail and reasons, **Real alert / False alarm** buttons saved in
  the database, statistics. It listens on 127.0.0.1 only.
- **Sentinel-2 time-lapse:** one real image per collected date at the full 10 m detail (`tools/make_frames.py`:
  reprojected to the web map and cut into map tiles for zooms 10-14, cloud gaps filled from the previous clear
  image), swapped while the timeline plays, so the clearings appear on the ground. The dashboard builds the
  tiles in the background on start when they are missing or older than the image index (~20 min the first
  time, ~12 MB per date, 336 MB in `data/dashboard/frames/`).

### E-mail alerts (optional, never sent without you)

By default the e-mail is only written to `data/alerts/outbox/alerts_<date>.html` (dry run). To send
real e-mails, put these in `.env` (see `.env.example`) and run with `--send`:

```
SMTP_HOST=smtp.gmail.com
SMTP_PORT=465
SMTP_USER=your-address@gmail.com
SMTP_PASSWORD=xxxx xxxx xxxx xxxx
ALERT_TO=recipient@example.com
```

With Gmail, `SMTP_PASSWORD` must be an **app password**, not your normal password: turn on
2-Step Verification on the Google account, then open <https://myaccount.google.com/apppasswords>,
create one (name it e.g. "deforestation alerts") and copy the 16 characters. You can revoke it there
at any time. `.env` is git-ignored.

```powershell
python -m agents.alerter --year 2024 --notify --send
```

## 9. Pipeline and supervisor (Phase 8)

```powershell
python -m orchestrator.pipeline --backfill --year 2024    # collect + composites + early mode + detect + classify + alert
python -m orchestrator.pipeline --incremental             # only what new images changed (idempotent)
python -m orchestrator.pipeline --incremental --agent     # + supervisor: image decisions, French summaries, report
```

State in `data/state.json`, logs and a run report (`run_report_<stamp>.md`) in `data/logs/`. The optional supervisor uses Groq
(`GROQ_API_KEY` in `.env`); without a key it uses rules and templates. It never changes a
detection, cause or priority. Diagram, retries, idempotence and how to schedule the run weekly
with `schtasks` (not created for you): [docs/architecture.md](docs/architecture.md).

## 10. Final evaluation and report (Phase 9)

```powershell
python tools/replay.py --year 2024 --until 2025-09-30 --split test   # images one by one: delays per loss patch
python tools/plot_replay.py                                          # docs/figures/replay_delays.png
python tools/make_arch_fig.py                                        # docs/figures/architecture.png
cd docs/report; pdflatex final_report.tex; pdflatex final_report.tex  # report PDF (MiKTeX)
```

## 11. Tests and check notebooks

```powershell
python -m pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/01_check_collector.ipynb
python tools/make_nb03.py; jupyter nbconvert --to notebook --execute --inplace notebooks/03_baseline_detector.ipynb
```

## Data sources and licences

- Sentinel-2 L2A: Copernicus Sentinel data, via the Copernicus Data Space Ecosystem.
- Forest mask: © OpenStreetMap contributors (ODbL).
- Reference (Phase 3): Hansen/UMD/Google/USGS/NASA Global Forest Change v1.13;
  NASA OPERA DIST-ALERT-HLS / DIST-ANN-HLS (LP DAAC).
- ESA WorldCover 10 m 2021 v200 (CC BY 4.0).
- Context (Phase 6): OpenStreetMap extract from Geofabrik (ODbL); EFFIS burnt areas, European
  Commission JRC (CC BY 4.0); administrative boundaries from geoBoundaries (gbOpen, ODbL / CC BY).
- Pretrained encoder (Phase 5): SSL4EO-S12 ResNet18 MoCo weights via TorchGeo (inference only).
- Map tiles in the dashboard: © OpenStreetMap contributors; Esri World Imagery and World Dark Gray Canvas
  (© Esri and its data providers); Leaflet (BSD-2). Time-lapse: Copernicus Sentinel-2 data.
