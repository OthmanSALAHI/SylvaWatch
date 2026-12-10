# Work log — steps followed in each phase

*Détection précoce de la déforestation par télédétection (Maamora) — AI Agentique S9, Othman SALAHI, Groupe 2.*

This file lists **what was done, in order**, in each phase, with the commands, the choices made and the
problems met. Detailed results are in the other documents:
[scope.md](scope.md) (Phase 0), [reference_data.md](reference_data.md) (Phase 3),
[results_baseline.md](results_baseline.md) (Phase 4).

---

## Phase 0 — Scope

1. **Study area.** Read the published extent of the Maamora forest (6°00'–6°45' W, 34°00'–34°20' N,
   ~130,000 ha, 5 cantons) and compared it with OpenStreetMap: the OSM relation *Forêt de la Maâmora*
   only covers the western cantons, while forest polygons continue east to −5.97°.
   → AOI bounding box set to **lon −6.80 → −5.95, lat 33.95 → 34.36** (`data/aoi/maamora.geojson`).
2. **Forest polygons.** OSM `landuse=forest` / `natural=wood` downloaded with the Overpass API
   (`tools/build_forest_mask.py`) → `data/aoi/maamora_forest_osm.geojson`.
3. **Time window and season rule.** 2021-01-01 → 2025-12-31. Only the **same season of different
   years** is compared (summer drought lowers NDVI every year).
4. **Minimum mapping unit** 0.5 ha (50 px at 10 m); **5 cause classes** (harvest, fire, agriculture,
   urban, degradation); **metrics** (precision, recall, F1 at pixel and object level, detection delay).
5. Everything written in [docs/scope.md](scope.md).

## Phase 1 — Project skeleton, environment, git

1. Folder structure: `agents/`, `orchestrator/`, `data/`, `models/`, `notebooks/`, `tests/`, `docs/`, `tools/`.
2. `config.yaml` for every parameter (AOI, dates, bands, thresholds, tile size, storage limits);
   `.env` for secrets (CDSE keys), `.env.example` committed, `.env` git-ignored.
3. `agents/common.py`: project root, logger, config loader, `.env` loader, free-space and folder-size checks.
4. Stubs with one main function and a CLI each: `detector.py`, `classifier.py`, `alerter.py`,
   `orchestrator/pipeline.py`. Agents never call each other: they read and write shared storage
   (`data/` + `data/index.csv`).
5. **Conda env** created inside the project (`.conda/deforest`, packages cache in `.conda/pkgs`,
   conda-forge only) from `environment.yml` (after asking).
   - First creation failed → dependency list slimmed down, then rerun.
   - Reading Sentinel-2 `.jp2` failed (*plugin gdal_JP2OpenJPEG.dll is not available*) →
     installed `libgdal-jp2openjpeg`; the env must be **activated** (sets `GDAL_DRIVER_PATH`, `GDAL_DATA`, `PROJ_DATA`).
   - Jupyter kernel crashed (*Bad file descriptor, epoll.cpp*) with the conda `zeromq` build →
     `pyzmq==26.2.0` from pip.
6. **git** initialised; commits by user `othmansalahi`.

## Phase 2 — Collecteur-Imagerie agent (`agents/collector.py`)

1. Checked the official CDSE documentation: STAC API `https://stac.dataspace.copernicus.eu/v1`,
   collection `sentinel-2-l2a`, asset keys `B02_10m … B12_20m`, `SCL_20m`, S3 endpoint
   `eodata.dataspace.copernicus.eu`.
2. **Search**: STAC search with a CQL2 filter on cloud cover; duplicates (reprocessed products) removed;
   items grouped by date; the MGRS tiles needed to cover the AOI are selected (≥ 80 % AOI coverage).
3. **Read only the AOI window** of B02, B03, B04, B08 (10 m), B11, B12, SCL (20 m) directly from CDSE S3
   (GDAL `/vsis3/`, HTTP range requests, no full product download), warped (WarpedVRT) onto the
   project grid **EPSG:32629, 10 m, 7956 × 4750 px**.
4. **Radiometry**: processing baseline ≥ 04.00 has a −1000 offset → all dates harmonised to the same scale.
5. **Cloud mask** from SCL: classes 0, 1, 3, 8, 9, 10 set to nodata; dates with < 30 % valid pixels rejected.
6. **Storage**: one COG per date in `data/raw/S2L2A_<date>.tif` (int16, reflectance × 10000, band 7 = SCL),
   256 × 256 tiles touching the forest in `data/tiles/<date>/` (VRT), one row per date in `data/index.csv`.
   Dates already in the index are skipped; the agent stops if `data/` would exceed the size limit.
7. **Tests** (`tests/test_collector.py`, synthetic arrays): cloud mask, valid %, offset, deduplication,
   grouping, tile windows, index round-trip…
8. **Real run** on one CDSE date (April 2024) + check notebook `notebooks/01_check_collector.ipynb`
   (one collected date with its cloud mask and forest outline, and one 256 × 256 tile at full resolution).
   - Bug found: empty index cells read back as NaN → `fillna("")` on the text columns.
   - Notebook first showed a farmland tile → it now picks the tile with the most forest.
9. Commits `dca687b` (Phases 0–2) and `68d62a3` (collector checked on real data).

## Phase 3 — Reference data (`agents/reference.py`, `agents/labeling.py`)

1. **Hansen GFC v1.13** (latest version on the official page, 2000–2025), granule `40N_010W`:
   treecover2000, lossyear, datamask. Only the AOI rows read over HTTP, cropped with a 0.05° margin,
   reprojected to the grid (**bilinear** for treecover, **nearest** for lossyear and datamask).
   - Bug found: nodata = 0 turned real zeros into ones after warping → nodata = 255 for every layer.
   - Finding: treecover2000 ≈ 0 in Maamora (only 1 % of the AOI ≥ 25 %), but Hansen **loss** follows
     the plantation harvest blocks well.
2. **ESA WorldCover 2021 v200** (tiles N33W009, N33W006) on the grid.
3. **Forest mask**: compared Hansen ≥ 25 % / ≥ 30 % with WorldCover tree / shrub / grass by area and by the
   share of 2021–2025 Hansen loss they contain. Chosen:
   `(Hansen ≥ 25 % OR WorldCover tree OR WorldCover shrub) AND OSM forest domain (+1 km) − Hansen loss before 2021`
   → 72,718 ha, holds 74.8 % of the 2021–2025 loss.
4. **Annual labels** `data/labels/loss_<year>.tif` (1 = loss that year, 0 = no loss, 255 = no data/water), 2021–2025.
5. **OPERA DIST**: found through NASA CMR; needs a free Earthdata login → asked, `EARTHDATA_TOKEN` added to `.env`.
   Used the annual product **DIST-ANN-HLS v1** (2023–2025, 5 MGRS tiles, 15 granules, 92 MB) instead of
   hundreds of daily DIST-ALERT granules: confirmed disturbance, first-detection date, max anomaly,
   overlapping tiles combined (earliest date).
6. **Manual validation points**: 150 points inside the forest mask, ≥ 200 m apart, seed 42 (75 in Hansen loss
   2022–2025, 75 without loss) → `data/labels/manual_points.geojson` (tracked in git).
7. **Labelling tool** (`LabelTool().show()`, ipywidgets, installed after asking): RGB chips of the same season
   in N−1 and N, blind to the stratum, labels loss / no_loss / unsure + cause, saved after each answer.
8. **Alignment tests**: every reference layer and the S2 COG have the same CRS, transform and shape.
9. Notebook `notebooks/02_reference_data.ipynb` executed (first 16 MB → JPEG figures at dpi 60 → 0.9 MB);
   write-up in [reference_data.md](reference_data.md). Commit `736a76c`.

## Phase 4 — Baseline change detector (`agents/detector.py`, `agents/evaluate.py`)

1. **Seasonal images.** Added `--per-month k` to the collector (best date per month, max cloud 30 %) and
   started collecting April–September for 2021–2025 (~29 dates). One worker took ~8 min per date, so the job
   was split into two parallel workers (2021–2022 and 2025→2023), each with its own copy of the index,
   to be merged at the end.
2. **Composites** (`build_composite`): for each year and window (**spring** April–June, **dry** July–September),
   per-pixel median of the valid (cloud-free) observations, computed by blocks of 256 rows;
   NDVI (B08, B04), NBR (B08, B12) and NDMI (B08, B11) from the median bands; NOBS band;
   `data/composites/<year>/composite_<window>.tif`.
   - `np.nanmedian` was too slow → replaced by a sort-based median (NaN sorted last).
   - First composite 494 MB → pixels outside the forest domain blanked + near-lossless LERC compression
     (same as the raw COGs) → 219 MB (~2.2 GB for 10 composites, inside the 8 GB budget).
3. **Methods**:
   - `diff`: dNDVI = NDVI(N−1) − NDVI(N) > threshold (0.25) inside the forest mask;
   - `zscore`: z = (x_N − mean of previous years) / max(std, 0.03) for NDVI and NBR, flag when both z < −2
     (needs ≥ 2 previous years, so from 2023).
   Score rasters saved in `data/detections/scores/` so the threshold sweep needs no recomputation.
4. **Clean-up and polygons**: 3 × 3 morphological opening, patches < 0.5 ha removed, polygons →
   `data/detections/detections.gpkg` (layer `detections`: id, year, method, window, area_ha, mean_dNDVI,
   mean_dNBR, lon, lat, threshold, status = candidate). A rerun replaces only the rows of the same
   year/method/window.
5. **Early-detection mode** (`early_detect`): each new single image is compared with the mean NDVI of the
   previous years' composites **of the same window** as the image date; first flag = candidate, flagged
   again within `confirm_days` (30, also tested 45) = confirmed; first and confirmation dates stored
   (layer `early`).
6. **Evaluation** (`agents/evaluate.py`): pixel and object precision / recall / F1 against Hansen loss of
   year N (*strict*) and of N−1 or N (*season*: a spring-to-spring comparison covers July N−1 → June N);
   threshold sweep and PR curves; operating point = best season F1; manual points when labelled;
   delay against the DIST first-detection date; maps of 3 good detections and 3 false alarms.
7. **Forest mask follow-up**: new step `s2dry` = dry-season 2021 NDVI ≥ threshold (trees stay green when grass
   is dry) as an extra source, to recover young plantations missed by WorldCover; optional `regrown_source`
   to keep stands cut before 2021 that have grown back.
8. **Tests** (`tests/test_detector.py`, synthetic arrays): indices, int16 round-trip, median composite,
   dNDVI, z-score (floor, sample std, min years), combination of z, opening + min-area filter, polygon areas
   and statistics, early-mode state machine, pixel / object metrics, PR curve, operating point, delays,
   manual-point agreement, and two end-to-end runs on tiny grids (composites → detection → GeoPackage →
   evaluation; early mode with confirmation dates).
   - The end-to-end test found a bug: rerunning one method deleted the other method's rows in the
     GeoPackage → fixed.
9. Driver `tools/run_phase4.py` (whole chain + summary tables + case maps), notebook generator
   `tools/make_nb03.py`, README section 5.

10. **Real run** (`python tools/run_phase4.py`): indexes merged (29 dates), 10 composites, detection and evaluation
    2022–2025 for both windows, early mode on the DIST years, case maps (the z-score 2022 case map crashed for lack
    of a baseline → skipped, `--cases-only` flag added). The dry-NDVI mask source was tested and rejected (keeps
    23 % of the known forest, adds ~9,900 ha of fields). Notebook 03 executed (setup cell now adds the project to
    `sys.path`). Results in `docs/results_baseline.md`: pooled spring F1 z-score 0.39 vs dNDVI 0.20.

## Phase 5 — Improved Détecteur-Changement, CPU only (no deep-learning training)

1. **Step 0 (state check).** Tests: 63 passed. Phase 4 numbers not available yet (seasonal images still
   downloading). Hansen loss inside the forest mask, pixels / patches ≥ 0.5 ha: 2021 23,089 / 80,
   2022 294,717 / 357, 2023 442,063 / 544, 2024 189,985 / 345, 2025 87,046 / 242 (0.3–6 % of the forest:
   strong class imbalance). Manual points: 150, 0 labelled. Disk: 44 GB free. RAM 15.7 GB (1.4 GB free
   during the downloads). CPU i5-1135G7, 8 threads, no GPU.
2. **Packages (after OK).** scikit-learn 1.9.1 was already installed (enough for the random forest).
   torchgeo latest (0.10.1) needs Python ≥ 3.12 and the env is 3.11 → `pip install torchgeo --dry-run`
   resolves 0.8.1. Installed `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu` from the PyTorch CPU index,
   then `torchgeo==0.8.1`; `pip check` clean; added to `environment.yml`.
3. **Pretrained weights checked in the installed source** (`torchgeo/models/resnet.py`):
   `ResNet18_Weights.SENTINEL2_ALL_MOCO` (SSL4EO-S12, 13 bands B1…B12 with B8a and B10) and
   `SENTINEL2_RGB_MOCO` (B4 B3 B2); transform = resize 256, crop 224, divide by 10000. Weights (43 MB)
   cached in `models/torch_cache/`.
4. **CPU timing before running anything big:** dense feature map on a 1024² tile 0.8 s; 64 × 64 patches
   at native 10 m 256 patches / 1.2 s; patches resized to 224 px 64 / 3.1 s (≈ 30 min per year → rejected).
   Chosen: native 10 m, one pass per large tile (≈ 1–1.5 min per year for the whole AOI).
   First real test (2021 vs 2024 spring, 20 × 20 km): mean cosine distance 0.22 on loss cells vs 0.11 on
   stable forest, AUC 0.80 (dNDVI on the same cells: AUC 0.93).
5. **Spatial split** (`agents/splits.py`, `python -m agents.splits`): 5 × 5 km blocks, 109 of 160 with
   ≥ 100 ha of forest; blocks sorted by loss and dealt to train / val / test (40 / 30 / 30 %) so every split
   has a similar mix → loss 2022–25: train 4,069 ha, val 3,093 ha, test 2,932 ha.
   Train = random forest only; val = every threshold and variant choice; test = reporting only.
6. **5a, no model** (`agents/improved.py`): drought correction = subtract the median drop of the forest in the
   same year (`global`) or per 5 km block (`local`); drops divided by a robust spread (1.4826 × MAD) so
   NDVI, NBR, NDMI share one threshold; rule `k_of_n` (2 of 3 indices) = the 2nd largest normalised drop, or
   `mean` (combined score), or `ndvi` (NDVI only, corrected).
7. **5b, random forest** (`agents/rf.py`, `python -m agents.rf --train`): 26 per-pixel features from the two
   same-season composites (bands and indices of both years, raw and corrected drops, z-scores); train blocks
   only; balanced sample (150,000 pixels per class over 2022–2025); label = Hansen loss N−1 or N;
   200 trees; saved as `models/rf_v1.joblib` + importance CSV. Features are computed only for the needed
   pixels (the full 26-layer stack would need ~4 GB of RAM).
8. **5c, embedding change** (`agents/embedding.py`): pretrained encoder used for inference only; 6 stored
   bands → 13 (missing bands interpolated by wavelength, B10 = 0); feature map at layer2 (80 m grid) or
   layer3 (160 m) = grid of patch embeddings; score = cosine distance N−1 vs N, upsampled to 10 m.
9. **Integration:** `python -m agents.detector --year N --method multi|rf|embed` uses the same output as the
   baseline (score raster, polygons in `detections.gpkg`); `python -m agents.evaluate --split val|test`.
10. **Comparison tool** (`tools/compare_methods.py`): screening of variants on val (fast raw pixel PR),
    threshold chosen on val with the full clean-up, all methods reported on the same test blocks.
11. **Tests** (`tests/test_phase5.py`, 12 tests): block numbering, balanced dealing, robust statistics, global
    and local drought correction, k-of-n = k-th largest, combined rules, balanced sampling, RF on a synthetic
    change, 13-band construction, cosine distance, encoder feature-map shapes (random weights, no download).
12. **Real run.** RF trained in 117 s on 300,000 pixels (OOB accuracy 0.91); comparison 67.7 min on the CPU.
    Test blocks, pixel F1 (season): diff 0.18, zscore 0.36, multi (local drought, 2 of 3) 0.37, embed 0.41,
    **rf 0.68**. Drought correction alone: val F1 0.22 → 0.31 (global) → 0.33 (local). Most useful RF
    features: zNBR, drought-corrected dNBR, zNDVI, NDMI before. Thresholds in `config.yaml` set to the val
    values; `cause.detector_method: rf`. Details in `docs/results_phase5.md`.

---

## Phase 6 — Classificateur-Cause (`agents/context.py`, `agents/features.py`, `agents/classifier.py`)

*Code and tests done; results on the real detections are added once the detections exist.*

1. **Choices asked first:** no FIRMS key → fire evidence = EFFIS burnt areas + the spectral signature
   (dNBR, NBR after); pyarrow not installed → `features.csv` instead of parquet; no SDPT for Morocco →
   **approximate plantation mask** = Hansen loss 2001–2020 inside the forest domain, morphologically closed
   (stands that were already clear-cut once are managed plantations: eucalyptus / pine rotations).
2. **Context data** (`python -m agents.context --steps admin,osm,effis,plantation`), every layer cropped to the
   AOI, free space checked before each download:
   geoBoundaries ADM1 / ADM2 (the URL read directly gave HTTP 403 → downloaded with `requests` first);
   Geofabrik Morocco OSM (.pbf read with the GDAL OSM driver through pyogrio, layers `lines` and
   `multipolygons` with a bbox and SQL filter → roads, built-up, farmland; the 245 MB .pbf is deleted after);
   EFFIS burnt areas (read inside the zip with a bbox); plantation mask (50,958 ha).
3. **Features per polygon** (`features.py`, 27 columns): index drops, surface after the loss (NDBI, BSI),
   regrowth one year later, crop-like seasonal cycle (spring − dry NDVI), shape (compactness, rectangularity,
   elongation), plantation / cropland / built-up shares, distances to crops, built-up and roads, EFFIS fire
   within 1 km and ±30 days, province and region. Zonal statistics by rasterising the polygons once.
4. **Rules** (`classifier.py`, documented in [cause_rules.md](cause_rules.md)): weighted criteria per class,
   some required; evidence = met weight / tested weight × (0.5 + 0.5 coverage) so missing data lowers
   confidence; a close second class lowers it again; below 0.5 → `unknown` with the best guess in the reason.
   A test showed a rectangular block outside the plantation mask classed as harvest → weight of
   `in_plantation` raised from 3 to 4.
5. **Write back:** cause, cause_confidence, cause_reason added to the `detections` layer of the GeoPackage and
   `data/detections/causes_<method>_<window>_<year>.csv`.
6. **Cause labelling tool** (`CauseLabelTool` in `labeling.py`): N−1 / N / N+1-dry chips, polygon outline,
   context facts, predicted cause hidden, sample balanced across predicted causes; writes
   `data/labels/cause_labels.csv` (kept in git). The optional RF (`--method rf`) refuses to run with fewer
   than 80 labels.
7. **Tests** (`tests/test_phase6.py`, 15): shape metrics, zonal statistics, distances, plantation mask,
   each cause on a typical polygon, unknown when evidence is weak, missing features, balanced label sample.
8. **Real run on the RF detections 2022–2025** (`python -m agents.detector --year N --method rf`, then
   `python -m agents.classifier --year N --detector rf --rebuild-features`, then `python tools/phase6_report.py`).
   What the real data changed:
   - **New-drop gate** (`detection.new_drop_min: 0.05`, `detector.is_new_drop`): 25–73 % of the RF polygons had
     no NDVI drop; they cover Hansen loss of N−1 (41–43 %) far more than of N (7–9 %) = land already bare in the
     previous spring. Only polygons whose mean dNDVI or dNBR ≥ 0.05 get a cause or an alert. Test blocks:
     season precision 0.71 → 0.77, recall 0.63 → 0.50; year-N F1 0.34 → 0.41. `mean_score` added to the polygons.
   - **Harvest**: dense canopy (dry NDVI > 0.5) alone found almost no harvest (median dry NDVI of the polygons
     0.33) → regrowth > 0.25 in N+1 (eucalyptus coppice) is a second required criterion; degradation gets
     "persistent" (no regrowth). 2023 harvests: 22 → 204.
   - **Fire**: 2 polygons inside EFFIS burnt areas were called degradation (understorey fires, dNBR 0.20–0.23)
     → new `effis_overlap` feature; inside a burnt area the drop is not "other" loss. A weight-6 criterion was
     tried first and rejected (lowered every polygon near a fire). Result: 7/7 detected EFFIS fires called fire.
   - **Bugs found**: `build_features` returned the features of all methods of the year; a rebuild kept the old
     rows of gated-out polygons (fixed: the whole year / window / method block is replaced; stale causes are
     cleared in `write_back`).
   Result (2,016 polygons, 13,408 ha): degradation 52 % of the area, harvest 19 %, unknown 19 %, urban 5 %,
   fire 5 %, agriculture 0.5 %. Map and 2 examples per cause in `docs/results_phase6.md` (2 of the 12 examples
   are clear errors, both medium-density harvests). No labels yet → no confusion matrix.

## Phase 7 — Alerteur-Géolocalisé (`agents/alerter.py`, `agents/db.py`, `dashboard/`)

1. **Database:** one SQLite file (`agents/db.py`, class `AlertStore`), geometry as WKT in EPSG:4326 + its
   bounding box (indexed) for the spatial pre-filter; full alert schema (dates, cause and reason, detection
   confidence and reason, priority and reason, level, province, status, feedback, French summary, thumbnail)
   and a history table of every change. Status changes are checked against allowed transitions.
2. **Detection confidence** = 0.5 × strength (how far the mean dNDVI is above the threshold) + 0.25 × size
   + 0.25 × NBR agreement, with a sentence that explains it. **Level:** `alert` if ≥ 0.6 (e-mailed),
   else `candidate` (dashboard only).
3. **Deduplication:** a new polygon that overlaps an existing alert (IoU ≥ 0.3 or ≥ 50 % of the smaller one)
   within 400 days updates it (detection ids merged, history entry) instead of creating a second alert.
   Re-running the same year is idempotent (tested).
4. **Priority:** points for area, confidence and cause (fire / urban 3, agriculture 2, degradation 1,
   unknown 1, harvest 0) → high ≥ 5, medium ≥ 3, low; the reason lists the points.
5. **Outputs:** before/after thumbnails (`data/alerts/thumbs/`), GeoJSON + CSV exports, HTML e-mail written
   to `data/alerts/outbox/` (dry run). Real sending (`--send`) only with SMTP settings in `.env`; Gmail app
   password explained in the README.
6. **Dashboard** (Streamlit not installed → standard-library web server + Leaflet): map with OSM and a
   Sentinel-2 overlay, alerts coloured by cause and outlined by priority, candidates dashed; filters; details
   with reasons and thumbnail; Real alert / False alarm buttons saved as feedback; stats per month, area per
   cause, status. Checked in a browser on a demo database (click, feedback, history, no console error).
7. **Tests** (`tests/test_phase7.py`, 8): store, transitions, feedback, confidence, priority, duplicates,
   build + rerun + merge + export + dry-run e-mail, dashboard API (filters, feedback, no path traversal).
8. **Real run on the RF detections 2022–2025.** What the real data changed:
   - **Confidence of RF alerts:** the strength compared the mean dNDVI with the RF threshold (0.7, a
     probability) → almost every RF alert had strength 0. The detector now stores `mean_score` (mean RF
     probability / z-score / distance of the polygon) and the strength uses it with a span per method
     (`alerts.confidence.strength_span`: diff / early / rf 0.25, zscore / multi 2.0, embed 0.2).
   - **Invalid geometries:** a GEOS `TopologyException` stopped the duplicate check on some RF polygons →
     `make_valid` when geometries are loaded and before the overlap test.
   - **Sizes:** PNG thumbnails took 239 MB and the dry-run e-mail 163 MB (all thumbnails inlined) → JPEG
     thumbnails (quality 80, `--redo-thumbs`) and the e-mail lists only the 25 most recent **high**-priority
     alerts (`alerts.email`) and counts the others → 37 MB of thumbnails, 0.7 MB e-mail.
   - **Early alerts:** `build_early_alerts` turns the confirmed early-mode polygons into alerts first; the
     annual detection of the same cut is merged into them by `store_detection` (keeps the first date, adds
     the cause). Tested (`test_phase7.py`: early then annual → one alert).
   Tests: 113 passed.

## Phase 8 — Orchestration and optional agentic layer (`orchestrator/`)

1. **Runner** (Prefect not installed → plain Python, `orchestrator/pipeline.py`): collect → composites (N−1, N)
   → detect → classify → alerts → export + outbox; retries with doubling delay; one log line per step with
   time; log file per run in `data/logs/`; state in `data/state.json`.
2. **Idempotence by signatures:** each product stores the hash of its inputs (image dates, settings). Unchanged
   → step skipped. A second run in a row skips everything (tested). Modes `--backfill --year N`,
   `--incremental` (images after `last_image_date`), `--no-collect`.
3. **Supervisor** (`orchestrator/supervisor.py`, `--agent`): LLM provider Groq (checked in the official docs:
   OpenAI-compatible endpoint `https://api.groq.com/openai/v1`, tool calling; Llama 3.x models announced for
   shutdown → `openai/gpt-oss-120b`). Rules decide clear images (≥ 60 % clear → use, < 30 % → wait); the LLM
   only borderline ones; every decision logged in `decisions.jsonl`. French summaries of high-priority alerts:
   the LLM reads the alert through a `get_alert` tool; a summary with any number not in the alert fields is
   rejected and replaced by a template. Run report in Markdown. Without `GROQ_API_KEY` everything falls back
   to rules and templates. The supervisor writes only `summary_fr`.
4. **Scheduling:** `schtasks` command documented in [architecture.md](architecture.md), not created.
5. **Bugs found by the end-to-end test:** a log line used `relative_to(project)` and crashed for outputs outside
   the project; features crashed without WorldCover (now optional); thumbnail paths stored relative to the
   project (now the file name).
6. **Tests** (`tests/test_phase8.py`, 7): retries and back-off, state signatures, rule decisions, template and
   number guard, summaries without key, scripted LLM tool loop with a rejected hallucination, **end-to-end on
   synthetic images** (4 dates → composites → 1 detection → 1 alert → rerun skips everything) in ~2 s.
7. **Real run** (`python -m orchestrator.pipeline --incremental --no-collect`, 29 images, empty alert database).
   What the real data changed:
   - **Early mode was not a pipeline step** (only a CLI) → new step `early/{year}`, run once per year inside the
     year chain, after the composites it needs (a first version ran it before them and broke the idempotence
     test); its signature is part of the alert signature, so new early polygons redo the alerts.
   - **Composites rebuilt after `state.json` was deleted** → an existing composite whose stored image dates
     match is adopted instead of rebuilt (`composite_dates`; tested).
   - **Run report** was written only with `--agent` → always written (tables; the LLM paragraph only with
     `--agent`), inside a `try` so it can never fail a run.
   - The classify step rebuilds the features (`rebuild_features=True`) so they always match the polygons.
   Result: 26 steps, 0 failed, 46 min (early 849 s, detect 597 s, classify 665 s, alerts 647 s); 2,924 alerts;
   **second run 2.6 s, all 25 steps skipped**. Dashboard checked on this database in the browser.
   Tests: 113 passed (8 in `test_phase8.py`).

## Phase 9 — Evaluation of the delay, final documents (`tools/replay.py`, `docs/`)

1. **Replay** (`python tools/replay.py --year 2024 --until 2025-09-30 --split test`): the images of the year are
   given one by one in date order; for each Hansen loss patch ≥ 0.5 ha in the test blocks: first clear image
   after the cut, first early flag, confirmation, date the annual method (RF, `cause.detector_method`) sees it,
   OPERA DIST first date. Output `data/detections/eval/replay_{objects,summary}_{year}_{split}_t{thr}_c{days}`.
2. **Early threshold:** 0.25 (Phase 4 value) found only 16–20 % of the patches → 0.10 finds 73–80 % but one hazy
   image opens ~1,400 candidates → **0.15** (38–54 %, alerts on real loss 60–66 %).
3. **Confirmation window:** 30 days confirmed few flags with ~1 image a month → **45 days** (confirmed patches
   14 → 27 of 38 in 2024, 4 → 33 of 43 in 2025). Pipeline re-run with both values.
4. **Delay result:** flagged on the first clear image after the cut (median 0 d), confirmed 35 d later, 70 d
   (2024) / 35 d (2025) before the annual composite method, ≥ 6 months before an annual map; vs OPERA DIST
   +40 d (2024), −14 d (2025). Figure `tools/plot_replay.py` → `docs/figures/replay_delays.png`.
5. **Documents:** `docs/final_results.md` (tables, delay, threshold trade-off, error analysis, operational run),
   `docs/final_report.md` → `.docx` / `.pdf` with `tools/export_report.py` (python-docx installed with the
   user's OK; MiKTeX for the PDF; every page checked), architecture figure `tools/make_arch_fig.py`,
   `docs/demo_script.md` (7 min), `docs/slides_outline.md` (11 slides), README (quick start, results).
   Export bugs found by looking at the PDF: list items with a continuation line were printed twice; title-page
   lines repeated; `--` printed as one dash in code.
6. **Clean-up:** unused packages removed from `environment.yml` (xarray, rioxarray, folium, boto3, tqdm: never
   imported); no unused function left. Tests: 113 passed. Tag `v1.0`.

## After v1.0 — dashboard redesign

1. **New look (`dashboard/index.html`):** dark theme, KPI cards over the map (alerts, area lost, high priority,
   share caught early), basemaps Dark / Satellite (Esri) / Streets + Sentinel-2 overlay; CARTO dark tiles now
   need an API key, so Esri's dark grey canvas is used.
2. **Filter studio:** presets (high priority, fires, caught early, ≥ 10 ha, last 12 months, to review), cause /
   province / status chips with an "only" shortcut, priority / found-by / level / feedback toggles, area range
   (log scale) and minimum detection confidence, each with a histogram. Counts next to every choice show what it
   would give with the other filters. Active filters appear as removable tags on the map.
3. **Timeline:** monthly bars stacked by cause; click a month, drag a range, presets (6 / 12 / 24 months) and a
   play button. The time filter works in days: play adds 10 days per step, 0.9 s per step by default (speed
   button: slow 1.6 s / normal 0.9 s / fast 0.35 s; pause then play resumes; with a range selected,
   e.g. "Last 6 mo", play runs only that range). Bars stay monthly; inside each bar
   the alerts already in the range are bright, the rest dimmed.
4. **Details:** dates as steps, gauges for the confidences, before/after image (click to enlarge), previous /
   next alert (arrow keys), feedback and history. The whole view (filters + selected alert) is kept in the URL,
   so "Share view" copies a link that reopens it.
5. Filtering now runs in the browser on all alerts (instant); the server API is unchanged. Cause colours are the
   report's hue families, adjusted for the dark map and checked for colour-blind separation. Tests: 113 passed;
   checked in the browser at 1600×900 and 1280×800, no console errors.
6. **Sentinel-2 time-lapse:** the satellite basemap (Esri) is one fixed mosaic, so it cannot show change.
   `tools/make_frames.py` makes one frame per collected image (29 dates, Apr 2021 – Sep 2025): true colour,
   ~30 m, reprojected to EPSG:3857 so it sits exactly on the map, same fixed stretch for every date, cloud gaps
   filled from the previous clear image (share stored per frame: 0–1 % except 24 Jun 2024, 51 %). Only the zone
   imaged on at least half of the dates is shown (the collector keeps the tiles around the forest; the 2021
   images covered more, which would have stayed frozen). Playing the timeline turns the layer on and shows the
   latest image before the current date; the image dates are marked ▲ under the timeline; alert shapes become
   outlines so the ground stays visible. Checked on the fire alert A-EA2023-00412: the burn scar is absent on
   the 8 Sep 2022 frame and visible on 6 May 2023. Built in the background by the dashboard when missing.
7. **Time-lapse at 10 m:** the 30 m images were blurry once zoomed in. `tools/make_frames.py` now reprojects
   each date at full resolution onto the zoom-14 web-map grid (~8 m pixels here) and cuts it into 256 px WebP
   tiles for zooms 10-14 (~1,050 tiles and ~45 s per date; 29 dates = 30,489 tiles, 336 MB, 22 min; data folder 7.1 GB).
   The dashboard serves `/tiles/<date>/<z>/<x>/<y>.webp`, shows a date only once its visible tiles are loaded
   and preloads the next date, so playing does not flicker.

## After v1.0 — final report in the faculty template

1. **Report rebuilt in the structure of the faculty template** (`report` class, FSBM title page, header, chapters
   in separate files): `docs/report/final_report.tex` + `chapters/` → `docs/report/final_report.pdf` (21 pages).
   Order: title page (supervisor Pr. Chemlal Yman, course AI Agentique, 2026–2027), contents, list of figures,
   abstract, abbreviations, 1 context and objectives (with related work), 2 project and data, 3 methodology and
   agentic architecture (two code listings), 4 evaluation and results, 5 discussion / limitations / conclusion,
   bibliography (20 references). Same numbers as `docs/final_results.md`; figures from `docs/figures/`. A
   `logo_university.png` placed in `docs/report/` is shown on the title page automatically. The older single-file
   report (`docs/final_report.*`) is kept unchanged.
2. **Screenshots of the redesigned dashboard** (headless Edge driven over the DevTools protocol, test server on
   port 8502, 1600 × 1000): `docs/figures/dashboard_overview.jpg` (all 2,924 alerts, filter studio, insights),
   `dashboard_detail.jpg` (high-priority filter, detail of alert A-EA2023-00412) and `dashboard_timelapse.jpg`
   (same place on the 8 Sep 2022 and 6 May 2023 Sentinel-2 frames at zoom 14). Added to the report as
   Figures 3.2, 3.3 and 4.6 (22 pages); the old `dashboard.jpg` is no longer used by the report. The time-lapse
   shows that this 274 ha "fire" alert is a clearing turned into parcels (a small EFFIS fire of 27 Jun 2023 lies
   within 1 km): used in § 5.1.3 as an example of a wrong cause.
3. **Clean-up of `docs/`:** removed what the new report replaced: the single-file report
   (`docs/final_report.md/.tex/.pdf/.docx` and its builder `tools/export_report.py`), `slides_outline.md`
   (replaced by the presentation), `progress.md` (summary already covered by this file) and the old dashboard
   screenshot `figures/dashboard.jpg`. LaTeX build files of `docs/report/` are now git-ignored. README links point
   to `docs/report/final_report.pdf`. All of these stay in the git history.

## After v1.0 — audit fixes

1. **Alert ids no longer collide.** Detection ids are renumbered on every run (`RS2025-00001`...), and a new polygon
   with no matching alert reused the id `A-<det_id>` of an older alert at another place, overwriting its location
   while keeping its status and feedback (reproduced: a new cut 20 km away inherited "false alarm"). A new alert
   now gets a free id (`A-<det_id>-2`, ...). Test `test_renumbered_detection_does_not_overwrite_other_alert`.
2. **Dashboard POSTs must be JSON** (`Content-Type: application/json`, else 415): another website could send a
   plain-text POST to `127.0.0.1:8501` and change feedback (CSRF). Unused routes `/api/stats` and `/api/status`
   removed. Test added to `test_dashboard_api`.
3. `.claude/` (local preview settings pointing to temporary folders) is no longer tracked; the description in
   `agents/__init__.py` no longer calls the agents "stubs". Tests: 115 passed.
