# Progress — one entry per phase

*Short summary written at the end of each phase (tests run, what changed, main numbers, what is left).
The detailed steps are in [steps.md](steps.md).*

---

## Phase 4 — Baseline change detector

- **Built:** seasonal median composites (spring Apr–Jun, dry Jul–Sep, 2021–2025, 29 images); `diff`
  (dNDVI) and `zscore` (NDVI and NBR vs all earlier years) detectors; clean-up and polygons in
  `detections.gpkg`; single-image early mode with first / confirmed dates; `agents/evaluate.py`
  (pixel and object P/R/F1, sweeps, PR curves, operating point, DIST delay, manual points); case maps.
- **Main numbers** ([results_baseline.md](results_baseline.md)): pooled 2023–2025 spring pixel F1 —
  z-score 0.39 (threshold 1.5) vs dNDVI 0.20 (threshold 0.10); the usual dNDVI > 0.25 threshold recalls only
  5 % of the loss (real clear-cuts drop by 0.14–0.20). Early mode: 74–86 % of alerts are real loss, median
  1 day after OPERA DIST in 2024 (10 days once confirmed).
- **Problems found:** most false alarms are the 2023 drought (woodland browning, no cut); a composite of
  494 MB → domain blanking + LERC_ZSTD (219 MB); `save_detections` key bug (found by the end-to-end test);
  case maps crashed on z-score 2022 (no baseline) → skipped.
- **Decision:** forest mask unchanged (Sentinel-2 dry-season NDVI layer tested and rejected).
- **Tests:** 105 passed (whole suite, run during Phase 8 work; the code of Phases 4–8 was written before the
  real images were all downloaded).

## Phase 5 — Improved change detector (CPU only)

- **Built:** spatial 5 km train / val / test blocks; `multi` (NDVI + NBR + NDMI, drought / phenology correction
  global or per block, 2-of-3 rule); random forest on 26 per-pixel features (train blocks only, balanced
  300,000 pixels, 117 s); pretrained SSL4EO ResNet18 embeddings (torchgeo 0.8.1, inference only, cosine
  distance); `--method multi|rf|embed` in the detector; `tools/compare_methods.py` (choices on val, report on test).
- **Main numbers** ([results_phase5.md](results_phase5.md)), test blocks, spring 2023–2025, pixel F1:
  diff 0.18 · zscore 0.36 · multi 0.37 · embed 0.41 · **rf 0.68** (P 0.72, R 0.64; object F1 0.65).
  Drought correction alone raises the val F1 from 0.22 to 0.33.
- **Decision:** `rf` (threshold 0.7) is the detector used by the cause classifier, alerts and pipeline; the
  other thresholds are set to their validation values.
- **Limits:** spatial generalisation only (same years); retrain yearly with the new Hansen loss.
- **Tests:** 107 passed.

## Phase 6 — Likely cause of each detection

- **Built:** context layers (geoBoundaries, OSM roads / buildings / farmland, EFFIS burnt areas, approximate
  plantation ring); 25 features per polygon (spectral change, after / next-year state, seasonality, canopy
  density before, shape, land use, distances, fire, admin); explainable weighted rules → `cause`,
  `cause_confidence`, `cause_reason` written to `detections.gpkg`; `CauseLabelTool`; optional RF (≥ 80 labels);
  `tools/phase6_report.py` (tables, EFFIS check, map, examples).
- **Main numbers** ([results_phase6.md](results_phase6.md)), RF detections 2022–2025 with a new drop:
  2,016 polygons, 13,408 ha — degradation / other 52 % of the area, harvest 19 % (2023 = harvest year),
  unknown 19 %, urban 5 %, fire 5 %, agriculture 0.5 %. EFFIS: 7 of 11 forest fires detected, all 7 called fire.
- **Changes from the real data:** new-drop gate (the RF also flags land already bare in N−1), regrowth as
  harvest evidence, EFFIS overlap for fires; two feature bugs fixed.
- **Limits:** no cause labels yet (no accuracy); medium-density harvests can be called urban / unknown;
  the latest year has no regrowth test.
- **Tests:** 110 passed.

## Phase 7 — Geolocated alerts, database, dashboard

- **Built:** one SQLite database (`agents/db.py`: alerts + history of every change, status transitions,
  feedback); `agents/alerter.py`: detection confidence and level (alert ≥ 0.6 / candidate), deduplication of the
  same event (IoU ≥ 0.3 or ≥ 50 % of the smaller polygon, within 400 days), priority with its reason, JPEG
  before / after thumbnails, GeoJSON + CSV export, HTML e-mail in `data/alerts/outbox/` (dry run; `--send` only
  with SMTP settings in `.env`); early alerts first, the annual detection of the same cut merged into them.
  Dashboard (`dashboard/app.py`, standard library + Leaflet; Streamlit not installed): map, filters, details,
  real / false alarm buttons, statistics.
- **Changes from the real data:** RF confidence uses the mean RF probability (`mean_score`) with a span per
  method; `make_valid` before overlap tests (GEOS error); thumbnails 239 → 37 MB (JPEG), e-mail 163 → 0.7 MB
  (25 most recent high-priority alerts, the rest counted).
- **Limits:** no real e-mail sent (needs an SMTP app password and the user's yes); feedback not yet used.
- **Tests:** 113 passed (12 in `test_phase7.py`).

## Phase 8 — Orchestration and optional agentic layer

- **Built:** deterministic runner `orchestrator/pipeline.py` (plain Python, Prefect not installed): collect →
  composites → early mode → annual detection → causes → alerts → export + e-mail (dry run); retries with
  doubling delay, step timings, one log per run, `data/state.json` with a signature per product (idempotent),
  `--backfill --year N`, `--incremental`, `--no-collect`, `--agent`. Optional supervisor
  `orchestrator/supervisor.py` (Groq, tool calls, number guard, rules / templates without a key) that only
  decides on borderline images and writes French summaries and the run report. `docs/architecture.md` (Mermaid,
  `schtasks` command — task not created). End-to-end test on synthetic images in ~2 s.
- **Real run** (29 images, empty database): 26 steps, 0 failed, **46 min**; 2,924 alerts (15,808 ha), 244 high
  priority; **second run 2.6 s, all steps skipped**. Fixed on the way: early mode added as a step, existing
  composites adopted after a lost state file, run report always written.
- **Limits:** no scheduled task (needs your OK); the supervisor was tested with a scripted client only (no Groq
  key in `.env`).
- **Tests:** 113 passed (8 in `test_phase8.py`).

## Phase 9 — Evaluation of the delay and final documents

- **Built:** image-by-image replay of 2024 and 2025 (`tools/replay.py`) against Hansen (annual) and OPERA DIST
  (dates); figures `replay_delays.png`, `architecture.png`, `dashboard.jpg`; `docs/final_results.md`,
  `docs/final_report.md` → `.docx` / `.pdf` (`tools/export_report.py`), `docs/demo_script.md`,
  `docs/slides_outline.md`; README results; `environment.yml` cleaned (5 unused packages removed).
- **Main numbers:** a cut is flagged on the **first clear image** after it (median 0 d; 79 % / 93 % of the found
  patches), confirmed 35 d later, **70 d (2024) and 35 d (2025) before the annual composite method**, ≥ 6 months
  before an annual map, 14 d before OPERA DIST in 2025 (40 d after in 2024). Early mode finds 38 / 100 (2024)
  and 43 / 79 (2025) loss patches; with the annual RF, 85 % / 94 % of the patches cut before the last image.
- **Changes:** early threshold 0.25 → 0.15 and confirmation 30 → 45 days, chosen on the replay; pipeline re-run.
- **Limits:** one image a month and none after September; early-only alerts have no cause; no cause labels.
- **Tests:** 113 passed. Tag `v1.0`.
