# Architecture (Phase 8)

Four agents, one runner, one optional supervisor. The agents never call each other: each one
reads what the previous one wrote to shared storage, so any step can be re-run alone.

```mermaid
flowchart LR
    subgraph ext[External data]
        CDSE[(Copernicus Data Space<br/>Sentinel-2 L2A)]
        REF[(Hansen GFC, WorldCover,<br/>OSM Geofabrik, EFFIS,<br/>geoBoundaries)]
    end

    subgraph run[orchestrator/pipeline.py — deterministic runner]
        C[1 Collecteur-Imagerie<br/>agents/collector.py]
        K[2 Composites<br/>same season, per-pixel median]
        D[3 Détecteur-Changement<br/>agents/detector.py<br/>diff · zscore · multi · rf · embed]
        X[4 Classifieur-Causes<br/>agents/features.py + classifier.py<br/>rules → cause, confidence, reason]
        E[3a Early mode<br/>each new image vs earlier years<br/>flag → confirm within 45 days]
        A[5 Alerteur-Géolocalisé<br/>agents/alerter.py<br/>dedup · confidence · priority]
        C --> K --> D --> X --> A
        C --> E --> A
    end

    subgraph store[Shared storage — data/]
        RAW[raw/*.tif + index.csv]
        COMP[composites/YEAR/composite_SEASON.tif]
        GPKG[detections/detections.gpkg<br/>features.csv]
        DB[(alerts/alerts.sqlite<br/>alerts + history)]
        ST[state.json<br/>logs/]
    end

    CDSE --> C
    REF --> X
    C --> RAW --> K --> COMP --> D --> GPKG --> X --> GPKG
    RAW --> E --> GPKG
    A --> DB
    run -. signatures, timings, retries .-> ST

    DB --> OUT[exports GeoJSON / CSV<br/>outbox/*.html e-mail dry run<br/>SMTP only with .env + yes]
    DB <--> DASH[dashboard/app.py<br/>map · filters · feedback]
    DASH -->|real / false alarm| DB

    SUP{{orchestrator/supervisor.py<br/>optional LLM — Groq}}
    RAW -. clear % of new images .-> SUP
    SUP -. use / wait now .-> run
    DB -. read alert fields .-> SUP
    SUP -. summary_fr only .-> DB
    SUP -. run_report.md .-> ST
```

## What each part owns

| Part | Reads | Writes | Can be run alone |
|---|---|---|---|
| Collector | CDSE STAC + S3 | `data/raw/S2L2A_<date>.tif`, `data/index.csv` | `python -m agents.collector --start … --end …` |
| Composites | raw + index | `data/composites/<year>/composite_<season>.tif` | `python -m agents.detector --composites --years …` |
| Detector | 2 composites (same season, N-1 and N), forest mask | `detections.gpkg` layer `detections`, score rasters | `python -m agents.detector --year 2024 --method rf` |
| Early mode | each new image + composites of earlier years | `detections.gpkg` layer `early` (first / confirmed dates) | `python -m agents.detector --early --start 2024-04-01 --end 2024-09-30` |
| Classifier | detections, composites N-1/N/N+1, context | `features.csv`, cause columns in the gpkg | `python -m agents.classifier --year 2024` |
| Alerter | early polygons, detections + causes | `alerts.sqlite`, thumbnails, exports, outbox | `python -m agents.alerter --year 2024 --early` then `--year 2024 --notify` |
| Dashboard | `alerts.sqlite` | feedback / status in `alerts.sqlite` | `python dashboard/app.py` |
| Runner | everything above | `data/state.json`, `data/logs/pipeline_*.log` | `python -m orchestrator.pipeline --incremental` |
| Supervisor | index, alerts | `decisions.jsonl`, `summary_fr`, `run_report_*.md` | with `--agent` |

## The runner

- **Order**: collect → composites (N-1, N) → early mode of N + early alerts → detect → classify → alerts
  (merged into the early alerts of the same place) → export + outbox. A run report
  (`data/logs/run_report_<stamp>.md`) is written every time.
- **First run on existing files**: a composite whose stored image dates match the index is adopted
  instead of rebuilt.
- **Retries**: each step gets `orchestrator.retries` extra attempts, the delay doubles (5 s, 10 s …).
  A failed step is logged and the steps that need it are skipped; the run ends with status `failed`
  (exit code 1).
- **Timing and logs**: one line per step (status, seconds, short result) in the console and in
  `data/logs/pipeline_<stamp>.log`; the last 30 runs are kept in `data/state.json`.
- **Idempotence**: each product has a signature = hash of its inputs (image dates of the
  composites, detection settings, cause rules, alert rules). A step whose signature did not
  change is **skipped**; a second run in a row does nothing (tested in `tests/test_phase8.py`).
  New image → only the composites of its season and year change → only the detections of that
  year and the next one are recomputed. Alerts are merged, never duplicated (dedup in the alerter).
- **Modes**:

```powershell
python -m orchestrator.pipeline --backfill --year 2024       # collect + process 2023/2024 seasons
python -m orchestrator.pipeline --incremental                 # images since data/state.json last_image_date
python -m orchestrator.pipeline --incremental --no-collect    # reprocess what is on disk
python -m orchestrator.pipeline --incremental --agent         # + supervisor (LLM if GROQ_API_KEY is set)
```

## The supervisor (optional agentic layer)

The LLM is **advisory and read-only** with one exception, the text field `summary_fr`:

| Task | Rules (always) | LLM (only with `--agent` and a key) | Guard |
|---|---|---|---|
| New image clear enough? | ≥ 60 % clear → use, < 30 % → wait | asked only for 30–60 % | answer must be JSON `use`/`wait`; else rule (≥ 45 % → use) |
| Alert summary (French) | fixed template from DB fields | gets the fields through a `get_alert` tool | every number in the text must exist in the fields, else template |
| Run report | step table, decisions, alert counts | 3-sentence French paragraph | same number check |

All decisions go to `data/logs/decisions.jsonl` (date, clear %, decision, by rules/llm, reason).
The supervisor cannot change a detection, a cause, a confidence or a priority. Provider:
Groq's OpenAI-compatible API (`llm:` in `config.yaml`, model `openai/gpt-oss-120b`).

## Scheduling (not created — run these yourself if you want it)

Windows Task Scheduler, every Monday at 07:00, from the project folder:

```powershell
schtasks /Create /TN "Maamora-deforestation" /SC WEEKLY /D MON /ST 07:00 /TR "cmd /c cd /d \"D:\studies\S9\AI AGENTIQUE\projet\" && .conda\deforest\python.exe -m orchestrator.pipeline --incremental >> data\logs\schedule.log 2>&1"
```

```powershell
schtasks /Query /TN "Maamora-deforestation"
```

```powershell
schtasks /Delete /TN "Maamora-deforestation" /F
```

Sentinel-2 revisits every 5 days, so weekly is enough; the run does nothing when there is no new
image (idempotence). Linux equivalent (cron): `0 7 * * 1 cd /path/projet && python -m orchestrator.pipeline --incremental`.

## Storage choices

| Need | Choice | Why |
|---|---|---|
| Rasters | Cloud-optimised GeoTIFF, int16 × 10000, LERC_ZSTD | small (≈ 220 MB per composite), read by window |
| Detections | GeoPackage (one file, several layers) | standard GIS format, opens in QGIS |
| Alerts | SQLite (`agents/db.py`), geometry as WKT + bbox | one file, no server; PostGIS could replace it behind the same class |
| State | `data/state.json` | readable, atomic write |
