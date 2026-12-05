# Détection précoce de la déforestation par télédétection — Maamora (Maroc)

AI Agentique (S9) — Othman SALAHI, Groupe 2.

An agentic system that detects forest loss in the Maamora forest from free Sentinel-2
images as early as possible, estimates its cause and produces geolocated alerts.
Scope, classes and metrics: [docs/scope.md](docs/scope.md).

## Agents

| Agent | Module | Status |
|---|---|---|
| Collecteur-Imagerie | `agents/collector.py` | **done** (Phase 2) |
| Reference data | `agents/reference.py`, `agents/labeling.py` | **done** (Phase 3) |
| Détecteur-Changement | `agents/detector.py` | stub (Phase 4) |
| Classificateur-Cause | `agents/classifier.py` | stub |
| Alerteur-Géolocalisé | `agents/alerter.py` | stub |
| Orchestrator (Prefect) | `orchestrator/pipeline.py` | stub |

Agents never call each other: each one reads from and writes to shared storage
(`data/` files + `data/index.csv`, a database later). Each module has one main function
(`collect`, `detect`, `classify`, `alert`) and a CLI.

```
projet/
├── agents/          collector.py, detector.py, classifier.py, alerter.py, common.py
├── orchestrator/    pipeline.py
├── data/            (git-ignored except aoi/)
│   ├── aoi/         maamora.geojson (AOI bbox), maamora_forest_osm.geojson (forest mask)
│   ├── raw/         S2L2A_<date>.tif  — one COG per date, 10 m, EPSG:32629
│   ├── tiles/       <date>/r###_c###.tif — 256x256 tiles (same grid for all dates)
│   ├── labels/  reference/
│   └── index.csv    date, product ids, cloud %, valid %, paths, status
├── models/  notebooks/  tests/  docs/  tools/
├── config.yaml      AOI, dates, bands, tile size, cloud and NDVI thresholds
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
`C:\ProgramData\anaconda3\Scripts\conda.exe`.) torch/torchgeo are listed but commented
out in `environment.yml`; they are installed in Phase 5.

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
before downloading if `data/` would exceed `max_data_gb` (5 GB) or the disk has less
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

## 5. Tests and check notebook

```powershell
python -m pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/01_check_collector.ipynb
```

## Data sources and licences

- Sentinel-2 L2A: Copernicus Sentinel data, via the Copernicus Data Space Ecosystem.
- Forest mask: © OpenStreetMap contributors (ODbL).
- Reference (Phase 3): Hansen/UMD/Google/USGS/NASA Global Forest Change v1.13;
  NASA OPERA DIST-ALERT-HLS / DIST-ANN-HLS (LP DAAC).
