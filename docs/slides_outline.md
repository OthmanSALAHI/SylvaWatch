# Slides outline (11 slides)

*Each slide: title, what to show, 2–4 short points. Figures are in `docs/figures/`.*

1. **Early detection of deforestation in the Maamora forest** — Othman SALAHI, Groupe 2, AI Agentique S9.
   Visual: Sentinel-2 spring composite of the AOI (`composites_spring_dry.png`).

2. **Problem** — Maamora: ~130,000 ha of cork oak, eucalyptus, pine and acacia next to Rabat–Salé–Kénitra;
   plantation harvests, clearing for farms and houses, summer fires, drought dieback. Annual loss maps
   (Hansen) arrive months after the year. *Question: how soon can free Sentinel-2 images show a cut, and why
   did it happen?*

3. **Data** — Sentinel-2 L2A (CDSE, 2021–2025, 29 images, cropped COGs, 6.3 GB); references: Hansen GFC
   v1.13, NASA OPERA DIST (dates), ESA WorldCover, OSM, EFFIS, geoBoundaries. Rule: **same season compared
   across years only**. Visual: forest mask + Hansen loss map (`ndvi_by_class_2021.png` or the reference map).

4. **Architecture** — 4 agents (collector, detector, cause classifier, alerter) sharing files and one SQLite
   database; deterministic runner with signatures (idempotent), retries, logs; optional Groq supervisor that
   only reads. Visual: Mermaid diagram from `architecture.md`.

5. **Baseline and why it fails** — dNDVI > 0.25 finds 5 % of the loss: a clear-cut here lowers NDVI by only
   0.14–0.20 (open canopy, sandy soil). z-score vs earlier years: F1 0.39. False alarms = 2023 drought.
   Visual: `case_good_2.png` + `case_false_alarm_1.png`.

6. **Better detector on a CPU** — spatial train / val / test blocks; drought correction (+0.11 F1); RF on
   26 features **F1 0.68** vs 0.36 (z-score), 0.41 (pretrained embeddings). Most useful: NBR z-score,
   drought-corrected NBR drop, moisture before. Visual: `compare_pr_spring.png`.

7. **Likely cause, explained** — weighted rules on context features (canopy density before, regrowth,
   EFFIS burnt area, distance to crops / buildings, seasonality, shape); confidence and a sentence for every
   polygon; *unknown* when evidence is weak. 2022–2025: degradation 52 %, harvest 19 %, unknown 19 %, fire 5 %,
   urban 5 % of the area; 7/7 detected EFFIS fires called fire. Visual: `cause_map.png` + one example strip.

8. **Alerts and dashboard** — dedup of the same event, priority (size, confidence, cause), candidate vs
   alert, French summary, before / after thumbnail, feedback buttons, GeoJSON / CSV / e-mail (dry run).
   Full run 2022–2025: 2,924 alerts, 244 high priority, 46 min on the CPU; second run 2.6 s (all
   skipped). Visual: `dashboard.jpg`.

9. **How early? (replay of 2024–2025)** — flagged on the **first clear image** after the cut (median 0 days),
   confirmed ~35 days later (1 image a month); **35–70 days before the annual composite method**, ≥ 6 months
   before an annual map; 2025: 2 weeks before OPERA DIST. Table of the threshold trade-off (0.25 / 0.15 / 0.10).

10. **Limits and errors** — early mode finds 38–54 % of the patches (small NDVI drops; no image after
    September in the archive); no cause labels yet (2 of 12 examples wrong, both harvests); Hansen labels are
    annual and 30 m; RF tested on new places, not on a new year.

11. **Next steps** — label 100 polygons (tool ready) → train the cause model; use every clear image;
    FIRMS active fires; weekly `schtasks` run; PostGIS if several forests. Thank you / questions.
