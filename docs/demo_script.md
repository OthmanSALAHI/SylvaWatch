# Demo script (5–7 minutes)

*Before the demo: open a terminal in the project folder, `conda activate .\.conda\deforest`, and run
`python dashboard/app.py` once to check it starts (http://localhost:8501). Close everything else.
Everything runs on the laptop CPU; nothing needs the internet except the map tiles.*

| Time | Show | Say |
|---|---|---|
| 0:00–0:40 | Title slide / README | "Maamora is the largest cork-oak forest in Morocco, next to Rabat, Salé and Kénitra. It is cut for eucalyptus and pine plantations, cleared for farms and houses, and burns in summer. Annual maps like Hansen arrive months after the year ends. Goal: detect the loss **as soon as a clear Sentinel-2 image shows it**, say **why** it probably happened, and send a **geolocated alert**." |
| 0:40–1:30 | `docs/architecture.md` (Mermaid diagram) | "Four agents that never call each other — they read and write shared files: the **collector** downloads Sentinel-2 L2A from Copernicus, crops it to the forest; the **detector** compares each new image and each season with the same season of earlier years; the **cause classifier** explains each polygon with rules; the **alerter** stores alerts in one SQLite file, makes thumbnails, exports and e-mails. A deterministic runner chains them; an optional LLM supervisor only reads." |
| 1:30–2:30 | Terminal: `python -m orchestrator.pipeline --incremental --no-collect` (second run) | "The runner keeps a signature of the images behind every product. I ran it on five years once; running it again does nothing — every step is *skipped, up to date*. A new image would only redo what it changes." Then open the last `data/logs/run_report_*.md`: steps, times, numbers. |
| 2:30–4:00 | Dashboard http://localhost:8501 | Filter **priority = high**. Click a red (fire) polygon: "What, where, when, likely cause **with the reason in plain words**, confidence, before / after thumbnail." Click a harvest: "dense canopy before, regrowth one year later — eucalyptus coppice." Press **False alarm** on one: "the feedback is stored with its history; these labels will train the cause model." Show the statistics bars (by month, by cause). |
| 4:00–4:30 | `data/alerts/outbox/alerts_*.html` in the browser | "The e-mail lists the 25 most recent high-priority alerts and counts the rest. It is a dry run: a real e-mail needs an SMTP app password in `.env` and an explicit `--send`." |
| 4:30–5:45 | `docs/final_results.md` § 1–2 | "Detector: a random forest on 26 per-pixel features reaches F1 0.68 on blocks never used for training or tuning, against 0.36 for the z-score baseline and 0.18 for the classic dNDVI rule. **Delay:** replaying 2024 and 2025 image by image, a cut is flagged on the **first clear image** after it (median 0 days), confirmed on the next, **35–70 days before the annual composite method** and at least half a year before an annual map. In 2025 it is 2 weeks ahead of NASA OPERA DIST, which uses many more images." |
| 5:45–6:30 | `docs/final_results.md` § 3 | "Honest limits: early mode finds 38–54 % of the loss patches — cuts in open woodland change NDVI very little, and my archive has one image a month and none after September. The causes have no labels yet; two of my twelve example images are wrong, both harvests." |
| 6:30–7:00 | Slide "Next steps" | "Label 100 polygons with the labelling tool, use every clear image, add FIRMS fire points, and schedule the weekly run with `schtasks` — the command is in the docs." |

## Backup if something fails

- Dashboard does not start (port in use): `python dashboard/app.py --port 8502`.
- No internet (no map tiles): the alerts and the Sentinel-2 overlay still show; use the thumbnails.
- Show the pre-made figures instead: `docs/figures/cause_map.png`, `cause_examples_*.png`,
  `compare_pr_spring.png`.
