"""Deterministic pipeline (Phase 8): collect -> composites -> early mode -> detect -> classify -> alert.

A plain Python runner (no Prefect install): each step has retries with back-off, its time is
measured, everything is logged to ``data/logs/pipeline_<stamp>.log`` and the state of the
work is kept in ``data/state.json``.

Idempotent: every derived product has a **signature** (the image dates and settings it was
built from). A step whose signature did not change since its last successful run is skipped,
so running the pipeline twice in a row does nothing the second time.

    python -m orchestrator.pipeline --backfill --year 2024        # one year (N-1 and N seasons)
    python -m orchestrator.pipeline --incremental                  # new images since the last run
    python -m orchestrator.pipeline --incremental --no-collect     # reprocess what is on disk
    python -m orchestrator.pipeline --incremental --agent          # + supervisor (LLM, optional)

The supervisor (``orchestrator/supervisor.py``) only *reads* results: it can decide to wait
for a clearer image before re-running detection, write French summaries of high-priority
alerts and a run report. It never changes detections, causes or priorities.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agents.common import get_logger, load_config, project_path

log = get_logger("pipeline")


# --------------------------------------------------------------------------
# State (data/state.json)
# --------------------------------------------------------------------------
def signature(*parts: Any) -> str:
    """Short stable hash of JSON-serialisable inputs."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"products": {}, "runs": []}


def save_state(state: dict, path: Path) -> None:
    """Atomic write (a crash never leaves a half-written state file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def is_fresh(state: dict, key: str, sig: str) -> bool:
    p = state["products"].get(key)
    return bool(p) and p.get("signature") == sig and p.get("status") == "ok"


def mark(state: dict, key: str, sig: str, **info) -> None:
    state["products"][key] = {"signature": sig, "status": "ok", "at": now(), **info}


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------
# Step runner (retries + timing)
# --------------------------------------------------------------------------
@dataclass
class StepResult:
    name: str
    status: str = "ok"            # ok | skipped | failed
    seconds: float = 0.0
    attempts: int = 0
    detail: Any = None
    error: str = ""


@dataclass
class Run:
    mode: str
    started: str = field(default_factory=now)
    steps: list[StepResult] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    status: str = "running"

    def as_dict(self) -> dict:
        return {"mode": self.mode, "started": self.started, "finished": now(), "status": self.status,
                "decisions": self.decisions,
                "steps": [{"name": s.name, "status": s.status, "seconds": round(s.seconds, 2),
                           "attempts": s.attempts, "detail": s.detail, "error": s.error} for s in self.steps]}


def run_step(run: Run, name: str, fn: Callable[[], Any], retries: int = 2, delay_s: float = 5.0,
             sleep: Callable[[float], None] = time.sleep) -> StepResult:
    """Run ``fn`` with ``retries`` extra attempts (delay doubles each time). Never raises."""
    res = StepResult(name)
    t0 = time.perf_counter()
    for attempt in range(1, retries + 2):
        res.attempts = attempt
        try:
            res.detail = fn()
            res.status = "ok"
            res.error = ""
            break
        except Exception as e:  # noqa: BLE001 - a failing step must not stop the logging
            res.status, res.error = "failed", f"{type(e).__name__}: {e}"
            log.warning("%s: attempt %d failed (%s)", name, attempt, res.error)
            if attempt <= retries:
                sleep(delay_s * 2 ** (attempt - 1))
    res.seconds = time.perf_counter() - t0
    log.info("step %-28s %-7s %6.1f s  %s", name, res.status, res.seconds,
             "" if res.detail is None else str(res.detail)[:120])
    run.steps.append(res)
    return res


def skipped(run: Run, name: str, why: str) -> None:
    run.steps.append(StepResult(name, "skipped", detail=why))
    log.info("step %-28s skipped  (%s)", name, why)


# --------------------------------------------------------------------------
# Inputs of each product
# --------------------------------------------------------------------------
def season_dates(cfg: dict, year: int, window: str) -> list[str]:
    """Dates of usable images of ``year`` inside the seasonal window (from data/index.csv)."""
    from agents.collector import load_index

    idx = load_index(project_path(cfg["storage"]["index"]))
    if idx.empty:
        return []
    a, b = cfg["composites"]["windows"][window]
    lo, hi = f"{year}-{a}", f"{year}-{b}"
    ok = idx[(idx["status"] == "ok") & (idx["date"] >= lo) & (idx["date"] <= hi)]
    return sorted(ok["date"].astype(str))


def composite_dates(path: Path) -> list[str] | None:
    """Image dates stored in a composite's tags (None if the file does not exist)."""
    if not path.exists():
        return None
    import rasterio

    with rasterio.open(path) as s:
        d = s.tags().get("dates", "")
    return sorted(x for x in d.split(",") if x)


def detection_settings(cfg: dict, method: str) -> dict:
    d = cfg["detection"]
    return {"method": method, "params": d.get(method), "min_area_ha": d["min_area_ha"],
            "opening": d["opening_radius_px"], "new_drop_min": d.get("new_drop_min")}


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class Pipeline:
    """Runs the agents in order; each step reads what the previous one wrote."""

    def __init__(self, cfg: dict | None = None, agent: bool = False, collect: bool = True,
                 thumbs: bool = True, retries: int | None = None, sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg or load_config()
        oc = self.cfg.get("orchestrator", {})
        self.state_path = project_path(oc.get("state", "data/state.json"))
        self.logs_dir = project_path(oc.get("logs_dir", "data/logs"))
        self.retries = oc.get("retries", 2) if retries is None else retries
        self.delay = oc.get("retry_delay_s", 5)
        self.method = self.cfg["cause"]["detector_method"]
        self.windows = oc.get("windows") or [self.cfg["composites"]["default_window"]]
        self.agent, self.collect, self.thumbs, self.sleep = agent, collect, thumbs, sleep
        self.state = load_state(self.state_path)
        self._early_done: dict[int, str | None] = {}

    # ---- helpers ----
    def step(self, run: Run, name: str, fn: Callable[[], Any]) -> StepResult:
        return run_step(run, name, fn, self.retries, self.delay, self.sleep)

    def _file_handler(self) -> logging.Handler:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(self.logs_dir / f"pipeline_{dt.datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        return h

    # ---- steps ----
    def collect_period(self, run: Run, start: str, end: str) -> list[str]:
        """Collect new images (returns the new dates). Skipped with --no-collect."""
        if not self.collect:
            skipped(run, "collect", "--no-collect")
            return []
        from agents.collector import collect

        oc = self.cfg.get("orchestrator", {})
        r = self.step(run, f"collect {start}..{end}",
                      lambda: collect(start, end, per_month=oc.get("per_month", 1)))
        if r.status != "ok" or r.detail is None:
            return []
        df = r.detail
        new = sorted(df.loc[df["status"] == "ok", "date"].astype(str)) if len(df) else []
        r.detail = {"new_dates": new, "rows": len(df)}
        return new

    def composites(self, run: Run, year: int, window: str) -> str | None:
        """(Re)build the composite of (year, window) if its image dates changed; returns its signature."""
        from agents import detector as D

        dates = season_dates(self.cfg, year, window)
        key = f"composite/{year}/{window}"
        if not dates:
            skipped(run, key, "no image")
            return None
        sig = signature(dates, self.cfg["composites"].get("min_obs"))
        path = D.composite_path(self.cfg, year, window)
        if is_fresh(self.state, key, sig) and path.exists():
            skipped(run, key, "up to date")
            return sig
        if key not in self.state.get("products", {}) and composite_dates(path) == sorted(dates):
            mark(self.state, key, sig, dates=dates, adopted=True)      # built before the first run: same images
            skipped(run, key, "existing file, same images")
            return sig
        r = self.step(run, key, lambda: str(D.build_composite(year, window, cfg=self.cfg)))
        if r.status != "ok":
            return None
        mark(self.state, key, sig, dates=dates)
        return sig

    def detect(self, run: Run, year: int, window: str, sig_prev: str, sig_cur: str) -> str | None:
        from agents import detector as D

        key = f"detect/{year}/{window}/{self.method}"
        sig = signature(sig_prev, sig_cur, detection_settings(self.cfg, self.method))
        if is_fresh(self.state, key, sig):
            skipped(run, key, "up to date")
            return sig

        def go():
            gdf = D.detect(year, self.method, window, cfg=self.cfg)
            return {"polygons": len(gdf), "area_ha": round(float(gdf["area_ha"].sum()), 1) if len(gdf) else 0.0}

        r = self.step(run, key, go)
        if r.status != "ok":
            return None
        mark(self.state, key, sig, **r.detail)
        return sig

    def classify(self, run: Run, year: int, window: str, sig_det: str) -> str | None:
        from agents.classifier import classify

        key = f"classify/{year}/{window}/{self.method}"
        sig = signature(sig_det, self.cfg["cause"])
        if is_fresh(self.state, key, sig):
            skipped(run, key, "up to date")
            return sig

        def go():
            # features are rebuilt: a new detection run may renumber the polygons
            df = classify(year, "rules", window, self.method, cfg=self.cfg, rebuild_features=True)
            return {"polygons": len(df), "causes": df["cause"].value_counts().to_dict() if len(df) else {}}

        r = self.step(run, key, go)
        if r.status != "ok":
            return None
        mark(self.state, key, sig, **r.detail)
        return sig

    def alerts(self, run: Run, year: int, window: str, sig_cls: str) -> bool:
        from agents.alerter import build_alerts

        key = f"alerts/{year}/{window}/{self.method}"
        sig = signature(sig_cls, self.cfg["alerts"])
        if is_fresh(self.state, key, sig):
            skipped(run, key, "up to date")
            return False
        r = self.step(run, key, lambda: build_alerts(year, self.method, window, cfg=self.cfg, thumbs=self.thumbs))
        if r.status != "ok":
            return False
        mark(self.state, key, sig, **r.detail)
        return True

    def early(self, run: Run, year: int) -> str | None:
        """Single-image early mode on the images of ``year`` + alerts from its confirmed polygons.

        Re-run only when the images of the year, the early settings or the baseline composites change.
        """
        from agents import detector as D
        from agents.alerter import build_early_alerts

        ec = self.cfg["detection"]["early"]
        wins = self.cfg["composites"]["windows"]
        names = list(wins) if ec["window"] == "all" else [ec["window"]]
        key = f"early/{year}"
        dates = sorted(d for w in names for d in season_dates(self.cfg, year, w))
        base = {f"{y}/{w}": composite_dates(D.composite_path(self.cfg, y, w))
                for w in names for y in self.cfg["composites"]["years"] if y < year}
        if not dates:
            skipped(run, key, "no image")
            return None
        if sum(v is not None for v in base.values()) < ec["min_baseline_years"]:
            skipped(run, key, "no baseline composite yet")
            return None
        sig = signature(dates, ec, base, self.cfg["alerts"])
        if is_fresh(self.state, key, sig):
            skipped(run, key, "up to date")
            return sig
        start = f"{year}-{min(wins[w][0] for w in names)}"
        end = f"{year}-{max(wins[w][1] for w in names)}"

        def go():
            gdf = D.early_detect(start, end, cfg=self.cfg)
            res = build_early_alerts(year, cfg=self.cfg, thumbs=self.thumbs)
            return {"polygons": len(gdf), "confirmed": int((gdf["status"] == "confirmed").sum()) if len(gdf) else 0,
                    "alerts_created": res["created"], "alerts_merged": res["updated"]}

        r = self.step(run, key, go)
        if r.status != "ok":
            return None
        mark(self.state, key, sig, **r.detail)
        return sig

    def year_chain(self, run: Run, year: int, window: str) -> bool:
        """composites N-1 and N -> early mode of N (once per year) -> detect -> classify -> alerts for one
        (year, window). The early alerts come first so the annual detections merge into them. True if alerts
        changed."""
        s_prev = self.composites(run, year - 1, window)
        s_cur = self.composites(run, year, window)
        if year not in self._early_done:
            self._early_done[year] = self.early(run, year)
        s_early = self._early_done[year]
        if not (s_prev and s_cur):
            skipped(run, f"detect/{year}/{window}/{self.method}", "needs the composites of N-1 and N")
            return False
        s_det = self.detect(run, year, window, s_prev, s_cur)
        s_cls = s_det and self.classify(run, year, window, s_det)
        return bool(s_cls) and self.alerts(run, year, window, signature(s_cls, s_early))

    @staticmethod
    def _early_changed(run: Run) -> bool:
        return any(s.name.startswith("early/") and s.status == "ok" for s in run.steps)

    def notify(self, run: Run) -> None:
        """Export GeoJSON/CSV and write the e-mail to the outbox (dry run; real sending is manual)."""
        from agents.alerter import export, notify

        self.step(run, "export + outbox", lambda: {"files": [str(p.name) for p in export(self.cfg)],
                                                    "outbox": str(getattr(notify(self.cfg, send=False), "name", None))})

    # ---- modes ----
    def backfill(self, year: int) -> Run:
        """Collect (optional) and process one year: same season of N-1 and N."""
        run = Run(f"backfill {year}")
        with_handler = self._file_handler()
        logging.getLogger().addHandler(with_handler)
        try:
            for window in self.windows:
                a, b = self.cfg["composites"]["windows"][window]
                for y in (year - 1, year):
                    self.collect_period(run, f"{y}-{a}", f"{y}-{b}")
            changed = [self.year_chain(run, year, w) for w in self.windows]
            if any(changed) or self._early_changed(run):
                self.notify(run)
            self.supervise(run, [])
            return self.finish(run)
        finally:
            logging.getLogger().removeHandler(with_handler)
            with_handler.close()

    def incremental(self, today: dt.date | None = None) -> Run:
        """Collect images newer than the last one, then bring every configured year up to date."""
        run = Run("incremental")
        h = self._file_handler()
        logging.getLogger().addHandler(h)
        try:
            today = today or dt.date.today()
            last = self.state.get("last_image_date") or self._last_indexed()
            start = (dt.date.fromisoformat(last) + dt.timedelta(days=1)).isoformat() if last \
                else f"{min(self.cfg['composites']['years'])}-01-01"
            new = self.collect_period(run, start, today.isoformat()) if start <= today.isoformat() else []
            if self.agent or new:
                proceed = self.decide_images(run, new)
                if not proceed:
                    skipped(run, "detection", "supervisor: waiting for a clearer image")
                    return self.finish(run)
            years = sorted(self.cfg["composites"]["years"])
            changed = [self.year_chain(run, y, w) for y in years[1:] for w in self.windows]
            if any(changed) or self._early_changed(run):
                self.notify(run)
            self.supervise(run, new)
            return self.finish(run)
        finally:
            logging.getLogger().removeHandler(h)
            h.close()

    def _last_indexed(self) -> str | None:
        from agents.collector import load_index

        idx = load_index(project_path(self.cfg["storage"]["index"]))
        ok = idx[idx["status"] == "ok"] if len(idx) else idx
        return str(ok["date"].max()) if len(ok) else None

    # ---- supervisor hooks (read-only) ----
    def decide_images(self, run: Run, new_dates: list[str]) -> bool:
        """Should detection run now? Rules (and the LLM with --agent) look at how clear the new images are."""
        from orchestrator import supervisor as S

        decisions = S.decide_images(self.cfg, new_dates, use_llm=self.agent)
        run.decisions.extend(decisions)
        S.log_decisions(self.cfg, decisions)
        return not decisions or any(d["decision"] == "use" for d in decisions)

    def supervise(self, run: Run, new_dates: list[str]) -> None:
        if not self.agent:
            return
        from orchestrator import supervisor as S

        self.step(run, "supervisor summaries", lambda: S.summarise_alerts(self.cfg))

    def finish(self, run: Run) -> Run:
        failed = [s for s in run.steps if s.status == "failed"]
        run.status = "failed" if failed else "ok"
        last = self._last_indexed()
        if last:
            self.state["last_image_date"] = last
        self.state["runs"] = (self.state.get("runs", []) + [run.as_dict()])[-30:]
        self.state["updated_at"] = now()
        save_state(self.state, self.state_path)
        from orchestrator import supervisor as S

        try:                                                   # tables always; LLM summary only with --agent
            S.run_report(self.cfg, run.as_dict(), use_llm=self.agent)
        except Exception as e:  # noqa: BLE001 - a report must never fail the run
            log.warning("run report: %s", e)
        total = sum(s.seconds for s in run.steps)
        log.info("run %s: %s, %d steps (%d skipped, %d failed), %.1f s", run.mode, run.status, len(run.steps),
                 sum(s.status == "skipped" for s in run.steps), len(failed), total)
        return run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Deforestation pipeline: collect -> detect -> classify -> alert")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--backfill", action="store_true", help="process one year (with --year)")
    g.add_argument("--incremental", action="store_true", help="new images since the last run")
    p.add_argument("--year", type=int, help="year N for --backfill")
    p.add_argument("--no-collect", action="store_true", help="do not download, use the images on disk")
    p.add_argument("--no-thumbs", action="store_true", help="no alert thumbnails (faster)")
    p.add_argument("--agent", action="store_true", help="supervisor: image decisions, French summaries, report")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    if a.backfill and not a.year:
        p.error("--backfill needs --year")
    pipe = Pipeline(load_config(a.config), agent=a.agent, collect=not a.no_collect, thumbs=not a.no_thumbs)
    run = pipe.backfill(a.year) if a.backfill else pipe.incremental()
    raise SystemExit(0 if run.status == "ok" else 1)


if __name__ == "__main__":
    main()
