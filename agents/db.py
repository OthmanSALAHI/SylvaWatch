"""Alert database (Phase 7): one SQLite file, behind a small interface so PostGIS could replace it later.

Why SQLite: a single file (``data/alerts/alerts.sqlite``), part of Python (``sqlite3``), nothing to
install on Windows. Geometries are stored as WKT in EPSG:4326 with their bounding box (for a fast
spatial pre-filter); exact geometry tests are done with shapely. ``export_gpkg`` writes a GeoPackage
for GIS software. To move to PostGIS, implement the same ``AlertStore`` methods with psycopg and a
``geometry(MultiPolygon, 4326)`` column.

Table ``alerts`` (one row per alert) and table ``alert_history`` (every status change / feedback, audit).

Status life cycle (``TRANSITIONS``)::

    new ──> confirmed ──> sent ──> resolved
     │          │          │
     └──────────┴──────────┴──> false_alarm ──> new (re-opened)
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from agents.common import get_logger

log = get_logger("db")

STATUSES = ("new", "confirmed", "sent", "false_alarm", "resolved")
TRANSITIONS = {
    "new": {"confirmed", "sent", "false_alarm"},
    "confirmed": {"sent", "false_alarm", "resolved"},
    "sent": {"confirmed", "false_alarm", "resolved"},
    "false_alarm": {"new"},
    "resolved": set(),
}

COLUMNS = {
    "alert_id": "TEXT PRIMARY KEY",
    "detection_ids": "TEXT",            # comma-separated detection ids (detections.gpkg)
    "geometry_wkt": "TEXT",             # EPSG:4326
    "minx": "REAL", "miny": "REAL", "maxx": "REAL", "maxy": "REAL",
    "lon": "REAL", "lat": "REAL",
    "area_ha": "REAL",
    "year": "INTEGER",
    "method": "TEXT",
    "first_detected_date": "TEXT",
    "confirmed_date": "TEXT",
    "event_start": "TEXT",              # earliest possible date of the change
    "cause": "TEXT",
    "cause_confidence": "REAL",
    "cause_reason": "TEXT",
    "detection_confidence": "REAL",
    "detection_reason": "TEXT",
    "priority": "TEXT",
    "priority_reason": "TEXT",
    "level": "TEXT",                    # alert (sent) | candidate (dashboard only)
    "province": "TEXT",
    "region": "TEXT",
    "status": "TEXT",
    "created_at": "TEXT",
    "updated_at": "TEXT",
    "sent_at": "TEXT",
    "user_feedback": "TEXT",            # real | false_alarm
    "feedback_note": "TEXT",
    "feedback_date": "TEXT",
    "summary_fr": "TEXT",               # short French summary (supervisor agent, Phase 8)
    "thumb": "TEXT",                    # relative path of the before/after thumbnail
}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class InvalidTransition(ValueError):
    pass


class AlertStore:
    """SQLite implementation of the alert store."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            cols = ", ".join(f"{k} {v}" for k, v in COLUMNS.items())
            c.execute(f"CREATE TABLE IF NOT EXISTS alerts ({cols})")
            have = {r[1] for r in c.execute("PRAGMA table_info(alerts)")}
            for k, v in COLUMNS.items():                     # simple forward migration
                if k not in have:
                    c.execute(f"ALTER TABLE alerts ADD COLUMN {k} {v.replace('PRIMARY KEY', '')}")
            c.execute("CREATE TABLE IF NOT EXISTS alert_history (alert_id TEXT, at TEXT, event TEXT, "
                      "old_status TEXT, new_status TEXT, note TEXT)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_alerts_bbox ON alerts (minx, maxx, miny, maxy)")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ------------------------------------------------------------------ read
    def get(self, alert_id: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(r) if r else None

    def query(self, start: str | None = None, end: str | None = None, causes=None, priorities=None,
              statuses=None, levels=None) -> list[dict]:
        """Alerts filtered by first_detected_date range and by cause / priority / status / level lists."""
        sql, args = "SELECT * FROM alerts WHERE 1=1", []
        if start:
            sql += " AND first_detected_date >= ?"
            args.append(start)
        if end:
            sql += " AND first_detected_date <= ?"
            args.append(end)
        for col, vals in (("cause", causes), ("priority", priorities), ("status", statuses), ("level", levels)):
            if vals:
                sql += f" AND {col} IN ({','.join('?' * len(vals))})"
                args += list(vals)
        sql += " ORDER BY first_detected_date DESC, alert_id"
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, args)]

    def candidates_near(self, bounds: tuple[float, float, float, float], buffer_deg: float = 0.0) -> list[dict]:
        """Alerts whose bounding box intersects ``bounds`` (minx, miny, maxx, maxy) + buffer."""
        minx, miny, maxx, maxy = bounds
        with self.conn() as c:
            rows = c.execute("SELECT * FROM alerts WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?",
                             (minx - buffer_deg, maxx + buffer_deg, miny - buffer_deg, maxy + buffer_deg))
            return [dict(r) for r in rows]

    def history(self, alert_id: str) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM alert_history WHERE alert_id = ? ORDER BY at",
                                               (alert_id,))]

    def count(self) -> int:
        with self.conn() as c:
            return c.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]

    # ----------------------------------------------------------------- write
    def upsert(self, rec: dict, event: str = "upsert") -> None:
        """Insert or update an alert (keys = column names; geometry given as shapely ``geometry``)."""
        rec = dict(rec)
        g = rec.pop("geometry", None)
        if g is not None:
            rec["geometry_wkt"] = g.wkt
            rec["minx"], rec["miny"], rec["maxx"], rec["maxy"] = g.bounds
        rec = {k: v for k, v in rec.items() if k in COLUMNS}
        old = self.get(rec["alert_id"])
        ts = now()
        rec["updated_at"] = ts
        with self.conn() as c:
            if old is None:
                rec.setdefault("created_at", ts)
                rec.setdefault("status", "new")
                cols = ",".join(rec)
                c.execute(f"INSERT INTO alerts ({cols}) VALUES ({','.join('?' * len(rec))})", list(rec.values()))
                c.execute("INSERT INTO alert_history VALUES (?,?,?,?,?,?)",
                          (rec["alert_id"], ts, "created", None, rec["status"], ""))
            else:
                rec.pop("created_at", None)
                rec.pop("status", None)                      # status only changes through set_status
                sets = ",".join(f"{k} = ?" for k in rec if k != "alert_id")
                c.execute(f"UPDATE alerts SET {sets} WHERE alert_id = ?",
                          [v for k, v in rec.items() if k != "alert_id"] + [rec["alert_id"]])
                c.execute("INSERT INTO alert_history VALUES (?,?,?,?,?,?)",
                          (rec["alert_id"], ts, event, old["status"], old["status"], ""))

    def set_status(self, alert_id: str, new: str, note: str = "") -> dict:
        """Change the status, enforcing ``TRANSITIONS``; returns the updated alert."""
        if new not in STATUSES:
            raise InvalidTransition(f"unknown status {new!r}")
        a = self.get(alert_id)
        if a is None:
            raise KeyError(alert_id)
        if new == a["status"]:
            return a
        if new not in TRANSITIONS[a["status"]]:
            raise InvalidTransition(f"{alert_id}: {a['status']} -> {new} is not allowed")
        ts = now()
        with self.conn() as c:
            extra = ", sent_at = ?" if new == "sent" else ""
            args = [new, ts] + ([ts] if new == "sent" else []) + [alert_id]
            c.execute(f"UPDATE alerts SET status = ?, updated_at = ?{extra} WHERE alert_id = ?", args)
            c.execute("INSERT INTO alert_history VALUES (?,?,?,?,?,?)", (alert_id, ts, "status", a["status"], new, note))
        return self.get(alert_id)

    def feedback(self, alert_id: str, verdict: str, note: str = "") -> dict:
        """User feedback from the dashboard: ``real`` (-> confirmed) or ``false_alarm`` (-> false_alarm)."""
        if verdict not in ("real", "false_alarm"):
            raise ValueError("verdict must be 'real' or 'false_alarm'")
        a = self.get(alert_id)
        if a is None:
            raise KeyError(alert_id)
        ts = now()
        with self.conn() as c:
            c.execute("UPDATE alerts SET user_feedback = ?, feedback_note = ?, feedback_date = ?, updated_at = ? "
                      "WHERE alert_id = ?", (verdict, note, ts, ts, alert_id))
            c.execute("INSERT INTO alert_history VALUES (?,?,?,?,?,?)",
                      (alert_id, ts, f"feedback:{verdict}", a["status"], a["status"], note))
        target = "confirmed" if verdict == "real" else "false_alarm"
        cur = self.get(alert_id)["status"]
        if target != cur and target in TRANSITIONS[cur]:
            self.set_status(alert_id, target, f"user feedback: {verdict}")
        return self.get(alert_id)

    def set_field(self, alert_id: str, **fields) -> None:
        fields = {k: v for k, v in fields.items() if k in COLUMNS and k not in ("alert_id", "status")}
        if not fields:
            return
        fields["updated_at"] = now()
        with self.conn() as c:
            c.execute(f"UPDATE alerts SET {','.join(f'{k} = ?' for k in fields)} WHERE alert_id = ?",
                      list(fields.values()) + [alert_id])

    # ---------------------------------------------------------------- export
    def to_geodataframe(self, rows: list[dict] | None = None):
        import geopandas as gpd
        from shapely import wkt

        rows = self.query() if rows is None else rows
        if not rows:
            return gpd.GeoDataFrame({c: [] for c in COLUMNS if c != "geometry_wkt"}, geometry=[], crs="EPSG:4326")
        geoms = [wkt.loads(r["geometry_wkt"]) for r in rows]
        data = [{k: v for k, v in r.items() if k not in ("geometry_wkt", "minx", "miny", "maxx", "maxy")} for r in rows]
        return gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:4326")

    def export_gpkg(self, path: str | Path) -> Path:
        self.to_geodataframe().to_file(path, layer="alerts", driver="GPKG")
        return Path(path)

    def stats(self) -> dict:
        with self.conn() as c:
            by_month = [dict(r) for r in c.execute(
                "SELECT substr(first_detected_date, 1, 7) AS month, COUNT(*) AS n, ROUND(SUM(area_ha), 1) AS area_ha "
                "FROM alerts GROUP BY month ORDER BY month")]
            by_cause = [dict(r) for r in c.execute(
                "SELECT cause, COUNT(*) AS n, ROUND(SUM(area_ha), 1) AS area_ha FROM alerts GROUP BY cause "
                "ORDER BY area_ha DESC")]
            by_status = [dict(r) for r in c.execute("SELECT status, COUNT(*) AS n FROM alerts GROUP BY status")]
            fb = [dict(r) for r in c.execute("SELECT user_feedback, COUNT(*) AS n FROM alerts "
                                             "WHERE user_feedback IS NOT NULL GROUP BY user_feedback")]
        return {"by_month": by_month, "by_cause": by_cause, "by_status": by_status, "feedback": fb}


def open_store(cfg: dict) -> AlertStore:
    """The configured alert store (``alerts.db``)."""
    from agents.common import project_path

    return AlertStore(project_path(cfg["alerts"]["db"]))


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
