"""Alert dashboard (Phase 7) — a small local web app, standard library only (no Streamlit install).

    python dashboard/app.py            # then open http://localhost:8501

- Map of the AOI (OpenStreetMap basemap + optional Sentinel-2 RGB overlay of the latest composite),
  alerts coloured by cause, outlined / sized by priority, candidates dashed.
- Filters: date range, cause, priority, status, level.
- Click an alert: what / where / when / cause and why / priority, before-after thumbnail, history.
- Feedback buttons "real alert" / "false alarm" saved in the alert database (``user_feedback``,
  later used as labels).
- Statistics: alerts per month, area per cause, status counts, feedback.

The server listens on 127.0.0.1 only. Leaflet 1.9.4 is loaded from the same CDN as folium.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.common import get_logger, load_config, project_path  # noqa: E402
from agents.db import AlertStore, open_store  # noqa: E402

log = get_logger("dashboard")
HERE = Path(__file__).resolve().parent
# Same hue families as the report figures, shifted for the dark map and checked for colour-blind
# separation in this order (adjacent pairs); "unknown" stays a neutral grey on purpose.
CAUSE_COLORS = {"plantation_harvest": "#3d95dc", "fire": "#ef5b4b", "degradation_other": "#22b08c",
                "agriculture": "#c8930f", "urban_infrastructure": "#a368d6", "unknown": "#8691a3"}


def alerts_geojson(store: AlertStore, q: dict) -> dict:
    """GeoJSON FeatureCollection of the filtered alerts."""
    from shapely import wkt
    from shapely.geometry import mapping

    def lst(k):
        v = q.get(k, [""])[0]
        return [x for x in v.split(",") if x] or None

    rows = store.query(start=q.get("start", [None])[0] or None, end=q.get("end", [None])[0] or None,
                       causes=lst("cause"), priorities=lst("priority"), statuses=lst("status"), levels=lst("level"))
    feats = []
    for r in rows:
        g = wkt.loads(r.pop("geometry_wkt"))
        for k in ("minx", "miny", "maxx", "maxy"):
            r.pop(k, None)
        feats.append({"type": "Feature", "geometry": mapping(g), "properties": r})
    return {"type": "FeatureCollection", "features": feats}


def s2_overlay(cfg: dict) -> dict | None:
    """Downsampled RGB PNG of the latest spring composite (+ its lat/lon bounds) for the map."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds

    from agents import detector as D
    from agents.labeling import stretch_rgb

    out = HERE / "static" / "s2_rgb.png"
    meta = HERE / "static" / "s2_rgb.json"
    if out.exists() and meta.exists():
        return json.loads(meta.read_text())
    years = [y for y in sorted(cfg["composites"]["years"], reverse=True)
             if D.composite_path(cfg, y, cfg["composites"]["default_window"]).exists()]
    if not years:
        return None
    p = D.composite_path(cfg, years[0], cfg["composites"]["default_window"])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with rasterio.open(p) as s:
        f = 8
        shape = (s.height // f, s.width // f)
        names = list(s.descriptions)
        rgb = [D.to_float(s.read(names.index(n) + 1, out_shape=shape, resampling=Resampling.average))
               for n in ("B04", "B03", "B02")]
        b = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
    img = stretch_rgb(np.dstack(rgb))
    alpha = np.isfinite(rgb[0]).astype(float)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(out, np.dstack([img, alpha]))
    m = {"url": "/static/s2_rgb.png", "bounds": [[b[1], b[0]], [b[3], b[2]]],
         "label": f"Sentinel-2 {cfg['composites']['default_window']} {years[0]} (approximate overlay)"}
    meta.write_text(json.dumps(m))
    return m


FRAMES = {"state": "idle", "error": None}


def frames_info(cfg: dict) -> dict:
    """Time-lapse frames for the map (list of dates + bounds), or the build state while they are made."""
    from tools.make_frames import frames_dir, is_fresh

    from tools.make_frames import VERSION

    meta = frames_dir(cfg) / "frames.json"
    m = json.loads(meta.read_text()) if meta.exists() else {}
    if FRAMES["state"] != "building" and m.get("version") == VERSION:
        for f in m["frames"]:
            f["url"] = f"/tiles/{f['date']}/{{z}}/{{x}}/{{y}}.webp"
        return {"state": "ready" if is_fresh(cfg) else "outdated", **m}
    return {"state": FRAMES["state"] if FRAMES["state"] != "idle" else "missing", "error": FRAMES["error"], "frames": []}


_EMPTY_TILE: bytes = b""


def empty_tile() -> bytes:
    """Transparent 1x1 PNG returned for tiles outside the imaged zone (no broken-image icons)."""
    global _EMPTY_TILE
    if not _EMPTY_TILE:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGBA", (1, 1)).save(buf, "PNG")
        _EMPTY_TILE = buf.getvalue()
    return _EMPTY_TILE


def build_frames_async(cfg: dict) -> None:
    """(Re)build the time-lapse frames in a thread if they are missing or older than the image index."""
    from tools import make_frames as MF

    if MF.is_fresh(cfg):
        return
    if MF.building(cfg):                                       # e.g. started by hand: just wait for it
        FRAMES["state"] = "building"

        def wait():
            import time

            while MF.building(cfg):
                time.sleep(10)
            FRAMES["state"] = "ready" if MF.is_fresh(cfg) else "failed"

        threading.Thread(target=wait, daemon=True).start()
        return

    def run():
        FRAMES["state"] = "building"
        try:
            MF.build(cfg)
            FRAMES["state"] = "ready"
        except Exception as e:  # noqa: BLE001 - shown in the dashboard, the map still works
            FRAMES.update(state="failed", error=str(e))
            log.warning("time-lapse frames not built: %s", e)

    print("Building the Sentinel-2 time-lapse frames in the background (~3 min the first time)...")
    threading.Thread(target=run, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    store: AlertStore = None
    cfg: dict = None

    def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # the browser cancelled the request (map tiles it no longer needs after a pan, zoom or date change)
            self.close_connection = True

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"), "application/json")

    def _file(self, base: Path, name: str, ctype: str) -> None:
        p = (base / name).resolve()
        if base.resolve() not in p.parents or not p.is_file():       # no path traversal
            return self._send(404, b"not found", "text/plain")
        self._send(200, p.read_bytes(), ctype)

    def log_message(self, fmt, *args):  # noqa: N802 - quieter console
        log.debug(fmt, *args)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            html = (HERE / "index.html").read_text(encoding="utf-8")
            html = html.replace("__CAUSE_COLORS__", json.dumps(CAUSE_COLORS))
            return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/api/alerts":
            return self._json(alerts_geojson(self.store, q))
        if u.path == "/api/history":
            return self._json(self.store.history(q.get("id", [""])[0]))
        if u.path == "/api/overlay":
            return self._json(s2_overlay(self.cfg) or {})
        if u.path == "/api/frames":
            return self._json(frames_info(self.cfg))
        if u.path.startswith("/tiles/"):                       # time-lapse tiles: /tiles/<date>/<z>/<x>/<y>.webp
            from tools.make_frames import frames_dir

            base = frames_dir(self.cfg) / "tiles"
            p = (base / u.path[len("/tiles/"):]).resolve()
            if base.resolve() not in p.parents:                 # no path traversal
                return self._send(404, b"not found", "text/plain")
            if not p.is_file():
                return self._send(200, empty_tile(), "image/png", "max-age=3600")
            return self._send(200, p.read_bytes(), "image/webp", "max-age=86400")
        if u.path.startswith("/thumbs/"):
            name = u.path[len("/thumbs/"):]
            ctype = "image/jpeg" if name.lower().endswith((".jpg", ".jpeg")) else "image/png"
            return self._file(project_path(self.cfg["alerts"]["dir"]) / "thumbs", name, ctype)
        if u.path.startswith("/static/"):
            return self._file(HERE / "static", u.path[len("/static/"):], "image/png")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        # other websites cannot send this header without a CORS check this server never grants (no CSRF)
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._json({"error": "Content-Type must be application/json"}, 415)
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        try:
            if u.path == "/api/feedback":
                return self._json(self.store.feedback(data["alert_id"], data["verdict"], data.get("note", "")))
        except (KeyError, ValueError) as e:
            return self._json({"error": str(e)}, 400)
        self._send(404, b"not found", "text/plain")


class QuietServer(ThreadingHTTPServer):
    """Threaded server that does not print a traceback when the browser drops a connection
    (Leaflet cancels the map tiles it no longer needs after a pan, zoom or date change)."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def make_server(cfg: dict | None = None, store: AlertStore | None = None, port: int | None = None):
    cfg = cfg or load_config()
    Handler.cfg = cfg
    Handler.store = store or open_store(cfg)
    dc = cfg["dashboard"]
    return QuietServer((dc["host"], dc["port"] if port is None else port), Handler)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", help="alert database (default: alerts.db in config.yaml)")
    ap.add_argument("--port", type=int, help="port (default: dashboard.port in config.yaml)")
    a = ap.parse_args(argv)
    srv = make_server(store=AlertStore(project_path(a.db)) if a.db else None, port=a.port)
    host, port = srv.server_address[:2]
    build_frames_async(Handler.cfg)
    print(f"Dashboard on http://localhost:{port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
