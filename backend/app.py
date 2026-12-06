"""
FastAPI backend for the Wildlife Poaching realtime Alert System.

  - WebSocket  /ws/alerts           -> live alert stream
  - POST /api/detect                -> upload image, video, or audio; one combined alert
  - GET  /api/corridor              -> satellite corridors + hotspots (separate feature)
  - POST /api/corridor/locate       -> is this lat/lon on a corridor? (not a detection alert)
  - GET  /api/alerts                -> alert history (optional ?risk=&limit=)
  - GET  /api/stats                 -> counts by risk level
  - POST /api/alerts/{id}/ack       -> acknowledge an alert
  - GET  /api/status                -> system status (mode, connected clients)
  - GET  /                          -> the frontend dashboard

Run:  python -m uvicorn backend.app:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Make sibling modules (alert_engine, detector) importable whether the
# server is launched from the project root (`python -m uvicorn backend.app:app`)
# or from inside the backend folder (`python -m uvicorn app:app`).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from alert_engine import AlertStore, RISK_META, RISK_LEVELS
from corridor_service import corridor_payload, locate as corridor_locate
from detector import build_detector
from wildlife_detect import analyze_upload

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("alerts")

# ---- config (override via env vars if needed) ----
import os
MODE = os.environ.get("ALERT_MODE", "simulation")          # simulation | inference
SOURCE_DIR = Path(os.environ.get("ALERT_SOURCE_DIR", "../sample_images"))
INTERVAL_SEC = float(os.environ.get("ALERT_INTERVAL", "4"))  # seconds between frames

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

# ---- shared state ----
store = AlertStore(max_history=500)


class ConnectionManager:
    """Track connected WebSocket clients and broadcast alerts to all of them."""

    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)
        log.info("Client connected (%d total)", len(self.active))

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)
        log.info("Client disconnected (%d total)", len(self.active))

    async def broadcast(self, payload: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()
detector_fn = None
detector_desc = ""
detect_task: asyncio.Task | None = None


# ---- the continuous detection loop ----
async def detection_loop():
    log.info("Detection loop started: %s (every %.1fs)", detector_desc, INTERVAL_SEC)
    while True:
        try:
            # Real YOLO inference is blocking -> run it in a worker thread
            # so the async event loop (and WebSockets) stay responsive.
            if MODE == "simulation":
                alert = detector_fn(store)
            else:
                alert = await asyncio.to_thread(detector_fn, store)

            if alert is not None:
                store.add(alert)
                await manager.broadcast({"type": "alert", "data": alert.to_dict()})
                log.info("Alert %s [%s] %s", alert.id, alert.risk, alert.title)
        except Exception as e:
            log.exception("Detection loop error: %s", e)

        await asyncio.sleep(INTERVAL_SEC)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector_fn, detector_desc, detect_task
    try:
        src = SOURCE_DIR if SOURCE_DIR.exists() else None
        detector_fn, detector_desc = build_detector(MODE, src)
    except Exception as e:
        log.warning("Falling back to simulation mode: %s", e)
        detector_fn, detector_desc = build_detector("simulation", None)

    detect_task = asyncio.create_task(detection_loop())
    log.info("Backend ready. Open http://localhost:8000")
    yield
    detect_task.cancel()
    try:
        await detect_task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="Wildlife Poaching Alert System", lifespan=lifespan)

# /static  -> frontend HTML, CSS, JS
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# /img     -> project images (im1.png, alert.png, poaching.png, ranger.png)
IMG_DIR = BACKEND_DIR.parent / "img"
if IMG_DIR.exists():
    app.mount("/img", StaticFiles(directory=IMG_DIR), name="img")


@app.get("/")
async def index():
    # Serve the dashboard HTML directly.
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, media_type="text/html")
    return JSONResponse({"detail": "frontend not found"}, status_code=404)


@app.get("/api/status")
async def status():
    return {
        "mode": MODE,
        "detector": detector_desc,
        "interval_sec": INTERVAL_SEC,
        "connected_clients": len(manager.active),
        "risk_levels": {r: RISK_META[r] for r in RISK_LEVELS},
    }


@app.get("/api/stats")
async def stats():
    return store.stats()


@app.get("/api/alerts")
async def list_alerts(risk: str | None = None, limit: int = 100):
    if risk is not None and risk not in RISK_LEVELS:
        return JSONResponse({"detail": f"risk must be one of {RISK_LEVELS}"},
                            status_code=400)
    return [a.to_dict() for a in store.all(risk=risk, limit=limit)]


ZONES = [
    "Sector A North Boundary",
    "Sector B East Trail",
    "Sector C Waterhole",
    "Sector D South Boundary",
    "Sector E Ranger Post",
]
MAX_UPLOAD = 80 * 1024 * 1024


@app.post("/api/detect")
async def detect_upload(
    file: UploadFile = File(...),
    zone: str = Form("Sector A North Boundary"),
):
    """Image, video, or audio -> one wildlife-detection alert.

    Video is split into frames and those frames are checked together with
    the soundtrack. Satellite corridors are not applied here.
    """
    if zone not in ZONES:
        zone = ZONES[0]
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="File is larger than 80 MB.")
    name = Path(file.filename or "upload.bin").name
    suffix = Path(name).suffix.lower() or ".bin"
    tmp_dir = BACKEND_DIR / "tmp_uploads"
    tmp_dir.mkdir(exist_ok=True)
    dest = tmp_dir / f"upload_{os.getpid()}_{id(raw)}{suffix}"
    try:
        dest.write_bytes(raw)
        alert, analysis = await asyncio.to_thread(analyze_upload, dest, zone, store, name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    finally:
        dest.unlink(missing_ok=True)
    store.add(alert)
    await manager.broadcast({"type": "alert", "data": alert.to_dict()})
    return {"alert": alert.to_dict(), "analysis": analysis}


@app.get("/api/corridor")
async def corridor():
    """Satellite movement corridors and conflict hotspots. Not a detection."""
    return corridor_payload()


@app.post("/api/corridor/locate")
async def corridor_check(body: dict):
    """Look up a coordinate on the corridor map. Does not create an alert."""
    try:
        lat = float(body.get("lat"))
        lon = float(body.get("lon"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Send JSON with numeric lat and lon.")
    try:
        return corridor_locate(lat, lon)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/alerts/{alert_id}/ack")
async def acknowledge(alert_id: str):
    ok = store.acknowledge(alert_id)
    if ok:
        await manager.broadcast({"type": "ack", "data": {"id": alert_id}})
    return {"acknowledged": ok, "id": alert_id}


@app.websocket("/ws/alerts")
async def ws_alerts(ws: WebSocket):
    await manager.connect(ws)
    # Send recent history on connect so the dashboard isn't empty on load.
    try:
        recent = [a.to_dict() for a in store.all(limit=25)]
        await ws.send_text(json.dumps({"type": "history", "data": recent}))
        while True:
            # Keep the socket open; we don't expect client messages except pings.
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception:
        manager.disconnect(ws)
