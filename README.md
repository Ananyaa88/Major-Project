# 🐾 Wildlife Poaching Alert System

A real-time alert dashboard for anti-poaching patrols. A **YOLOv8** model detects poachers, humans and wildlife in camera feeds, and each detection is streamed over **WebSockets** to a live web dashboard as a **High / Medium / Low** risk alert.

**Built with:** Python · FastAPI · WebSockets · Ultralytics YOLOv8 · HTML / CSS / JavaScript

---

## How it works

```
model.py  (trains YOLOv8 on Kaggle)
    │  exports best.pt
    ▼
backend/   FastAPI + WebSocket  ── pushes alerts ──►  frontend/   live dashboard
  ├─ detector.py      real YOLO inference, or simulation
  └─ alert_engine.py  risk categorisation + alert store
```

---

## Quick start (simulation mode)

No trained model is needed. The backend generates realistic alerts so you can demo the dashboard straight away.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi "uvicorn[standard]"
.\run.bat
```

Open **http://localhost:8000**

---

## Real inference mode

Use your own trained model on a folder of images.

```powershell
pip install -r backend\requirements.txt    # includes ultralytics + torch

# 1. Place your trained weights at: backend\weights\best.pt
# 2. Point the server at your images and switch mode
$env:ALERT_SOURCE_DIR = "C:\path\to\images"
$env:ALERT_MODE = "inference"
.\run.bat
```

> If no `.pt` weights are found, the server falls back to simulation mode automatically.

---

## Risk levels

| Risk | Trigger |
|------|---------|
| 🔴 **High** | Poacher or weapon detected, or a human near a boundary or gate |
| 🟠 **Medium** | Unarmed human activity inside a monitored zone |
| 🟢 **Low** | Normal wildlife movement, or distant / low-confidence detections |

Thresholds and class names can be changed in `backend/alert_engine.py`.

---

## Project layout

```
Major-Project/
├── model.py              # YOLOv8 training script (run on Kaggle)
├── run.bat               # Windows launcher
├── backend/
│   ├── app.py            # FastAPI server: WebSocket, REST, serves the frontend
│   ├── detector.py       # YOLO inference + simulation fallback
│   ├── alert_engine.py   # High / Medium / Low classification + alert store
│   ├── requirements.txt
│   └── weights/          # put best.pt here
└── frontend/
    ├── index.html        # dashboard
    ├── styles.css
    └── app.js            # WebSocket client, rendering, notifications
```

---

## Configuration

Set these as environment variables.

| Variable | Default | Meaning |
|----------|---------|---------|
| `ALERT_MODE` | `simulation` | `simulation` or `inference` |
| `ALERT_INTERVAL` | `4` | Seconds between processed frames |
| `ALERT_SOURCE_DIR` | `../sample_images` | Image folder used in inference mode |

---

## API

| Method | Path | Description |
|--------|------|-------------|
| `WS` | `/ws/alerts` | Live alert stream plus recent history |
| `GET` | `/api/alerts?risk=&limit=` | Alert history, filterable by risk |
| `GET` | `/api/stats` | Alert counts by risk level |
| `POST` | `/api/alerts/{id}/ack` | Acknowledge an alert |
| `GET` | `/api/status` | Current mode and connected clients |