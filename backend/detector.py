"""
Detection source.

Two modes:
  1. "simulation"  -> generates realistic fake alerts on a timer.
                     Needs NO ML libraries. Use this to demo the interface.
  2. "inference"   -> loads a YOLOv8 model (best.pt from model.py) and runs
                     real detection on an image folder or webcam.

The heavy imports (ultralytics / cv2) are done lazily so the server starts
even when those packages aren't installed (i.e. simulation-only setups).
"""

from __future__ import annotations

import asyncio
import itertools
import random
from pathlib import Path

from alert_engine import Detection, Alert, AlertStore, make_alert

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


# ---------------------------------------------------------------- simulation

_SIM_CAMERAS = [
    ("Camera 01 North Gate", "Sector A North Boundary"),
    ("Camera 02 East Trail",  "Sector B East Trail"),
    ("Camera 03 Waterhole",   "Sector C Waterhole"),
    ("Camera 04 South Fence", "Sector D South Boundary"),
    ("Camera 05 Ranger Post", "Sector E Ranger Post"),
    ("Drone 01 Aerial",       "Sector A North Boundary"),
]

# class -> relative weight (rarer = poacher/weapon)
_SIM_CLASSES = [
    ("elephant", 5), ("deer", 6), ("tiger", 3), ("boar", 4),
    ("leopard", 2), ("rhino", 1), ("bird", 6),
    ("human", 3), ("poacher", 1), ("weapon", 1),
    ("vehicle", 2),
]


def _weighted_choices(items, k=1):
    classes, weights = zip(*items)
    return random.choices(classes, weights=weights, k=k)


def _rand_bbox() -> list:
    cx, cy = random.uniform(0.15, 0.85), random.uniform(0.15, 0.85)
    w = h = random.uniform(0.08, 0.25)
    return [round(max(0, cx - w / 2), 3), round(max(0, cy - h / 2), 3),
            round(min(1, cx + w / 2), 3), round(min(1, cy + h / 2), 3)]


def generate_simulated_alert(store: AlertStore) -> Alert:
    """Produce one realistic alert. Mostly wildlife, sometimes humans/poachers."""
    source, zone = random.choice(_SIM_CAMERAS)
    # 1-3 detections per frame, biased toward single objects.
    n = random.choices([1, 2, 3], weights=[6, 3, 1])[0]
    classes = _weighted_choices(_SIM_CLASSES, k=n)

    detections = []
    for cls in classes:
        detections.append(Detection(
            class_name=cls,
            confidence=round(random.uniform(0.45, 0.97), 3),
            bbox=_rand_bbox(),
            zone=zone,
            source=source,
        ))
    return make_alert(detections, store)


# ---------------------------------------------------------------- real inference

class YoloDetector:
    """Wraps an Ultralytics YOLOv8 model for real inference."""

    def __init__(self, weights: Path, source_dir: Path | None = None):
        # Lazy import so simulation setups aren't forced to install torch.
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError(
                "ultralytics is not installed. Install the ML deps "
                "(see requirements.txt) or run in simulation mode."
            ) from e
        if not weights.exists():
            raise FileNotFoundError(f"Model weights not found: {weights}")

        self.model = YOLO(str(weights))
        self.source_dir = source_dir
        self._images = self._gather_images(source_dir) if source_dir else []
        self._cycle = itertools.cycle(self._images) if self._images else None
        self._class_names = self.model.names  # {id: name}

    @staticmethod
    def _gather_images(folder: Path) -> list[Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)

    def next_alert(self, store: AlertStore, zone: str = "Sector A North Boundary",
                   source: str = "Camera 01") -> Alert | None:
        """Run inference on the next image and return an alert (or None)."""
        if not self._cycle:
            return None
        img_path = next(self._cycle)
        results = self.model.predict(str(img_path), conf=0.25, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls.item())
                cls_name = self._class_names.get(cls_id, f"class_{cls_id}")
                detections.append(Detection(
                    class_name=cls_name,
                    confidence=round(float(box.conf.item()), 3),
                    bbox=[round(v, 3) for v in box.xywhn[0].tolist()] if box.xywhn is not None
                          else [0, 0, 0, 0],
                    zone=zone,
                    source=source,
                ))
        if not detections:
            return None
        return make_alert(detections, store)


# ---------------------------------------------------------------- factory

def build_detector(mode: str, source_dir: Path | None):
    """
    Return a callable: (store) -> Alert | None, plus a description string.
    In simulation mode the callable is async-friendly (pure python, no I/O).
    """
    if mode == "simulation":
        return generate_simulated_alert, "simulation (no ML model loaded)"

    # Real inference: locate weights.
    weights = None
    if WEIGHTS_DIR.exists():
        candidates = sorted(WEIGHTS_DIR.glob("*.pt"), key=lambda p: p.name)
        if candidates:
            weights = candidates[0]
    if weights is None:
        raise FileNotFoundError(
            f"No .pt weights found in {WEIGHTS_DIR}. Drop your trained "
            "best.pt there (export from model.py on Kaggle) or use mode=simulation."
        )
    detector = YoloDetector(weights, source_dir)
    return detector.next_alert, f"inference using {weights.name}"
