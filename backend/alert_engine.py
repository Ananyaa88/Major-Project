"""
Alert engine: turns raw object detections into categorized risk alerts
and keeps an in-memory history of alerts.

Risk levels for a wildlife anti-poaching system:
  high   -> poacher / weapon / armed human near a boundary  (act now)
  medium -> unarmed human activity in a monitored zone       (monitor)
  low    -> normal wildlife movement, distant/low-conf hits  (log)
"""

from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

RISK_LEVELS = ("high", "medium", "low")

# Colours reused by the frontend via the /api/status endpoint.
RISK_META = {
    "high":   {"label": "High Risk",   "color": "#ef4444", "priority": 0},
    "medium": {"label": "Medium Risk", "color": "#f59e0b", "priority": 1},
    "low":    {"label": "Low Risk",    "color": "#22c55e", "priority": 2},
}

# What each class name counts as for risk scoring.
HUMAN_CLASSES = {"poacher", "human", "person", "people", "man", "hunter"}
WEAPON_CLASSES = {"weapon", "gun", "rifle", "knife", "bow", "gunshot"}
ANIMAL_CLASSES = {"elephant", "tiger", "deer", "leopard", "animal", "rhino",
                  "boar", "bear", "zebra", "giraffe", "bird"}
VEHICLE_CLASSES = {"vehicle", "car", "truck", "motorcycle", "bike"}


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: list           # [x1, y1, x2, y2] normalized 0-1
    zone: str
    source: str
    modality: str = "vision"   # vision | audio


@dataclass
class Alert:
    id: str
    timestamp: str       # ISO-8601 UTC
    risk: str            # high | medium | low
    title: str
    message: str
    zone: str
    source: str
    confidence: float
    detections: list     # list of {class_name, confidence, bbox}
    acknowledged: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class AlertStore:
    """Thread-safe-ish in-memory store. Single-process is fine for this app."""

    def __init__(self, max_history: int = 500):
        self._alerts: deque[Alert] = deque(maxlen=max_history)
        self._ids = itertools.count(1)
        self._lock_count = {"high": 0, "medium": 0, "low": 0}

    def add(self, alert: Alert) -> Alert:
        self._alerts.appendleft(alert)
        self._lock_count[alert.risk] += 1
        return alert

    def next_id(self) -> str:
        return f"ALT{next(self._ids):04d}"

    def all(self, risk: str | None = None, limit: int = 100) -> list[Alert]:
        out = list(self._alerts)
        if risk in RISK_LEVELS:
            out = [a for a in out if a.risk == risk]
        return out[:limit]

    def get(self, alert_id: str) -> Alert | None:
        return next((a for a in self._alerts if a.id == alert_id), None)

    def acknowledge(self, alert_id: str) -> bool:
        alert = self.get(alert_id)
        if alert and not alert.acknowledged:
            alert.acknowledged = True
            return True
        return False

    def stats(self) -> dict:
        total = len(self._alerts)
        acknowledged = sum(1 for a in self._alerts if a.acknowledged)
        return {
            "total": total,
            "acknowledged": acknowledged,
            "unacknowledged": total - acknowledged,
            "by_risk": dict(self._lock_count),
            "high": self._lock_count["high"],
            "medium": self._lock_count["medium"],
            "low": self._lock_count["low"],
        }


# ---------------------------------------------------------------- risk logic

def _norm(cls: str) -> str:
    return cls.strip().lower().replace(" ", "_")


def categorize_risk(detections: list[Detection]) -> str:
    """Decide an overall risk level for a set of detections in one frame."""
    if not detections:
        return "low"

    classes = [_norm(d.class_name) for d in detections]
    confidences = [d.confidence for d in detections]
    zones = [d.zone.lower() for d in detections]
    near_boundary = any("bound" in z or "gate" in z for z in zones)

    has_human = any(c in HUMAN_CLASSES for c in classes)
    has_poacher = "poacher" in classes
    has_weapon = any(c in WEAPON_CLASSES for c in classes)
    has_animal = any(c in ANIMAL_CLASSES for c in classes)
    has_vehicle = any(c in VEHICLE_CLASSES for c in classes)
    max_conf = max(confidences)

    # Armed human / poacher / weapon -> high, no matter the zone.
    if has_poacher or has_weapon or (has_human and has_weapon):
        return "high"

    # Unarmed human near a reserve boundary or gate -> high (intrusion).
    if has_human and near_boundary and max_conf >= 0.45:
        return "high"

    # Unarmed human inside monitored zone -> medium.
    if has_human and max_conf >= 0.4:
        return "medium"

    # Human but very low confidence -> keep it as medium watch, not high.
    if has_human:
        return "medium"

    # Vehicle near boundary at odd hours -> medium (could be smuggling).
    if has_vehicle and near_boundary:
        return "medium"

    # Animals are normal activity -> low.
    if has_animal:
        return "low"

    return "low"


def threat_confidence(detections: list[Detection]) -> float:
    """Confidence of the most-suspicious object (human / weapon / poacher).
    Falls back to the overall max confidence when no threat object exists,
    so a wildlife-only frame still reports a sensible number."""
    threat = [d for d in detections
              if _norm(d.class_name) in HUMAN_CLASSES
              or _norm(d.class_name) in WEAPON_CLASSES]
    if threat:
        return max(d.confidence for d in threat)
    return max((d.confidence for d in detections), default=0.0)


def build_title_message(risk: str, detections: list[Detection]) -> tuple[str, str]:
    """Return (title, message) for an alert based on its risk and detections."""
    humans = [d for d in detections if _norm(d.class_name) in HUMAN_CLASSES]
    weapons = [d for d in detections if _norm(d.class_name) in WEAPON_CLASSES]
    animals = [d for d in detections if _norm(d.class_name) in ANIMAL_CLASSES]
    vehicles = [d for d in detections if _norm(d.class_name) in VEHICLE_CLASSES]
    zones = sorted({d.zone for d in detections})
    zone_txt = zones[0] if len(zones) == 1 else ", ".join(zones)
    # Headline confidence reflects the threat object, not incidental wildlife.
    top_conf = threat_confidence(detections)

    if risk == "high":
        has_poacher = any(_norm(d.class_name) == "poacher" for d in detections)
        has_gunshot = any(_norm(d.class_name) == "gunshot" for d in detections)
        if has_gunshot and humans:
            subject = "gunshot together with a person"
        elif has_gunshot:
            subject = "gunshot"
        elif has_poacher:
            subject = "poacher"
        elif weapons:
            subject = "armed intruder"
        else:
            subject = "human intruder"   # human near a boundary, no weapon
        title = f"Poaching threat detected in {zone_txt}"
        if has_gunshot and not humans and not has_poacher:
            title = f"Gunshot detected in {zone_txt}"
        msg = (f"Possible {subject} detected in {zone_txt} at "
               f"{round(top_conf * 100)}% confidence. "
               f"{'Weapon visible. ' if weapons and not has_gunshot else ''}"
               f"Immediate ranger response recommended.")
    elif risk == "medium":
        if humans:
            title = f"Human activity in {zone_txt}"
            msg = (f"Unidentified human movement detected in {zone_txt} "
                   f"at {round(top_conf * 100)}% confidence. Monitor closely.")
        else:
            title = f"Suspicious vehicle in {zone_txt}"
            msg = (f"Vehicle detected near {zone_txt}. Verify access authorization.")
    else:
        if animals:
            species = animals[0].class_name
            title = f"Wildlife movement: {species} in {zone_txt}"
            msg = (f"{species.capitalize()} detected in {zone_txt}. "
                   f"Normal activity logged at {round(top_conf * 100)}% confidence.")
        else:
            title = f"Minor activity in {zone_txt}"
            msg = "Minor movement detected. No threat indicators present."
    return title, msg


def make_alert(detections: list[Detection], store: AlertStore) -> Alert:
    risk = categorize_risk(detections)
    title, message = build_title_message(risk, detections)
    conf = threat_confidence(detections)
    # Representative zone/source for the alert header.
    zone = detections[0].zone if detections else "Unknown"
    source = detections[0].source if detections else "Unknown"
    return Alert(
        id=store.next_id(),
        timestamp=datetime.now(timezone.utc).isoformat(),
        risk=risk,
        title=title,
        message=message,
        zone=zone,
        source=source,
        confidence=round(conf, 3),
        detections=[{"class_name": d.class_name,
                     "confidence": round(d.confidence, 3),
                     "bbox": d.bbox,
                     "modality": d.modality} for d in detections],
    )
