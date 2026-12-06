"""
Satellite corridor feature.

Separate from wildlife detection. This serves habitat corridors and
road/rail conflict hotspots, and answers "is this coordinate on a corridor?"
It does not create a detection alert and it does not change detection scores.

If wg_out/corridors.geojson and wg_out/hotspots.geojson exist (from the
corridor stage), those files are used. Otherwise a built-in demo layer for
the Corbett–Rajaji study box is served so the map still works.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = ROOT / "wg_out"

# Study window used by the corridor pipeline (W, S, E, N).
DEMO_BBOX = (78.0, 29.0, 79.3, 30.2)
NEAR_CORRIDOR_M = 800

# Demo corridors are simplified habitat links inside the study box.
# Coordinates are [lon, lat].
_DEMO_CORRIDORS = [
    {
        "name": "Ramganga forest link",
        "coordinates": [
            [78.35, 29.55], [78.55, 29.62], [78.72, 29.70],
            [78.90, 29.78], [79.05, 29.90],
        ],
    },
    {
        "name": "South ridge crossing",
        "coordinates": [
            [78.20, 29.30], [78.48, 29.38], [78.70, 29.42], [78.95, 29.48],
        ],
    },
    {
        "name": "Northern foothill link",
        "coordinates": [
            [78.40, 30.00], [78.62, 29.95], [78.85, 29.88], [79.10, 29.82],
        ],
    },
]

_DEMO_HOTSPOTS = [
    {"name": "NH road cut, Ramganga", "lat": 29.70, "lon": 78.72, "level": "HIGH", "type": "road"},
    {"name": "Rail approach, south ridge", "lat": 29.42, "lon": 78.70, "level": "MEDIUM", "type": "railway"},
    {"name": "Village edge, foothills", "lat": 29.95, "lon": 78.62, "level": "LOW", "type": "road"},
    {"name": "Highway pinch, east link", "lat": 29.90, "lon": 79.05, "level": "HIGH", "type": "road"},
]


def corridor_payload() -> dict:
    corridors, hotspots, source = _load()
    lats = [h["lat"] for h in hotspots]
    lons = [h["lon"] for h in hotspots]
    if lats and lons:
        center = [round(sum(lats) / len(lats), 4), round(sum(lons) / len(lons), 4)]
    else:
        center = [(DEMO_BBOX[1] + DEMO_BBOX[3]) / 2, (DEMO_BBOX[0] + DEMO_BBOX[2]) / 2]
    return {
        "feature": "satellite_corridor",
        "source": source,
        "bbox": list(DEMO_BBOX) if source == "demo" else _bbox_of(corridors, hotspots),
        "center": center,
        "corridors": corridors,
        "hotspots": hotspots,
        "note": (
            "Demo corridors for the study area. Run the corridor stage to replace "
            "them with the satellite model output."
            if source == "demo"
            else "Loaded from the satellite corridor pipeline output."
        ),
    }


def locate(lat: float, lon: float) -> dict:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude must be -90..90 and longitude -180..180.")
    corridors, hotspots, source = _load()
    dist_c, corridor_name = _nearest_corridor_m(lat, lon, corridors)
    inside = dist_c <= NEAR_CORRIDOR_M
    nearest = None
    dist_h = None
    if hotspots:
        nearest = min(hotspots, key=lambda h: _haversine_m(lat, lon, h["lat"], h["lon"]))
        dist_h = round(_haversine_m(lat, lon, nearest["lat"], nearest["lon"]))
    if inside and nearest and dist_h is not None and dist_h <= 2000 and nearest["level"] == "HIGH":
        summary = (
            f"Inside {corridor_name or 'a movement corridor'}, "
            f"{dist_h} m from a high-risk road or rail crossing ({nearest['name']})."
        )
    elif inside:
        summary = (
            f"Inside {corridor_name or 'a movement corridor'} "
            f"({dist_c} m from the corridor line)."
        )
    else:
        summary = f"Outside mapped corridors ({dist_c} m from the nearest line)."
    return {
        "feature": "satellite_corridor",
        "source": source,
        "lat": lat,
        "lon": lon,
        "inside_corridor": inside,
        "corridor_name": corridor_name,
        "distance_to_corridor_m": dist_c,
        "nearest_hotspot": nearest,
        "nearest_hotspot_m": dist_h,
        "summary": summary,
    }


def _load() -> tuple[dict, list[dict], str]:
    corr_path = PIPELINE_DIR / "corridors.geojson"
    hot_path = PIPELINE_DIR / "hotspots.geojson"
    if corr_path.exists() and hot_path.exists():
        corridors = json.loads(corr_path.read_text(encoding="utf-8"))
        hot_raw = json.loads(hot_path.read_text(encoding="utf-8"))
        hotspots = []
        for feat in hot_raw.get("features", []):
            props = feat.get("properties") or {}
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or [None, None]
            if geom.get("type") != "Point":
                continue
            hotspots.append({
                "name": str(props.get("type") or "hotspot"),
                "lon": float(coords[0]),
                "lat": float(coords[1]),
                "level": str(props.get("level") or "MEDIUM"),
                "type": str(props.get("type") or "road"),
            })
        return corridors, hotspots, "pipeline"

    features = []
    for line in _DEMO_CORRIDORS:
        features.append({
            "type": "Feature",
            "properties": {"name": line["name"]},
            "geometry": {"type": "LineString", "coordinates": line["coordinates"]},
        })
    return (
        {"type": "FeatureCollection", "features": features},
        list(_DEMO_HOTSPOTS),
        "demo",
    )


def _bbox_of(corridors: dict, hotspots: list[dict]) -> list[float]:
    xs, ys = [], []
    for h in hotspots:
        xs.append(h["lon"])
        ys.append(h["lat"])
    for feat in corridors.get("features", []):
        for lon, lat in _lines_of(feat.get("geometry") or {}):
            xs.append(lon)
            ys.append(lat)
    if not xs:
        return list(DEMO_BBOX)
    return [min(xs), min(ys), max(xs), max(ys)]


def _lines_of(geom: dict):
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "LineString":
        yield from coords
    elif gtype == "MultiLineString":
        for line in coords:
            yield from line
    elif gtype == "Polygon":
        for ring in coords:
            yield from ring
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                yield from ring


def _nearest_corridor_m(lat: float, lon: float, corridors: dict) -> tuple[int, str | None]:
    best = 1e12
    name = None
    for feat in corridors.get("features", []):
        geom = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        label = str(props.get("name") or props.get("usage") or "corridor")
        points = list(_lines_of(geom))
        if len(points) < 2:
            if len(points) == 1:
                d = _haversine_m(lat, lon, points[0][1], points[0][0])
                if d < best:
                    best, name = d, label
            continue
        for a, b in zip(points, points[1:]):
            d = _dist_to_segment_m(lat, lon, a[1], a[0], b[1], b[0])
            if d < best:
                best, name = d, label
    if best >= 1e12:
        return 0, None
    return int(round(best)), name


def _dist_to_segment_m(lat, lon, lat1, lon1, lat2, lon2) -> float:
    # Local equirectangular projection in metres, then point-to-segment.
    lat0 = math.radians((lat1 + lat2) / 2)
    def xy(la, lo):
        return (
            math.radians(lo) * math.cos(lat0) * 6371000,
            math.radians(la) * 6371000,
        )
    px, py = xy(lat, lon)
    ax, ay = xy(lat1, lon1)
    bx, by = xy(lat2, lon2)
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))
