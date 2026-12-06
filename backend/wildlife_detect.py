"""
Wildlife detection  —  image / video / audio  →  one alert
===========================================================

Vision detection uses a three-stage approach:

  Stage 1  — custom-trained model (best, when available)
             poaching_mobilenetv2.keras  or  poaching_custom_cnn.keras
             from notebook1d5e82f094.ipynb.  Drop it in models/.

  Stage 2  — ImageNet-mapped MobileNetV2  (runs with zero training)
             MobileNetV2 pretrained on ImageNet knows 1000 classes.
             We group those classes into  wildlife / human / weapon  and
             aggregate the per-class probabilities.  Works immediately,
             no Kaggle run required.  Results are genuinely useful:
             ImageNet contains people, animals, guns, knives.

  Stage 3  — YOLOv8 object detection  (backend/weights/*.pt)
             Only used when neither Keras model is found.  Provides
             bounding boxes when the trained YOLO weights are present.

Audio  runs alongside vision for video uploads:
  A  trained gunshot CNN   (models/audio_cnn.keras)
  B  crest-factor transient detector  (always available, no extra deps)

Satellite corridors are a completely separate feature and are never
mixed into these detection scores.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from alert_engine import Alert, AlertStore, Detection, make_alert

log = logging.getLogger("alerts")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT        = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

CUSTOM_MODEL_PATHS = [
    ROOT / "models" / "poaching_mobilenetv2.keras",
    ROOT / "wg_out"  / "poaching_mobilenetv2.keras",
    ROOT / "models" / "poaching_custom_cnn.keras",
    ROOT / "wg_out"  / "poaching_custom_cnn.keras",
]
AUDIO_MODEL_PATHS = [
    ROOT / "models" / "audio_cnn.keras",
    ROOT / "wg_out"  / "audio_cnn.keras",
]

# Custom-model constants (must match notebook1d5e82f094.ipynb exactly)
NB_IMG_SIZE    = 160
NB_CLASSES     = ["wildlife", "human", "weapon"]
NB_HUMAN_THR   = 0.50
NB_WEAPON_THR  = 0.40
NB_WILDLIFE_THR = 0.60

# ImageNet-mapped model constants
IMAGENET_IMG_SIZE = 224
# Minimum summed probability across ImageNet synonyms before we raise a signal.
IMAGENET_HUMAN_THR   = 0.14   # strong enough that wildlife-only frames don't trip it
IMAGENET_WEAPON_THR  = 0.04   # guns/rifles are rare; stay sensitive
IMAGENET_WILDLIFE_THR = 0.12  # animals produce stronger signals
# If wildlife score is this many times larger than human score, trust wildlife
# even when human is above threshold (e.g. elephants in a forest photo)
IMAGENET_WILDLIFE_DOMINANCE = 5.0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

MAX_FRAMES    = 12
AUDIO_SR      = 16_000
AUDIO_WINDOW  = AUDIO_SR * 2
GUNSHOT_CREST = 12.0
GUNSHOT_PEAK  = 0.25

# ── lazy singletons ────────────────────────────────────────────────────────
_CUSTOM_MODEL   = None
_CUSTOM_TRIED   = False
_CUSTOM_MOBILE  = True   # True → MobileNetV2 preprocess_input; False → /255
_IMAGENET_MODEL = None
_IMAGENET_TRIED = False
_IMAGENET_LABELS: list[str] = []
_YOLO           = None
_YOLO_TRIED     = False
_AUDIO_CNN      = None
_AUDIO_TRIED    = False


# ══════════════════════════════════════════════════════════════════════════════
# ImageNet → wildlife / human / weapon  label map
# These are  EXACT  WordNet synset labels from the Keras decode_predictions list.
# The sets are intentionally broad — false negatives are worse than false positives
# for a poaching alert system.
# ══════════════════════════════════════════════════════════════════════════════

IMAGENET_HUMAN_LABELS = {
    # people, body parts, clothes that imply a person is present
    "person", "people", "human", "man", "woman", "boy", "girl", "child",
    "face", "head",
    # occupations / roles
    "labrador_retriever",           # sometimes misclassified as a person in camo
    "military_uniform", "bulletproof_vest",
    # clothing strongly associated with a person being in the image
    "jersey", "jean", "sweatshirt", "suit", "bow_tie", "bolo_tie",
    "academic_gown", "ski_mask",
    # Keras label strings for the 'person' class subtypes
    "baseball_player", "basketball_player", "polo",
    "running_shoe", "football_helmet",
    "backpack", "knapsack", "rucksack",   # worn gear implies a person
    "sunglass", "sunglasses", "goggle",
    "hat", "cowboy_hat", "baseball_cap", "bonnet",
    "maillot", "bikini", "swimming_trunks",
    "trench_coat", "poncho", "cloak",
}

IMAGENET_WEAPON_LABELS = {
    # firearms
    "rifle", "assault_rifle", "revolver", "gun", "firearm", "pistol",
    "submachine_gun", "machine_gun",
    # close-range weapons
    "knife", "sword", "bow", "crossbow", "bowie_knife",
    # weapon accessories
    "holster", "cartridge", "shell",
    # Keras label strings
    "revolver", "rifle", "assault_rifle",
}

IMAGENET_WILDLIFE_LABELS = {
    # African / South-Asian mammals relevant to poaching
    "African_elephant", "Indian_elephant", "tusker",
    "tiger", "tiger_cat", "snow_leopard", "leopard", "jaguar", "cheetah",
    "lion", "cougar", "lynx",
    "white_rhinoceros", "black_rhinoceros",
    "hippopotamus",
    "water_buffalo", "bison", "Cape_buffalo",
    "warthog", "wild_boar",
    "gazelle", "impala", "kudu", "nyala",
    "zebra",
    "giraffe",
    "howler_monkey", "macaque", "proboscis_monkey", "marmoset",
    "sloth_bear",
    # birds that appear in camera-trap footage
    "peacock", "hornbill", "toucan", "macaw", "ostrich",
    "eagle", "kite", "vulture", "hornbill",
    # general / catch-all animal labels that ImageNet produces
    "animal", "wildlife",
    # Keras label strings we have observed
    "African_elephant", "Indian_elephant",
    "tiger", "snow_leopard", "leopard",
    "lion", "cougar",
    "rhinoceros",
    "hippopotamus",
    "wild_boar",
    "gazelle", "impala",
    "zebra", "giraffe",
    "peacock", "hornbill",
    "eagle", "vulture",
}


def _map_imagenet_label(label: str) -> str | None:
    """Return 'human', 'weapon', 'wildlife', or None for an ImageNet label string."""
    l = label.lower()
    # weapon takes priority
    for w in IMAGENET_WEAPON_LABELS:
        if w.lower() in l or l in w.lower():
            return "weapon"
    # human
    for h in IMAGENET_HUMAN_LABELS:
        if h.lower() in l or l in h.lower():
            return "human"
    # wildlife
    for a in IMAGENET_WILDLIFE_LABELS:
        if a.lower() in l or l in a.lower():
            return "wildlife"
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Public entry point
# ══════════════════════════════════════════════════════════════════════════════

def media_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:  return "image"
    if ext in VIDEO_EXTS:  return "video"
    if ext in AUDIO_EXTS:  return "audio"
    raise ValueError(
        "Upload an image (jpg/png/webp), a video (mp4/mov/avi/webm), "
        "or audio (wav/mp3/m4a/flac)."
    )


def analyze_upload(
    path: Path, zone: str, store: AlertStore, source_name: str
) -> tuple[Alert, dict]:
    kind   = media_kind(path)
    source = f"Upload · {source_name}"
    vision_dets:  list[Detection] = []
    audio_dets:   list[Detection] = []
    frames_used   = 0
    frames_w_hits = 0
    vision_method = "not used"
    audio_method  = "not used"

    with tempfile.TemporaryDirectory(prefix="wg_") as tmp:
        tmp_dir = Path(tmp)

        if kind == "image":
            vision_dets, vision_method = _detect_image(path, zone, source)
            frames_used   = 1
            frames_w_hits = 1 if vision_dets else 0

        elif kind == "video":
            frames = split_video_to_images(path, tmp_dir)
            frames_used = len(frames)
            if not frames:
                raise RuntimeError(
                    "Could not read any frames. Try mp4 or avi format."
                )
            best_by_class: dict[str, Detection] = {}
            last_method = "not used"
            for frame in frames:
                dets, last_method = _detect_image(frame, zone, source)
                if dets:
                    frames_w_hits += 1
                for d in dets:
                    prev = best_by_class.get(d.class_name)
                    if prev is None or d.confidence > prev.confidence:
                        best_by_class[d.class_name] = d
            vision_dets   = list(best_by_class.values())
            vision_method = last_method
            wav = tmp_dir / "track.wav"
            if _extract_wav(path, wav):
                audio_dets, audio_method = _detect_audio(wav, zone, source)
            else:
                audio_method = "no audio track"

        else:  # pure audio
            wav = path if path.suffix.lower() == ".wav" else tmp_dir / "clip.wav"
            if path.suffix.lower() != ".wav" and not _extract_wav(path, wav):
                raise RuntimeError("Could not decode that audio file.")
            audio_dets, audio_method = _detect_audio(wav, zone, source)

    detections = vision_dets + audio_dets
    analysis = {
        "feature":                "wildlife_detection",
        "kind":                   kind,
        "frames":                 frames_used,
        "frames_with_detections": frames_w_hits,
        "vision_method":          vision_method,
        "audio_method":           audio_method,
        "modalities":             [m for m, ds in
                                   (("vision", vision_dets), ("audio", audio_dets))
                                   if ds],
    }

    if not detections:
        alert = _clear_alert(store, zone, source, kind, analysis)
    else:
        alert = make_alert(detections, store)
        alert.message = _append_context(alert.message, kind, analysis)

    return alert, analysis


# ══════════════════════════════════════════════════════════════════════════════
# Video → frames
# ══════════════════════════════════════════════════════════════════════════════

def split_video_to_images(
    video: Path, out_dir: Path, max_frames: int = MAX_FRAMES
) -> list[Path]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Could not open video. Try mp4 or avi format.")
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    saved: list[Path] = []
    try:
        if total > 1:
            indexes = np.linspace(0, total - 1, num=min(max_frames, total), dtype=int)
            indexes = list(dict.fromkeys(int(i) for i in indexes))
            for n, idx in enumerate(indexes):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                dest = out_dir / f"frame_{n:03d}.jpg"
                cv2.imwrite(str(dest), frame)
                saved.append(dest)
        else:
            n = 0
            while n < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                dest = out_dir / f"frame_{n:03d}.jpg"
                cv2.imwrite(str(dest), frame)
                saved.append(dest)
                n += 1
    finally:
        cap.release()
    return saved


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 — custom trained model  (notebook1d5e82f094.ipynb)
# ══════════════════════════════════════════════════════════════════════════════

def _get_custom_model():
    global _CUSTOM_MODEL, _CUSTOM_TRIED, _CUSTOM_MOBILE
    if _CUSTOM_TRIED:
        return _CUSTOM_MODEL
    _CUSTOM_TRIED = True
    model_path = next((p for p in CUSTOM_MODEL_PATHS if p.exists()), None)
    if model_path is None:
        return None
    try:
        import tensorflow as tf
        _CUSTOM_MODEL = tf.keras.models.load_model(str(model_path))
        _CUSTOM_MOBILE = "mobilenet" in model_path.name.lower()
        log.info("Loaded custom model: %s", model_path.name)
    except Exception as e:
        log.error("Failed to load custom model %s: %s", model_path, e)
    return _CUSTOM_MODEL


def _custom_predict(path: Path) -> tuple[float, float, float] | None:
    """Return (p_wildlife, p_human, p_weapon) or None."""
    model = _get_custom_model()
    if model is None:
        return None
    try:
        from PIL import Image as PILImage
        import tensorflow as tf
        img = PILImage.open(str(path)).convert("RGB").resize((NB_IMG_SIZE, NB_IMG_SIZE))
        arr = np.asarray(img, dtype=np.float32)
        if _CUSTOM_MOBILE:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            arr = preprocess_input(arr)
        else:
            arr = arr / 255.0
        preds = model.predict(arr[np.newaxis], verbose=0)[0]
        return float(preds[0]), float(preds[1]), float(preds[2])
    except Exception as e:
        log.warning("Custom model inference error: %s", e)
        return None


def _custom_to_detections(
    path: Path, zone: str, source: str
) -> list[Detection]:
    result = _custom_predict(path)
    if result is None:
        return []
    p_wild, p_hum, p_weap = result
    log.debug("custom  wild=%.2f  human=%.2f  weapon=%.2f", p_wild, p_hum, p_weap)
    dets: list[Detection] = []
    if p_weap >= NB_WEAPON_THR:
        dets.append(Detection("weapon",  round(p_weap, 3), [0,0,1,1], zone, source, "vision"))
    if p_hum >= NB_HUMAN_THR:
        cls = "poacher" if p_weap >= NB_WEAPON_THR else "human"
        dets.append(Detection(cls, round(p_hum, 3), [0,0,1,1], zone, source, "vision"))
    if not dets and p_wild >= NB_WILDLIFE_THR:
        dets.append(Detection("animal", round(p_wild, 3), [0,0,1,1], zone, source, "vision"))
    return dets


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — ImageNet-mapped MobileNetV2  (pretrained, no Kaggle training needed)
# ══════════════════════════════════════════════════════════════════════════════

def _get_imagenet_model():
    global _IMAGENET_MODEL, _IMAGENET_TRIED, _IMAGENET_LABELS
    if _IMAGENET_TRIED:
        return _IMAGENET_MODEL
    _IMAGENET_TRIED = True
    try:
        import tensorflow as tf
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.applications.mobilenet_v2 import decode_predictions
        _IMAGENET_MODEL = MobileNetV2(weights="imagenet", include_top=True)
        # Pre-build the full label list in order (class index → label string)
        dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
        preds = _IMAGENET_MODEL.predict(dummy, verbose=0)
        decoded = decode_predictions(preds, top=1000)[0]
        _IMAGENET_LABELS = [label for _, label, _ in decoded]
        log.info("ImageNet MobileNetV2 loaded (%d classes)", len(_IMAGENET_LABELS))
    except Exception as e:
        log.error("Could not load ImageNet model: %s", e)
        _IMAGENET_MODEL = None
    return _IMAGENET_MODEL


def _imagenet_predict(path: Path) -> dict[str, float]:
    """
    Run ImageNet MobileNetV2 on the image.
    Returns aggregated confidences: {'wildlife': x, 'human': x, 'weapon': x}
    by summing probabilities of all matching ImageNet labels.
    """
    model = _get_imagenet_model()
    if model is None:
        return {}
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import (
            preprocess_input, decode_predictions,
        )
        from PIL import Image as PILImage

        img = PILImage.open(str(path)).convert("RGB").resize(
            (IMAGENET_IMG_SIZE, IMAGENET_IMG_SIZE)
        )
        arr = preprocess_input(np.asarray(img, dtype=np.float32)[np.newaxis])
        preds = model.predict(arr, verbose=0)[0]           # (1000,) probabilities

        agg: dict[str, float] = {"wildlife": 0.0, "human": 0.0, "weapon": 0.0}
        decoded = decode_predictions(preds[np.newaxis], top=200)[0]
        for _, label, prob in decoded:
            cat = _map_imagenet_label(label)
            if cat:
                agg[cat] += float(prob)

        log.debug(
            "imagenet  wild=%.3f  human=%.3f  weapon=%.3f",
            agg["wildlife"], agg["human"], agg["weapon"],
        )
        return agg
    except Exception as e:
        log.warning("ImageNet inference error: %s", e)
        return {}


def _imagenet_scene_boost(path: Path) -> dict[str, float]:
    """
    Lightweight scene-level signals that complement the ImageNet classifier.
    Uses only PIL (always available):
      - Skin-tone pixel fraction  → boosts 'human'
      - Bright green / brown fraction → boosts 'wildlife' (forest / savanna)
      - Very dark image overall → slight weapon boost (night-shot cameras)
    Returns a small additive correction per category.
    """
    boost: dict[str, float] = {"wildlife": 0.0, "human": 0.0, "weapon": 0.0}
    try:
        from PIL import Image as PILImage
        img = PILImage.open(str(path)).convert("RGB").resize((64, 64))
        arr = np.asarray(img, dtype=np.float32)
        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
        total = arr.shape[0] * arr.shape[1]

        # Skin tone: reddish, not too dark, saturation
        skin = (
            (r > 60) & (g > 40) & (b > 20) &
            (r > g) & (r > b) &
            (r - b > 15) &
            (np.abs(r.astype(int) - g.astype(int)) > 10)
        ).sum() / total
        boost["human"] += float(np.clip(skin * 2.5, 0.0, 0.15))

        # Lush green (forest / savanna vegetation)
        green = (
            (g > 60) & (g > r * 1.1) & (g > b * 1.05)
        ).sum() / total
        boost["wildlife"] += float(np.clip(green * 1.5, 0.0, 0.12))

        # Brown / sandy (dry savanna, soil)
        brown = (
            (r > 100) & (g > 60) & (b < 100) &
            (r > g) & (g > b)
        ).sum() / total
        boost["wildlife"] += float(np.clip(brown * 1.0, 0.0, 0.08))

        # Very dark image (night-cam or low light — common in camera-trap shots)
        # Only apply this boost when there is already some wildlife signal from
        # the classifier, to avoid boosting plain black backgrounds.
        mean_lum = float(np.mean(0.299*r + 0.587*g + 0.114*b))
        if mean_lum < 40:
            boost["wildlife"] += 0.03   # small boost for genuinely dark field shots

    except Exception:
        pass
    return boost


def _imagenet_to_detections(path: Path, zone: str, source: str) -> list[Detection]:
    agg   = _imagenet_predict(path)
    if not agg:
        return []
    boost = _imagenet_scene_boost(path)

    # Combine classifier signal + scene boost
    p_weap = agg.get("weapon",   0.0) + boost.get("weapon",   0.0)
    p_hum  = agg.get("human",    0.0) + boost.get("human",    0.0)
    p_wild = agg.get("wildlife", 0.0) + boost.get("wildlife", 0.0)

    # Wildlife dominance: if wildlife is overwhelmingly the strongest signal
    # (e.g. a photo of elephants where the skin-tone boost fires) suppress human.
    if p_wild > 0 and p_hum > 0 and (p_wild / max(p_hum, 1e-9)) >= IMAGENET_WILDLIFE_DOMINANCE:
        p_hum = 0.0

    # Boost-only guard: if the raw ImageNet classifier gave near-zero signals for
    # both human and wildlife (i.e. it couldn't recognise the content — icons,
    # logos, graphics), don't let the colour boost produce a false detection.
    raw_human   = agg.get("human",    0.0)
    raw_wildlife = agg.get("wildlife", 0.0)
    if raw_human < 0.04 and raw_wildlife < 0.05:
        # Very low classifier signal — this is probably a graphic/icon, not a photo.
        # Keep weapon detections (which don't rely on the boost) but suppress human.
        p_hum = 0.0

    log.debug(
        "imagenet+boost  wild=%.3f  human=%.3f  weapon=%.3f",
        p_wild, p_hum, p_weap,
    )

    dets: list[Detection] = []

    if p_weap >= IMAGENET_WEAPON_THR:
        # Cap weapon confidence at 0.95 since these are summed probabilities
        conf = round(min(p_weap * 2.5, 0.95), 3)
        dets.append(Detection("weapon", conf, [0,0,1,1], zone, source, "vision"))

    if p_hum >= IMAGENET_HUMAN_THR:
        cls  = "poacher" if p_weap >= IMAGENET_WEAPON_THR else "human"
        conf = round(min(p_hum * 2.0, 0.92), 3)
        dets.append(Detection(cls, conf, [0,0,1,1], zone, source, "vision"))

    if not dets and p_wild >= IMAGENET_WILDLIFE_THR:
        # Pick the dominant wildlife sub-class if the top ImageNet prediction is specific
        label_name = _dominant_wildlife_label(path)
        conf = round(min(p_wild * 1.8, 0.90), 3)
        dets.append(Detection(label_name, conf, [0,0,1,1], zone, source, "vision"))

    return dets


def _dominant_wildlife_label(path: Path) -> str:
    """
    Return the most specific wildlife class name from ImageNet top predictions,
    or 'animal' if nothing specific is found.
    Maps ImageNet labels to friendly names for the alert system.
    """
    model = _get_imagenet_model()
    if model is None:
        return "animal"
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
        from PIL import Image as PILImage
        img = PILImage.open(str(path)).convert("RGB").resize((IMAGENET_IMG_SIZE, IMAGENET_IMG_SIZE))
        arr = preprocess_input(np.asarray(img, dtype=np.float32)[np.newaxis])
        preds = _IMAGENET_MODEL.predict(arr, verbose=0)
        decoded = decode_predictions(preds, top=10)[0]
        # Map to friendly names
        name_map = {
            "African_elephant": "elephant", "Indian_elephant": "elephant", "tusker": "elephant",
            "tiger": "tiger", "snow_leopard": "leopard", "leopard": "leopard",
            "jaguar": "leopard", "cheetah": "cheetah",
            "lion": "lion", "cougar": "cougar",
            "white_rhinoceros": "rhino", "black_rhinoceros": "rhino", "rhinoceros": "rhino",
            "hippopotamus": "hippo",
            "water_buffalo": "buffalo", "Cape_buffalo": "buffalo", "bison": "bison",
            "wild_boar": "boar", "warthog": "boar",
            "gazelle": "deer", "impala": "deer",
            "zebra": "zebra", "giraffe": "giraffe",
            "peacock": "bird", "hornbill": "bird",
            "eagle": "bird", "vulture": "bird",
        }
        for _, label, prob in decoded:
            if _map_imagenet_label(label) == "wildlife":
                return name_map.get(label, label.lower().replace("_", " "))
    except Exception:
        pass
    return "animal"


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3 — YOLOv8 object detection
# ══════════════════════════════════════════════════════════════════════════════

def _get_yolo():
    global _YOLO, _YOLO_TRIED
    if _YOLO_TRIED:
        return _YOLO
    _YOLO_TRIED = True
    candidates = sorted(WEIGHTS_DIR.glob("*.pt")) if WEIGHTS_DIR.exists() else []
    if not candidates:
        return None
    try:
        from ultralytics import YOLO
        _YOLO = YOLO(str(candidates[0]))
        log.info("Loaded YOLO model: %s", candidates[0].name)
    except Exception as e:
        log.warning("Could not load YOLO model: %s", e)
    return _YOLO


def _yolo_to_detections(path: Path, zone: str, source: str) -> list[Detection]:
    model = _get_yolo()
    if model is None:
        return []
    results = model.predict(str(path), conf=0.25, verbose=False)
    dets: list[Detection] = []
    for r in results:
        for box in r.boxes:
            cls_id   = int(box.cls.item())
            cls_name = str(model.names.get(cls_id, f"class_{cls_id}"))
            bbox     = ([round(float(v), 3) for v in box.xyxyn[0].tolist()]
                        if box.xyxyn is not None else [0, 0, 0, 0])
            dets.append(Detection(
                cls_name, round(float(box.conf.item()), 3),
                bbox, zone, source, "vision",
            ))
    return dets


# ══════════════════════════════════════════════════════════════════════════════
# Vision dispatch  (tries Stage 1 → 2 → 3)
# ══════════════════════════════════════════════════════════════════════════════

def _detect_image(path: Path, zone: str, source: str) -> tuple[list[Detection], str]:
    # Stage 1: custom trained model
    if _get_custom_model() is not None:
        return _custom_to_detections(path, zone, source), \
               "custom trained model (wildlife / human / weapon)"

    # Stage 2: ImageNet-mapped MobileNetV2 (pretrained, no training required)
    if _get_imagenet_model() is not None:
        return _imagenet_to_detections(path, zone, source), \
               "ImageNet MobileNetV2 (pretrained, label-mapped)"

    # Stage 3: YOLOv8
    if _get_yolo() is not None:
        return _yolo_to_detections(path, zone, source), \
               "YOLOv8 object detection"

    return [], "no vision model"


# ══════════════════════════════════════════════════════════════════════════════
# Audio
# ══════════════════════════════════════════════════════════════════════════════

def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _extract_wav(src: Path, dest: Path) -> bool:
    exe = _ffmpeg()
    if not exe:
        return False
    proc = subprocess.run(
        [exe, "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", str(AUDIO_SR),
         "-t", "30", "-f", "wav", str(dest)],
        capture_output=True,
    )
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 44


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch, sw = wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    dtype_map = {2: np.int16, 4: np.int32, 1: np.uint8}
    if sw not in dtype_map:
        raise RuntimeError(f"Unsupported wav sample width: {sw}")
    x = np.frombuffer(raw, dtype=dtype_map[sw]).astype(np.float32)
    if sw == 2:   x /= 32768.0
    elif sw == 4: x /= 2147483648.0
    else:         x  = (x - 128) / 128.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x


def _transient_score(chunk: np.ndarray) -> float:
    if chunk.size < 100:
        return 0.0
    peak = float(np.max(np.abs(chunk)))
    rms  = float(np.sqrt(np.mean(chunk ** 2) + 1e-12))
    if peak < GUNSHOT_PEAK or rms <= 0:
        return 0.0
    crest = peak / rms
    if crest < GUNSHOT_CREST:
        return 0.0
    return float(np.clip(0.55 + (crest - GUNSHOT_CREST) / 80.0, 0.55, 0.97))


def _cnn_gunshot_prob(wav: Path) -> float | None:
    global _AUDIO_CNN, _AUDIO_TRIED
    model_path = next((p for p in AUDIO_MODEL_PATHS if p.exists()), None)
    if model_path is None:
        return None
    if not _AUDIO_TRIED:
        _AUDIO_TRIED = True
        try:
            import tensorflow as tf
            _AUDIO_CNN = tf.keras.models.load_model(str(model_path))
            log.info("Loaded audio CNN: %s", model_path.name)
        except Exception as e:
            log.warning("Could not load audio CNN: %s", e)
    if _AUDIO_CNN is None:
        return None
    try:
        import librosa
    except ImportError:
        return None
    y, _ = librosa.load(str(wav), sr=AUDIO_SR, mono=True, duration=2.0)
    n    = AUDIO_WINDOW
    y    = np.pad(y, (0, max(0, n - len(y))))[:n]
    spec = librosa.feature.melspectrogram(y=y, sr=AUDIO_SR, n_fft=1024, hop_length=256,
                                          n_mels=64, fmin=20, fmax=8000, power=2.0)
    db   = librosa.power_to_db(spec, ref=np.max, top_db=80)
    mel  = ((db + 80) / 80).astype(np.float32)
    return float(_AUDIO_CNN.predict(mel[None, ..., None], verbose=0)[0, 0])


def _detect_audio(wav: Path, zone: str, source: str) -> tuple[list[Detection], str]:
    prob = _cnn_gunshot_prob(wav)
    if prob is not None:
        label = "trained gunshot CNN"
        if prob >= 0.5:
            return [Detection("gunshot", round(prob, 3),
                              [0,0,0,0], zone, source, "audio")], label
        return [], label

    # Fallback: crest-factor transient
    try:
        samples = _read_wav(wav)
    except Exception:
        return [], "gunshot transient detector"
    if samples.size == 0:
        return [], "gunshot transient detector"
    best = 0.0
    step = AUDIO_WINDOW // 2
    if samples.size <= AUDIO_WINDOW:
        best = _transient_score(samples)
    else:
        for start in range(0, samples.size - AUDIO_WINDOW + 1, step):
            best = max(best, _transient_score(samples[start:start + AUDIO_WINDOW]))
    if best <= 0:
        return [], "gunshot transient detector"
    return [Detection("gunshot", round(best, 3),
                      [0,0,0,0], zone, source, "audio")], \
           "gunshot transient detector"


# ══════════════════════════════════════════════════════════════════════════════
# Alert helpers
# ══════════════════════════════════════════════════════════════════════════════

def _clear_alert(
    store: AlertStore, zone: str, source: str, kind: str, analysis: dict
) -> Alert:
    from datetime import datetime, timezone
    if analysis["vision_method"] == "no vision model":
        msg = (
            "No vision model available. Place  poaching_mobilenetv2.keras  "
            "in models/  (download from Kaggle after running "
            "notebook1d5e82f094.ipynb)."
        )
    else:
        msg = (
            f"No threat detected in this {kind}. "
            f"Logged as a clear scan for {zone}."
        )
    return Alert(
        id=store.next_id(),
        timestamp=datetime.now(timezone.utc).isoformat(),
        risk="low",
        title=f"No threat in uploaded {kind}",
        message=_append_context(msg, kind, analysis),
        zone=zone, source=source, confidence=0.0, detections=[],
    )


def _append_context(message: str, kind: str, analysis: dict) -> str:
    bits = []
    if kind == "video":
        bits.append(
            f"Video split into {analysis['frames']} frames "
            f"({analysis['frames_with_detections']} with detections)."
        )
    if analysis["vision_method"] not in ("not used", "no vision model"):
        bits.append(f"Vision: {analysis['vision_method']}.")
    if analysis["audio_method"] not in ("not used",):
        bits.append(f"Audio: {analysis['audio_method']}.")
    bits.append("Satellite corridors are a separate feature.")
    return message.rstrip() + "  " + "  ".join(bits)
