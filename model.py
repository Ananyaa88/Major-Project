
import random
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

# ---------------- CONFIG ----------------
DATASET_ROOT = Path("/kaggle/input/datasets/amisha2704/wildlife-poacher-image-human")
DATASET_DIR = DATASET_ROOT / "train"                 # read-only (has images/ and labels/)
OUTPUT_DIR = Path("/kaggle/working/dataset_split")   # writable
VAL_RATIO = 0.2
MODEL = "yolov8n.pt"   # use yolov8n-seg.pt if your labels are polygons
EPOCHS = 50
IMG_SIZE = 640
BATCH = 16
SEED = 42

# Optional: set your real class names (in class-ID order) to override everything.
# Example: CLASS_NAMES = ["human", "poacher", "animal"]
CLASS_NAMES = None
# ----------------------------------------

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dataset():
    images = sorted(p for p in (DATASET_DIR / "images").iterdir()
                    if p.suffix.lower() in IMG_EXTS)
    random.seed(SEED)
    random.shuffle(images)

    n_val = max(1, int(len(images) * VAL_RATIO))
    splits = {"val": images[:n_val], "train": images[n_val:]}

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split, files in splits.items():
        (OUTPUT_DIR / "images" / split).mkdir(parents=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True)
        for img in files:
            shutil.copy(img, OUTPUT_DIR / "images" / split / img.name)
            label = DATASET_DIR / "labels" / (img.stem + ".txt")
            if label.exists():
                shutil.copy(label, OUTPUT_DIR / "labels" / split / label.name)

    print(f"Train images: {len(splits['train'])} | Val images: {len(splits['val'])}")


def find_class_names():
    """1) manual CLASS_NAMES  2) any data.yaml/yml in the dataset  3) infer from label files."""
    if CLASS_NAMES:
        return list(CLASS_NAMES)

    candidates = [p for p in DATASET_ROOT.rglob("*")
                  if p.suffix.lower() in {".yaml", ".yml"}]
    for yp in candidates:
        try:
            with open(yp) as f:
                cfg = yaml.safe_load(f)
            if isinstance(cfg, dict) and "names" in cfg:
                names = cfg["names"]
                if isinstance(names, dict):
                    names = [names[k] for k in sorted(names, key=int)]
                print(f"Using class names from: {yp}")
                return list(names)
        except Exception as e:
            print(f"Could not read {yp}: {e}")

    # Fallback: infer class IDs from the label files
    print("WARNING: no data.yaml found. Inferring class IDs from labels.")
    ids = set()
    for lf in (DATASET_DIR / "labels").glob("*.txt"):
        with open(lf) as f:
            for line in f:
                if line.strip():
                    ids.add(int(float(line.split()[0])))
    names = [f"class_{i}" for i in range(max(ids) + 1)]
    print("Set CLASS_NAMES in the config to use real names.")
    return names


def write_yaml():
    names = find_class_names()
    new_cfg = {
        "path": str(OUTPUT_DIR),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(new_cfg, f, sort_keys=False)

    print(f"Classes ({len(names)}): {names}")
    return yaml_path


def main():
    split_dataset()
    yaml_path = write_yaml()

    model = YOLO(MODEL)
    model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        project="/kaggle/working/runs",
        name="my_model",
        device=0,
    )

    metrics = model.val()
    print("mAP50:", metrics.box.map50, "| mAP50-95:", metrics.box.map)

    best = YOLO(model.trainer.best)
    best.predict(
        source=str(OUTPUT_DIR / "images" / "val"),
        save=True,
        conf=0.25,
        project="/kaggle/working/runs",
        name="predictions",
    )


main()
