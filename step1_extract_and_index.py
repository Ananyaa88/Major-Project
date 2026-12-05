"""
STEP 1 - extract every archive and build a manifest of all audio files.

What it does
  1. Unzips every .zip found in data/raw/zenodo and data/raw/kaggle into data/extracted/<source>/<zip name>/
     (also unzips zips nested inside zips; safe against "zip-slip" paths; skips work already done).
  2. Walks all extracted folders (plus any audio you already unzipped by hand inside data/raw/...)
     and writes data/manifest.csv with one row per audio file:
        path, source, group, class_name, binary_name, subtype, distance_m, duration, sr, channels

Labelling rules
  Zenodo : AR*/shotgun*/hunting_rifle* zips -> gunshot (subtype = weapon, distance_m = 10/50/150/350)
           background_noise, humanactivity, hyenas, lions, storm -> non_gunshot (class_name = zip name)
  Kaggle : every file is a gunshot; subtype = name of the folder holding the file (the gun type)
  Extra  : (v2) HARD NEGATIVES you add yourself in data/raw/extra/<class_name>/... ; every file is
           non_gunshot and class_name = the first folder name (e.g. car_backfire, door_slam, thunder)
"""
import re
import zipfile
from pathlib import Path

import librosa
import pandas as pd
import soundfile as sf
from tqdm import tqdm

import config as C

NOISE_CLASSES = ("background_noise", "humanactivity", "hyenas", "lions", "storm")


def safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract zip_path into dest once (a .done marker file records completion)."""
    marker = dest / ".done"
    if marker.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()
    print(f"[unzip] {zip_path.name} -> {dest.relative_to(C.ROOT)}")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.filename.startswith("__MACOSX"):
                continue
            target = (dest / member.filename).resolve()
            if target != dest_root and dest_root not in target.parents:
                print(f"[warn] skipping unsafe path in zip: {member.filename}")
                continue
            zf.extract(member, dest)
    marker.touch()


def extract_source(source: str) -> None:
    raw_dir = C.RAW_SOURCES[source]
    out_root = C.EXTRACT_DIR / source
    for z in sorted(raw_dir.rglob("*.zip")):
        safe_extract(z, out_root / z.stem)
    # zips inside zips (a few passes is plenty)
    for _ in range(5):
        new = 0
        for z in sorted(out_root.rglob("*.zip")):
            dest = z.parent / (z.stem + "_unzipped")
            if not (dest / ".done").exists():
                safe_extract(z, dest)
                new += 1
        if new == 0:
            break


def gather_audio(source: str):
    """Return [(path, group)] for every audio file of a source. group = first folder below the base."""
    seen, items = set(), []
    for base in (C.EXTRACT_DIR / source, C.RAW_SOURCES[source]):
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in C.AUDIO_EXTS:
                continue
            if p.name.startswith("._") or "__MACOSX" in p.parts:
                continue
            key = p.resolve()
            if key in seen:
                continue
            seen.add(key)
            rel = p.relative_to(base)
            items.append((p, rel.parts[0] if len(rel.parts) > 1 else "root"))
    return items


def describe(source: str, path: Path, group: str):
    """Return (class_name, binary_name, subtype, distance_m) or None if the file should be ignored."""
    if source == "zenodo":
        g = group.lower()
        m = re.match(r"^(ar|shotgun|hunting_rifle)_?(\d+)m", g)
        if m:
            return "gunshot", "gunshot", m.group(1), int(m.group(2))
        for noise in NOISE_CLASSES:
            if noise in g:
                return noise, "non_gunshot", "", None
        return None
    if source == "extra":
        return group, "non_gunshot", "", None
    # kaggle: all gunshots; the folder name is the gun type
    subtype = path.parent.name
    return "gunshot", "gunshot", subtype, None


def audio_info(path: Path):
    try:
        info = sf.info(str(path))
        return info.duration, info.samplerate, info.channels
    except Exception:
        try:
            y, sr = librosa.load(str(path), sr=None, mono=False)
            ch = 1 if y.ndim == 1 else y.shape[0]
            return y.shape[-1] / sr, sr, ch
        except Exception as e:
            print(f"[warn] unreadable audio skipped: {path.name} ({e})")
            return None


def main():
    rows, unknown_groups = [], set()
    for source in C.RAW_SOURCES:
        extract_source(source)
        items = gather_audio(source)
        print(f"[index] {source}: {len(items)} audio files found")
        for path, group in tqdm(items, desc=f"reading {source}"):
            desc = describe(source, path, group)
            if desc is None:
                unknown_groups.add(group)
                continue
            info = audio_info(path)
            if info is None:
                continue
            class_name, binary_name, subtype, dist = desc
            rows.append(dict(
                path=path.relative_to(C.ROOT).as_posix(), source=source, group=group,
                class_name=class_name, binary_name=binary_name, subtype=subtype, distance_m=dist,
                duration=round(info[0], 3), sr=info[1], channels=info[2]))

    if unknown_groups:
        print(f"[warn] ignored folders I could not label (rename them or edit describe()): {sorted(unknown_groups)}")
    if not rows:
        raise SystemExit("No audio found. Put the dataset zips in data/raw/zenodo and data/raw/kaggle first.")

    df = pd.DataFrame(rows)
    df.to_csv(C.MANIFEST_CSV, index=False)
    summary = df.groupby(["source", "class_name"]).agg(
        files=("path", "count"), hours=("duration", lambda s: round(s.sum() / 3600, 2)))
    print("\n", summary, "\n")
    print(f"[done] manifest with {len(df)} files -> {C.MANIFEST_CSV.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
