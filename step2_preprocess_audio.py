"""
STEP 2 - preprocessing: turn every file into fixed 2-second, 16 kHz, mono clips.

Follows the preprocessing of Kabealo et al. (2023), Data in Brief 48:109091, Section 4:
  * gunshot peaks = samples above 5 x RMS of the whole file
  * at most one gunshot per 0.25 s
  * cut the audio into 2 s windows so that every window contains at least one gunshot;
    audio between shots that are further apart than the window is discarded

Extra handling for this project
  * Zenodo clips are already 2 s -> only padded/trimmed
  * Non-gunshot recordings (background, lions, ...) are cut into 2 s windows (capped, see config.py)
  * Kaggle gunshots get a second "noisy" copy with savanna background noise mixed in (domain-gap fix)

Output: data/processed/clips/<class_name>/*.wav  and  data/processed/clips.csv
"""
import shutil

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from scipy.signal import find_peaks
from tqdm import tqdm

import config as C

rng = np.random.default_rng(C.SEED)
N = C.CLIP_SAMPLES


def load_audio(rel_path, offset=0.0, duration=None):
    y, _ = librosa.load(str(C.ROOT / rel_path), sr=C.SR, mono=True, offset=offset, duration=duration)
    return y.astype(np.float32)


def pad_or_trim(y):
    """Force exactly N samples. Short clips are padded with noise at the clip's own noise-floor level
    (zero padding would let the model learn 'silence at the end = gunshot dataset')."""
    if len(y) >= N:
        return y[:N]
    floor = 1.4826 * np.median(np.abs(y)) if len(y) else 0.0
    pad = rng.normal(0.0, floor, N - len(y)).astype(np.float32)
    return np.concatenate([y, pad])


def normalize(y):
    if C.NORMALIZE == "peak":
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if peak > 0:
            y = y / peak * 0.9
    return y.astype(np.float32)


def detect_peaks(y):
    """Gunshot peaks: > 5 x file RMS, at most one per 0.25 s. Falls back to the loudest sample."""
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-12
    env = np.abs(y)
    peaks, _ = find_peaks(env, height=C.PEAK_RMS_MULT * rms, distance=int(C.MIN_PEAK_GAP_SEC * C.SR))
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(env))])
    return peaks


def gunshot_clips(y):
    """Return [(clip, n_peaks_in_clip)] - every clip is N samples and contains >= 1 gunshot."""
    peaks = detect_peaks(y)
    if len(y) <= N + int(0.05 * C.SR):                 # already a short clip
        return [(pad_or_trim(y), len(peaks))]
    clips, covered_until = [], -1
    pre = int(C.PRE_PEAK_SEC * C.SR)
    for p in peaks:
        if p < covered_until:                           # this peak is inside the previous clip
            continue
        start = min(max(p - pre, 0), len(y) - N)
        n_in = int(np.sum((peaks >= start) & (peaks < start + N)))
        clips.append((y[start:start + N], n_in))
        covered_until = start + N
    return clips


def noise_clips(row, quota):
    """Up to `quota` 2 s windows from a non-gunshot recording."""
    n_possible = int(row.duration // C.CLIP_SEC)
    if n_possible <= 1:
        return [pad_or_trim(load_audio(row.path))]
    if n_possible <= quota:                              # small file: read once, slice
        y = load_audio(row.path)
        return [y[i * N:(i + 1) * N] for i in range(n_possible) if len(y[i * N:(i + 1) * N]) == N]
    idx = rng.choice(n_possible, quota, replace=False)   # long file: random windows, read only those
    return [pad_or_trim(load_audio(row.path, offset=float(i) * C.CLIP_SEC, duration=C.CLIP_SEC)) for i in idx]


def save_clip(y, class_name, source, counter):
    out_dir = C.CLIPS_DIR / class_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{source}_{counter:06d}.wav"
    sf.write(str(path), normalize(y), C.SR, subtype="PCM_16")
    return path.relative_to(C.ROOT).as_posix()


def mix_background(rows, counter):
    """Add a 'noisy' copy of each Kaggle gunshot clip with savanna noise at a random SNR."""
    pool_class = next((c for c in ("background_noise", "storm") if any(r["class_name"] == c for r in rows)), None)
    if pool_class is None:
        print("[warn] no background_noise/storm clips available -> skipping noise mixing")
        return []
    pool = [r["clip_path"] for r in rows if r["class_name"] == pool_class]
    new = []
    targets = [r for r in rows if r["source"] == "kaggle" and r["variant"] == "clean"]
    for r in tqdm(targets, desc=f"mixing {pool_class} into kaggle gunshots"):
        g, _ = sf.read(str(C.ROOT / r["clip_path"]), dtype="float32")
        b, _ = sf.read(str(C.ROOT / pool[int(rng.integers(len(pool)))]), dtype="float32")
        snr = rng.uniform(*C.MIX_SNR_DB)
        rms_g = np.sqrt(np.mean(g ** 2)) + 1e-9
        rms_b = np.sqrt(np.mean(b ** 2)) + 1e-9
        mixed = g + b * (rms_g / (rms_b * 10 ** (snr / 20)))
        counter += 1
        new.append({**r, "clip_path": save_clip(mixed, "gunshot", "kaggle_noisy", counter), "variant": "noisy"})
    return new


def main():
    man = pd.read_csv(C.MANIFEST_CSV)
    if C.CLIPS_DIR.exists():
        shutil.rmtree(C.CLIPS_DIR)                       # always rebuild from scratch
    rows, counter = [], 0

    # ---- 1) gunshots
    gun = man[man.binary_name == "gunshot"]
    for r in tqdm(gun.itertuples(), total=len(gun), desc="gunshot files"):
        try:
            y = load_audio(r.path)
        except Exception as e:
            print(f"[warn] cannot read {r.path}: {e}")
            continue
        for clip, n_peaks in gunshot_clips(y):
            counter += 1
            rows.append(dict(clip_path=save_clip(clip, "gunshot", r.source, counter), class_name="gunshot",
                             binary_name="gunshot", source=r.source, subtype=r.subtype, distance_m=r.distance_m,
                             group_id=r.path, variant="clean", n_peaks=n_peaks))
    n_gun = len(rows)
    print(f"[info] {n_gun} gunshot clips")

    # ---- 2) non-gunshot (balanced against the gunshot count)
    neg = man[man.binary_name == "non_gunshot"]
    neg_classes = sorted(neg.class_name.unique())
    budget = C.MAX_CLIPS_PER_NOISE_CLASS
    if C.NEG_TO_POS_RATIO and n_gun and neg_classes:
        budget = int(np.ceil(C.NEG_TO_POS_RATIO * n_gun / len(neg_classes)))
    budget = min(C.MAX_CLIPS_PER_NOISE_CLASS, max(C.MIN_CLIPS_PER_NOISE_CLASS, budget))
    print(f"[info] up to {budget} clips for each of {neg_classes}")
    for cls in neg_classes:
        files = neg[neg.class_name == cls]
        taken = 0
        for i in tqdm(rng.permutation(len(files)), desc=cls):
            if taken >= budget:
                break
            r = next(files.iloc[[i]].itertuples())
            quota = min(C.MAX_CLIPS_PER_FILE, budget - taken)
            try:
                clips = noise_clips(r, quota)
            except Exception as e:
                print(f"[warn] cannot read {r.path}: {e}")
                continue
            for clip in clips[:quota]:
                counter += 1
                rows.append(dict(clip_path=save_clip(clip, cls, r.source, counter), class_name=cls,
                                 binary_name="non_gunshot", source=r.source, subtype="", distance_m=np.nan,
                                 group_id=r.path, variant="clean", n_peaks=0))
                taken += 1

    # ---- 3) noisy copies of Kaggle gunshots
    if C.MIX_BACKGROUND_INTO_KAGGLE:
        rows += mix_background(rows, counter)

    df = pd.DataFrame(rows)
    df.to_csv(C.CLIPS_CSV, index=False)
    print("\n", pd.crosstab(df.class_name, df.source), "\n")
    print(f"[done] {len(df)} clips -> {C.CLIPS_CSV.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
